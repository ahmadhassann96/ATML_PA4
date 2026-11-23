"""Part C: pretrained KV-cache memory with Qwen/Qwen2.5-1.5B-Instruct (FP16, SDPA, greedy).

  python -m task2.part_c --steps validate          # C1 full-cache reference checks
  python -m task2.part_c --steps evaluate          # C2-C5 on all 180 prompts (resumable)
  python -m task2.part_c --steps bench             # C5 packed encode/decode + decode-step timing
  python -m task2.part_c --limit 6 --steps evaluate   # smoke test

Protocol per prompt
  1. The user text is wrapped once with the tokenizer's chat template (add_generation_prompt=True).
     The pre-question context is every token before the token containing "QUESTION_BEGIN"; the
     question suffix (question + template tail) is identical for every policy.
  2. The context is prefilled once in FP16 with SDPA -> full cache (L positions).
  3. The case-specific budget = actual packed bytes of the uniform INT4 cktv cache of those L
     positions (verified against the formula).
  4. Each policy compresses the context cache, the suffix is run on it (absolute rotary positions
     L..L+S-1 are kept; cache_position follows the physical cache length), then greedy decoding
     (<= 10 new tokens) produces the answer; the gold code is also teacher-forced for its NLL and
     teacher-forced logit KL against the FP16 reference.
Policies: fp16 (reference), evict_sink_recent, evict_question, int4_tt, int4_cktv, hybrid_int2_cktv.

Outputs (results/task2/part_c/): validation.json, per_prompt.jsonl (one row per prompt x policy),
selections/<id>.json (fixed qualitative set), bench.json, environment.json.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .common import (DATA_DIR, RESULTS_DIR, Timer, _json_default, environment_info, free_cuda, is_oom, load_json, peak_stats,
                     read_jsonl, reset_peak, save_json, set_seed, source_revisions, time_fn)
from .kvcache import (GROUP, RECENT, SINK, CacheShape, Compressed, cache_from_tensors, cache_kv,
                      cache_shape_from_config, clone_cache, compress_evict, layout_pair, compress_fp16, compress_hybrid, compress_quant, make_cache, pack_tensor,
                      question_scores, unpack_tensor)

OUT = RESULTS_DIR / "part_c"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_NEW = 10
POLICIES = ["fp16", "evict_sink_recent", "evict_question", "int4_tt", "int4_cktv", "hybrid_int2_cktv"]
# fixed a priori qualitative set: case 00 of every (length, position) cell with 2 distractors
QUAL_IDS = [f"KV-{n}-{p}-2-00" for n in (2048, 4096) for p in ("start", "middle", "end")]
CODE_RE = re.compile(r"(?<!\d)(\d{5})(?!\d)")


# ----------------------------------------------------------------------------- model / data
def load_model(revision: Optional[str] = None, device: str = "cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=revision, torch_dtype=torch.float16,
                                                 attn_implementation="sdpa").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def load_cases() -> List[Dict]:
    return read_jsonl(DATA_DIR / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz")


def encode_case(tok, case: Dict) -> Dict:
    """Tokenise with the chat template; locate the question split and evidence/code tokens via
    character offsets (gold spans are used for evaluation only, never by a policy)."""
    user = case["user_text"]
    text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    ids_ref = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=True, add_generation_prompt=True)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids = enc["input_ids"]
    assert ids == list(ids_ref), "offset tokenisation differs from chat-template tokenisation"
    offs = enc["offset_mapping"]
    base = text.index(user)
    split_char = base + user.index("QUESTION_BEGIN")
    split = next(i for i, (s, e) in enumerate(offs) if e > split_char)
    ev_s, ev_e = base + case["evidence_char_start"], base + case["evidence_char_end"]
    ev_text = user[case["evidence_char_start"]:case["evidence_char_end"]]
    code_s = ev_s + ev_text.rindex(case["code"])
    code_e = code_s + len(case["code"])
    ev_tok = [i for i, (s, e) in enumerate(offs) if s < ev_e and e > ev_s]
    code_tok = [i for i, (s, e) in enumerate(offs) if s < code_e and e > code_s]
    assert ev_tok and max(ev_tok) < split, "evidence must lie in the pre-question context"
    gold = tok.encode(case["code"], add_special_tokens=False)
    return {"ids": ids, "split": split, "evidence_tokens": ev_tok, "code_tokens": code_tok, "gold_ids": gold,
            "n_tokens": len(ids), "context_len": split, "suffix_len": len(ids) - split}


def extract_code(text: str) -> str:
    m = CODE_RE.search(text)
    return m.group(1) if m else ""


def eos_ids(tok) -> set:
    s = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0:
            s.add(i)
    return s


# ----------------------------------------------------------------------------- decoding primitives
def _forward(model, cache, ids: torch.Tensor, abs_pos: int, tracker=None, keep: int = 1):
    phys = cache.get_seq_length()
    n = ids.shape[1]
    out = model(input_ids=ids, past_key_values=cache, use_cache=True,
                position_ids=torch.arange(abs_pos, abs_pos + n, device=ids.device)[None],
                cache_position=torch.arange(phys, phys + n, device=ids.device), logits_to_keep=keep)
    if tracker is not None:
        tracker.after_step(cache)
    return out.logits[0].float()


@torch.no_grad()
def run_policy(model, comp: Compressed, suffix: torch.Tensor, gold: List[int], eos: set,
               ref: Optional[Dict] = None) -> Dict:
    """Suffix -> teacher-forced gold code (on a copy) -> greedy decoding."""
    dev = suffix.device
    L = comp.context_len
    S = suffix.shape[1]
    res: Dict = {}
    with Timer() as t:
        first = _forward(model, comp.cache, suffix, L, comp.tracker)[-1]
    res["suffix_ms"] = t.seconds * 1e3
    res["first_logits_finite"] = bool(torch.isfinite(first).all())
    # teacher forcing on a copy of the post-suffix state
    tf_cache = clone_cache(comp.cache)
    tf_tracker = comp.tracker.copy() if comp.tracker is not None else None
    tf_logits = [first]
    for j, g in enumerate(gold[:-1]):
        tf_logits.append(_forward(model, tf_cache, torch.tensor([[g]], device=dev), L + S + j, tf_tracker)[-1])
    tf = torch.stack(tf_logits)                                  # (n_gold, V)
    logp = torch.log_softmax(tf, -1)
    nll = -logp[torch.arange(len(gold)), torch.tensor(gold)].sum().item()
    res["ref_answer_nll"] = nll
    res["ref_answer_nll_per_token"] = nll / len(gold)
    del tf_cache
    # greedy decoding
    gen: List[int] = []
    nxt = int(first.argmax())
    with Timer() as t:
        for step in range(MAX_NEW):
            gen.append(nxt)
            if nxt in eos:
                break
            logits = _forward(model, comp.cache, torch.tensor([[nxt]], device=dev), L + S + step, comp.tracker)[-1]
            nxt = int(logits.argmax())
    res["decode_ms"] = t.seconds * 1e3
    res["generated_ids"] = gen
    res["n_generated"] = len(gen)
    if ref is not None:
        p_ref = torch.log_softmax(ref["tf_logits"], -1)
        kl = (p_ref.exp() * (p_ref - logp)).sum(-1)              # KL(ref || policy) per position
        res["kl_post_prefill"] = kl[0].item()
        res["kl_teacher_forced_mean"] = kl.mean().item()
        res["top1_agree_post_prefill"] = bool(tf[0].argmax() == ref["tf_logits"][0].argmax())
    res["tf_logits"] = tf
    if comp.tracker is not None:
        res["live_quant_bytes_end"] = comp.tracker.live_bytes(comp.cache)
        res["groups_quantized_during_decode"] = comp.tracker.groups_added
    return res


# ----------------------------------------------------------------------------- C1 validation
@torch.no_grad()
def validate(model, tok, cases: List[Dict], device, n: int = 6) -> Dict:
    """Full forward vs split prefill (+chunked suffix, +token-by-token suffix); 100%-retention through
    the cache-editing path vs ordinary generate(); finiteness; position-ID preservation check."""
    eos = eos_ids(tok)
    rows = []
    for case in [c for c in cases if c["id"] in QUAL_IDS][:n]:
        e = encode_case(tok, case)
        ids = torch.tensor([e["ids"]], device=device)
        L, S = e["split"], e["suffix_len"]
        full = model(input_ids=ids, use_cache=False, logits_to_keep=S).logits[0].float()       # (S,V)
        pre = model(input_ids=ids[:, :L], use_cache=True)
        cache = pre.past_key_values
        split_chunk = _forward(model, clone_cache(cache), ids[:, L:], L, keep=S)
        c2 = clone_cache(cache)
        step_logits = torch.stack([_forward(model, c2, ids[:, L + j:L + j + 1], L + j)[-1] for j in range(S)])
        # 100% retention through the editing path: gather all indices per layer and rebuild
        all_idx = torch.arange(L, device=device)
        edited = make_cache([(k.index_select(2, all_idx), v.index_select(2, all_idx)) for k, v in cache_kv(cache)])
        comp = Compressed("fp16_edit_all", edited, L, L, {})
        r = run_policy(model, comp, ids[:, L:], e["gold_ids"], eos)
        hf = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW, do_sample=False, num_beams=1,
                            pad_token_id=tok.eos_token_id, eos_token_id=list(eos))[0, ids.shape[1]:].tolist()
        # wrong-position control: evict half of the middle context but feed suffix positions as if the
        # cache were contiguous (positions restart at the physical length) -> should differ from correct
        keep = torch.cat([torch.arange(0, L // 4), torch.arange(L // 2, L)]).to(device)
        ev = [(k.index_select(2, keep), v.index_select(2, keep)) for k, v in cache_kv(cache)]
        right = _forward(model, make_cache(ev), ids[:, L:], L)[-1]
        wrong = _forward(model, make_cache(ev), ids[:, L:], len(keep))[-1]

        def md(a, b):
            return (a - b).abs().max().item()

        def kl(a, b):
            pa = torch.log_softmax(a, -1)
            return (pa.exp() * (pa - torch.log_softmax(b, -1))).sum(-1).max().item()

        rows.append({
            "id": case["id"], "context_len": L, "suffix_len": S,
            "full_vs_split_chunk_maxabs": md(full, split_chunk), "full_vs_split_chunk_maxKL": kl(full, split_chunk),
            "full_vs_tokenwise_maxabs": md(full, step_logits), "full_vs_tokenwise_maxKL": kl(full, step_logits),
            "argmax_agree_all_positions": bool((full.argmax(-1) == step_logits.argmax(-1)).all()),
            "edited_100pct_generated": r["generated_ids"], "hf_generate": hf,
            "edited_matches_hf_generate": r["generated_ids"] == hf[:len(r["generated_ids"])],
            "edited_first_vs_full_last_maxabs": md(r["tf_logits"][0], full[-1]),
            "all_finite": bool(torch.isfinite(full).all() and torch.isfinite(step_logits).all()),
            "position_control_correct_vs_wrong_maxabs": md(right, wrong),
        })
        print(rows[-1], flush=True)
        del cache, pre, edited
        free_cuda()
    return {"checks": rows, "tolerance_note": "FP16 SDPA; chunked vs token-wise kernels differ in accumulation order"}


# ----------------------------------------------------------------------------- C2-C5 evaluation
@torch.no_grad()
def evaluate_case(model, tok, case: Dict, device, cs: CacheShape, save_selection: bool = False) -> List[Dict]:
    eos = eos_ids(tok)
    e = encode_case(tok, case)
    ids = torch.tensor([e["ids"]], device=device)
    L = e["split"]
    suffix = ids[:, L:]
    gold = e["gold_ids"]
    free_cuda()
    base = reset_peak()
    with Timer() as t_pre:
        cache = model(input_ids=ids[:, :L], use_cache=True, logits_to_keep=1).past_key_values
    prefill = {"prefill_ms": t_pre.seconds * 1e3, **{f"prefill_{k}": v for k, v in peak_stats(base).items()}}
    kv = cache_kv(cache)
    # case-specific budget: actual packed bytes of uniform INT4 cktv
    with Timer() as t_ref_q:
        ref_int4 = compress_quant(kv, L, cs, 4, "cktv")
    budget = ref_int4.bytes["total"]
    assert budget == cs.quant_bytes(L, 4)
    # question-aware scores (shared by evict_question and the hybrid)
    with Timer() as t_sc:
        scores, _ = question_scores(model, cache, suffix, L)
    kv = cache_kv(cache)
    ev_set = set(e["evidence_tokens"])
    code_set = set(e["code_tokens"])
    rows, ref = [], None
    shared = {"id": case["id"], "target_tokens": case["target_tokens"], "position": case["position"],
              "distractors": case["distractors"], "code": case["code"], "n_tokens": e["n_tokens"],
              "context_len": L, "suffix_len": e["suffix_len"], "budget_bytes": budget,
              "fp16_context_bytes": cs.fp16_bytes(L), **prefill}
    selections = {}
    for pol in POLICIES:
        free_cuda()
        base = reset_peak()
        with Timer() as t_c:
            if pol == "fp16":
                comp = compress_fp16(kv, L, cs)
            elif pol == "evict_sink_recent":
                comp = compress_evict(kv, L, cs, budget, "sink_recent")
            elif pol == "evict_question":
                comp = compress_evict(kv, L, cs, budget, "question", scores)
            elif pol == "int4_tt":
                comp = compress_quant(kv, L, cs, 4, "tt")
            elif pol == "int4_cktv":
                comp = compress_quant(kv, L, cs, 4, "cktv")
            elif pol == "hybrid_int2_cktv":
                comp = compress_hybrid(kv, L, cs, budget, scores, bits=2, layout="cktv")
        r = run_policy(model, comp, suffix, gold, eos, ref=ref)
        mem = peak_stats(base)
        text = tok.decode(r["generated_ids"], skip_special_tokens=True)
        pred = extract_code(text)
        row = {**shared, "policy": pol, "prediction": pred, "generated_text": text,
               "exact_match": pred == case["code"], "compress_ms": t_c.seconds * 1e3,
               "scoring_ms": t_sc.seconds * 1e3 if pol in ("evict_question", "hybrid_int2_cktv") else 0.0,
               "physical_len": comp.physical_len, "bytes": comp.bytes,
               "realized_bytes": comp.bytes["total"],
               "frac_fp16_bytes": comp.bytes["total"] / cs.fp16_bytes(L),
               "within_budget": comp.bytes["total"] <= budget if pol != "fp16" else None,
               "info": comp.info,
               # decode-time shared FP16 component: suffix + generated tokens (all policies)
               "decode_component_fp16_bytes": cs.per_token_layer_fp16 * cs.n_layers * (e["suffix_len"] + r["n_generated"]),
               **{f"{k}": v for k, v in mem.items()},
               **{k: v for k, v in r.items() if k not in ("tf_logits", "generated_ids")},
               "generated_ids": r["generated_ids"]}
        if comp.tracker is None:
            row["total_live_bytes_end"] = row["realized_bytes"] + row["decode_component_fp16_bytes"]
        else:
            row["total_live_bytes_end"] = r["live_quant_bytes_end"]["total"]
        if comp.kept is not None:
            per_layer_ev = [len(ev_set & set(ix.tolist())) / len(ev_set) for ix in comp.kept]
            per_layer_code = [len(code_set & set(ix.tolist())) / len(code_set) for ix in comp.kept]
            row["evidence_retained_mean"] = float(np.mean(per_layer_ev))
            row["evidence_retained_min_layer"] = float(np.min(per_layer_ev))
            row["code_tokens_retained_mean"] = float(np.mean(per_layer_code))
            row["code_all_layers"] = float(np.mean([c == 1.0 for c in per_layer_code]))
            if save_selection:
                selections[pol] = [ix.tolist() for ix in comp.kept]
        if pol == "fp16":
            ref = {"tf_logits": r["tf_logits"]}
            row["kl_post_prefill"] = 0.0
            row["kl_teacher_forced_mean"] = 0.0
        rows.append(row)
        del comp
    ref_ok = rows[0]["exact_match"]
    for row in rows:
        row["reference_correct"] = ref_ok
    rows[0]["int4_reference_compress_ms"] = t_ref_q.seconds * 1e3
    if save_selection:
        save_json({"id": case["id"], "evidence_tokens": e["evidence_tokens"], "code_tokens": e["code_tokens"],
                   "context_len": L, "ids": e["ids"], "selections": selections,
                   "scores_layer_mean": torch.stack(scores).mean(0).cpu().numpy(),
                   "generations": {r["policy"]: r["generated_text"] for r in rows}},
                  OUT / "selections" / f"{case['id']}.json")
    del cache, kv, scores
    return rows


# ----------------------------------------------------------------------------- C5 systems benchmark
@torch.no_grad()
def bench(model, device, cs1: CacheShape, reps: int = 10) -> List[Dict]:
    rows = []
    for B in (1, 8):
        for L in (2048, 4096):
            cs = CacheShape(cs1.n_layers, cs1.n_kv_heads, cs1.head_dim, B)
            free_cuda()
            g = torch.Generator(device="cpu").manual_seed(6304 + B * 10000 + L)
            try:
                kv = [(torch.randn(B, cs.n_kv_heads, L, cs.head_dim, generator=g).half().to(device),
                       torch.randn(B, cs.n_kv_heads, L, cs.head_dim, generator=g).half().to(device))
                      for _ in range(cs.n_layers)]
            except RuntimeError as exc:
                rows.append({"B": B, "L": L, "status": "OOM allocating cache" if is_oom(exc) else str(exc)[:200]})
                continue
            tok_in = torch.randint(0, 1000, (B, 1), device=device)
            pos = torch.full((B, 1), L, device=device)
            cpos = torch.tensor([L], device=device)

            def fp16_step(cache):
                model(input_ids=tok_in, past_key_values=cache, use_cache=True, position_ids=pos,
                      cache_position=cpos, logits_to_keep=1)
                cache.crop(L)

            rec_fp = {"B": B, "L": L, "method": "fp16", "serialized_bytes": cs.fp16_bytes(L)}
            try:
                cache = cache_from_tensors(kv)
                base = reset_peak()
                rec_fp["decode_step"] = time_fn(lambda: fp16_step(cache), reps=reps)
                rec_fp.update(peak_stats(base))
                rec_fp["status"] = "ok"
                del cache
            except RuntimeError as exc:
                rec_fp["status"] = "OOM" if is_oom(exc) else str(exc)[:200]
            rows.append(rec_fp)
            for bits, layout in ((4, "cktv"), (4, "tt"), (2, "cktv")):
                rec = {"B": B, "L": L, "method": f"int{bits}_{layout}", "bits": bits, "layout": layout}
                free_cuda()
                try:
                    kl_, vl_ = layout_pair(layout)
                    Lq = (L // GROUP) * GROUP

                    def encode():
                        return [(pack_tensor(k[:, :, :Lq], bits, kl_), pack_tensor(v[:, :, :Lq], bits, vl_))
                                for k, v in kv]

                    rec["pack"] = time_fn(encode, reps=reps)
                    packed = encode()
                    nbytes = sum(pk.nbytes + pv.nbytes for pk, pv in packed) + sum(
                        (k[:, :, Lq:].numel() + v[:, :, Lq:].numel()) * 2 for k, v in kv)
                    rec["serialized_bytes"] = nbytes
                    rec["formula_bytes"] = cs.quant_bytes(L, bits)
                    assert nbytes == rec["formula_bytes"]
                    bufs = [(torch.empty_like(k), torch.empty_like(v)) for k, v in kv]

                    def decode():
                        for (pk, pv), (bk, bv), (k, v) in zip(packed, bufs, kv):
                            bk[:, :, :Lq] = unpack_tensor(pk)
                            bv[:, :, :Lq] = unpack_tensor(pv)
                            bk[:, :, Lq:] = k[:, :, Lq:]
                            bv[:, :, Lq:] = v[:, :, Lq:]

                    rec["unpack_dequant"] = time_fn(decode, reps=reps)
                    decode()
                    cache = cache_from_tensors(bufs)

                    def unpack_and_step():
                        decode()
                        for layer, (bk, bv) in zip(cache.layers, bufs):
                            layer.keys, layer.values = bk, bv
                        fp16_step(cache)

                    base = reset_peak()
                    rec["decode_step_with_unpack"] = time_fn(unpack_and_step, reps=reps)
                    rec.update(peak_stats(base))
                    rec["status"] = "ok"
                    del packed, bufs, cache
                except RuntimeError as exc:
                    rec["status"] = "OOM" if is_oom(exc) else str(exc)[:200]
                rows.append(rec)
                print(B, L, rec["method"], rec.get("status"), flush=True)
            del kv
    return rows


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=["validate", "evaluate", "bench"],
                    choices=["validate", "evaluate", "bench", "lengths"])
    ap.add_argument("--revision", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT, help="output directory")
    args = ap.parse_args()
    OUT = args.out
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed()
    revision = args.revision
    lock = source_revisions()
    if revision is None and lock:
        revision = lock["revisions"].get("model_target")
    model, tok = load_model(revision, device)
    cs = cache_shape_from_config(model.config)
    env = environment_info({"model_id": MODEL_ID, "model_revision": getattr(model.config, "_commit_hash", revision),
                            "tokenizer": tok.name_or_path, "dtype": "float16",
                            "attn_implementation": model.config._attn_implementation,
                            "cache_shape": cs.__dict__, "group": GROUP, "sink": SINK, "recent": RECENT,
                            "max_new_tokens": MAX_NEW})
    save_json(env, OUT / "environment.json")
    cases = load_cases()
    if args.limit:
        cases = cases[:: max(1, len(cases) // args.limit)][:args.limit]
    if "lengths" in args.steps:
        save_json([{"id": c["id"], **{k: v for k, v in encode_case(tok, c).items()
                                      if k in ("n_tokens", "context_len", "suffix_len")}} for c in cases],
                  OUT / "lengths.json")
    if "validate" in args.steps:
        save_json(validate(model, tok, load_cases(), device), OUT / "validation.json")
    if "evaluate" in args.steps:
        path = OUT / "per_prompt.jsonl"
        done = set()
        if path.exists() and not args.force:
            done = {r["id"] for r in read_jsonl(path)}
        elif path.exists():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        for i, case in enumerate(cases):
            if case["id"] in done:
                continue
            rows = evaluate_case(model, tok, case, device, cs, save_selection=case["id"] in QUAL_IDS)
            with open(path, "a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, default=_json_default) + "\n")
            print(i, case["id"], " ".join(f"{r['policy']}={int(r['exact_match'])}" for r in rows), flush=True)
    if "bench" in args.steps:
        save_json(bench(model, device, cs), OUT / "bench.json")


if __name__ == "__main__":
    main()
