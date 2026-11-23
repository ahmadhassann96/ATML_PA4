"""Sampler validation, isolated model costs, speculative benchmarks and standalone draft quality.

  python -m task3.bench --steps toy                 # 100,000-sequence Markov chi-square check (+ negative control)
  python -m task3.bench --steps validate            # tokenizer/template agreement, split-prefill, cache rollback
  python -m task3.bench --steps costs               # isolated prefill / decode-step / verify costs -> c, v
  python -m task3.bench --steps bench               # primary EOS-aware 64-token benchmark (resumable)
  python -m task3.bench --steps fixed64 unmerged    # ignore-EOS throughput diagnostic; unmerged-adapter timing
  python -m task3.bench --steps quality             # standalone answer quality (512 math / 32 short)
  --drafts original on_s6304 --limit 4              # restrict for smoke tests

Benchmark protocol: target = Qwen2.5-1.5B-Instruct, drafts = original 0.5B + the four merged LoRA students;
gamma in {2,4}; T=1, top-p=1; 120 prompts; 2 paired repetitions (seeds shared by every draft and gamma).
Every speculative run has an adjacent target-only run of the same prompt (same seed), with the order
(spec first / target first) alternating by (prompt index + rep + gamma index); draft order is reversed in rep 1.
Both samplers synchronise CUDA at phase boundaries: prefill, draft proposals, target verification,
accept/residual sampling, cache rollback/advancement; host overhead = total - sum(phases).

Outputs (results/task3/bench/): toy_check.json, validation.json, costs.json, runs_<suite>.jsonl, quality.jsonl.
"""
from __future__ import annotations

import argparse
import json
import time
from typing import Dict, List, Optional

import torch

from .common import (DRAFT_ID, GAMMAS, RESULTS_DIR, all_runs, chat_ids, derived_seed, draft_revision, eos_ids,
                     free_cuda, load_original_draft, load_target, load_tokenizer, model_environment, peak_stats,
                     reset_peak, save_json, sync, time_fn)
from .data import EVAL_CAPS, N_FIXED64, SPEED_CAP, score_answer, test_prompts, train_pool
from .distill import ADAPTERS, load_draft
from .lora import apply_lora, load_adapter_file, load_adapter_state
from .specdec import probs, run_toy_check, speculative_generate, target_generate

OUT = RESULTS_DIR / "bench"
DRAFTS = ["original"] + all_runs()
REPS = (0, 1)
WARMUP_PROMPT = "Write one sentence about the weather."


def _gen(device="cuda", seed=0):
    return torch.Generator(device=device).manual_seed(seed)


def _append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _done_keys(path, fields):
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {tuple(json.loads(l)[k] for k in fields) for l in f if l.strip()}


# ----------------------------------------------------------------------------- toy
def step_toy(n: int, log=print) -> None:
    r = run_toy_check(n=n)
    save_json(r, OUT / "toy_check.json")
    for x in r["runs"]:
        log(f"toy residual={x['residual']} gamma={x['gamma']}: chi2={x['chi2']:.1f} (df {x['df']}) "
            f"p={x['p_value']:.3g} min E={x['min_expected']:.0f} -> {'PASS' if x['passes'] else 'FAIL'}")
    log(f"toy check all_pass={r['all_pass']}")


# ----------------------------------------------------------------------------- validation
@torch.inference_mode()
def _split_prefill_check(model, ids: List[int], cont: List[int]) -> Dict:
    from transformers import DynamicCache
    full = model(input_ids=torch.tensor([ids + cont], device=model.device)).logits[0].float()
    ref = full[len(ids) - 1:]                           # predicts cont[0..] and the token after cont
    cache = DynamicCache()
    model(input_ids=torch.tensor([ids[:-1]], device=model.device), past_key_values=cache, use_cache=True)
    inc = []
    for t in [ids[-1]] + cont:
        inc.append(model(input_ids=torch.tensor([[t]], device=model.device), past_key_values=cache,
                         use_cache=True).logits[0, -1].float())
    inc = torch.stack(inc)
    # rollback: crop 5 tokens, re-feed them as one verification chunk, compare with the fresh forward
    keep = len(ids) - 1 + len(cont) + 1 - 5
    cache.crop(keep)
    seq = ids + cont
    chunk = model(input_ids=torch.tensor([seq[keep:]], device=model.device), past_key_values=cache,
                  use_cache=True).logits[0].float()
    chunk_ref = full[keep:]
    return {"incremental_max_abs_logit_diff": float((inc - ref).abs().max()),
            "incremental_argmax_agree": float((inc.argmax(-1) == ref.argmax(-1)).float().mean()),
            "incremental_max_prob_diff": float((inc.softmax(-1) - ref.softmax(-1)).abs().max()),
            "crop_refeed_max_abs_logit_diff": float((chunk - chunk_ref).abs().max()),
            "crop_refeed_max_prob_diff": float((chunk.softmax(-1) - chunk_ref.softmax(-1)).abs().max()),
            "cache_len_after": cache.get_seq_length(), "expected_cache_len": len(seq),
            "all_finite": bool(torch.isfinite(full).all() and torch.isfinite(inc).all())}


@torch.inference_mode()
def _recorded_vs_fresh(model, ids: List[int], res) -> Dict:
    seq = ids + res.tokens
    full = model(input_ids=torch.tensor([seq], device=model.device)).logits[0].float()
    fresh = probs(full[len(ids) - 1:len(seq) - 1])
    rec = torch.stack(res.target_probs).to(fresh.device)
    return {"n_tokens": len(res.tokens), "max_prob_diff_vs_fresh_forward": float((rec - fresh).abs().max()),
            "hit_eos": res.hit_eos, "rounds": res.rounds, "accepted": res.accepted, "paths": res.paths}


def step_validate(log=print) -> None:
    from transformers import AutoTokenizer
    tok = load_tokenizer()
    dtok = AutoTokenizer.from_pretrained(DRAFT_ID, revision=draft_revision())
    texts = [t["text"] for t in test_prompts()] + [p["text"] for p in train_pool()]
    mismatch = [i for i, s in enumerate(texts) if chat_ids(tok, s) != chat_ids(dtok, s)]
    eos = eos_ids(tok)
    out: Dict = {"tokenizer": {"n_prompts": len(texts), "chat_template_mismatches": len(mismatch),
                               "eos_ids": eos, "eos_tokens": tok.convert_ids_to_tokens(eos),
                               "vocab_target_tok": len(tok), "vocab_draft_tok": len(dtok),
                               "example_prompt": tok.decode(chat_ids(tok, texts[0]))}}
    target, _ = load_target()
    draft, _ = load_original_draft()
    out["tokenizer"]["config_vocab"] = {"target": target.config.vocab_size, "draft": draft.config.vocab_size}
    assert target.config.vocab_size == draft.config.vocab_size, "target/draft vocabularies differ"
    tp = test_prompts()
    sel = [next(t for t in tp if t["workload"] == w) for w in ("math", "short_familiar", "short_shifted")]
    out["split_prefill"] = []
    for p in sel:
        ids = chat_ids(tok, p["text"])
        cont = target_generate(target, ids, 24, _gen(seed=1), (), profile=False).tokens
        for name, m in (("target", target), ("draft", draft)):
            out["split_prefill"].append(dict(prompt_id=p["prompt_id"], model=name, **_split_prefill_check(m, ids, cont)))
    out["recorded_vs_fresh"] = []
    for p in sel:
        ids = chat_ids(tok, p["text"])
        for gamma, max_new in ((4, 64), (2, 33), (4, 1), (1, 7)):
            res = speculative_generate(target, draft, ids, gamma, max_new, _gen(seed=7), eos, record_probs=True)
            out["recorded_vs_fresh"].append(dict(prompt_id=p["prompt_id"], sampler="spec", gamma=gamma, max_new=max_new,
                                                 len_ok=len(res.tokens) <= max_new,
                                                 eos_last_only=all(t not in eos for t in res.tokens[:-1]),
                                                 **_recorded_vs_fresh(target, ids, res)))
        res = target_generate(target, ids, 64, _gen(seed=7), eos, record_probs=True)
        out["recorded_vs_fresh"].append(dict(prompt_id=p["prompt_id"], sampler="target", gamma=0, max_new=64,
                                             **_recorded_vs_fresh(target, ids, res)))
    # self-speculation: draft == target must accept (almost) every proposal
    ids = chat_ids(tok, sel[0]["text"])
    res = speculative_generate(target, target, ids, 4, 40, _gen(seed=3), eos)
    out["self_speculation"] = {"accepted": res.accepted, "examined": res.examined, "rounds": res.rounds,
                               "n_tokens": len(res.tokens), "paths": res.paths}
    out["env"] = model_environment()
    save_json(out, OUT / "validation.json")
    worst = max(r["max_prob_diff_vs_fresh_forward"] for r in out["recorded_vs_fresh"])
    log(f"validate: template mismatches {len(mismatch)}, worst recorded-vs-fresh prob diff {worst:.2e}, "
        f"self-spec accepted {res.accepted}/{res.examined}")


# ----------------------------------------------------------------------------- isolated costs
@torch.inference_mode()
def _model_costs(model, base_ids: List[int], lengths=(128, 512, 1024), ks=(1, 3, 5), reps: int = 20) -> List[Dict]:
    from transformers import DynamicCache
    out = []
    for L in lengths:
        ids = (base_ids * (L // len(base_ids) + 1))[:L]
        x = torch.tensor([ids], device=model.device)
        pre = time_fn(lambda: model(input_ids=x, use_cache=True, logits_to_keep=1), reps=10, warmup=3)
        cache = DynamicCache()
        model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1)
        row = {"context": L, "prefill_ms": pre["median_ms"]}
        for k in ks:
            y = torch.tensor([ids[:k]], device=model.device)

            def step():
                model(input_ids=y, past_key_values=cache, use_cache=True, logits_to_keep=k)
                cache.crop(L)
            r = time_fn(step, reps=reps, warmup=5)
            row[f"forward_{k}tok_ms"] = r["median_ms"]
            row[f"forward_{k}tok_std_ms"] = r["std_ms"]
        out.append(row)
    return out


def step_costs(log=print) -> None:
    tok = load_tokenizer()
    base_ids = chat_ids(tok, test_prompts()[0]["text"])
    res: Dict = {"reps": 20, "unit": "ms (median, CUDA-synchronised)", "models": {}}
    sync()
    t0 = time.perf_counter()
    target, t_load = load_target()
    x = torch.tensor([base_ids], device="cuda")
    with torch.inference_mode():
        sync(); t1 = time.perf_counter(); target(input_ids=x); sync()
    res["warm_setup"] = {"target_load_s": t_load, "target_first_forward_s": time.perf_counter() - t1}
    res["models"]["target"] = _model_costs(target, base_ids)
    for d in ["original"] + [r for r in all_runs() if (ADAPTERS / f"{r}.pt").exists()][:1]:
        m, load_s = load_draft(d)
        with torch.inference_mode():
            sync(); t1 = time.perf_counter(); m(input_ids=x); sync()
        res["warm_setup"][f"{d}_load_s"] = load_s
        res["warm_setup"][f"{d}_first_forward_s"] = time.perf_counter() - t1
        res["models"][f"draft_{d}"] = _model_costs(m, base_ids, ks=(1,))
        del m
        free_cuda()
    runs = [r for r in all_runs() if (ADAPTERS / f"{r}.pt").exists()]
    if runs:
        m, _ = load_original_draft()
        apply_lora(m, 0)
        load_adapter_state(m, load_adapter_file(ADAPTERS / f"{runs[0]}.pt")["state"])
        res["models"][f"draft_{runs[0]}_unmerged"] = _model_costs(m, base_ids, ks=(1,))
        del m
        free_cuda()
    ratios = []
    for i, row in enumerate(res["models"]["target"]):
        d = res["models"]["draft_original"][i]
        r = {"context": row["context"], "c": d["forward_1tok_ms"] / row["forward_1tok_ms"]}
        for g in GAMMAS:
            r[f"v_gamma{g}"] = row[f"forward_{g + 1}tok_ms"] / row["forward_1tok_ms"]
        ratios.append(r)
    res["ratios_original_draft"] = ratios
    res["total_s"] = time.perf_counter() - t0
    res["env"] = model_environment()
    save_json(res, OUT / "costs.json")
    log(f"costs: {ratios}")


# ----------------------------------------------------------------------------- speculative benchmark
def _row(res, **kw) -> Dict:
    s = res.summary()
    s.update(kw)
    return s


def _run_suite(suite: str, prompts: List[Dict], drafts: List[str], max_new: int, ignore_eos: bool,
               reps=REPS, gammas=GAMMAS, unmerged: bool = False, log=print) -> None:
    tok = load_tokenizer()
    eos = eos_ids(tok)
    path = OUT / f"runs_{suite}.jsonl"
    fields = ("draft", "gamma", "rep", "prompt_id", "mode")
    done = _done_keys(path, fields)
    target, _ = load_target()
    warm_ids = chat_ids(tok, WARMUP_PROMPT)
    enc = {p["prompt_id"]: chat_ids(tok, p["text"]) for p in prompts}
    for rep in reps:
        order = drafts if rep % 2 == 0 else list(reversed(drafts))
        for d in order:
            gs = list(gammas) if rep % 2 == 0 else list(reversed(gammas))
            label = f"{d}_unmerged" if unmerged else d
            if all((label, g, rep, p["prompt_id"], m) in done for g in gs for p in prompts for m in ("spec", "target")):
                continue
            if unmerged:
                draft, _ = load_original_draft()
                apply_lora(draft, 0)
                load_adapter_state(draft, load_adapter_file(ADAPTERS / f"{d}.pt")["state"])
            else:
                draft, _ = load_draft(d)
            for _ in range(2):  # warm-up of both paths (not recorded)
                speculative_generate(target, draft, warm_ids, 4, 16, _gen(seed=0), eos)
                target_generate(target, warm_ids, 16, _gen(seed=0), eos)
            static_mem = torch.cuda.memory_allocated()
            for gi, g in enumerate(gs):
                t0 = time.perf_counter()
                for j, p in enumerate(prompts):
                    pid = p["prompt_id"]
                    seed = derived_seed("bench", suite, rep, pid)
                    spec_first = (j + rep + gi) % 2 == 0
                    for mode in (("spec", "target") if spec_first else ("target", "spec")):
                        if (label, g, rep, pid, mode) in done:
                            continue
                        base = reset_peak()
                        if mode == "spec":
                            res = speculative_generate(target, draft, enc[pid], g, max_new, _gen(seed=seed), eos,
                                                       ignore_eos=ignore_eos)
                        else:
                            res = target_generate(target, enc[pid], max_new, _gen(seed=seed), eos, ignore_eos=ignore_eos)
                        mem = peak_stats(base)
                        _append(path, _row(res, suite=suite, draft=label, gamma=g, rep=rep, prompt_id=pid,
                                           domain=p["domain"], workload=p["workload"], mode=mode, seed=seed,
                                           order="spec_first" if spec_first else "target_first",
                                           prompt_len=len(enc[pid]), max_new=max_new, ignore_eos=ignore_eos,
                                           static_allocated=static_mem, **mem))
                log(f"  [{suite}] rep {rep} draft {label} gamma {g}: {len(prompts)} prompts "
                    f"({time.perf_counter() - t0:.0f}s)")
            del draft
            free_cuda()
    del target
    free_cuda()


def step_quality(models: List[str], reps=REPS, limit: Optional[int] = None, log=print) -> None:
    tok = load_tokenizer()
    eos = eos_ids(tok)
    path = OUT / "quality.jsonl"
    done = _done_keys(path, ("model", "rep", "prompt_id"))
    prompts = test_prompts()[:limit] if limit else test_prompts()
    for name in models:
        if all((name, r, p["prompt_id"]) in done for r in reps for p in prompts):
            continue
        model, _ = load_target() if name == "target" else load_draft(name)
        for rep in reps:
            t0 = time.perf_counter()
            for p in prompts:
                if (name, rep, p["prompt_id"]) in done:
                    continue
                seed = derived_seed("quality", rep, p["prompt_id"])
                res = target_generate(model, chat_ids(tok, p["text"]), EVAL_CAPS[p["domain"]], _gen(seed=seed), eos,
                                      profile=False)
                text = tok.decode([t for t in res.tokens if t not in eos])
                _append(path, dict(model=name, rep=rep, prompt_id=p["prompt_id"], domain=p["domain"],
                                   workload=p["workload"], seed=seed, n_tokens=len(res.tokens), hit_eos=res.hit_eos,
                                   cap=EVAL_CAPS[p["domain"]], text=text, gold=p["answer"],
                                   **score_answer(p, text, res.hit_eos)))
            log(f"  quality {name} rep {rep}: {time.perf_counter() - t0:.0f}s")
        del model
        free_cuda()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", required=True,
                    choices=["toy", "validate", "costs", "bench", "fixed64", "unmerged", "quality"])
    ap.add_argument("--drafts", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N prompts (smoke tests)")
    ap.add_argument("--toy-n", type=int, default=100_000)
    a = ap.parse_args()
    available = ["original"] + [r for r in all_runs() if (ADAPTERS / f"{r}.pt").exists()]
    drafts = a.drafts or available
    prompts = test_prompts()
    if a.limit:
        prompts = prompts[:a.limit]
    fixed = [p for p in test_prompts() if p["domain"] == "math"][:N_FIXED64]
    if "toy" in a.steps:
        step_toy(a.toy_n)
    if "validate" in a.steps:
        step_validate()
    if "costs" in a.steps:
        step_costs()
    if "bench" in a.steps:
        _run_suite("primary", prompts, drafts, SPEED_CAP, ignore_eos=False)
    if "fixed64" in a.steps:
        _run_suite("fixed64", fixed[:a.limit] if a.limit else fixed, drafts, SPEED_CAP, ignore_eos=True)
    if "unmerged" in a.steps:
        runs = [d for d in drafts if d != "original"][:1]
        if runs:
            _run_suite("unmerged", fixed[:a.limit] if a.limit else fixed, runs, SPEED_CAP, ignore_eos=True,
                       reps=(0,), unmerged=True)
            _run_suite("unmerged", fixed[:a.limit] if a.limit else fixed, runs, SPEED_CAP, ignore_eos=True, reps=(0,))
    if "quality" in a.steps:
        step_quality(["target"] + drafts, limit=a.limit)


if __name__ == "__main__":
    main()
