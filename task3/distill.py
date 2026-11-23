"""Off-policy and on-policy forward-KL distillation of the 0.5B student (LoRA) towards the 1.5B teacher.

  python -m task3.distill --steps train merge                      # 2 methods x 2 seeds, then merge
  python -m task3.distill --steps train --methods on --seeds 6304  # one run
  python -m task3.distill --steps train --quota-scale 0.01         # smoke test (400 tokens)

Objective (both methods): L = 1/|H| sum_{h in H} KL(p_T(.|h) || q_theta(.|h)) over the full common vocabulary at
every supervised response prefix h; teacher probabilities are soft targets (the sampled token is never a label).
  off-policy: H from a frozen teacher-response collection, prepared BEFORE training by walking the prompt
              schedule (one teacher sample per pool prompt reached, `--collection-samples` K per prompt;
              the v-th visit of a prompt re-uses sample v mod K), then cycled deterministically to the quota.
  on-policy:  H from a fresh response of the CURRENT student (LoRA as updated so far, no gradient through
              sampling) for every presentation, scored by the teacher.
Budget: 30,000 math + 10,000 short-form teacher-scored response tokens per run; caps 192/32; T=1, top-p=1.
One optimizer update per 256 teacher-scored tokens (last update: 40,000 mod 256 = 64 tokens); a response that
crosses an update boundary is split there (the remainder is re-scored by a student forward after the step);
the KL sum is divided by the number of tokens in its update. A response that hits the category quota is scored
only up to the quota (recorded as quota_truncated). AdamW(3e-4, wd 0.01, constant LR), FP16 autocast + dynamic
GradScaler, unscale -> clip global norm 1.0 -> step; skipped (overflow) updates are recorded.

Outputs (results/task3/distill/<run>/): config.json, collection.jsonl.gz (off), presentations.jsonl.gz,
updates.jsonl, summary.json; adapters in results/task3/checkpoints/adapters/<run>.pt; merged FP16 drafts in
results/task3/checkpoints/merged/<run>/ (+ merge.json with merged-vs-unmerged logit error).
"""
from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .common import (CKPT_DIR, DRAFT_ID, METHODS, RESULTS_DIR, SEED, TRAIN_SEEDS, all_runs, chat_ids, derived_seed,
                     draft_revision, eos_ids, free_cuda, load_causal_lm, load_original_draft, load_target,
                     load_tokenizer, model_environment, n_params, peak_stats, reset_peak, run_name, save_json, sync,
                     write_jsonl)
from .data import CAPS, QUOTA, PromptSchedule, test_prompts, train_pool
from .lora import (ALPHA, DROPOUT, R, TARGET_MODULES, apply_lora, load_adapter_file, load_adapter_state,
                   lora_parameters, merge_lora, save_adapter, set_lora_enabled)
from .specdec import target_generate

OUT = RESULTS_DIR / "distill"
ADAPTERS = CKPT_DIR / "adapters"
MERGED = CKPT_DIR / "merged"

TOKENS_PER_UPDATE = 256
LR, WD, CLIP = 3e-4, 0.01, 1.0


# ----------------------------------------------------------------------------- pieces
def forward_kl(teacher_logits: torch.Tensor, student_logits: torch.Tensor) -> torch.Tensor:
    """Per-position KL(p_T || q_S) in FP32 over the full vocabulary. [n, V] x [n, V] -> [n]."""
    assert teacher_logits.shape == student_logits.shape, (teacher_logits.shape, student_logits.shape)
    lp = F.log_softmax(teacher_logits.float(), dim=-1)
    lq = F.log_softmax(student_logits.float(), dim=-1)
    return (lp.exp() * (lp - lq)).sum(-1)


def rollout(model, prompt_ids: Sequence[int], cap: int, seed: int, eos: Sequence[int]) -> Dict:
    gen = torch.Generator(device=model.device).manual_seed(seed)
    sync()
    t0 = time.perf_counter()
    r = target_generate(model, prompt_ids, cap, gen, eos, temperature=1.0, profile=False)
    sync()
    return {"response": r.tokens, "termination": "eos" if r.hit_eos else "cap", "gen_s": time.perf_counter() - t0}


@torch.inference_mode()
def teacher_logits(teacher, prompt_ids: Sequence[int], response: Sequence[int], n: int) -> torch.Tensor:
    """Teacher logits predicting response[0..n-1]: one forward over prompt + response[:n-1]."""
    ids = list(prompt_ids) + list(response[:n - 1])
    x = torch.tensor([ids], device=teacher.device)
    return teacher(input_ids=x, use_cache=False, logits_to_keep=n).logits[0].clone()


def _autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


# ----------------------------------------------------------------------------- presentations
def offpolicy_collection(teacher, sched: PromptSchedule, seed: int, eos, caps, samples_per_prompt: int,
                         log) -> List[Dict]:
    """Walk the schedule to the quota, generating each needed teacher sample once (frozen before training)."""
    collection: Dict[tuple, Dict] = {}
    plan = []
    while not sched.done():
        p = sched.next()
        k = p["visit"] % samples_per_prompt
        key = (p["source_id"], k)
        if key not in collection:
            rs = derived_seed("teacher-rollout", seed, p["source_id"], k)
            r = rollout(teacher, p["ids"], caps[p["category"]], rs, eos)
            collection[key] = dict(source_id=p["source_id"], category=p["category"], sample=k, rollout_seed=rs, **r)
        c = collection[key]
        n = sched.consume(p["category"], len(c["response"]))
        plan.append(dict(source_id=p["source_id"], category=p["category"], visit=p["visit"], sample=k,
                         prompt_ids=p["ids"], response=c["response"], rollout_seed=c["rollout_seed"],
                         termination=c["termination"], n_scored=n, quota_truncated=n < len(c["response"]),
                         producer="teacher", gen_s=0.0))
        if len(plan) % 200 == 0:
            log(f"  collection: {len(plan)} presentations, {len(collection)} teacher samples, {sched.scored}")
    log(f"  collection done: {len(collection)} teacher samples for {len(plan)} presentations")
    return list(collection.values()), plan


def onpolicy_presentations(student, sched: PromptSchedule, seed: int, eos, caps, state: Dict) -> Iterator[Dict]:
    """Fresh current-student rollouts, generated lazily so each uses the latest adapter weights."""
    idx = 0
    while not sched.done():
        p = sched.next()
        rs = derived_seed("student-rollout", seed, idx)
        r = rollout(student, p["ids"], caps[p["category"]], rs, eos)
        n = sched.consume(p["category"], len(r["response"]))
        yield dict(source_id=p["source_id"], category=p["category"], visit=p["visit"], prompt_ids=p["ids"],
                   response=r["response"], rollout_seed=rs, termination=r["termination"], n_scored=n,
                   quota_truncated=n < len(r["response"]), producer=f"student@update{state['updates']}",
                   gen_s=r["gen_s"])
        idx += 1


# ----------------------------------------------------------------------------- training
def train_run(method: str, seed: int, teacher, student, pool: List[Dict], eos: Sequence[int], out_dir: Path,
              quota: Optional[Dict[str, int]] = None, caps: Optional[Dict[str, int]] = None,
              tokens_per_update: int = TOKENS_PER_UPDATE, lr: float = LR, collection_samples: int = 1,
              log=print) -> Dict:
    """Train one LoRA student in place (adapters must already be applied). `pool` items need an `ids` field."""
    assert method in METHODS
    quota = dict(quota or QUOTA)
    caps = dict(caps or CAPS)
    dev = next(student.parameters()).device
    out_dir.mkdir(parents=True, exist_ok=True)
    params = lora_parameters(student)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=WD)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    sched = PromptSchedule(pool, seed, quota)
    total_quota = sum(quota.values())
    cost = {"teacher_generation_s": 0.0, "student_rollout_s": 0.0, "teacher_scoring_s": 0.0,
            "student_fwd_bwd_s": 0.0, "optimizer_s": 0.0}
    state = {"updates": 0}
    base_mem = reset_peak()
    t_run = time.perf_counter()

    if method == "off":
        t0 = time.perf_counter()
        collection, plan = offpolicy_collection(teacher, sched, seed, eos, caps, collection_samples, log)
        sync()
        cost["teacher_generation_s"] = time.perf_counter() - t0
        write_jsonl(out_dir / "collection.jsonl.gz", collection)
        presentations: Iterator[Dict] = iter(plan)
    else:
        presentations = onpolicy_presentations(student, sched, seed, eos, caps, state)

    done_tokens = 0                       # teacher-scored tokens consumed by finished or running updates
    upd_tokens = {"math": 0, "short": 0}
    upd_size = min(tokens_per_update, total_quota)
    acc = 0
    loss_acc = 0.0
    t_upd = time.perf_counter()
    pres_log, upd_log = [], []
    for k, pr in enumerate(presentations):
        cost["student_rollout_s"] += pr["gen_s"]
        n = pr["n_scored"]
        if n == 0:
            continue
        t0 = time.perf_counter()
        tl = teacher_logits(teacher, pr["prompt_ids"], pr["response"], n)
        sync()
        t_score = time.perf_counter() - t0
        cost["teacher_scoring_s"] += t_score
        pos, t_train, segments = 0, 0.0, 0
        while pos < n:
            kk = min(n - pos, upd_size - acc)
            t0 = time.perf_counter()
            ids = list(pr["prompt_ids"]) + list(pr["response"][:pos + kk - 1])
            x = torch.tensor([ids], device=dev)
            with _autocast(dev):
                sl = student(input_ids=x, use_cache=False, logits_to_keep=kk).logits[0]
            kl = forward_kl(tl[pos:pos + kk], sl)
            loss = kl.sum() / upd_size
            scaler.scale(loss).backward()
            sync()
            dt = time.perf_counter() - t0
            t_train += dt
            cost["student_fwd_bwd_s"] += dt
            loss_acc += float(kl.detach().sum())
            upd_tokens[pr["category"]] += kk
            acc += kk
            pos += kk
            segments += 1
            if acc == upd_size:
                t0 = time.perf_counter()
                scaler.unscale_(opt)
                gn = float(torch.nn.utils.clip_grad_norm_(params, CLIP))
                scale_before = scaler.get_scale() if scaler.is_enabled() else 1.0
                scaler.step(opt)
                scaler.update()
                scale_after = scaler.get_scale() if scaler.is_enabled() else 1.0
                opt.zero_grad(set_to_none=True)
                sync()
                cost["optimizer_s"] += time.perf_counter() - t0
                done_tokens += upd_size
                state["updates"] += 1
                skipped = (scale_after < scale_before) or not torch.isfinite(torch.tensor(gn)).item()
                upd_log.append(dict(update=state["updates"], tokens=upd_size, cum_tokens=done_tokens,
                                    tokens_math=upd_tokens["math"], tokens_short=upd_tokens["short"],
                                    kl=loss_acc / upd_size, lr=lr, grad_norm=gn, scale=scale_before,
                                    skipped=bool(skipped), seconds=time.perf_counter() - t_upd,
                                    elapsed=time.perf_counter() - t_run))
                if state["updates"] % 10 == 0 or done_tokens == total_quota:
                    log(f"  [{method} s{seed}] update {state['updates']} tokens {done_tokens}/{total_quota} "
                        f"KL {loss_acc / upd_size:.4f} gn {gn:.3f}{' SKIPPED' if skipped else ''}")
                upd_tokens = {"math": 0, "short": 0}
                acc, loss_acc = 0, 0.0
                upd_size = min(tokens_per_update, total_quota - done_tokens)
                t_upd = time.perf_counter()
        pres_log.append(dict(index=k, source_id=pr["source_id"], category=pr["category"], visit=pr["visit"],
                             sample=pr.get("sample"), producer=pr["producer"], rollout_seed=pr["rollout_seed"],
                             response_ids=pr["response"], response_len=len(pr["response"]),
                             termination=pr["termination"], n_scored=n, quota_truncated=pr["quota_truncated"],
                             split_segments=segments, gen_s=pr["gen_s"], score_s=t_score, train_s=t_train))
        del tl
    assert acc == 0 and done_tokens == total_quota, (acc, done_tokens, total_quota)
    wall = time.perf_counter() - t_run
    write_jsonl(out_dir / "presentations.jsonl.gz", pres_log)
    write_jsonl(out_dir / "updates.jsonl", upd_log)
    lens = {c: [p["response_len"] for p in pres_log if p["category"] == c] for c in quota}
    summary = {
        "method": method, "seed": seed, "updates": state["updates"],
        "skipped_updates": sum(u["skipped"] for u in upd_log),
        "teacher_scored_tokens": {c: sum(p["n_scored"] for p in pres_log if p["category"] == c) for c in quota},
        "presentations": len(pres_log),
        "presentations_by_category": {c: len(v) for c, v in lens.items()},
        "unique_prompts": len({p["source_id"] for p in pres_log}),
        "mean_response_len": {c: (sum(v) / len(v) if v else None) for c, v in lens.items()},
        "eos_fraction": {c: (sum(p["termination"] == "eos" for p in pres_log if p["category"] == c) / max(1, len(lens[c])))
                         for c in quota},
        "quota_truncated_presentations": sum(p["quota_truncated"] for p in pres_log),
        "split_presentations": sum(p["split_segments"] > 1 for p in pres_log),
        "final_kl": upd_log[-1]["kl"] if upd_log else None,
        "first_kl": upd_log[0]["kl"] if upd_log else None,
        "costs_s": cost, "wall_s": wall,
        "teacher_samples": len(collection) if method == "off" else 0,
        "peak_memory": peak_stats(base_mem),
    }
    save_json(summary, out_dir / "summary.json")
    return summary


# ----------------------------------------------------------------------------- driver
def encode_pool(tok) -> List[Dict]:
    pool = train_pool()
    for p in pool:
        p["ids"] = chat_ids(tok, p["text"])
    return pool


def step_train(methods, seeds, quota_scale: float, collection_samples: int, force: bool, log=print) -> None:
    tok = load_tokenizer()
    eos = eos_ids(tok)
    pool = encode_pool(tok)
    test = test_prompts()
    overlap = {p["text"] for p in pool} & {t["text"] for t in test}
    assert not overlap, f"training/test prompt overlap: {len(overlap)}"
    quota = {c: max(1, int(round(v * quota_scale))) for c, v in QUOTA.items()}
    teacher, t_load = load_target()
    for method in methods:
        for seed in seeds:
            name = run_name(method, seed)
            out_dir = OUT / name
            if (out_dir / "summary.json").exists() and (ADAPTERS / f"{name}.pt").exists() and not force:
                log(f"{name}: done, skipping")
                continue
            log(f"=== train {name} quota {quota}")
            torch.manual_seed(seed)
            student, s_load = load_original_draft()
            total = n_params(student)
            wrapped = apply_lora(student, seed)
            trainable = n_params(student, trainable_only=True)
            cfg = dict(method=method, seed=seed, quota=quota, caps=CAPS, temperature=1.0, top_p=1.0,
                       tokens_per_update=TOKENS_PER_UPDATE, lr=LR, weight_decay=WD, lr_schedule="constant",
                       clip=CLIP, optimizer="AdamW", amp="fp16 autocast + dynamic GradScaler", lora=dict(
                           r=R, alpha=ALPHA, dropout=DROPOUT, targets=list(TARGET_MODULES),
                           init="A ~ kaiming_uniform(a=sqrt(5)) with torch.Generator(seed), B = 0",
                           n_wrapped=len(wrapped)),
                       collection_samples=collection_samples if method == "off" else None,
                       student_params_total=total, adapter_params=trainable, eos_ids=eos,
                       schedule="seeded round-robin per category; lowest consumed-quota fraction first",
                       env=model_environment({"teacher_load_s": t_load, "student_load_s": s_load}))
            save_json(cfg, out_dir / "config.json")
            summary = train_run(method, seed, teacher, student, pool, eos, out_dir, quota=quota,
                                collection_samples=collection_samples, log=log)
            save_adapter(student, ADAPTERS / f"{name}.pt", {"method": method, "seed": seed, "base": DRAFT_ID,
                                                            "base_revision": draft_revision()})
            log(f"{name}: {summary['updates']} updates, KL {summary['first_kl']:.4f} -> {summary['final_kl']:.4f}, "
                f"wall {summary['wall_s']:.0f}s")
            del student
            free_cuda()


@torch.inference_mode()
def compare_logits(a, b, prompts: List[List[int]]) -> Dict:
    md, mean_abs, kls, maxp = 0.0, [], [], 0.0
    for ids in prompts:
        x = torch.tensor([ids], device=a.device)
        la, lb = a(input_ids=x).logits[0].float(), b(input_ids=x).logits[0].float()
        d = (la - lb).abs()
        md = max(md, float(d.max()))
        mean_abs.append(float(d.mean()))
        pa, pb = la.softmax(-1), lb.softmax(-1)
        maxp = max(maxp, float((pa - pb).abs().max()))
        kls.append(float((pa * (pa.clamp_min(1e-30).log() - pb.clamp_min(1e-30).log())).sum(-1).max()))
    return {"max_abs_logit_diff": md, "mean_abs_logit_diff": sum(mean_abs) / len(mean_abs),
            "max_prob_diff": maxp, "max_token_kl": max(kls), "n_prompts": len(prompts)}


def merged_draft(run: str, device: str = "cuda"):
    """Fresh FP16 0.5B backbone + adapter, merged in FP32 and cast once to FP16. Returns (model, merge_s)."""
    model, _ = load_original_draft(device)
    apply_lora(model, 0)
    load_adapter_state(model, load_adapter_file(ADAPTERS / f"{run}.pt")["state"])
    sync()
    t0 = time.perf_counter()
    merge_lora(model)
    sync()
    return model, time.perf_counter() - t0


def step_merge(runs, force: bool, save_merged: bool = True, log=print) -> None:
    tok = load_tokenizer()
    tp = test_prompts()
    prompts = [chat_ids(tok, t["text"]) for t in tp[:6] + tp[60:66]]
    for run in runs:
        dest = MERGED / run
        if (dest / "merge.json").exists() and not force:
            log(f"{run}: merged, skipping")
            continue
        merged, merge_s = merged_draft(run)
        unmerged, _ = load_original_draft()
        apply_lora(unmerged, 0)
        load_adapter_state(unmerged, load_adapter_file(ADAPTERS / f"{run}.pt")["state"])
        err = compare_logits(merged, unmerged, prompts)
        set_lora_enabled(unmerged, False)
        base_vs_merged = compare_logits(merged, unmerged, prompts)
        t0 = time.perf_counter()
        if save_merged:
            merged.save_pretrained(dest, safe_serialization=True)
            tok.save_pretrained(dest)
        save_s = time.perf_counter() - t0
        rec = {"run": run, "merge_s": merge_s, "save_s": save_s, "merged_vs_unmerged": err,
               "merged_vs_original_base": base_vs_merged,
               "note": "unmerged = FP16 base + LoRA wrapper (adapter matmuls in FP16, no autocast)"}
        save_json(rec, dest / "merge.json")
        log(f"{run}: merge {merge_s * 1e3:.1f} ms, merged-vs-unmerged max|dlogit| {err['max_abs_logit_diff']:.3g}")
        del merged, unmerged
        free_cuda()


def load_draft(run: str, device: str = "cuda"):
    """'original' or a trained run: the saved merged checkpoint if present, else merge on the fly."""
    if run == "original":
        return load_original_draft(device)
    d = MERGED / run
    if (d / "config.json").exists():
        return load_causal_lm(d, None, device)
    m, _ = merged_draft(run, device)
    return m, 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=["train", "merge"], choices=["train", "merge"])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(TRAIN_SEEDS))
    ap.add_argument("--quota-scale", type=float, default=1.0, help="smoke tests only")
    ap.add_argument("--collection-samples", type=int, default=1, help="teacher samples per prompt (off-policy)")
    ap.add_argument("--no-save-merged", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if "train" in a.steps:
        step_train(a.methods, a.seeds, a.quota_scale, a.collection_samples, a.force)
    if "merge" in a.steps:
        step_merge([run_name(m, s) for m in a.methods for s in a.seeds], a.force, not a.no_save_merged)


if __name__ == "__main__":
    main()
