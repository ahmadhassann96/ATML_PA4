"""Prefix banks and common-prefix distribution alignment.

  python -m task3.banks --steps generate     # missing banks: teacher/original_draft fallback, exact-spec, students
  python -m task3.banks --steps score        # fKL / rKL / TV / expected acceptance / greedy agreement

Banks (same schema as the course file; 120 held-out prompts, T=1, top-p=1, 192-token cap, positions from the
course sampler `PA4-banks-v1:6304:{pid}:{bank}`: 8 in [1,16], 8 in [17,32], 16 in [33,64], 16 in [65,192]):
  teacher, original_draft        course file if present. The course script calls generate(generator=...), which
                                 transformers 4.57.1 rejects, so by default they are regenerated here with
                                 specdec.target_generate and the course seeds (6304 + 10007 j [+123]).
  exact_spec_original_gamma4     our exact speculative sampler, original 0.5B draft, gamma = 4 (consistency control
                                 for the teacher bank: same target-prefix law).
  student_<run>                  each trained student's own rollouts (merged checkpoint named in the record).
Scoring evaluates the target and every draft (original + 4 LoRA students, unmerged adapters on one shared
backbone; merged-vs-unmerged error is reported by distill merge) on exactly the same saved prefixes.

Outputs (results/task3/banks/, results/task3/alignment/): <bank>.jsonl.gz, spec_bank_stats.jsonl,
per_prefix.jsonl.gz (one row per bank x record x draft), disagreements.json.
"""
from __future__ import annotations

import argparse
import time
from typing import Dict, List

import torch
import torch.nn.functional as F

from .common import (RESULTS_DIR, all_runs, chat_ids, eos_ids, free_cuda, load_original_draft, load_target,
                     load_tokenizer, model_environment, read_jsonl, save_json, write_jsonl)
from .data import BANK_DIR, COURSE_BANK, bank_path, bank_records, group_bank, load_bank, pos_bin, test_prompts
from .distill import ADAPTERS, MERGED, load_draft
from .lora import apply_lora, load_adapter_file, load_adapter_state, set_lora_enabled
from .specdec import speculative_generate, target_generate

ALIGN = RESULTS_DIR / "alignment"
BANK_CAP = 192
SPEC_BANK = "exact_spec_original_gamma4"
DRAFTS = ["original"] + all_runs()


def bank_seed(j: int, which: str) -> int:
    offsets = {"teacher": 0, "original_draft": 123, SPEC_BANK: 0}
    if which in offsets:
        return 6304 + 10007 * j + offsets[which]
    return 6304 + 10007 * j + 1000 + all_runs().index(which.replace("student_", ""))


def all_banks() -> List[str]:
    return ["teacher", "original_draft", SPEC_BANK] + [f"student_{r}" for r in all_runs()]


# ----------------------------------------------------------------------------- generation
def _generate_bank(which: str, prompts, tok, sample_fn, extra=None, log=print) -> None:
    rows, stats = [], []
    t0 = time.perf_counter()
    for j, p in enumerate(prompts):
        seed = bank_seed(j, which)
        res = sample_fn(chat_ids(tok, p["text"]), seed)
        rows += bank_records(p, which, res.tokens, seed, extra)
        stats.append(dict(prompt_id=p["prompt_id"], bank=which, seed=seed, **res.summary()))
        if (j + 1) % 20 == 0:
            log(f"  {which}: {j + 1}/{len(prompts)} ({time.perf_counter() - t0:.0f}s)")
    write_jsonl(bank_path(which), rows)
    write_jsonl(BANK_DIR / f"{which}_generation.jsonl", stats)


def step_generate(force: bool, log=print) -> None:
    tok = load_tokenizer()
    eos = eos_ids(tok)
    prompts = test_prompts()
    dev = "cuda"
    need = lambda w: force or not bank_path(w).exists()  # noqa: E731
    base_needed = [w for w in ("teacher", "original_draft") if not COURSE_BANK.exists() and need(w)]
    spec_needed = need(SPEC_BANK)
    target = None
    if base_needed or spec_needed:
        target, _ = load_target(dev)
    if "teacher" in base_needed:
        log("generating teacher bank (fallback for the course script)")
        _generate_bank("teacher", prompts, tok, lambda ids, s: target_generate(
            target, ids, BANK_CAP, torch.Generator(device=dev).manual_seed(s), eos, profile=False),
            {"sampler": "task3.specdec.target_generate"}, log)
    if "original_draft" in base_needed or spec_needed:
        draft, _ = load_original_draft(dev)
        if "original_draft" in base_needed:
            log("generating original_draft bank (fallback for the course script)")
            _generate_bank("original_draft", prompts, tok, lambda ids, s: target_generate(
                draft, ids, BANK_CAP, torch.Generator(device=dev).manual_seed(s), eos, profile=False),
                {"sampler": "task3.specdec.target_generate"}, log)
        if spec_needed:
            log("generating exact-speculative bank (original draft, gamma=4)")
            _generate_bank(SPEC_BANK, prompts, tok, lambda ids, s: speculative_generate(
                target, draft, ids, 4, BANK_CAP, torch.Generator(device=dev).manual_seed(s), eos, profile=False),
                {"sampler": "task3.specdec.speculative_generate", "gamma": 4, "draft": "original"}, log)
        del draft
    del target
    free_cuda()
    for run in all_runs():
        which = f"student_{run}"
        if not need(which):
            continue
        if not (ADAPTERS / f"{run}.pt").exists():
            log(f"{which}: adapter missing, skipped")
            continue
        model, _ = load_draft(run, dev)
        log(f"generating {which}")
        ckpt = str(MERGED / run) if (MERGED / run / "config.json").exists() else f"{ADAPTERS / run}.pt (merged in memory)"
        _generate_bank(which, prompts, tok, lambda ids, s: target_generate(
            model, ids, BANK_CAP, torch.Generator(device=dev).manual_seed(s), eos, profile=False),
            {"sampler": "task3.specdec.target_generate", "producing_checkpoint": ckpt}, log)
        del model
        free_cuda()


# ----------------------------------------------------------------------------- scoring
def divergences(t_logits: torch.Tensor, d_logits: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Rows: positions. All in FP32 over the full common vocabulary (T = 1)."""
    lp = F.log_softmax(t_logits.float(), -1)
    lq = F.log_softmax(d_logits.float(), -1)
    p, q = lp.exp(), lq.exp()
    tv = 0.5 * (p - q).abs().sum(-1)
    return {"fkl": (p * (lp - lq)).sum(-1), "rkl": (q * (lq - lp)).sum(-1), "tv": tv,
            "exp_accept": torch.minimum(p, q).sum(-1), "greedy_agree": (p.argmax(-1) == q.argmax(-1)).float(),
            "target_entropy": -(p * lp).sum(-1), "draft_entropy": -(q * lq).sum(-1)}


@torch.inference_mode()
def _logits_at(model, ids: List[int], idx: torch.Tensor) -> torch.Tensor:
    x = torch.tensor([ids], device=model.device)
    return model(input_ids=x, use_cache=False, logits_to_keep=idx).logits[0]


def step_score(banks: List[str], log=print) -> None:
    tok = load_tokenizer()
    workload = {p["prompt_id"]: p["workload"] for p in test_prompts()}
    target, _ = load_target()
    student, _ = load_original_draft()
    apply_lora(student, 0)
    adapters = {r: load_adapter_file(ADAPTERS / f"{r}.pt")["state"] for r in all_runs()
                if (ADAPTERS / f"{r}.pt").exists()}
    drafts = ["original"] + list(adapters)
    rows, examples = [], []
    for which in banks:
        try:
            recs = load_bank(which)
        except FileNotFoundError as e:
            log(f"skip {which}: {e}")
            continue
        t0 = time.perf_counter()
        for grp in group_bank(recs):
            ids = chat_ids(tok, grp["prompt"]) + grp["longest"]
            P = len(ids) - len(grp["longest"])
            idx = torch.tensor([P - 1 + r["position"] - 1 for r in grp["records"]], device=target.device)
            tl = _logits_at(target, ids, idx)
            per_draft = {}
            for d in drafts:
                if d == "original":
                    set_lora_enabled(student, False)
                else:
                    set_lora_enabled(student, True)
                    load_adapter_state(student, adapters[d])
                dl = _logits_at(student, ids, idx)
                m = {k: v.tolist() for k, v in divergences(tl, dl).items()}
                per_draft[d] = (m, dl.float().softmax(-1).topk(5))
                for i, r in enumerate(grp["records"]):
                    rows.append(dict(bank=which, prompt_id=grp["prompt_id"], domain=grp["domain"],
                                     workload=workload.get(grp["prompt_id"]), position=r["position"],
                                     pos_bin=pos_bin(r["position"]), draft=d, **{k: v[i] for k, v in m.items()}))
            # aligned disagreements: records where some draft's greedy token differs from the target's
            tp = tl.float().softmax(-1).topk(5)
            for i, r in enumerate(grp["records"]):
                if which != "teacher" or not any(per_draft[d][0]["greedy_agree"][i] < 1 for d in drafts):
                    continue
                examples.append(dict(
                    bank=which, prompt_id=grp["prompt_id"], workload=workload.get(grp["prompt_id"]),
                    position=r["position"], context_tail=tok.decode(r["response_prefix_token_ids"][-40:]),
                    target_top5=[(tok.decode([t]), float(pv)) for pv, t in zip(tp.values[i].tolist(), tp.indices[i].tolist())],
                    drafts={d: {"top5": [(tok.decode([t]), float(pv)) for pv, t in
                                         zip(per_draft[d][1].values[i].tolist(), per_draft[d][1].indices[i].tolist())],
                                "tv": per_draft[d][0]["tv"][i], "fkl": per_draft[d][0]["fkl"][i]} for d in drafts}))
        log(f"scored {which}: {len(recs)} prefixes x {len(drafts)} drafts ({time.perf_counter() - t0:.0f}s)")
    write_jsonl(ALIGN / "per_prefix.jsonl.gz", rows)
    # fixed selection: first 3 disagreement records (prompt order, then position) per workload
    sel: Dict[str, List[Dict]] = {}
    for e in examples:
        sel.setdefault(e["workload"], [])
        if len(sel[e["workload"]]) < 3:
            sel[e["workload"]].append(e)
    save_json({"selection_rule": "teacher bank; first 3 records per workload (prompt order, then position) where "
                                 "any draft's argmax differs from the target's", "examples": sel,
               "n_disagreement_records": len(examples), "drafts": drafts,
               "note": "trained drafts scored as unmerged LoRA on one FP16 backbone",
               "env": model_environment()}, ALIGN / "disagreements.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=["generate", "score"], choices=["generate", "score"])
    ap.add_argument("--banks", nargs="+", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if "generate" in a.steps:
        step_generate(a.force)
    if "score" in a.steps:
        step_score(a.banks or all_banks())


if __name__ == "__main__":
    main()
