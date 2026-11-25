"""Task 1 experiment driver.

Examples
--------
  python -m task1.run --steps baseline
  python -m task1.run --steps P1 P2 P2_24
  python -m task1.run --steps probe select_p3 P3
  python -m task1.run --steps Q1 Q2 select_q3 Q3
  python -m task1.run --steps all

Every condition starts from a fresh copy of the unchanged FP16 weights and writes
results/task1/conditions/<name>/{summary.json, ppl_wikitext2.json, ppl_c4.json,
hellaswag.json, compression.json, continuations.json}.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict

import torch

from . import data as D
from .allocate import P3_CANDIDATES, Q3_CANDIDATES, p3_allocation, q3_allocation
from .common import (ELIGIBLE, RunConfig, Timer, check_inventory, eligible_modules, enable_tf32,
                     environment_info, load_json, load_model, restore_state, save_json, sequential_pass,
                     set_seed, snapshot_state)
from .evaluate import QUALITATIVE_PROMPTS, continuations, dev_perplexity, hellaswag, perplexity
from .prune import make_prune_layer_fn, sparse_storage, uniform_zeros
from .quant import make_quant_layer_fn, quant_storage, uniform_bits
from .resources import measure_latency, model_storage
from .sensitivity import load_probe, run_probe

SPARSITIES = [0.25, 0.50, 0.75]
P3_TARGETS = [0.50, 0.75]
BITS = [8, 4, 3]
# Conditions that get the full 2,000-example HellaSwag evaluation; all others use the
# first 512 manifest IDs as the paired diagnostic subset.
FULL_HS = {"baseline", "P1_s50", "P2_s50", "P3_s50", "Q1_b4", "Q1_b3", "Q2_b4", "Q2_b3",
           "Q3_int4budget", "Q3_int3budget"}
ALL_STEPS = ["baseline", "P1", "P2", "P2_24", "probe", "select_p3", "P3", "Q1", "Q2", "select_q3", "Q3"]


class Ctx:
    def __init__(self, args):
        revision = args.revision
        lock = D.source_revisions()
        if revision is None and lock and args.model_id == lock["repos"].get("model_base"):
            # pin the checkpoint to the commit recorded by the course setup script
            revision = lock["revisions"]["model_base"]
        self.cfg = RunConfig(model_id=args.model_id, revision=revision, data_dir=args.data_dir,
                             results_dir=args.results_dir, micro_bs=args.micro_bs, eval_bs=args.eval_bs,
                             latency_reps=args.latency_reps)
        self.force = args.force
        self.skip_latency = args.skip_latency
        self.res = Path(self.cfg.results_dir)
        set_seed()
        enable_tf32()
        self.model, self.tok = load_model(self.cfg.model_id, self.cfg.revision)
        self.orig = snapshot_state(self.model)
        md = self.cfg.data_dir
        self.calib = D.load_token_sequences(md, "calib")
        self.dev = D.load_token_sequences(md, "dev")
        self.windows = {s: D.load_eval_windows(md, s) for s in ("wikitext2", "c4")}
        self._hs = None
        mods = eligible_modules(self.model)
        self.numels = {k: m.weight.numel() for k, m in mods.items()}
        self.shapes = {k: tuple(m.weight.shape) for k, m in mods.items()}
        save_json({"env": environment_info(self.model, self.tok), "config": self.cfg.to_dict(),
                   "inventory": check_inventory(self.model)}, self.res / "environment.json")
        save_json(D.data_provenance(md), self.res / "data_provenance.json")

    def hs(self, n=None):
        if self._hs is None:
            self._hs = D.load_hellaswag(self.cfg.data_dir)
        return self._hs if n is None else self._hs[:n]

    def reset(self):
        restore_state(self.model, self.orig)
        torch.cuda.empty_cache()

    def cond_dir(self, name):
        return self.res / "conditions" / name

    def done(self, name):
        return (self.cond_dir(name) / "summary.json").exists() and not self.force


# ----------------------------------------------------------------------------- evaluation of one condition
def evaluate_condition(ctx: Ctx, name: str, comp: Dict, storage: Dict):
    m, d = ctx.model, ctx.cond_dir(name)
    print(f"[{name}] evaluating", flush=True)
    ppl = {}
    for suite in ("wikitext2", "c4"):
        r = perplexity(m, ctx.windows[suite], ctx.cfg.eval_bs)
        save_json(r, d / f"ppl_{suite}.json")
        ppl[suite] = {k: r[k] for k in ("ppl", "mean_nll", "n_scored_tokens", "n_windows")}
    n_hs = None if name in FULL_HS else D.N_HELLASWAG_DIAG
    hs = hellaswag(m, ctx.tok, ctx.hs(n_hs))
    hs["task_version"] = D.HELLASWAG_TASK_VERSION
    save_json(hs, d / "hellaswag.json")
    dev = dev_perplexity(m, ctx.dev, ctx.cfg.eval_bs)
    save_json(continuations(m, ctx.tok, QUALITATIVE_PROMPTS), d / "continuations.json")
    lat = None if ctx.skip_latency else measure_latency(m, reps=ctx.cfg.latency_reps, warmup=ctx.cfg.latency_warmup)
    summary = {"name": name, "ppl": ppl, "dev_c4_train": dev,
               "hellaswag": {k: hs[k] for k in ("n", "acc", "acc_norm")},
               "storage": storage, "latency": lat,
               "compression_seconds": comp.get("seconds"), "calibration_tokens": comp.get("calibration_tokens")}
    save_json(comp, d / "compression.json")
    save_json(summary, d / "summary.json")
    print(f"[{name}] wt2 ppl={ppl['wikitext2']['ppl']:.3f} c4 ppl={ppl['c4']['ppl']:.3f} "
          f"hs acc={hs['acc']:.4f} acc_norm={hs['acc_norm']:.4f} (n={hs['n']})", flush=True)


def _calib_tokens(ctx):
    return int(ctx.calib.numel())


# ----------------------------------------------------------------------------- conditions
def run_baseline(ctx: Ctx):
    if ctx.done("baseline"):
        return
    ctx.reset()
    storage = model_storage(ctx.model, representation="dense_fp16")
    evaluate_condition(ctx, "baseline", {"seconds": 0.0, "method": "none"}, storage)


def apply_pruning(ctx: Ctx, method: str, zeros_map, structure="unstructured"):
    infos = []
    with Timer() as t:
        infos = sequential_pass(ctx.model, ctx.calib, make_prune_layer_fn(method, zeros_map, structure),
                                micro_bs=ctx.cfg.micro_bs, propagate="compressed")
    return {"seconds": t.seconds, "method": method, "structure": structure, "propagate": "compressed",
            "calibration_tokens": _calib_tokens(ctx), "layers": infos}


def pruning_storage(ctx: Ctx):
    sp = sparse_storage(ctx.model)
    st = model_storage(ctx.model, sp["eligible_sparse_bytes"], representation="mask(1 bit)+fp16 nonzeros")
    st["dense_fp16_reference"] = model_storage(ctx.model, None, "dense_fp16 (zeros stored)")
    st["sparse_detail"] = {k: v for k, v in sp.items() if k != "per_matrix"}
    return st


def run_uniform_pruning(ctx: Ctx, method: str, tag: str):
    for s in SPARSITIES:
        name = f"{tag}_s{int(s * 100)}"
        if ctx.done(name):
            continue
        ctx.reset()
        print(f"[{name}] {method} pruning to {s:.2f}", flush=True)
        comp = apply_pruning(ctx, method, uniform_zeros(ctx.numels, s))
        comp["target_sparsity"] = s
        comp["masked_zeros"] = sum(p["numel"] - p["nonzero"] for l in comp["layers"] for p in l["proj"].values())
        evaluate_condition(ctx, name, comp, pruning_storage(ctx))


def run_24(ctx: Ctx):
    name = "P2_24"
    if ctx.done(name):
        return
    ctx.reset()
    comp = apply_pruning(ctx, "wanda", None, structure="2:4")
    comp["target_sparsity"] = 0.5
    evaluate_condition(ctx, name, comp, pruning_storage(ctx))


def probe_path(ctx):
    return ctx.res / "sensitivity" / "probe.json"


def run_probe_step(ctx: Ctx):
    if probe_path(ctx).exists() and not ctx.force:
        return
    ctx.reset()
    print("[probe] sensitivity pass", flush=True)
    run_probe(ctx.model, ctx.calib, ctx.cfg, probe_path(ctx))


def run_select_p3(ctx: Ctx):
    path = ctx.res / "selection" / "p3_selection.json"
    if path.exists() and not ctx.force:
        return
    probe = load_probe(probe_path(ctx))
    lo, hi = ctx.cfg.p3_bounds
    out = {"criterion": "lowest dev perplexity (32 x 512 C4-train dev manifest), per target sparsity",
           "candidates": P3_CANDIDATES, "targets": {}}
    t_all = time.perf_counter()
    for target in P3_TARGETS:
        rows = {}
        # uniform Wanda reference on the dev set (not a selectable candidate)
        ctx.reset()
        comp = apply_pruning(ctx, "wanda", uniform_zeros(ctx.numels, target))
        rows["uniform_wanda"] = {"dev": dev_perplexity(ctx.model, ctx.dev, ctx.cfg.eval_bs),
                                 "calib_block_err_sum": sum(l["block_rel_error"] for l in comp["layers"])}
        for c in P3_CANDIDATES:
            alloc = p3_allocation(c, probe, ctx.numels, target, lo, hi)
            ctx.reset()
            comp = apply_pruning(ctx, "wanda", alloc["zeros"])
            rows[c] = {"dev": dev_perplexity(ctx.model, ctx.dev, ctx.cfg.eval_bs),
                       "calib_block_err_sum": sum(l["block_rel_error"] for l in comp["layers"]),
                       "allocation": alloc, "seconds": comp["seconds"]}
            print(f"[select_p3] s={target} {c}: dev ppl={rows[c]['dev']['ppl']:.3f}", flush=True)
        best = min(P3_CANDIDATES, key=lambda c: rows[c]["dev"]["ppl"])
        out["targets"][str(target)] = {"rows": rows, "selected": best}
    out["selection_seconds"] = time.perf_counter() - t_all
    save_json(out, path)


def run_p3(ctx: Ctx):
    sel = load_json(ctx.res / "selection" / "p3_selection.json")
    for target in P3_TARGETS:
        name = f"P3_s{int(target * 100)}"
        if ctx.done(name):
            continue
        t = sel["targets"][str(target)]
        alloc = t["rows"][t["selected"]]["allocation"]
        ctx.reset()
        print(f"[{name}] non-uniform Wanda ({t['selected']})", flush=True)
        comp = apply_pruning(ctx, "wanda", alloc["zeros"])
        comp.update({"target_sparsity": target, "allocation": alloc, "selected_candidate": t["selected"]})
        st = pruning_storage(ctx)
        masked = sum(p["numel"] - p["nonzero"] for l in comp["layers"] for p in l["proj"].values())
        uniform_target = sum(uniform_zeros(ctx.numels, target).values())
        assert masked == alloc["target_zeros"] == uniform_target, "P3 budget does not match P1/P2"
        comp["masked_zeros"] = masked
        evaluate_condition(ctx, name, comp, st)


def apply_quant(ctx: Ctx, bits_map, awq: bool):
    # Q1, Q2 and Q3 all propagate FP (unquantized) block outputs, so their per-projection / per-block
    # calibration errors are measured on identical inputs and are directly comparable. RTN weights do not
    # depend on the calibration inputs, so this choice changes only Q1's diagnostics, not its model.
    with Timer() as t:
        infos = sequential_pass(ctx.model, ctx.calib, make_quant_layer_fn(ctx.model, bits_map, awq, ctx.cfg),
                                micro_bs=ctx.cfg.micro_bs, propagate="dense")
    return {"seconds": t.seconds, "method": "awq" if awq else "rtn", "group_size": ctx.cfg.group_size,
            "awq_alpha_grid": list(ctx.cfg.awq_grid) if awq else None,
            "propagate": "dense (FP rescaled)" if awq else "dense (FP)",
            "calibration_tokens": _calib_tokens(ctx), "bits": bits_map, "layers": infos}


def quant_model_storage(ctx: Ctx, bits_map):
    qs = quant_storage(ctx.model, bits_map, ctx.cfg.group_size)
    st = model_storage(ctx.model, qs["eligible_packed_bytes"], representation="packed int codes + fp16 scales + packed zeros")
    st["quant_detail"] = {k: v for k, v in qs.items() if k != "per_matrix"}
    st["dense_fp16_reference"] = model_storage(ctx.model, None, "dense_fp16 (reconstructed)")
    # Reconstructed weights that round exactly to 0 are not pruning: report them separately and keep the
    # pruning-sense eligible sparsity at 0 so summary tables do not mix the two.
    st["zero_after_rounding_fraction"] = st.pop("eligible_sparsity")
    st["eligible_sparsity"] = 0.0
    return st


def run_uniform_quant(ctx: Ctx, awq: bool, tag: str):
    for b in BITS:
        name = f"{tag}_b{b}"
        if ctx.done(name):
            continue
        ctx.reset()
        print(f"[{name}] {'AWQ' if awq else 'RTN'} INT{b}", flush=True)
        bm = uniform_bits(ctx.model, b)
        comp = apply_quant(ctx, bm, awq)
        evaluate_condition(ctx, name, comp, quant_model_storage(ctx, bm))


def run_select_q3(ctx: Ctx):
    path = ctx.res / "selection" / "q3_selection.json"
    if path.exists() and not ctx.force:
        return
    probe = load_probe(probe_path(ctx))
    out = {"criterion": "lowest dev perplexity (32 x 512 C4-train dev manifest), per budget",
           "candidates": Q3_CANDIDATES, "budgets": {}}
    t_all = time.perf_counter()
    for b in (4, 3):
        budget = quant_storage(ctx.model, uniform_bits(ctx.model, b), ctx.cfg.group_size)["eligible_packed_bytes"]
        rows = {}
        ctx.reset()
        comp = apply_quant(ctx, uniform_bits(ctx.model, b), True)
        rows["uniform_awq"] = {"dev": dev_perplexity(ctx.model, ctx.dev, ctx.cfg.eval_bs),
                               "calib_block_err_sum": sum(l["block_rel_error"] for l in comp["layers"])}
        for c in Q3_CANDIDATES:
            alloc = q3_allocation(c, probe, ctx.shapes, budget, ctx.cfg.group_size)
            ctx.reset()
            comp = apply_quant(ctx, alloc["bits"], True)
            rows[c] = {"dev": dev_perplexity(ctx.model, ctx.dev, ctx.cfg.eval_bs),
                       "calib_block_err_sum": sum(l["block_rel_error"] for l in comp["layers"]),
                       "allocation": alloc, "seconds": comp["seconds"]}
            print(f"[select_q3] INT{b} budget {c}: dev ppl={rows[c]['dev']['ppl']:.3f}", flush=True)
        best = min(Q3_CANDIDATES, key=lambda c: rows[c]["dev"]["ppl"])
        out["budgets"][f"int{b}"] = {"budget_eligible_bytes": budget, "rows": rows, "selected": best}
    out["selection_seconds"] = time.perf_counter() - t_all
    save_json(out, path)


def run_q3(ctx: Ctx):
    sel = load_json(ctx.res / "selection" / "q3_selection.json")
    for b in (4, 3):
        name = f"Q3_int{b}budget"
        if ctx.done(name):
            continue
        t = sel["budgets"][f"int{b}"]
        alloc = t["rows"][t["selected"]]["allocation"]
        bm = {k: int(v) for k, v in alloc["bits"].items()}
        ctx.reset()
        print(f"[{name}] mixed precision ({t['selected']})", flush=True)
        comp = apply_quant(ctx, bm, True)
        comp.update({"allocation": alloc, "selected_candidate": t["selected"]})
        st = quant_model_storage(ctx, bm)
        assert st["eligible_bytes"] <= t["budget_eligible_bytes"], "Q3 exceeds budget"
        st["budget_eligible_bytes"] = t["budget_eligible_bytes"]
        evaluate_condition(ctx, name, comp, st)


def rebuild_condition(ctx: Ctx, name: str) -> Dict:
    """Re-apply a finished condition's compression exactly as recorded in its
    compression.json, and check it reproduces the saved per-block calibration error."""
    ctx.reset()
    if name == "baseline":
        return {"check": "baseline (no compression)"}
    comp = load_json(ctx.cond_dir(name) / "compression.json")
    if name.startswith("P"):
        if name == "P2_24":
            new = apply_pruning(ctx, "wanda", None, structure="2:4")
        elif name.startswith("P3"):
            new = apply_pruning(ctx, "wanda", comp["allocation"]["zeros"])
        else:
            method = "magnitude" if name.startswith("P1") else "wanda"
            new = apply_pruning(ctx, method, uniform_zeros(ctx.numels, comp["target_sparsity"]))
    else:
        bits = {k: int(v) for k, v in comp["bits"].items()}
        new = apply_quant(ctx, bits, awq=not name.startswith("Q1"))
    old_err = [l["block_rel_error"] for l in comp["layers"]]
    new_err = [l["block_rel_error"] for l in new["layers"]]
    worst = max(abs(a - b) / max(abs(b), 1e-12) for a, b in zip(new_err, old_err))
    assert worst < 1e-2, f"{name}: rebuilt model differs from the evaluated one (max rel diff {worst:.2e})"
    return {"check": "per-block calibration error reproduced", "max_rel_diff_block_error": worst}


def run_latency(ctx: Ctx, reps: int, warmup: int):
    """Re-measure latency/peak memory for every finished condition in one session
    (fixed inputs, more repetitions). Quality results are not touched; the original
    measurement is kept in summary.json as latency_original."""
    names = [p.parent.name for p in sorted((ctx.res / "conditions").glob("*/summary.json"))]
    for name in names:
        d = ctx.cond_dir(name)
        if (d / "latency.json").exists() and not ctx.force:
            continue
        print(f"[latency] {name}: rebuilding", flush=True)
        check = rebuild_condition(ctx, name)
        lat = measure_latency(ctx.model, reps=reps, warmup=warmup)
        lat["rebuild_check"] = check
        save_json(lat, d / "latency.json")
        s = load_json(d / "summary.json")
        if "latency_original" not in s:
            s["latency_original"] = s.get("latency")
        s["latency"] = lat
        s["latency_note"] = ("re-measured in a single dedicated session after all conditions finished; "
                             "latency_original is the measurement taken during the main run")
        save_json(s, d / "summary.json")
        print(f"[latency] {name}: prefill512 {lat['prefill_512']['median']:.1f} ms, prefill2048 "
              f"{lat['prefill_2048']['median']:.1f} ms, decode64 {lat['decode_64']['median']:.1f} ms (medians)",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["all"], choices=ALL_STEPS + ["all", "latency"],
                    help="'all' runs every experiment step; 'latency' (separate) re-measures timing for finished conditions")
    ap.add_argument("--latency-warmup", type=int, default=3)
    ap.add_argument("--model-id", default=RunConfig.model_id)
    ap.add_argument("--revision", default=None,
                    help="checkpoint commit (default: the model_base commit in the course revision lock)")
    ap.add_argument("--data-dir", default=RunConfig.data_dir,
                    help="atml-pa4-datasets/data/public_locked (built by scripts/setup_data.py --public)")
    ap.add_argument("--results-dir", default=RunConfig.results_dir)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--eval-bs", type=int, default=4)
    ap.add_argument("--latency-reps", type=int, default=5)
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute existing results")
    args = ap.parse_args()
    steps = ALL_STEPS if "all" in args.steps else args.steps
    ctx = Ctx(args)
    table = {
        "baseline": lambda: run_baseline(ctx),
        "P1": lambda: run_uniform_pruning(ctx, "magnitude", "P1"),
        "P2": lambda: run_uniform_pruning(ctx, "wanda", "P2"),
        "P2_24": lambda: run_24(ctx),
        "probe": lambda: run_probe_step(ctx),
        "select_p3": lambda: run_select_p3(ctx),
        "P3": lambda: run_p3(ctx),
        "Q1": lambda: run_uniform_quant(ctx, False, "Q1"),
        "Q2": lambda: run_uniform_quant(ctx, True, "Q2"),
        "select_q3": lambda: run_select_q3(ctx),
        "Q3": lambda: run_q3(ctx),
    }
    for s in ALL_STEPS:
        if s in steps:
            table[s]()
    if "latency" in args.steps:
        run_latency(ctx, reps=args.latency_reps, warmup=args.latency_warmup)


if __name__ == "__main__":
    main()
