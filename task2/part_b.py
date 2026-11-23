"""Part B: multi-query associative recall (MQAR) with dense, local, dilated, linear and hybrid
attention.

  python -m task2.part_b --steps verify                    # generator invariants
  python -m task2.part_b --steps train --groups B1 B2 B3   # all runs x seeds 6304-6306
  python -m task2.part_b --steps train --runs dense_mixed_K16 --seeds 6304
  python -m task2.part_b --steps sweep resources           # inference sweep + theoretical costs

Per run (results/task2/part_b/runs/<run>/seed<s>/):
  config.json        model + optimisation config, parameter count
  curve.json         train loss/acc every 25 updates; dev accuracy at checkpoint updates
  model.pt           final checkpoint (update 4,500)
  eval_<variant>.json  test accuracy by (K, regime), by distance bin, chance baselines
  eval_<variant>.npz   per-query correctness in fixed test-file order (for paired analysis)
Variants: "trained" (its own attention); dense-trained runs additionally "testmask_window64"
(W=64 mask imposed at test time only) and "testtopk64" (post-hoc content top-64).

Training protocol (fixed for every run): AdamW (peak LR 8e-4, wd 0.01 on matrices, betas
0.9/0.999), batch 32, 4,500 updates, 200 warmup updates, linear decay to 15% of peak, global
grad-norm clip 1.0, fp32. Loss: cross-entropy over the 64 value classes at the K query positions.
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from . import mqar as Q
from .common import (RESULTS_DIR, SEEDS, environment_info, free_cuda, is_oom, load_json, peak_stats,
                     reset_peak, save_json, set_seed, time_fn)
from .models import MQARModel, ModelConfig, n_params, receptive_distances, theoretical_costs

OUT = RESULTS_DIR / "part_b"
PEAK_LR, WD, WARMUP, FINAL_FRAC, CLIP = 8e-4, 0.01, 200, 0.15, 1.0
CHECKPOINTS = (500, 1000, 1500, 2000, 3000, 4500)
LOG_EVERY = 25
EVAL_BS = 256

# run name -> (attention kind, training regime, K, group)
RUNS: Dict[str, tuple] = {
    # B1 dense and local baselines
    "dense_mixed_K4": ("dense", "mixed", 4, "B1"),
    "dense_mixed_K8": ("dense", "mixed", 8, "B1"),
    "dense_mixed_K16": ("dense", "mixed", 16, "B1"),
    "dense_near_K16": ("dense", "near", 16, "B1"),
    "window_near_K4": ("window", "near", 4, "B1"),
    "window_near_K8": ("window", "near", 8, "B1"),
    "window_near_K16": ("window", "near", 16, "B1"),
    "window_mixed_K16": ("window", "mixed", 16, "B1"),
    # B2 linear and dilated sparse alternatives
    "linear_mixed_K4": ("linear", "mixed", 4, "B2"),
    "linear_mixed_K8": ("linear", "mixed", 8, "B2"),
    "linear_mixed_K16": ("linear", "mixed", 16, "B2"),
    "dilated_mixed_K4": ("dilated_mixed", "mixed", 4, "B2"),
    "dilated_mixed_K16": ("dilated_mixed", "mixed", 16, "B2"),
    # B3 intervention: gated local(W=16)+linear hybrid, byte-matched to linear_mixed_K16's state
    "hybrid_mixed_K16": ("hybrid", "mixed", 16, "B3"),
}
B3_COMPARATOR = "linear_mixed_K16"
B3_PREDICTION = (
    "Prediction (stated before evaluation): ELU+1 linear attention cannot form the sharp "
    "previous-token (offset-1) attention that the two-layer induction circuit needs to bind each value "
    "to its key, and its fixed d x d state suffers associative interference at K=16. Adding an exact "
    "local W=16 softmax path through a learned per-head gate supplies the token shift exactly while the "
    "linear state keeps a compressed path to every earlier position. We therefore predict higher K=16 "
    "accuracy than the byte-matched linear baseline in every regime, with the gain not restricted to "
    "near queries (the local path serves binding, not retrieval), but remaining clearly below dense "
    "attention on far queries because retrieval still goes through the interfering linear state."
)


def model_config(kind: str) -> ModelConfig:
    return ModelConfig(attn=kind)


def lr_at(step: int) -> float:
    """step = number of updates already taken (0-based)."""
    if step < WARMUP:
        return PEAK_LR * (step + 1) / WARMUP
    frac = (step - WARMUP) / max(1, Q.UPDATES - WARMUP)
    return PEAK_LR * (1 - (1 - FINAL_FRAC) * frac)


def make_optimizer(model):
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "emb" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "emb" not in n)]
    return torch.optim.AdamW([{"params": decay, "weight_decay": WD},
                              {"params": no_decay, "weight_decay": 0.0}], lr=PEAK_LR, betas=(0.9, 0.999))


@torch.no_grad()
def evaluate(model, cells: Dict, device, override: Optional[Dict] = None) -> Dict[str, object]:
    """Accuracy over all supervised query positions for every (K, regime) cell."""
    model.eval()
    model.set_override(override)
    res, per_query = {}, {}
    try:
        for (k, regime), arr in cells.items():
            n = len(arr["tokens"])
            correct, losses = [], []
            for s in range(0, n, EVAL_BS):
                tok, qpos, y = Q.to_batch(arr, slice(s, s + EVAL_BS), device)
                logits = model(tok, qpos)
                losses.append(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                              reduction="none").cpu())
                correct.append((logits.argmax(-1) == y).cpu())
            c = torch.cat(correct).numpy()          # (n, K)
            dist = arr["dist"]
            bins = Q.dist_bin(dist)
            res[f"K{k}_{regime}"] = {
                "K": k, "regime": regime, "n_sequences": n, "n_queries": int(c.size),
                "acc": float(c.mean()), "loss": float(torch.cat(losses).mean()),
                "seq_all_correct": float(c.all(1).mean()),
                "chance_label": 1 / 64, "chance_present_values": 1 / k,
                "by_bin": {f"[{lo},{hi})": {"n": int((bins == b).sum()),
                                            "acc": float(c[bins == b].mean()) if (bins == b).any() else None}
                           for b, (lo, hi) in enumerate(Q.DIST_BINS)},
            }
            per_query[f"K{k}_{regime}"] = {"correct": c.astype(np.bool_), "dist": dist.astype(np.int16)}
    finally:
        model.set_override(None)
    return {"cells": res, "per_query": per_query}


def train_run(run: str, seed: int, device: str, cells_dev, cells_test, force: bool = False) -> Dict:
    kind, regime, k, group = RUNS[run]
    out = OUT / "runs" / run / f"seed{seed}"
    if (out / "eval_trained.json").exists() and not force:
        print(f"[skip] {run} seed{seed}")
        return load_json(out / "eval_trained.json")
    data = Q.train_stream(k, regime, seed, n=Q.BATCH * Q.UPDATES)
    set_seed(seed)
    cfg = model_config(kind)
    model = MQARModel(cfg).to(device)
    opt = make_optimizer(model)
    config = {"run": run, "group": group, "kind": kind, "train_regime": regime, "K": k, "seed": seed,
              "model": cfg.to_dict(), "n_params": n_params(model),
              "optim": {"peak_lr": PEAK_LR, "weight_decay": WD, "warmup": WARMUP, "final_frac": FINAL_FRAC,
                        "clip": CLIP, "batch": Q.BATCH, "updates": Q.UPDATES, "betas": [0.9, 0.999]},
              "train_indices": data["indices"].tolist(), "checkpoints": list(CHECKPOINTS)}
    if kind == "hybrid":
        config["prediction"] = B3_PREDICTION
        config["comparator"] = B3_COMPARATOR
        config["selection_rule"] = ("no hyper-parameter search: W=16 and FP16 state storage were fixed a priori by "
                                    "the byte-matching constraint; the reported model is the final update-4500 "
                                    "checkpoint (development accuracy is only logged, never used to select)")
    save_json(config, out / "config.json")
    curve = {"step": [], "loss": [], "acc": [], "lr": [], "grad_norm": [], "dev": {}}
    run_loss = run_acc = run_gn = 0.0
    t0 = time.perf_counter()
    model.train()
    for step in range(Q.UPDATES):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        sl = slice(step * Q.BATCH, (step + 1) * Q.BATCH)
        tok, qpos, y = Q.to_batch(data, sl, device)
        logits = model(tok, qpos)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        run_loss += loss.item()
        run_acc += (logits.argmax(-1) == y).float().mean().item()
        run_gn += gn.item()
        if (step + 1) % LOG_EVERY == 0:
            curve["step"].append(step + 1)
            curve["loss"].append(run_loss / LOG_EVERY)
            curve["acc"].append(run_acc / LOG_EVERY)
            curve["grad_norm"].append(run_gn / LOG_EVERY)
            curve["lr"].append(lr)
            run_loss = run_acc = run_gn = 0.0
        if not math.isfinite(loss.item()):
            curve["diverged_at"] = step + 1
            print(f"[warn] non-finite loss at update {step + 1}")
            break
        if (step + 1) in CHECKPOINTS:
            ev = evaluate(model, cells_dev, device)["cells"]
            curve["dev"][str(step + 1)] = {c: {"acc": v["acc"], "loss": v["loss"]} for c, v in ev.items()}
            model.train()
            msg = " ".join(f"{c}={v['acc']:.3f}" for c, v in ev.items() if c.startswith(f"K{k}_"))
            print(f"{run} s{seed} upd {step + 1} loss {loss.item():.3f} dev {msg}", flush=True)
    curve["train_seconds"] = time.perf_counter() - t0
    save_json(curve, out / "curve.json")
    torch.save({"config": config, "state_dict": model.state_dict()}, out / "model.pt")

    variants = {"trained": None}
    if kind == "dense":
        variants["testmask_window64"] = {"kind": "window", "W": 64}
        variants["testtopk64"] = {"kind": "topk", "k": 64}
    result = None
    for vname, ov in variants.items():
        ev = evaluate(model, cells_test, device, override=ov)
        summary = {"run": run, "seed": seed, "variant": vname, "override": ov, "cells": ev["cells"],
                   "learned": learned_flag(ev["cells"], k, regime)}
        save_json(summary, out / f"eval_{vname}.json")
        np.savez_compressed(out / f"eval_{vname}.npz",
                            **{f"{c}__{f}": v[f] for c, v in ev["per_query"].items() for f in v})
        if vname == "trained":
            result = summary
    return result


def learned_flag(cells: Dict, k: int, regime: str) -> Dict[str, object]:
    """Report (do not hide) failure to learn on the training distribution: accuracy on the training
    (K, regime) test cell vs the 1/K present-value baseline."""
    acc = cells[f"K{k}_{regime}"]["acc"]
    return {"train_cell_acc": acc, "above_2x_present_value_chance": acc > 2.0 / k}


# ----------------------------------------------------------------------------- inference sweep
SWEEP_T = (256, 1024, 4096, 8192)
SWEEP_IMPLS = {
    # name: (attention kind, implementation, note)
    "dense_sdpa": ("dense", "default", "SDPA is_causal (fused backend if available)"),
    "window_mask": ("window", "default", "dense (T x T) boolean mask through SDPA"),
    "window_gather": ("window", "efficient", "gather 64 keys per query, O(T*W)"),
    "dilated_mask": ("dilated_mixed", "default", "dense (H x T x T) boolean mask through SDPA"),
    "dilated_gather": ("dilated_mixed", "efficient", "gather 64 keys per query and head, O(T*64)"),
    "topk64": ("topk", "default", "all T x T scores computed, then top-64"),
    "linear_parallel": ("linear", "parallel", "explicit masked T x T kernel matrix"),
    "linear_chunked": ("linear", "efficient", "chunked recurrence (chunk 64), O(T) memory"),
    "hybrid_efficient": ("hybrid", "efficient", "W=16 gather + chunked linear"),
}


@torch.no_grad()
def inference_sweep(device, B: int = 1, reps: int = 10) -> List[Dict]:
    """Forward-only latency / memory of the full 2-layer model with random weights (seed 6304) and
    fixed random input embeddings, so only the attention operator differs."""
    rows = []
    for name, (kind, impl, note) in SWEEP_IMPLS.items():
        set_seed(6304)
        base_kind = kind if kind != "topk" else "dense"
        model = MQARModel(model_config(base_kind)).to(device).eval()
        if kind == "topk":
            model.set_override({"kind": "topk", "k": 64})
        if impl == "efficient":
            model.set_impl("efficient")
        for T in SWEEP_T:
            rec = {"impl": name, "kind": kind, "note": note, "T": T, "B": B, "H": 4, "d": 32}
            free_cuda()
            try:
                g = torch.Generator(device="cpu").manual_seed(6304 + T)
                x = torch.randn(B, T, 128, generator=g).to(device)
                if impl == "parallel":
                    for b in model.blocks:     # force the parallel form even when T > 1024
                        b.attn.training = True
                fn = lambda: model.hidden(embeds=x)
                fn()
                base = reset_peak()
                fn()
                rec.update(peak_stats(base))
                rec.update(time_fn(fn, reps=reps, warmup=3))
                rec["status"] = "ok"
            except RuntimeError as exc:
                rec["status"] = "OOM" if is_oom(exc) else "error"
                rec["error"] = str(exc).splitlines()[0][:200]
            finally:
                for b in model.blocks:
                    b.attn.training = False
            rows.append(rec)
            print(name, T, rec["status"], rec.get("median_ms"), rec.get("peak_allocated_above_baseline"), flush=True)
    return rows


def resources() -> Dict[str, object]:
    out = {}
    for kind in ("dense", "window", "dilated_mixed", "linear", "hybrid", "topk"):
        cfg = model_config(kind if kind != "topk" else "dense")
        m = MQARModel(cfg)
        out[kind] = {"theoretical_T256": theoretical_costs(cfg, 256, kind),
                     "receptive_field_2layer": receptive_distances(cfg, 256, kind),
                     "n_params": n_params(m)}
    lin, hyb = out["linear"], out["hybrid"]
    out["b3_matching"] = {
        "comparator": B3_COMPARATOR,
        "comparator_state_bytes_per_layer": lin["theoretical_T256"]["state_bytes_per_layer"],
        "intervention_state_bytes_per_layer": hyb["theoretical_T256"]["state_bytes_per_layer"],
        "param_ratio": hyb["n_params"] / lin["n_params"],
        "adjustment": "hybrid stores its local K/V buffer (16 positions) and linear state (S, z) in FP16; "
                      "linear comparator state is FP32",
    }
    assert out["b3_matching"]["intervention_state_bytes_per_layer"] <= out["b3_matching"]["comparator_state_bytes_per_layer"]
    assert abs(out["b3_matching"]["param_ratio"] - 1) <= 0.05
    return out


def main():
    global OUT, CHECKPOINTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=["verify", "train", "sweep", "resources"],
                    choices=["verify", "train", "sweep", "resources", "data"])
    ap.add_argument("--groups", nargs="+", default=["B1", "B2", "B3"])
    ap.add_argument("--runs", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT, help="output directory")
    ap.add_argument("--updates", type=int, default=None, help="smoke tests only: fewer updates")
    args = ap.parse_args()
    OUT = args.out
    Q.CACHE_DIR = OUT.parent / "mqar_cache"
    if args.updates:
        Q.UPDATES = args.updates
        CHECKPOINTS = tuple(sorted({max(1, args.updates // 2), args.updates}))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    save_json(environment_info(), OUT / "environment.json")
    runs = args.runs or [r for r, v in RUNS.items() if v[3] in args.groups]
    if "verify" in args.steps:
        save_json(Q.verify_generator(), OUT / "generator_checks.json")
        print("generator checks passed")
    if "data" in args.steps or "train" in args.steps:
        for r in runs:
            _, regime, k, _ = RUNS[r]
            for s in args.seeds:
                Q.train_stream(k, regime, s, n=Q.BATCH * Q.UPDATES, workers=args.workers)
    if "train" in args.steps:
        cells_dev = Q.group_records(Q.frozen_split("development"))
        cells_test = Q.group_records(Q.frozen_split("test"))
        for r in runs:
            for s in args.seeds:
                train_run(r, s, device, cells_dev, cells_test, force=args.force)
                free_cuda()
    if "resources" in args.steps:
        save_json(resources(), OUT / "resources.json")
    if "sweep" in args.steps:
        save_json(inference_sweep(device), OUT / "inference_sweep.json")


if __name__ == "__main__":
    main()
