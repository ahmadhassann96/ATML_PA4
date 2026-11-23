"""Part A: exact attention operators -- correctness, numerical stability, latency and memory.

  python -m task2.part_a                       # everything (A1, A2, A3)
  python -m task2.part_a --steps correctness   # A1/A2 checks only
  python -m task2.part_a --steps bench         # A2/A3 timing + memory

Outputs (results/task2/part_a/):
  correctness.json   output/gradient errors vs the dense FP32 reference, by method/dtype/L
  causality.json     future-perturbation tests
  edge_cases.json    all-masked rows, extreme scores (stable vs unstable softmax), tile sizes
  backends.json      SDPA backend availability / actual dispatch per dtype
  bench.json         forward and forward+backward latency, peak allocated/reserved memory
  environment.json
Tensors: B=2, H=4, d=64, L in {256,...,8192}; q,k,v ~ N(0,1) from seed 6304 (per L).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Callable, Dict, List

import torch

from .attention import (SDPA_BACKENDS, dense_attention, detect_sdpa_backend, sdpa_attention,
                        tiled_attention, tiled_attention_fa)
from .common import (RESULTS_DIR, SEED, environment_info, free_cuda, is_oom, peak_stats, reset_peak,
                     save_json, time_fn)

B, H, D = 2, 4, 64
LENGTHS = [256, 512, 1024, 2048, 4096, 8192]
DTYPES = {"fp32": torch.float32, "fp16": torch.float16}
TILE = 128
REPS, WARMUP = 10, 3
# Largest length at which the explicit dense FP32 *reference with gradients* is attempted.
# (B*H*L^2 fp32 scores + probabilities + their gradients ~ 5 * 32*L^2 bytes; 4096 -> ~2.7 GB.)
REF_MAX_L = 4096


def make_qkv(L: int, dtype, device, seed: int = SEED, requires_grad: bool = False):
    g = torch.Generator(device="cpu").manual_seed(seed + L)
    q, k, v = (torch.randn(B, H, L, D, generator=g) for _ in range(3))
    dout = torch.randn(B, H, L, D, generator=g)
    out = [t.to(device=device, dtype=dtype).requires_grad_(requires_grad) for t in (q, k, v)]
    return out + [dout.to(device=device, dtype=dtype)]


def methods(backend=None) -> Dict[str, Callable]:
    return {
        "dense": lambda q, k, v: dense_attention(q, k, v, causal=True),
        "tiled_autograd": lambda q, k, v: tiled_attention(q, k, v, causal=True, block_q=TILE, block_k=TILE),
        "tiled_recompute": lambda q, k, v: tiled_attention_fa(q, k, v, causal=True, block_q=TILE, block_k=TILE),
        "sdpa": lambda q, k, v: sdpa_attention(q, k, v, causal=True, backend=backend),
    }


def _err(a: torch.Tensor, ref: torch.Tensor) -> Dict[str, float]:
    a, ref = a.double(), ref.double()
    diff = a - ref
    return {"max_abs": diff.abs().max().item(),
            "mean_abs": diff.abs().mean().item(),
            "rel_fro": (diff.norm() / ref.norm().clamp_min(1e-30)).item(),
            "finite": bool(torch.isfinite(a).all().item())}


def run_fwd_bwd(fn, q, k, v, dout):
    q_, k_, v_ = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    o = fn(q_, k_, v_)
    o.backward(dout)
    return o.detach(), q_.grad, k_.grad, v_.grad


# ----------------------------------------------------------------------------- A1/A2 correctness
def correctness(device, lengths=LENGTHS) -> List[Dict]:
    rows = []
    for L in lengths:
        if L > REF_MAX_L:
            rows.append({"L": L, "skipped": f"dense FP32 reference with gradients not attempted above L={REF_MAX_L}"})
            continue
        free_cuda()
        q32, k32, v32, d32 = make_qkv(L, torch.float32, device)
        try:
            ref = run_fwd_bwd(lambda q, k, v: dense_attention(q, k, v, causal=True), q32, k32, v32, d32)
        except RuntimeError as exc:
            if not is_oom(exc):
                raise
            rows.append({"L": L, "skipped": "OOM building dense FP32 reference"})
            continue
        for dname, dt in DTYPES.items():
            q, k, v, dout = (t.to(dt) for t in (q32, k32, v32, d32))
            for mname, fn in methods().items():
                free_cuda()
                try:
                    o, gq, gk, gv = run_fwd_bwd(fn, q, k, v, dout)
                    rows.append({"L": L, "dtype": dname, "method": mname, "out": _err(o, ref[0]),
                                 "grad_q": _err(gq, ref[1]), "grad_k": _err(gk, ref[2]),
                                 "grad_v": _err(gv, ref[3])})
                except RuntimeError as exc:
                    rows.append({"L": L, "dtype": dname, "method": mname,
                                 "error": "OOM" if is_oom(exc) else str(exc).splitlines()[0][:300]})
                print(rows[-1].get("L"), dname, mname, rows[-1].get("out", rows[-1].get("error")), flush=True)
        del ref
    return rows


def causality(device, L: int = 512) -> List[Dict]:
    """Perturb keys/values at positions > t and check outputs at positions <= t are unchanged."""
    rows = []
    for dname, dt in DTYPES.items():
        q, k, v, _ = make_qkv(L, dt, device)
        for t in (0, 100, L // 2, L - 2):
            k2, v2 = k.clone(), v.clone()
            k2[:, :, t + 1:] += 10 * torch.randn_like(k2[:, :, t + 1:])
            v2[:, :, t + 1:] += 10 * torch.randn_like(v2[:, :, t + 1:])
            for mname, fn in methods().items():
                with torch.no_grad():
                    a, b = fn(q, k, v), fn(q, k2, v2)
                rows.append({"dtype": dname, "method": mname, "t": t,
                             "max_abs_change_past": (a[:, :, :t + 1].float() - b[:, :, :t + 1].float()).abs().max().item(),
                             "max_abs_change_future": (a[:, :, t + 1:].float() - b[:, :, t + 1:].float()).abs().max().item()
                             if t + 1 < L else None})
    return rows


def edge_cases(device) -> Dict[str, object]:
    out: Dict[str, object] = {}
    L = 512
    # (1) extreme scores: scaling q by 100 gives logits of order 1e3; exp overflows without max-subtraction
    ext = []
    for dname, dt in DTYPES.items():
        q, k, v, _ = make_qkv(L, dt, device)
        qx = (q.float() * 100).to(dt)
        ref = dense_attention(qx.double(), k.double(), v.double())
        for mname, fn in {**methods(),
                          "dense_unstable": lambda a, b, c: dense_attention(a, b, c, stable=False, softmax_fp32=False)
                          }.items():
            with torch.no_grad():
                o = fn(qx, k, v)
            ext.append({"dtype": dname, "method": mname, **_err(o, ref)})
    out["extreme_scores_q_x100"] = ext

    # (2) all-masked query rows: key-padding mask that removes keys 0..63 for batch 0 => causal rows
    #     0..63 of batch 0 have no admissible key. Convention for dense/tiled: output 0.
    q, k, v, _ = make_qkv(L, torch.float32, device)
    key_valid = torch.ones(B, 1, L, dtype=torch.bool, device=device)
    key_valid[0, :, :64] = False
    full_mask = key_valid[:, :, None, :]  # (B,1,1,L)
    dense = dense_attention(q, k, v, causal=True, mask=full_mask)
    tiled = tiled_attention(q, k, v, causal=True, key_mask=key_valid, block_q=64, block_k=64)
    res = {"dense_rows_all_masked_output_absmax": dense[0, :, :64].abs().max().item(),
           "tiled_rows_all_masked_output_absmax": tiled[0, :, :64].abs().max().item(),
           "tiled_vs_dense_other_rows": _err(tiled[:, :, 64:], dense[:, :, 64:]),
           "dense_finite": bool(torch.isfinite(dense).all()), "tiled_finite": bool(torch.isfinite(tiled).all())}
    try:
        sd = sdpa_attention(q, k, v, causal=True, mask=full_mask)
        res["sdpa_rows_all_masked_has_nan"] = bool(torch.isnan(sd[0, :, :64]).any())
        res["sdpa_rows_all_masked_absmax_nonnan"] = torch.nan_to_num(sd[0, :, :64]).abs().max().item()
        res["sdpa_vs_dense_other_rows"] = _err(sd[:, :, 64:], dense[:, :, 64:])
    except RuntimeError as exc:
        res["sdpa_error"] = str(exc).splitlines()[0][:300]
    out["all_masked_rows"] = res

    # (3) tile-size sweep (forward and gradients) vs dense fp32
    tiles = []
    L = 1000  # deliberately not a multiple of the tile sizes
    q32, k32, v32, d32 = make_qkv(L, torch.float32, device)
    ref = run_fwd_bwd(lambda a, b, c: dense_attention(a, b, c), q32, k32, v32, d32)
    for dname, dt in DTYPES.items():
        q, k, v, dout = (t.to(dt) for t in (q32, k32, v32, d32))
        for bq, bk in [(16, 16), (32, 64), (64, 64), (128, 128), (128, 32), (256, 256), (1000, 1000)]:
            for mname, fn in {"tiled_autograd": tiled_attention, "tiled_recompute": tiled_attention_fa}.items():
                o, gq, gk, gv = run_fwd_bwd(lambda a, b, c: fn(a, b, c, causal=True, block_q=bq, block_k=bk),
                                            q, k, v, dout)
                tiles.append({"dtype": dname, "method": mname, "block_q": bq, "block_k": bk, "L": L,
                              "out": _err(o, ref[0]), "grad_q": _err(gq, ref[1]),
                              "grad_k": _err(gk, ref[2]), "grad_v": _err(gv, ref[3])})
    out["tile_sweep"] = tiles

    # (4) intermediate storage (analytic, bytes per (batch, head)) for the forward pass
    store = []
    for L in LENGTHS:
        store.append({"L": L,
                      "dense_scores_fp32_bytes": 4 * L * L,
                      "dense_scores_plus_probs_bytes": 8 * L * L,
                      "tiled_tile_scores_bytes": 4 * TILE * TILE,
                      "tiled_running_state_bytes": 4 * TILE * (D + 2),
                      "lse_saved_for_backward_bytes": 4 * L})
    out["intermediate_storage_per_head"] = store
    return out


def backends(device) -> List[Dict]:
    rows = []
    if device != "cuda":
        return rows
    for dname, dt in DTYPES.items():
        q, k, v, _ = make_qkv(1024, dt, device)
        rows.append({"dtype": dname, "mode": "default", **detect_sdpa_backend(q, k, v, causal=True)})
        rows.append({"dtype": dname, "mode": "default+backward",
                     **detect_sdpa_backend(q.requires_grad_(True), k.requires_grad_(True),
                                           v.requires_grad_(True), causal=True, backward=True)})
        for be in SDPA_BACKENDS:
            q, k, v, _ = make_qkv(1024, dt, device)
            rows.append({"dtype": dname, "mode": "forced", **detect_sdpa_backend(q, k, v, causal=True, backend=be)})
    return rows


# ----------------------------------------------------------------------------- A2/A3 benchmark
def bench(device, lengths=LENGTHS, reps=REPS, warmup=WARMUP) -> List[Dict]:
    rows = []
    impls = {"dense": None, "tiled_autograd": None, "tiled_recompute": None, "sdpa": None}
    for be in SDPA_BACKENDS:
        impls[f"sdpa[{be}]"] = be
    skip_after_oom = {}
    for dname, dt in DTYPES.items():
        for L in lengths:
            for name, be in impls.items():
                fn = methods(backend=be)["sdpa" if name.startswith("sdpa") else name]
                for mode in ("forward", "forward_backward"):
                    key = (dname, name, mode)
                    rec = {"dtype": dname, "L": L, "method": name, "mode": mode, "B": B, "H": H, "d": D}
                    if key in skip_after_oom:
                        rec["status"] = f"skipped (OOM at L={skip_after_oom[key]})"
                        rows.append(rec)
                        continue
                    free_cuda()
                    try:
                        q, k, v, dout = make_qkv(L, dt, device, requires_grad=(mode == "forward_backward"))
                        if mode == "forward":
                            def step():
                                with torch.no_grad():
                                    fn(q, k, v)
                        else:
                            def step():
                                for t in (q, k, v):
                                    t.grad = None
                                fn(q, k, v).backward(dout)
                        step()  # surfaces unsupported/OOM before timing
                        base = reset_peak()
                        step()
                        rec.update(peak_stats(base))
                        rec["input_bytes"] = 3 * B * H * L * D * q.element_size()
                        rec.update(time_fn(step, reps=reps, warmup=warmup))
                        rec["status"] = "ok"
                    except RuntimeError as exc:
                        if is_oom(exc):
                            rec["status"] = "OOM"
                            skip_after_oom[key] = L
                        else:
                            rec["status"] = "unsupported"
                            rec["error"] = str(exc).splitlines()[0][:300]
                    finally:
                        q = k = v = dout = None
                    if name.startswith("sdpa") and rec.get("status") == "ok" and device == "cuda":
                        qq, kk, vv, _ = make_qkv(min(L, 1024), dt, device)
                        rec["dispatched"] = detect_sdpa_backend(qq, kk, vv, causal=True, backend=be).get("dispatched")
                    rows.append(rec)
                    print(dname, L, name, mode, rec.get("status"), rec.get("median_ms"), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=["correctness", "bench"], choices=["correctness", "bench"])
    ap.add_argument("--lengths", nargs="+", type=int, default=LENGTHS)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "part_a")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False  # FP32 means FP32 for the reference
    torch.backends.cudnn.allow_tf32 = False
    save_json(environment_info({"B": B, "H": H, "d": D, "tile": TILE, "reps": args.reps, "warmup": WARMUP,
                                "tf32": False}), args.out / "environment.json")
    if "correctness" in args.steps:
        save_json(correctness(device, args.lengths), args.out / "correctness.json")
        save_json(causality(device), args.out / "causality.json")
        save_json(edge_cases(device), args.out / "edge_cases.json")
        save_json(backends(device), args.out / "backends.json")
    if "bench" in args.steps:
        save_json(bench(device, args.lengths, reps=args.reps), args.out / "bench.json")


if __name__ == "__main__":
    main()
