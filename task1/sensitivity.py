"""Sensitivity probes for the adaptive allocations (P3, Q3) and for RQ1.

One sequential pass over the *unchanged* model (dense propagation, no weights are
modified) records for every eligible projection p, using the 128 calibration
sequences:

  P3 (pruning) probes
    * wanda_curve[s]   relative calibration output error tr(dW G dW^T)/tr(W G W^T) when p
                       alone is Wanda-pruned to sparsity s, s in {0.10, 0.15, ..., 0.85}
    * mag_err[s]       same for magnitude pruning at s in {0.25, 0.50, 0.75}
    * owl outlier ratio per block (pooled Wanda scores > M * mean) for M in {3, 5, 7}
  Q3 (quantization) probes
    * awq_err[b]       relative output error after AWQ-style scaling + b-bit quantization
                       of p's scaling group (scale searched for that b), b in {2, 3, 4, 8}
    * rtn_err[b]       same without scaling (alpha = 0)
  RQ1 diagnostics
    * Spearman correlation between |W| and the Wanda score, overlap (Jaccard) of the
      magnitude and Wanda pruned sets at 25/50/75 %, quantiles of |W|, ||X_j|| and the
      Wanda score (the "per-projection score distributions").

Limitations: each probe perturbs one projection (or one AWQ scaling group) in
isolation on dense inputs, so interactions between pruned/quantized layers and the
v_proj/up_proj row rescaling induced by the o/down AWQ folds are not captured.
"""
from __future__ import annotations

import time
from typing import Dict

import torch

from .common import (ELIGIBLE, INPUT_KEY, get_proj, quad_error, save_json, sequential_pass)
from .prune import nm_mask, row_mask, score_matrix
from .quant import AWQ_GROUPS, gqa_shared_mean, quantize_tensor, search_group_scale

WANDA_GRID = [round(0.10 + 0.05 * i, 2) for i in range(16)]  # 0.10 .. 0.85
MAG_GRID = [0.25, 0.50, 0.75]
QBITS = [2, 3, 4, 8]
OWL_M = [3.0, 5.0, 7.0]


def _spearman(a: torch.Tensor, b: torch.Tensor, n_sub: int = 2_000_000, seed: int = 6304) -> float:
    a, b = a.flatten(), b.flatten()
    if a.numel() > n_sub:
        g = torch.Generator(device="cpu").manual_seed(seed)
        idx = torch.randperm(a.numel(), generator=g)[:n_sub].to(a.device)
        a, b = a[idx], b[idx]
    ra = torch.argsort(torch.argsort(a)).float()
    rb = torch.argsort(torch.argsort(b)).float()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()))


def _quantiles(x: torch.Tensor, n_sub: int = 1_000_000, seed: int = 6304):
    x = x.flatten().float()
    if x.numel() > n_sub:
        g = torch.Generator(device="cpu").manual_seed(seed)
        x = x[torch.randperm(x.numel(), generator=g)[:n_sub].to(x.device)]
    q = torch.linspace(0, 1, 21, device=x.device)
    return torch.quantile(x, q).tolist()


def make_probe_layer_fn(model, cfg_run, out: Dict):
    mcfg = model.config
    n_heads, n_kv = mcfg.num_attention_heads, mcfg.num_key_value_heads
    head_dim = getattr(mcfg, "head_dim", None) or mcfg.hidden_size // n_heads
    gs = cfg_run.group_size

    def layer_fn(i, layer, stats, probe):
        blk = {"owl_outlier_ratio": {}}
        pooled = []
        for p in ELIGIBLE:
            name = f"layers.{i}.{p}"
            W = get_proj(layer, p).weight.data.float()
            st = stats[INPUT_KEY[p]]
            den = quad_error(W, st.gram)
            rec = {"numel": W.numel(), "shape": list(W.shape)}
            sw = score_matrix(W, "wanda", st)
            sm = W.abs()
            pooled.append(sw.flatten())
            # Wanda pruning curve
            order = torch.argsort(sw, dim=1)
            curve = {}
            for s in WANDA_GRID:
                k = int(round(s * W.shape[1]))
                keep = torch.ones_like(W, dtype=torch.bool).scatter_(1, order[:, :k], False)
                curve[s] = quad_error(W * ~keep, st.gram) / den
            rec["wanda_curve"] = curve
            # magnitude errors and mask overlap
            rec["mag_err"], rec["mask_jaccard"] = {}, {}
            for s in MAG_GRID:
                nz = int(round(s * W.numel()))
                km, kw = row_mask(sm, nz), row_mask(sw, nz)
                rec["mag_err"][s] = quad_error(W * ~km, st.gram) / den
                pm, pw = ~km, ~kw
                rec["mask_jaccard"][s] = float((pm & pw).sum() / (pm | pw).sum())
            k24 = nm_mask(sw)
            rec["wanda_2of4_err"] = quad_error(W * ~k24, st.gram) / den
            rec["spearman_mag_vs_wanda"] = _spearman(sm, sw)
            rec["quantiles"] = {"abs_w": _quantiles(sm), "act_norm": _quantiles(st.col_norm),
                                "log10_wanda": _quantiles(torch.log10(sw.clamp(min=1e-12)))}
            rec["rtn_err"] = {b: quad_error(W - quantize_tensor(W, b, gs), st.gram) / den for b in QBITS}
            out["proj"][name] = rec
        allw = torch.cat(pooled)
        mean = allw.mean()
        for M in OWL_M:
            blk["owl_outlier_ratio"][M] = float((allw > M * mean).float().mean())
        for p in ELIGIBLE:
            sw = score_matrix(get_proj(layer, p).weight.data, "wanda", stats[INPUT_KEY[p]])
            out["proj"][f"layers.{i}.{p}"]["owl_outlier_ratio_M5"] = float((sw > 5 * sw.mean()).float().mean())
        del allw, pooled
        # AWQ probes: per scaling group, uniform bits b
        for gname, key, projs, _ in AWQ_GROUPS:
            st = stats[key]
            am = st.abs_mean
            if gname == "o":
                am = gqa_shared_mean(am, n_heads, n_kv, head_dim)
            Ws = [get_proj(layer, p).weight.data.float() for p in projs]
            for b in QBITS:
                s, a, _ = search_group_scale(Ws, [b] * len(Ws), st, am, cfg_run.awq_grid, gs)
                for p, W in zip(projs, Ws):
                    W_eff = quantize_tensor(W * s, b, gs) / s
                    rec = out["proj"][f"layers.{i}.{p}"]
                    rec.setdefault("awq_err", {})[b] = quad_error(W - W_eff, st.gram) / quad_error(W, st.gram)
                    rec.setdefault("awq_alpha", {})[b] = a
        out["block"][i] = blk
        return {}

    return layer_fn


def run_probe(model, calib_ids, cfg_run, path) -> Dict:
    out = {"proj": {}, "block": {}, "grids": {"wanda": WANDA_GRID, "magnitude": MAG_GRID, "bits": QBITS,
                                              "owl_M": OWL_M, "awq_alpha": list(cfg_run.awq_grid)}}
    t0 = time.perf_counter()
    sequential_pass(model, calib_ids, make_probe_layer_fn(model, cfg_run, out), micro_bs=cfg_run.micro_bs,
                    propagate="dense", measure_block_error=False)
    out["probe_seconds"] = time.perf_counter() - t0
    save_json(out, path)
    return out


def load_probe(path) -> Dict:
    """JSON turns float/int dict keys into strings; convert them back."""
    from .common import load_json
    d = load_json(path)

    def fk(m):
        return {float(k): v for k, v in m.items()}

    for rec in d["proj"].values():
        rec["wanda_curve"] = fk(rec["wanda_curve"])
        rec["mag_err"] = fk(rec["mag_err"])
        rec["mask_jaccard"] = fk(rec["mask_jaccard"])
        rec["rtn_err"] = {int(k): v for k, v in rec["rtn_err"].items()}
        rec["awq_err"] = {int(k): v for k, v in rec["awq_err"].items()}
        rec["awq_alpha"] = {int(k): v for k, v in rec["awq_alpha"].items()}
    d["block"] = {int(k): {"owl_outlier_ratio": fk(v["owl_outlier_ratio"])} for k, v in d["block"].items()}
    return d
