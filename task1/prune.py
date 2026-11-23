"""Unstructured pruning (P1 magnitude, P2 Wanda, P3 non-uniform Wanda, 2:4 Wanda).

Masking convention (identical for every method): for a matrix that must lose
n_zero weights, each output row r loses k_r = floor(n_zero / d_out) weights, and the
first (n_zero mod d_out) rows lose one more, always the k_r lowest-scoring weights of
that row (ties broken by torch.topk / sort order). For the uniform targets 25/50/75%
n_zero / d_out is an integer, so every row loses exactly s * d_in weights. Only the
seven eligible projections are ever pruned.
"""
from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .common import ELIGIBLE, INPUT_KEY, InputStats, get_proj, quad_error


# ----------------------------------------------------------------------------- scores / masks
def score_matrix(W: torch.Tensor, method: str, stats: Optional[InputStats]) -> torch.Tensor:
    if method == "magnitude":
        return W.float().abs()
    if method == "wanda":
        return W.float().abs() * stats.col_norm[None, :]
    raise ValueError(method)


def row_mask(scores: torch.Tensor, n_zero: int) -> torch.Tensor:
    """Boolean keep-mask with exactly n_zero zeros distributed per row as above."""
    d_out, d_in = scores.shape
    n_zero = int(n_zero)
    assert 0 <= n_zero <= d_out * d_in
    k = n_zero // d_out
    extra = n_zero - k * d_out
    mask = torch.ones_like(scores, dtype=torch.bool)
    order = torch.argsort(scores, dim=1)  # ascending
    if k > 0:
        mask.scatter_(1, order[:, :k], False)
    if extra > 0:
        mask[torch.arange(extra, device=scores.device), order[:extra, k]] = False
    return mask


def nm_mask(scores: torch.Tensor, n: int = 2, m: int = 4) -> torch.Tensor:
    """Keep the n highest-scoring weights in each group of m contiguous input columns."""
    d_out, d_in = scores.shape
    assert d_in % m == 0
    g = scores.reshape(d_out, d_in // m, m)
    idx = torch.topk(g, n, dim=-1).indices
    keep = torch.zeros_like(g, dtype=torch.bool).scatter_(-1, idx, True)
    return keep.reshape(d_out, d_in)


# ----------------------------------------------------------------------------- layer function
def make_prune_layer_fn(method: str, zeros_map: Optional[Dict[str, int]], structure: str = "unstructured"):
    """Build a sequential_pass layer function.

    zeros_map: 'layers.{i}.{proj}' -> number of weights to zero. structure '2:4'
    ignores zeros_map and applies the 2:4 pattern. Records per-projection achieved
    sparsity and calibration output error tr(dW G dW^T) / tr(W G W^T)."""

    def layer_fn(i, layer, stats, probe):
        info = {"proj": {}}
        for p in ELIGIBLE:
            lin = get_proj(layer, p)
            W = lin.weight.data
            st = stats[INPUT_KEY[p]]
            sc = score_matrix(W, method, st)
            if structure == "2:4":
                keep = nm_mask(sc, 2, 4)
            else:
                keep = row_mask(sc, zeros_map[f"layers.{i}.{p}"])
            Wf = W.float()
            dW = Wf * (~keep)
            err = quad_error(dW, st.gram)
            den = quad_error(Wf, st.gram)
            W.mul_(keep.to(W.dtype))
            nz = int(keep.sum())
            info["proj"][p] = {"numel": W.numel(), "nonzero": nz, "sparsity": 1 - nz / W.numel(),
                               "rel_output_error": err / max(den, 1e-30), "abs_output_error": err}
        return info

    return layer_fn


def uniform_zeros(numels: Dict[str, int], s: float) -> Dict[str, int]:
    return {n: int(round(s * v)) for n, v in numels.items()}


# ----------------------------------------------------------------------------- storage
def sparse_storage(model) -> Dict:
    """Unstructured 16-bit sparse format: one mask bit per eligible weight plus 16 bits
    per nonzero, byte padded per matrix. Also returns the dense FP16 size."""
    from .common import eligible_modules
    tot_sparse, tot_dense, nnz, n = 0, 0, 0, 0
    per = {}
    for name, lin in eligible_modules(model).items():
        W = lin.weight
        k = int((W != 0).sum())
        b = math.ceil(W.numel() / 8) + 2 * k
        per[name] = {"numel": W.numel(), "nonzero": k, "sparse_bytes": b}
        tot_sparse += b
        tot_dense += 2 * W.numel()
        nnz += k
        n += W.numel()
    return {"eligible_sparse_bytes": tot_sparse, "eligible_dense_fp16_bytes": tot_dense,
            "eligible_nonzero": nnz, "eligible_numel": n, "achieved_sparsity": 1 - nnz / n,
            "sparse_bits_per_weight": 8 * tot_sparse / n, "per_matrix": per}


# ----------------------------------------------------------------------------- allocation
def exact_zero_counts(numels: Dict[str, int], s_raw: Dict[str, float], target: float,
                      lo: float, hi: float) -> Dict[str, int]:
    """Shift a raw allocation by a common constant (bisection) so that, after clipping
    to [lo, hi], it meets the global target; then convert to integer zero counts and
    distribute the rounding remainder by largest fractional part so the total equals
    round(target * N) exactly."""
    names = list(numels)
    n = np.array([numels[k] for k in names], dtype=np.float64)
    s = np.array([s_raw[k] for k in names], dtype=np.float64)
    N = n.sum()
    goal = int(round(target * N))
    assert lo * N <= goal <= hi * N, "target outside feasible range"

    def total(c):
        return (np.clip(s + c, lo, hi) * n).sum()

    a, b = -2.0, 2.0
    for _ in range(200):
        mid = 0.5 * (a + b)
        if total(mid) < goal:
            a = mid
        else:
            b = mid
    sf = np.clip(s + 0.5 * (a + b), lo, hi)
    real = sf * n
    z = np.floor(real).astype(np.int64)
    cap = np.floor(hi * n).astype(np.int64)
    floor_lo = np.ceil(lo * n).astype(np.int64)
    z = np.clip(z, floor_lo, cap)
    rem = goal - int(z.sum())
    frac = real - np.floor(real)
    order = np.argsort(-frac) if rem > 0 else np.argsort(frac)
    step = 1 if rem > 0 else -1
    i, max_iter = 0, (abs(rem) + 1) * len(order) + 1
    while rem != 0:
        j = order[i % len(order)]
        if (step > 0 and z[j] < cap[j]) or (step < 0 and z[j] > floor_lo[j]):
            z[j] += step
            rem -= step
        i += 1
        if i > max_iter:
            raise RuntimeError("could not meet exact target within bounds")
    assert int(z.sum()) == goal
    return {k: int(v) for k, v in zip(names, z)}


def owl_allocation(outlier_ratio_per_block: Sequence[float], block_numels: Sequence[int],
                   target: float, lam: float) -> List[float]:
    """OWL (Yin et al., 2024): blocks with a larger outlier ratio get lower sparsity.
    Outlier ratios are min-max normalized and mapped linearly onto
    [target - lam, target + lam] (high ratio -> target - lam); the exact global target
    is restored afterwards by exact_zero_counts."""
    D = np.asarray(outlier_ratio_per_block, dtype=np.float64)
    norm = (D - D.min()) / max(D.max() - D.min(), 1e-12)
    return list(target + lam - 2 * lam * norm)


def error_equalization_allocation(curves: Dict[str, Dict[float, float]], numels: Dict[str, int],
                                  weights: Dict[str, float], target: float, lo: float, hi: float,
                                  step: float = 0.05) -> Dict[str, float]:
    """Greedy marginal allocation that approximately minimizes
        sum_p w_p * e_p(s_p)   subject to   sum_p n_p s_p = target * N,  lo <= s_p <= hi
    where e_p(s) is the measured relative calibration output error of Wanda pruning
    projection p alone at sparsity s (piecewise-linear interpolation of the probe
    grid). Starting from s_p = lo, the unit with the smallest increase in weighted error
    per additionally pruned weight is advanced by ``step`` until the budget is used
    (equal-marginal-cost / Lagrangian solution for convex curves). The returned
    fractional allocation is made exact by exact_zero_counts."""
    names = list(numels)
    grid = {k: (np.array(sorted(curves[k])), np.array([curves[k][g] for g in sorted(curves[k])]))
            for k in names}

    def e(k, s):
        x, y = grid[k]
        return float(np.interp(s, x, y))

    s = {k: lo for k in names}
    goal = target * sum(numels.values())
    used = sum(numels[k] * s[k] for k in names)
    heap = []

    def push(k):
        if s[k] + 1e-9 < hi:
            ns = min(s[k] + step, hi)
            cost = weights[k] * (e(k, ns) - e(k, s[k])) / (numels[k] * (ns - s[k]))
            heapq.heappush(heap, (cost, k, ns))

    for k in names:
        push(k)
    while heap and used < goal - 1e-6:
        cost, k, ns = heapq.heappop(heap)
        add = numels[k] * (ns - s[k])
        if used + add > goal:  # partial last step
            ns = s[k] + (goal - used) / numels[k]
            add = goal - used
        s[k] = ns
        used += add
        push(k)
    return s
