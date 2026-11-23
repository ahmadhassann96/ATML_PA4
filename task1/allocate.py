"""Candidate allocation rules for P3 (non-uniform Wanda sparsity) and Q3 (mixed
precision). The candidate set and the selection criterion (lowest perplexity on the
32-sequence C4-train development manifest) are fixed here, before any held-out
evaluation of P3/Q3 is run.

P3 candidates (all keep the Wanda ranking rule and per-row masking fixed; bounds
s in [0.10, 0.85]; exact global zero count enforced by prune.exact_zero_counts):
  owl_l0.04, owl_l0.08 : OWL outlier-ratio rule, unit = block, M = 5
  erreq_w1             : error equalization, unit = projection, w_p = 1
  erreq_wnumel         : error equalization, unit = projection, w_p = n_p / mean(n)

Q3 candidates (same AWQ-style quantizer as Q2; bits in {2, 3, 4, 8}; unit = projection;
packed eligible bytes <= uniform-INT4 / uniform-INT3 budget):
  knap_w1     : minimize sum_p e_p(b_p)           (multiple-choice knapsack)
  knap_wnumel : minimize sum_p (n_p/mean n) e_p(b_p)
where e_p(b) is the probe's AWQ relative calibration output error.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .common import ELIGIBLE
from .prune import error_equalization_allocation, exact_zero_counts, owl_allocation
from .quant import packed_bytes

P3_CANDIDATES = ["owl_l0.04", "owl_l0.08", "erreq_w1", "erreq_wnumel"]
Q3_CANDIDATES = ["knap_w1", "knap_wnumel"]
Q3_BITS = [2, 3, 4, 8]


def _weights(numels: Dict[str, int], kind: str) -> Dict[str, float]:
    if kind == "w1":
        return {k: 1.0 for k in numels}
    mean = np.mean(list(numels.values()))
    return {k: v / mean for k, v in numels.items()}


def p3_allocation(candidate: str, probe: Dict, numels: Dict[str, int], target: float,
                  lo: float = 0.10, hi: float = 0.85) -> Dict:
    names = list(numels)
    n_layers = len(probe["block"])
    if candidate.startswith("owl"):
        lam = float(candidate.split("_l")[1])
        ratios = [probe["block"][i]["owl_outlier_ratio"][5.0] for i in range(n_layers)]
        blk_numel = [sum(numels[f"layers.{i}.{p}"] for p in ELIGIBLE) for i in range(n_layers)]
        s_blk = owl_allocation(ratios, blk_numel, target, lam)
        s_raw = {k: s_blk[int(k.split(".")[1])] for k in names}
        unit = "block"
    elif candidate.startswith("erreq"):
        w = _weights(numels, candidate.split("_")[1])
        curves = {k: probe["proj"][k]["wanda_curve"] for k in names}
        s_raw = error_equalization_allocation(curves, numels, w, target, lo, hi)
        unit = "projection"
    else:
        raise ValueError(candidate)
    zeros = exact_zero_counts(numels, s_raw, target, lo, hi)
    N = sum(numels.values())
    return {"candidate": candidate, "unit": unit, "target": target, "bounds": [lo, hi],
            "zeros": zeros, "sparsity": {k: zeros[k] / numels[k] for k in names},
            "achieved_global_sparsity": sum(zeros.values()) / N,
            "total_zeros": sum(zeros.values()), "target_zeros": int(round(target * N))}


def q3_allocation(candidate: str, probe: Dict, shapes: Dict[str, tuple], budget_bytes: int,
                  group_size: int = 128) -> Dict:
    """Multiple-choice knapsack solved by Lagrangian relaxation (bisection on lambda)
    followed by greedy upgrades that fit into the remaining budget."""
    names = list(shapes)
    numels = {k: shapes[k][0] * shapes[k][1] for k in names}
    w = _weights(numels, candidate.split("_")[1])
    cost = {k: {b: packed_bytes(*shapes[k], b, group_size)["total"] for b in Q3_BITS} for k in names}
    err = {k: {b: w[k] * probe["proj"][k]["awq_err"][b] for b in Q3_BITS} for k in names}

    def choose(lam):
        return {k: min(Q3_BITS, key=lambda b: err[k][b] + lam * cost[k][b]) for k in names}

    def total(bits):
        return sum(cost[k][bits[k]] for k in names)

    lo_l, hi_l = 0.0, 1.0
    while total(choose(hi_l)) > budget_bytes:
        hi_l *= 10
        if hi_l > 1e30:
            raise RuntimeError("budget infeasible even at 2 bits")
    for _ in range(200):
        mid = 0.5 * (lo_l + hi_l)
        if total(choose(mid)) > budget_bytes:
            lo_l = mid
        else:
            hi_l = mid
    bits = choose(hi_l)
    # greedy improvement with leftover budget: best error reduction per extra byte
    while True:
        left = budget_bytes - total(bits)
        best = None
        for k in names:
            for b in Q3_BITS:
                if b <= bits[k]:
                    continue
                extra = cost[k][b] - cost[k][bits[k]]
                gain = err[k][bits[k]] - err[k][b]
                if extra <= left and gain > 0 and (best is None or gain / extra > best[0]):
                    best = (gain / extra, k, b)
        if best is None:
            break
        bits[best[1]] = best[2]
    used = total(bits)
    assert used <= budget_bytes
    hist = {b: sum(1 for k in names if bits[k] == b) for b in Q3_BITS}
    return {"candidate": candidate, "unit": "projection", "bits": bits, "packed_bytes": used,
            "budget_bytes": budget_bytes, "histogram_matrices": hist,
            "nominal_bits_per_weight": sum(bits[k] * numels[k] for k in names) / sum(numels.values()),
            "objective_probe": sum(err[k][bits[k]] for k in names)}
