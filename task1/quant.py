"""Weight-only post-training quantization (Q1/Q2/Q3).

Quantizer convention (fixed across Q1, Q2 and Q3)
-------------------------------------------------
* groups of ``group_size`` (=128) consecutive input columns within each output row;
  a trailing partial group (not present for Qwen2.5-1.5B, where every d_in is a
  multiple of 128) is handled by replicating its last real column for the min/max
  statistics, so padding never changes the range and is not stored;
* asymmetric uniform quantizer per group:
      scale = max(w_max - w_min, 1e-5) / (2^b - 1)   -> rounded to FP16 (stored)
      z     = clamp(-round(w_min / scale), 0, 2^b - 1)  (integer zero-point, stored)
      q     = clamp(round(w / scale) + z, 0, 2^b - 1)
      w_hat = (q - z) * scale
  round() is round-half-to-even (torch.round); no clipping-ratio search;
* storage per matrix (row-major, one contiguous bit stream per array, byte padded):
      codes:  ceil(d_out * d_in * b / 8) bytes
      scales: 2 bytes per group (FP16)
      zeros:  ceil(n_groups * b / 8) bytes (zero-points packed at b bits)
  packing order: element k occupies bits [k*b, (k+1)*b) of the stream, little-endian
  bit order (see ``pack_codes``/``unpack_codes``).

AWQ-style activation-aware scaling (Q2/Q3)
------------------------------------------
For a group of projections that share one input x (q/k/v; gate/up; o; down) the
per-input-channel scale is s = mean|x|^alpha / sqrt(max * min), alpha from a fixed
grid (alpha = 0 is plain RTN). The weight is quantized as Q(W diag(s)) and the
inverse diag(1/s) is folded into the preceding operator:

  q/k/v     <- input_layernorm.weight         (RMSNorm gain, per channel)
  gate/up   <- post_attention_layernorm.weight
  down      <- up_proj output rows            (act(gate) * up is linear in up)
  o         <- v_proj output rows and bias    (attention output is linear in V);
               because of GQA, s is constrained to be identical for all query heads
               that share one KV head, so the fold is exact.

alpha is selected per group by minimising the summed calibration output error
sum_i tr(dW_i G dW_i^T) of the grouped projections (computed exactly from the Gram
matrix G of the 128 x 512 calibration tokens). Every fold is exact, so no extra
FP16 compensation scales need to be serialised.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from .common import ELIGIBLE, INPUT_KEY, InputStats, get_proj, quad_error

# Relative L2 change of a block's output allowed from the FP16 storage of the folded (rescaled) weights
# before any integer rounding; larger values are flagged (non-finite values abort the run).
FP_RESCALE_TOL = 1e-2

AWQ_GROUPS = [  # (group name, input key, projections, fold target)
    ("qkv", "attn_in", ("q_proj", "k_proj", "v_proj"), "input_layernorm"),
    ("o", "o_in", ("o_proj",), "v_proj"),
    ("gate_up", "mlp_in", ("gate_proj", "up_proj"), "post_attention_layernorm"),
    ("down", "down_in", ("down_proj",), "up_proj"),
]


# ----------------------------------------------------------------------------- quantizer
def _grouped(W: torch.Tensor, group_size: int) -> Tuple[torch.Tensor, int]:
    d_out, d_in = W.shape
    pad = (-d_in) % group_size
    if pad:
        W = torch.cat([W, W[:, -1:].expand(d_out, pad)], dim=1)
    return W.reshape(d_out, -1, group_size), pad


def quantize_tensor(W: torch.Tensor, bits: int, group_size: int = 128, return_codes: bool = False):
    """Fake-quantize W [d_out, d_in] (any float dtype) -> reconstructed float32 tensor."""
    d_out, d_in = W.shape
    Wg, pad = _grouped(W.float(), group_size)
    maxq = 2 ** bits - 1
    wmax = Wg.amax(-1, keepdim=True)
    wmin = Wg.amin(-1, keepdim=True)
    scale = ((wmax - wmin).clamp(min=1e-5) / maxq).half().float()
    zero = torch.clamp(-torch.round(wmin / scale), 0, maxq)
    q = torch.clamp(torch.round(Wg / scale) + zero, 0, maxq)
    W_hat = ((q - zero) * scale).reshape(d_out, -1)[:, :d_in]
    if return_codes:
        codes = q.reshape(d_out, -1)[:, :d_in].to(torch.uint8)
        return W_hat, codes, scale.squeeze(-1).half(), zero.squeeze(-1).to(torch.uint8)
    return W_hat


def pack_codes(codes: np.ndarray, bits: int) -> np.ndarray:
    """Pack unsigned integers < 2**bits into a byte stream (little-endian bit order)."""
    flat = np.ascontiguousarray(codes, dtype=np.uint8).ravel()
    planes = ((flat[:, None] >> np.arange(bits, dtype=np.uint8)) & 1).astype(np.uint8)
    return np.packbits(planes.ravel(), bitorder="little")


def unpack_codes(buf: np.ndarray, bits: int, n: int) -> np.ndarray:
    planes = np.unpackbits(buf, bitorder="little")[: n * bits].reshape(n, bits)
    return (planes * (1 << np.arange(bits, dtype=np.uint16))).sum(1).astype(np.uint8)


def packed_bytes(d_out: int, d_in: int, bits: int, group_size: int = 128) -> Dict[str, int]:
    """Serialized bytes of one quantized matrix under the convention above."""
    n_groups = d_out * math.ceil(d_in / group_size)
    codes = math.ceil(d_out * d_in * bits / 8)
    scales = 2 * n_groups
    zeros = math.ceil(n_groups * bits / 8)
    return {"codes": codes, "scales": scales, "zeros": zeros, "total": codes + scales + zeros,
            "n_groups": n_groups}


def serialize_matrix(W: torch.Tensor, bits: int, group_size: int = 128) -> Dict[str, np.ndarray]:
    """Actually pack one matrix (used by tests/verification of ``packed_bytes``)."""
    _, codes, scale, zero = quantize_tensor(W, bits, group_size, return_codes=True)
    return {"codes": pack_codes(codes.cpu().numpy(), bits),
            "scales": scale.cpu().numpy().astype(np.float16).view(np.uint8).ravel(),
            "zeros": pack_codes(zero.cpu().numpy(), bits)}


# ----------------------------------------------------------------------------- AWQ
def awq_scale(abs_mean: torch.Tensor, alpha: float) -> torch.Tensor:
    s = abs_mean.float().clamp(min=1e-4).pow(alpha)
    return s / (s.max() * s.min()).sqrt()


def gqa_shared_mean(abs_mean: torch.Tensor, n_heads: int, n_kv: int, head_dim: int) -> torch.Tensor:
    """Average o_proj input statistics over the query heads that share a KV head and
    broadcast back, so the resulting scale can be folded exactly into v_proj."""
    rep = n_heads // n_kv
    m = abs_mean.view(n_kv, rep, head_dim).mean(1, keepdim=True)
    return m.expand(n_kv, rep, head_dim).reshape(-1)


def search_group_scale(weights: Sequence[torch.Tensor], bits: Sequence[int], stats: InputStats,
                       abs_mean: torch.Tensor, grid: Sequence[float], group_size: int):
    """Grid search over alpha. Returns (best scale, best alpha, losses per alpha)."""
    Ws = [w.float() for w in weights]
    losses = []
    best = (math.inf, None, None)
    for a in grid:
        s = awq_scale(abs_mean, a)
        loss = 0.0
        for W, b in zip(Ws, bits):
            W_eff = quantize_tensor(W * s, b, group_size) / s
            loss += quad_error(W - W_eff, stats.gram)
        losses.append(loss)
        if loss < best[0]:
            best = (loss, a, s)
    return best[2], best[1], losses


@torch.no_grad()
def apply_fold(layer, group: str, s: torch.Tensor, cfg) -> None:
    """Multiply the grouped projections' input columns by s and fold 1/s into the
    preceding operator (exact in full precision)."""
    name, key, projs, target = next(g for g in AWQ_GROUPS if g[0] == group)
    for p in projs:
        lin = get_proj(layer, p)
        lin.weight.copy_((lin.weight.float() * s[None, :]).to(lin.weight.dtype))
    if target in ("input_layernorm", "post_attention_layernorm"):
        norm = getattr(layer, target)
        norm.weight.copy_((norm.weight.float() / s).to(norm.weight.dtype))
    elif target == "v_proj":
        v = layer.self_attn.v_proj
        n_kv = cfg.num_key_value_heads
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        rep = cfg.num_attention_heads // n_kv
        t = s.view(n_kv, rep, hd)[:, 0, :].reshape(-1)  # one scale per V output channel
        v.weight.copy_((v.weight.float() / t[:, None]).to(v.weight.dtype))
        if v.bias is not None:
            v.bias.copy_((v.bias.float() / t).to(v.bias.dtype))
    elif target == "up_proj":
        up = layer.mlp.up_proj
        up.weight.copy_((up.weight.float() / s[:, None]).to(up.weight.dtype))
        if up.bias is not None:
            up.bias.copy_((up.bias.float() / s).to(up.bias.dtype))
    else:
        raise ValueError(target)


def make_quant_layer_fn(model, bits_map: Dict[str, int], awq: bool, cfg_run):
    """Build a sequential_pass layer function.

    bits_map: 'layers.{i}.{proj}' -> bits. awq=False gives plain RTN (Q1).
    The function searches/folds AWQ scales from the block's FP statistics, verifies
    that the FP16 rescaled block is (numerically) unchanged, then quantizes all seven
    projections in place and records per-projection calibration output errors
    measured in the original (unscaled) coordinates."""
    mcfg = model.config
    n_heads, n_kv = mcfg.num_attention_heads, mcfg.num_key_value_heads
    head_dim = getattr(mcfg, "head_dim", None) or mcfg.hidden_size // n_heads
    gs = cfg_run.group_size
    grid = list(cfg_run.awq_grid)

    def layer_fn(i, layer, stats, probe):
        info = {"proj": {}}
        orig = {p: get_proj(layer, p).weight.detach().float().clone() for p in ELIGIBLE}
        scales = {p: None for p in ELIGIBLE}
        if awq:
            info["alpha"] = {}
            ref_out = probe().float()
            for gname, key, projs, _ in AWQ_GROUPS:
                am = stats[key].abs_mean
                if gname == "o":
                    am = gqa_shared_mean(am, n_heads, n_kv, head_dim)
                bits = [bits_map[f"layers.{i}.{p}"] for p in projs]
                # search on the current (possibly already row-rescaled) weights
                ws = [get_proj(layer, p).weight for p in projs]
                s, a, losses = search_group_scale(ws, bits, stats[key], am, grid, gs)
                info["alpha"][gname] = {"alpha": a, "loss_by_alpha": losses}
                apply_fold(layer, gname, s, mcfg)
                for p in projs:
                    scales[p] = s
            # verify that the (FP16-stored) rescaling preserves the block output before
            # any integer rounding is applied
            out = probe().float()
            rel = float((out - ref_out).norm() / ref_out.norm().clamp(min=1e-30))
            info["fp_rescale_check"] = {
                "rel_l2_error": rel,
                "max_abs_error": float((out - ref_out).abs().max()),
                "ok": bool(math.isfinite(rel) and rel < FP_RESCALE_TOL),
            }
            if not math.isfinite(rel):
                raise RuntimeError(f"block {i}: AWQ FP16 rescaling produced non-finite outputs "
                                   f"(alphas {info['alpha']})")
            if rel >= FP_RESCALE_TOL:
                print(f"  [warn] block {i}: FP16 AWQ rescaling changed the block output by rel-L2 {rel:.2e} "
                      f"(tolerance {FP_RESCALE_TOL:.0e}) before quantization", flush=True)
        for p in ELIGIBLE:
            lin = get_proj(layer, p)
            b = bits_map[f"layers.{i}.{p}"]
            Wq = quantize_tensor(lin.weight, b, gs)
            lin.weight.copy_(Wq.to(lin.weight.dtype))
            # effective weight in original coordinates. Note: v_proj / up_proj rows were
            # divided by the o / down scales, which changes their *output* coordinates;
            # undo that too so errors are relative to the original projection output.
            W_eff = lin.weight.float()
            if scales[p] is not None:
                W_eff = W_eff / scales[p][None, :]
            if awq and p == "v_proj":
                t = scales["o_proj"].view(n_kv, n_heads // n_kv, head_dim)[:, 0, :].reshape(-1)
                W_eff = W_eff * t[:, None]
            if awq and p == "up_proj":
                W_eff = W_eff * scales["down_proj"][:, None]
            g = stats[INPUT_KEY[p]].gram
            num = quad_error(orig[p] - W_eff, g)
            den = quad_error(orig[p], g)
            info["proj"][p] = {"bits": b, "rel_output_error": num / max(den, 1e-30), "abs_output_error": num}
        return info

    return layer_fn


def quant_storage(model, bits_map: Dict[str, int], group_size: int = 128) -> Dict:
    per, tot = {}, {"codes": 0, "scales": 0, "zeros": 0, "total": 0}
    n_w, bit_sum = 0, 0
    for name, lin in _eligible(model).items():
        d_out, d_in = lin.weight.shape
        b = bits_map[name]
        pb = packed_bytes(d_out, d_in, b, group_size)
        per[name] = {"bits": b, "bytes": pb["total"]}
        for k in tot:
            tot[k] += pb[k]
        n_w += d_out * d_in
        bit_sum += b * d_out * d_in
    return {"eligible_packed_bytes": tot["total"], "breakdown": tot, "per_matrix": per,
            "nominal_bits_per_weight": bit_sum / n_w,
            "effective_bits_per_weight": 8 * tot["total"] / n_w,
            "awq_extra_fp16_scale_bytes": 0}


def _eligible(model):
    from .common import eligible_modules
    return eligible_modules(model)


def uniform_bits(model, b: int) -> Dict[str, int]:
    return {n: b for n in _eligible(model)}
