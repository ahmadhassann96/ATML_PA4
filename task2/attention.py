"""Attention operators shared by Part A (exact attention) and Part B (MQAR models).

All functions take q, k, v of shape (B, H, L, d) (keys/values may have a different
length Lk for cross/decode use) and return (B, H, L, d).

Exact attention
  dense_attention        explicit L x L scores, causal mask, stable softmax, P V
  tiled_attention        blockwise online-softmax forward written with plain torch ops;
                         autograd differentiates through the Python loop, so its backward
                         STORES every tile's intermediates (reported as a limitation)
  tiled_attention_fa     same forward wrapped in a custom autograd.Function whose backward
                         recomputes tile scores from (Q, K, V, O, logsumexp) and never keeps
                         an L x L tensor (FlashAttention-2 style algorithm in Python; still not a
                         fused kernel)
  sdpa_attention         torch.nn.functional.scaled_dot_product_attention, optional forced backend
  detect_sdpa_backend    profiler-based record of the SDPA kernel that actually ran

Sparse / linear attention (Part B)
  window_mask, dilated_offsets, pattern_mask   boolean (H, L, L) masks (True = may attend)
  masked_attention        exact softmax attention under an explicit boolean mask (dense mask;
                          a correctness implementation, not an efficient sparse kernel)
  gather_pattern_attention  O(L * M) implementation for a fixed set of M causal offsets per head
                          (gathers the M candidate keys per query, no L x L tensor)
  topk_attention          content-selected top-k (computes all scores first -> quadratic work)
  linear_attention_parallel  causal ELU+1 linear attention via a masked (L x L) kernel matrix
  linear_attention_chunked   same function via chunked recurrence; state S (d_f x d), z (d_f)
  linear_attention_recurrent token-by-token recurrence (reference for tests / decoding)
"""
from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

NEG_INF = float("-inf")


# ============================================================================ exact attention
def causal_mask(Lq: int, Lk: int, device=None) -> torch.Tensor:
    """Boolean (Lq, Lk) mask, True where key j may be attended by query i. Queries are the
    last Lq positions of the key sequence (bottom-right alignment, as in decoding)."""
    off = Lk - Lq
    i = torch.arange(Lq, device=device)[:, None] + off
    j = torch.arange(Lk, device=device)[None, :]
    return j <= i


def dense_attention(q, k, v, causal: bool = True, mask: Optional[torch.Tensor] = None,
                    scale: Optional[float] = None, softmax_fp32: bool = True,
                    stable: bool = True) -> torch.Tensor:
    """Explicit-score attention.

    mask: optional boolean tensor broadcastable to (B, H, Lq, Lk); True = attend. Combined
    with the causal mask when causal=True. A query row with no admissible key returns 0
    (the normaliser is 0); this convention is shared with the tiled implementation.
    softmax_fp32: compute max/exp/sum in fp32 (scores and P@V stay in the input dtype).
    stable=False skips max subtraction (only used to demonstrate overflow).
    """
    Lq, Lk, d = q.shape[-2], k.shape[-2], q.shape[-1]
    scale = 1.0 / math.sqrt(d) if scale is None else scale
    s = torch.matmul(q, k.transpose(-1, -2)) * scale
    allowed = None
    if causal:
        allowed = causal_mask(Lq, Lk, q.device)
    if mask is not None:
        allowed = mask if allowed is None else (allowed & mask)
    sf = s.float() if softmax_fp32 else s
    if allowed is not None:
        sf = sf.masked_fill(~allowed, NEG_INF)
    if stable:
        m = sf.amax(dim=-1, keepdim=True)
        m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))  # all-masked rows
        e = torch.exp(sf - m)
    else:
        e = torch.exp(sf)
    denom = e.sum(dim=-1, keepdim=True)
    p = e / torch.where(denom > 0, denom, torch.ones_like(denom))
    return torch.matmul(p.to(v.dtype), v)


def _tile_forward(q, k, v, causal: bool, block_q: int, block_k: int, scale: float,
                  key_mask: Optional[torch.Tensor] = None):
    """Online-softmax tiled forward. Returns (O in q.dtype, logsumexp fp32 (B,H,L)).

    Running state per query tile (fp32): m (row max), l (normaliser), acc (unnormalised
    output). For every key tile:
        m_new = max(m, rowmax(s));  l = e^{m-m_new} l + sum_j e^{s_j - m_new}
        acc   = e^{m-m_new} acc + sum_j e^{s_j - m_new} V_j
    and finally O = acc / l. Tiles strictly above the causal diagonal are skipped.
    key_mask: optional boolean (B, 1|H, Lk) key-padding mask (True = valid key).
    """
    B, H, Lq, d = q.shape
    Lk = k.shape[-2]
    off = Lk - Lq
    out = torch.empty_like(q)
    lse = torch.empty(B, H, Lq, device=q.device, dtype=torch.float32)
    for qs in range(0, Lq, block_q):
        qe = min(qs + block_q, Lq)
        qt = q[:, :, qs:qe].float() * scale
        m = torch.full((B, H, qe - qs, 1), NEG_INF, device=q.device)
        l = torch.zeros((B, H, qe - qs, 1), device=q.device)
        acc = torch.zeros((B, H, qe - qs, d), device=q.device)
        k_end = min(Lk, qe + off) if causal else Lk
        for ks in range(0, k_end, block_k):
            ke = min(ks + block_k, k_end)
            s = torch.matmul(qt, k[:, :, ks:ke].float().transpose(-1, -2))
            if causal and ke - 1 > qs + off:  # tile touches the diagonal
                ii = torch.arange(qs, qe, device=q.device)[:, None] + off
                jj = torch.arange(ks, ke, device=q.device)[None, :]
                s = s.masked_fill(jj > ii, NEG_INF)
            if key_mask is not None:
                s = s.masked_fill(~key_mask[:, :, None, ks:ke], NEG_INF)
            m_new = torch.maximum(m, s.amax(dim=-1, keepdim=True))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.exp(m - m_safe)  # exp(-inf) = 0 on the first tile
            p = torch.exp(s - m_safe)
            l = alpha * l + p.sum(dim=-1, keepdim=True)
            acc = alpha * acc + torch.matmul(p, v[:, :, ks:ke].float())
            m = m_new
        safe_l = torch.where(l > 0, l, torch.ones_like(l))
        out[:, :, qs:qe] = (acc / safe_l).to(q.dtype)
        m_fin = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        lse[:, :, qs:qe] = torch.where(l > 0, m_fin + torch.log(safe_l),
                                       torch.full_like(l, NEG_INF)).squeeze(-1)
    return out, lse


def tiled_attention(q, k, v, causal: bool = True, block_q: int = 128, block_k: int = 128,
                    scale: Optional[float] = None, key_mask: Optional[torch.Tensor] = None):
    """Online-softmax tiled attention; differentiable through autograd (stores intermediates)."""
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
        # out[...] = slice assignment is not autograd-friendly for leaves; build by concatenation
        return _tiled_autograd(q, k, v, causal, block_q, block_k, scale, key_mask)
    return _tile_forward(q, k, v, causal, block_q, block_k, scale, key_mask)[0]


def _tiled_autograd(q, k, v, causal, block_q, block_k, scale, key_mask):
    B, H, Lq, d = q.shape
    Lk = k.shape[-2]
    off = Lk - Lq
    outs = []
    for qs in range(0, Lq, block_q):
        qe = min(qs + block_q, Lq)
        qt = q[:, :, qs:qe].float() * scale
        m = torch.full((B, H, qe - qs, 1), NEG_INF, device=q.device)
        l = torch.zeros((B, H, qe - qs, 1), device=q.device)
        acc = torch.zeros((B, H, qe - qs, d), device=q.device)
        k_end = min(Lk, qe + off) if causal else Lk
        for ks in range(0, k_end, block_k):
            ke = min(ks + block_k, k_end)
            s = torch.matmul(qt, k[:, :, ks:ke].float().transpose(-1, -2))
            if causal and ke - 1 > qs + off:
                ii = torch.arange(qs, qe, device=q.device)[:, None] + off
                jj = torch.arange(ks, ke, device=q.device)[None, :]
                s = s.masked_fill(jj > ii, NEG_INF)
            if key_mask is not None:
                s = s.masked_fill(~key_mask[:, :, None, ks:ke], NEG_INF)
            m_new = torch.maximum(m, s.detach().amax(dim=-1, keepdim=True))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.exp(m - m_safe)
            p = torch.exp(s - m_safe)
            l = alpha * l + p.sum(dim=-1, keepdim=True)
            acc = alpha * acc + torch.matmul(p, v[:, :, ks:ke].float())
            m = m_new
        safe_l = torch.where(l > 0, l, torch.ones_like(l))
        outs.append((acc / safe_l).to(q.dtype))
    return torch.cat(outs, dim=2)


class _TiledFlashFn(torch.autograd.Function):
    """Tiled forward + recomputation backward (FlashAttention-2 algorithm, Python loops).
    Saved tensors: q, k, v, o, lse  ->  O(L d) extra memory, no L x L storage."""

    @staticmethod
    def forward(ctx, q, k, v, causal, block_q, block_k, scale):
        o, lse = _tile_forward(q, k, v, causal, block_q, block_k, scale)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.cfg = (causal, block_q, block_k, scale)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        causal, block_q, block_k, scale = ctx.cfg
        B, H, Lq, d = q.shape
        Lk = k.shape[-2]
        off = Lk - Lq
        dq = torch.zeros(q.shape, device=q.device, dtype=torch.float32)
        dk = torch.zeros(k.shape, device=q.device, dtype=torch.float32)
        dv = torch.zeros(v.shape, device=q.device, dtype=torch.float32)
        D = (do.float() * o.float()).sum(-1, keepdim=True)  # (B,H,Lq,1)
        for qs in range(0, Lq, block_q):
            qe = min(qs + block_q, Lq)
            qt = q[:, :, qs:qe].float()
            dot = do[:, :, qs:qe].float()
            lse_t = lse[:, :, qs:qe, None]
            lse_t = torch.where(torch.isfinite(lse_t), lse_t, torch.full_like(lse_t, float("inf")))
            Dt = D[:, :, qs:qe]
            k_end = min(Lk, qe + off) if causal else Lk
            for ks in range(0, k_end, block_k):
                ke = min(ks + block_k, k_end)
                kt, vt = k[:, :, ks:ke].float(), v[:, :, ks:ke].float()
                s = torch.matmul(qt, kt.transpose(-1, -2)) * scale
                if causal and ke - 1 > qs + off:
                    ii = torch.arange(qs, qe, device=q.device)[:, None] + off
                    jj = torch.arange(ks, ke, device=q.device)[None, :]
                    s = s.masked_fill(jj > ii, NEG_INF)
                p = torch.exp(s - lse_t)
                dv[:, :, ks:ke] += torch.matmul(p.transpose(-1, -2), dot)
                dp = torch.matmul(dot, vt.transpose(-1, -2))
                ds = p * (dp - Dt)
                dq[:, :, qs:qe] += torch.matmul(ds, kt) * scale
                dk[:, :, ks:ke] += torch.matmul(ds.transpose(-1, -2), qt) * scale
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None, None, None


def tiled_attention_fa(q, k, v, causal: bool = True, block_q: int = 128, block_k: int = 128,
                       scale: Optional[float] = None):
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
    return _TiledFlashFn.apply(q, k, v, causal, block_q, block_k, scale)


# ---------------------------------------------------------------------------- SDPA
SDPA_BACKENDS = ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH")


def sdpa_context(backend: Optional[str]):
    if backend is None:
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([getattr(SDPBackend, backend)])


def sdpa_attention(q, k, v, causal: bool = True, mask: Optional[torch.Tensor] = None,
                   backend: Optional[str] = None):
    with sdpa_context(backend):
        if mask is not None:
            if causal:
                mask = mask & causal_mask(q.shape[-2], k.shape[-2], q.device)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


_SDPA_OP_NAMES = {
    "flash": "FLASH_ATTENTION", "efficient": "EFFICIENT_ATTENTION",
    "cudnn": "CUDNN_ATTENTION", "math": "MATH",
}


def detect_sdpa_backend(q, k, v, causal: bool = True, backend: Optional[str] = None,
                        backward: bool = False) -> Dict[str, object]:
    """Run SDPA once under the PyTorch profiler and report which aten SDPA op ran."""
    from torch.profiler import ProfilerActivity, profile
    acts = [ProfilerActivity.CPU]
    names: List[str] = []
    try:
        with profile(activities=acts) as prof:
            out = sdpa_attention(q, k, v, causal=causal, backend=backend)
            if backward:
                out.float().sum().backward()
        names = sorted({e.key for e in prof.key_averages() if "scaled_dot_product" in e.key
                        or "_flash_attention" in e.key or "_efficient_attention" in e.key
                        or "_cudnn_attention" in e.key})
    except RuntimeError as exc:
        return {"requested": backend, "ok": False, "error": str(exc).splitlines()[0][:300]}
    used = "MATH"
    for n in names:
        low = n.lower()
        for key, val in _SDPA_OP_NAMES.items():
            if key != "math" and key in low:
                used = val
    if not any(("flash" in n or "efficient" in n or "cudnn" in n) for n in names):
        used = "MATH"
    return {"requested": backend, "ok": True, "dispatched": used, "aten_ops": names}


# ============================================================================ sparse patterns
def window_mask(L: int, W: int, device=None) -> torch.Tensor:
    """(L, L) causal sliding window: query i attends to j in [i-W+1, i]."""
    i = torch.arange(L, device=device)[:, None]
    j = torch.arange(L, device=device)[None, :]
    return (j <= i) & (j > i - W)


def offsets_mask(L: int, offsets: Sequence[int], device=None) -> torch.Tensor:
    """(L, L) causal mask that allows i - j in `offsets` (and j >= 0)."""
    i = torch.arange(L, device=device)[:, None]
    j = torch.arange(L, device=device)[None, :]
    rel = i - j
    allow = torch.zeros(L, L, dtype=torch.bool, device=device)
    for o in offsets:
        allow |= rel == o
    return allow


def local_offsets(W: int) -> List[int]:
    return list(range(W))


def dilated_offsets(n: int = 64, stride: int = 4) -> List[int]:
    return [stride * m for m in range(n)]


def head_offsets(pattern: str, H: int, W: int = 64, dil_n: int = 64, dil_stride: int = 4) -> List[List[int]]:
    """Per-head causal offset sets for the fixed sparse patterns used in Part B."""
    if pattern == "window":
        return [local_offsets(W)] * H
    if pattern == "dilated_mixed":  # half the heads local, half dilated (B2)
        h_loc = H // 2
        return [local_offsets(W)] * h_loc + [dilated_offsets(dil_n, dil_stride)] * (H - h_loc)
    raise ValueError(pattern)


def pattern_mask(L: int, offsets_per_head: List[List[int]], device=None) -> torch.Tensor:
    """(H, L, L) boolean mask from per-head offset lists."""
    cache: Dict[tuple, torch.Tensor] = {}
    masks = []
    for offs in offsets_per_head:
        key = tuple(offs)
        if key not in cache:
            cache[key] = offsets_mask(L, offs, device)
        masks.append(cache[key])
    return torch.stack(masks, 0)


def masked_attention(q, k, v, allow: torch.Tensor) -> torch.Tensor:
    """Exact softmax attention under an explicit boolean mask broadcastable to (B,H,L,L).
    Uses SDPA with a dense boolean mask (correctness implementation)."""
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allow)


def gather_pattern_attention(q, k, v, offsets_per_head: List[List[int]]) -> torch.Tensor:
    """O(L*M) exact attention for fixed per-head causal offsets (all heads must use the same
    number M of offsets). Gathers the M candidate keys of each query: memory B*H*L*M*d."""
    B, H, L, d = q.shape
    M = len(offsets_per_head[0])
    assert all(len(o) == M for o in offsets_per_head)
    offs = torch.tensor(offsets_per_head, device=q.device)  # (H, M)
    pos = torch.arange(L, device=q.device)
    idx = pos[None, :, None] - offs[:, None, :]  # (H, L, M)
    valid = idx >= 0
    idx = idx.clamp(min=0)
    flat = idx.reshape(H, L * M)
    kg = torch.gather(k, 2, flat[None, :, :, None].expand(B, H, L * M, d)).view(B, H, L, M, d)
    vg = torch.gather(v, 2, flat[None, :, :, None].expand(B, H, L * M, d)).view(B, H, L, M, d)
    s = torch.einsum("bhld,bhlmd->bhlm", q.float(), kg.float()) / math.sqrt(d)
    s = s.masked_fill(~valid[None], NEG_INF)
    p = torch.softmax(s, dim=-1)
    return torch.einsum("bhlm,bhlmd->bhld", p, vg.float()).to(q.dtype)


def topk_attention(q, k, v, topk: int, causal: bool = True) -> torch.Tensor:
    """Content-selected top-k attention: each query keeps its `topk` largest admissible scores.
    All L x L scores are computed before selection (quadratic work and memory)."""
    L, d = q.shape[-2], q.shape[-1]
    s = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(d)
    if causal:
        s = s.masked_fill(~causal_mask(L, k.shape[-2], q.device), NEG_INF)
    kk = min(topk, k.shape[-2])
    thresh = s.topk(kk, dim=-1).values[..., -1:]
    s = s.masked_fill(s < thresh, NEG_INF)
    p = torch.softmax(s, dim=-1)
    return torch.matmul(p, v.float()).to(q.dtype)


# ============================================================================ linear attention
def elu1(x: torch.Tensor) -> torch.Tensor:
    return F.elu(x) + 1.0


def linear_attention_parallel(q, k, v, eps: float = 1e-6, feature_map=elu1) -> torch.Tensor:
    """Causal linear attention computed in parallel with an explicit (L x L) masked kernel
    matrix A_ij = phi(q_i).phi(k_j) [j <= i]. Exact same function as the recurrence; it is the
    training implementation at T=256 (it materialises an L x L tensor per head)."""
    fq, fk = feature_map(q.float()), feature_map(k.float())
    a = torch.matmul(fq, fk.transpose(-1, -2))
    a = a * causal_mask(q.shape[-2], k.shape[-2], q.device)
    num = torch.matmul(a, v.float())
    den = a.sum(-1, keepdim=True)
    return (num / (den + eps)).to(q.dtype)


def linear_attention_chunked(q, k, v, chunk: int = 64, eps: float = 1e-6, feature_map=elu1,
                             state=None, return_state: bool = False, state_dtype=None):
    """Causal linear attention by chunks: exact within a chunk (chunk x chunk kernel matrix),
    carried state S = sum phi(k) v^T (d_f x d) and z = sum phi(k) (d_f) across chunks.
    Memory O(L d + chunk^2), no L x L or L x d_f x d tensor.
    state_dtype: if given (e.g. torch.float16), the carried state is rounded to that precision
    after every chunk update, simulating a state stored at that precision."""
    B, H, L, d = q.shape
    fq, fk, vf = feature_map(q.float()), feature_map(k.float()), v.float()
    df = fq.shape[-1]
    if state is None:
        S = torch.zeros(B, H, df, d, device=q.device)
        z = torch.zeros(B, H, df, device=q.device)
    else:
        S, z = state
    outs = []
    for cs in range(0, L, chunk):
        ce = min(cs + chunk, L)
        qc, kc, vc = fq[:, :, cs:ce], fk[:, :, cs:ce], vf[:, :, cs:ce]
        a = torch.matmul(qc, kc.transpose(-1, -2)) * causal_mask(ce - cs, ce - cs, q.device)
        num = torch.matmul(a, vc) + torch.matmul(qc, S)
        den = a.sum(-1) + torch.matmul(qc, z.unsqueeze(-1)).squeeze(-1)
        outs.append(num / (den.unsqueeze(-1) + eps))
        S = S + torch.matmul(kc.transpose(-1, -2), vc)
        z = z + kc.sum(2)
        if state_dtype is not None:
            S, z = S.to(state_dtype).float(), z.to(state_dtype).float()
    out = torch.cat(outs, 2).to(q.dtype)
    return (out, (S, z)) if return_state else out


def linear_attention_recurrent(q, k, v, eps: float = 1e-6, feature_map=elu1) -> torch.Tensor:
    """Token-by-token recurrence S_t = S_{t-1} + phi(k_t) v_t^T, z_t = z_{t-1} + phi(k_t)."""
    B, H, L, d = q.shape
    fq, fk, vf = feature_map(q.float()), feature_map(k.float()), v.float()
    S = torch.zeros(B, H, fq.shape[-1], d, device=q.device)
    z = torch.zeros(B, H, fq.shape[-1], device=q.device)
    outs = []
    for t in range(L):
        S = S + fk[:, :, t, :, None] * vf[:, :, t, None, :]
        z = z + fk[:, :, t]
        num = torch.einsum("bhf,bhfd->bhd", fq[:, :, t], S)
        den = (fq[:, :, t] * z).sum(-1, keepdim=True)
        outs.append(num / (den + eps))
    return torch.stack(outs, 2).to(q.dtype)


# ============================================================================ accounting
def attended_pairs(L: int, offsets: Optional[Sequence[int]] = None, W: Optional[int] = None) -> int:
    """Number of (query, key) pairs a causal pattern admits for a length-L sequence (one head)."""
    if offsets is None and W is None:
        return L * (L + 1) // 2
    if W is not None:
        offsets = range(W)
    return sum(max(0, L - o) for o in offsets)
