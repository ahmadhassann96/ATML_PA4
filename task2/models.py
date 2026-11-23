"""Part B model: a small pre-norm decoder-only Transformer whose attention operator is the only
thing that changes between architectures.

  2 blocks, hidden 128, 4 heads x 32, 4x MLP (GELU), learned token embeddings (vocab 256),
  fixed sinusoidal positions, final LayerNorm, 64-way value classifier head applied at the
  marked query positions (classes = value IDs 128..191).

Attention kinds
  dense          causal softmax (SDPA, is_causal)
  window         causal sliding window W=64 (explicit boolean mask during training)
  dilated_mixed  heads 0-1: offsets 0..63; heads 2-3: offsets {0,4,...,252} (boolean mask)
  linear         causal ELU+1 linear attention (parallel masked form for training)
  hybrid         B3 intervention: per-head sigmoid gate mixing an exact local window (W=16)
                 with ELU+1 linear attention computed from the same q, k, v

A model's attention can be overridden at evaluation time (`eval_override`), e.g. a dense model
evaluated with the W=64 mask or with content top-k selection.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import (gather_pattern_attention, head_offsets, linear_attention_chunked,
                        linear_attention_parallel, local_offsets, pattern_mask, topk_attention, window_mask)

VOCAB = 256
N_CLASSES = 64       # value IDs 128..191
VALUE_OFFSET = 128


@dataclass
class ModelConfig:
    attn: str = "dense"
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    mlp_mult: int = 4
    vocab: int = VOCAB
    window: int = 64
    dil_n: int = 64
    dil_stride: int = 4
    hybrid_window: int = 16
    hybrid_state_dtype: str = "float16"   # precision used to *store* the hybrid state at eval
    linear_chunk: int = 64

    def to_dict(self):
        return asdict(self)


def sinusoidal(T: int, d: int, device=None) -> torch.Tensor:
    pos = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, device=device, dtype=torch.float32)
    ang = pos / torch.pow(10000.0, i / d)
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2] = torch.sin(ang)
    pe[:, 1::2] = torch.cos(ang)
    return pe


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.h, self.dh = cfg.n_heads, cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.out = nn.Linear(cfg.d_model, cfg.d_model)
        if cfg.attn == "hybrid":
            self.gate = nn.Linear(cfg.d_model, cfg.n_heads)
        self._mask_cache: Dict[tuple, torch.Tensor] = {}
        self.override: Optional[Dict] = None   # eval-time override
        self.impl = "default"                  # "default" | "efficient" (inference sweep)

    def _mask(self, kind: str, T: int, device, W: Optional[int] = None) -> torch.Tensor:
        key = (kind, T, str(device), W)
        if key not in self._mask_cache:
            if kind == "window":
                m = window_mask(T, W or self.cfg.window, device)[None]
            elif kind == "dilated_mixed":
                m = pattern_mask(T, head_offsets("dilated_mixed", self.h, self.cfg.window, self.cfg.dil_n,
                                                 self.cfg.dil_stride), device)
            else:
                raise ValueError(kind)
            self._mask_cache[key] = m
        return self._mask_cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        kind = self.cfg.attn
        ov = self.override
        if ov is not None:
            kind = ov["kind"]
        if kind == "dense":
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif kind == "window":
            W = ov.get("W", self.cfg.window) if ov else self.cfg.window
            if self.impl == "efficient":
                o = gather_pattern_attention(q, k, v, [local_offsets(W)] * self.h)
            else:
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=self._mask("window", T, x.device, W))
        elif kind == "dilated_mixed":
            if self.impl == "efficient":
                o = gather_pattern_attention(q, k, v, head_offsets("dilated_mixed", self.h, self.cfg.window,
                                                                   self.cfg.dil_n, self.cfg.dil_stride))
            else:
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=self._mask("dilated_mixed", T, x.device))
        elif kind == "topk":
            o = topk_attention(q, k, v, ov["k"])
        elif kind == "linear":
            if self.impl == "efficient" or not self.training and T > 1024:
                o = linear_attention_chunked(q, k, v, chunk=self.cfg.linear_chunk)
            else:
                o = linear_attention_parallel(q, k, v)
        elif kind == "hybrid":
            o = self._hybrid(x, q, k, v)
        else:
            raise ValueError(kind)
        return self.out(o.transpose(1, 2).reshape(B, T, C))

    def _hybrid(self, x, q, k, v):
        W = self.cfg.hybrid_window
        state_fp16 = (not self.training) and self.cfg.hybrid_state_dtype == "float16"
        if state_fp16:
            # stored-state precision used for the byte-matched comparison: local K/V buffer in FP16
            # and the recurrent state (S, z) rounded to FP16 after every chunk update
            k_loc, v_loc = k.half().float(), v.half().float()
        else:
            k_loc, v_loc = k, v
        if self.impl == "efficient":
            loc = gather_pattern_attention(q, k_loc, v_loc, [local_offsets(W)] * self.h)
        else:
            loc = F.scaled_dot_product_attention(q, k_loc, v_loc,
                                                 attn_mask=self._mask("window", q.shape[2], x.device, W))
        if state_fp16 or self.impl == "efficient":
            lin = linear_attention_chunked(q, k, v, chunk=self.cfg.linear_chunk,
                                           state_dtype=torch.float16 if state_fp16 else None)
        else:
            lin = linear_attention_parallel(q, k, v)
        g = torch.sigmoid(self.gate(x)).transpose(1, 2).unsqueeze(-1)  # (B,H,T,1)
        return g * loc + (1 - g) * lin


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(nn.Linear(cfg.d_model, cfg.mlp_mult * cfg.d_model), nn.GELU(),
                                 nn.Linear(cfg.mlp_mult * cfg.d_model, cfg.d_model))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class MQARModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, N_CLASSES)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def hidden(self, tokens: Optional[torch.Tensor] = None, embeds: Optional[torch.Tensor] = None):
        x = self.emb(tokens) if embeds is None else embeds
        x = x + sinusoidal(x.shape[1], x.shape[2], x.device)
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x)

    def forward(self, tokens: torch.Tensor, query_pos: Optional[torch.Tensor] = None):
        """Returns value-class logits (B, K, 64) at `query_pos` (B, K), or (B, T, 64) if None."""
        h = self.hidden(tokens)
        if query_pos is not None:
            h = torch.gather(h, 1, query_pos[..., None].expand(-1, -1, h.shape[-1]))
        return self.head(h)

    def set_override(self, override: Optional[Dict]):
        for b in self.blocks:
            b.attn.override = override

    def set_impl(self, impl: str):
        for b in self.blocks:
            b.attn.impl = impl


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------- resource accounting
def access_offsets(cfg: ModelConfig, kind: Optional[str] = None):
    """Per-head causal offset sets for exact-softmax patterns (None = all previous positions)."""
    kind = kind or cfg.attn
    if kind == "window":
        return [local_offsets(cfg.window)] * cfg.n_heads
    if kind == "dilated_mixed":
        return head_offsets("dilated_mixed", cfg.n_heads, cfg.window, cfg.dil_n, cfg.dil_stride)
    if kind == "hybrid":
        return [local_offsets(cfg.hybrid_window)] * cfg.n_heads
    return None


def receptive_distances(cfg: ModelConfig, T: int = 256, kind: Optional[str] = None) -> Dict[str, object]:
    """Source-query distances reachable through n_layers of exact attention (union over heads,
    since heads are mixed in the residual stream). Linear/dense reach everything."""
    offs = access_offsets(cfg, kind)
    if offs is None:
        return {"max_distance": T - 1, "all_distances_reachable": True, "n_reachable_lt_T": T}
    one = set()
    for o in offs:
        one |= set(o)
    reach = {0}
    for _ in range(cfg.n_layers):
        reach = {a + b for a in reach for b in one if a + b < T}
    if (kind or cfg.attn) == "hybrid":   # linear branch reaches everything (compressed)
        return {"exact_max_distance": max(reach), "compressed_path": "all previous positions",
                "n_exact_reachable_lt_T": len(reach)}
    missing = [d for d in range(T) if d not in reach]
    return {"max_distance": max(reach), "n_reachable_lt_T": len(reach),
            "unreachable_lt_T_first": missing[:20], "all_distances_reachable": not missing}


def theoretical_costs(cfg: ModelConfig, T: int = 256, kind: Optional[str] = None,
                      state_bytes_per_el: int = 4) -> Dict[str, object]:
    """Attended (query,key) pairs and persistent decoding state at sequence length T, per layer."""
    kind = kind or cfg.attn
    H, d = cfg.n_heads, cfg.d_model // cfg.n_heads
    dense_pairs = T * (T + 1) // 2
    out: Dict[str, object] = {"kind": kind, "T": T, "per_layer": True}
    if kind in ("dense", "topk"):
        out["pairs_per_head"] = dense_pairs
        out["kv_positions_per_query_max"] = T
        out["state_bytes_per_layer"] = 2 * T * H * d * state_bytes_per_el  # full KV cache
        out["state_note"] = "full KV cache (grows with T)"
        if kind == "topk":
            out["scores_computed_per_head"] = dense_pairs
    elif kind in ("window", "dilated_mixed"):
        offs = access_offsets(cfg, kind)
        pairs = [sum(max(0, T - o) for o in off) for off in offs]
        out["pairs_per_head"] = pairs
        out["kv_positions_per_query_max"] = [len(o) for o in offs]
        buf = [max(o) + 1 for o in offs]   # KV positions that must be kept to serve future queries
        out["state_bytes_per_layer"] = sum(2 * b * d * state_bytes_per_el for b in buf)
        out["state_note"] = f"rolling KV buffer per head of {buf} positions"
    elif kind == "linear":
        out["pairs_per_head"] = dense_pairs  # the parallel form evaluates the L x L kernel matrix
        out["kv_positions_per_query_max"] = "all (compressed)"
        out["state_bytes_per_layer"] = H * (d * d + d) * 4
        out["state_note"] = "S (d x d) + z (d) per head, fp32"
    elif kind == "hybrid":
        Wl = cfg.hybrid_window
        sb = 2 if cfg.hybrid_state_dtype == "float16" else 4
        out["pairs_per_head"] = {"local_exact": sum(max(0, T - o) for o in range(Wl)), "linear": dense_pairs}
        out["kv_positions_per_query_max"] = f"{Wl} exact + all (compressed)"
        lin = H * (d * d + d) * sb
        loc = 2 * Wl * H * d * sb
        out["state_bytes_per_layer"] = lin + loc
        out["state_breakdown"] = {"linear_state": lin, "local_kv_buffer": loc, "dtype": cfg.hybrid_state_dtype}
    return out
