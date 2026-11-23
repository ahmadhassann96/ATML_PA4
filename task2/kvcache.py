"""Part C library: KV-cache quantisation, bit packing, byte accounting and compressed-cache policies
for a Hugging Face Qwen2 model (transformers 4.57.1 DynamicCache).

Conventions (fixed for every method)
  * Group size 64. Asymmetric min/max quantisation: scale = max(x_max - x_min, 1e-5) / (2^b - 1)
    and offset = x_min, both stored in FP16 (4 metadata bytes per group); codes =
    clamp(round((x - offset) / scale), 0, 2^b - 1) with round-half-to-even; x_hat = code*scale + offset.
    There is no integer zero-point: the FP16 offset plays that role.
  * Codes are bit-packed little-endian (element i of a group occupies bits b*(i mod 8/b) of byte
    i div (8/b)); every group's codes fill whole bytes (64*b/8 bytes), so no padding is needed.
  * Layouts. token-wise: a group = 64 consecutive feature channels of one token (per head).
    channel-wise: a group = 64 consecutive tokens of one feature channel (per head).
    "cktv" = channel-wise keys + token-wise values (KIVI-style); "tt" = token-wise keys and values.
  * Trailing rule (both layouts): only complete 64-token blocks are quantised; the trailing
    r = L mod 64 positions of K and V stay FP16, including newly appended tokens, until 64 of them
    form a complete block, which is then quantised.
  * Attention always runs on FP16 tensors: quantised entries are unpacked and dequantised into the
    ordinary DynamicCache before SDPA. Packed storage is therefore accounted separately from
    allocated GPU memory.

Byte formula for a uniform b-bit cache (verified against the actual packed tensors):
  M_b(L) = 2 n Hkv dh [ floor(L/64) (64 b / 8 + 4) + 2 (L mod 64) ],   M_16(L) = 4 n Hkv dh L.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

GROUP = 64
SINK = 8
RECENT = 64
INDEX_BYTES = 2      # int16 positions (contexts are < 32,768 tokens)
RANGE_BYTES = 8      # sink/recent eviction: two int32 range boundaries describe the kept set


# ============================================================================ quantiser
def quantize_groups(x: torch.Tensor, bits: int):
    """x (..., 64) -> codes uint8 (..., 64), scale fp16 (..., 1), offset fp16 (..., 1)."""
    qmax = 2 ** bits - 1
    xf = x.float()
    xmin = xf.amin(-1, keepdim=True)
    xmax = xf.amax(-1, keepdim=True)
    scale = ((xmax - xmin).clamp_min(1e-5) / qmax).half()
    offset = xmin.half()
    codes = torch.round((xf - offset.float()) / scale.float()).clamp_(0, qmax).to(torch.uint8)
    return codes, scale, offset


def dequantize_groups(codes, scale, offset, dtype=torch.float16):
    return (codes.float() * scale.float() + offset.float()).to(dtype)


def pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """codes (..., N) uint8 with values < 2^bits -> (..., N*bits/8) uint8, little-endian."""
    assert 8 % bits == 0
    per = 8 // bits
    N = codes.shape[-1]
    assert N % per == 0
    c = codes.view(*codes.shape[:-1], N // per, per).to(torch.int32)
    shifts = torch.arange(per, device=codes.device, dtype=torch.int32) * bits
    return (c << shifts).sum(-1).to(torch.uint8)


def unpack_bits(packed: torch.Tensor, bits: int) -> torch.Tensor:
    per = 8 // bits
    shifts = torch.arange(per, device=packed.device, dtype=torch.int32) * bits
    c = (packed.to(torch.int32)[..., None] >> shifts) & (2 ** bits - 1)
    return c.reshape(*packed.shape[:-1], packed.shape[-1] * per).to(torch.uint8)


@dataclass
class PackedTensor:
    """One quantised (B, H, Lq, dh) block in a given layout."""
    codes: torch.Tensor     # packed uint8
    scale: torch.Tensor     # fp16
    offset: torch.Tensor    # fp16
    bits: int
    layout: str             # "token" | "channel"
    shape: Tuple[int, ...]  # (B, H, Lq, dh)

    @property
    def nbytes(self) -> int:
        return (self.codes.numel() * self.codes.element_size() + self.scale.numel() * 2
                + self.offset.numel() * 2)


def _group_view(x: torch.Tensor, layout: str) -> torch.Tensor:
    B, H, L, d = x.shape
    if layout == "token":
        assert d % GROUP == 0
        return x.reshape(B, H, L, d // GROUP, GROUP)
    if layout == "channel":
        assert L % GROUP == 0
        return x.reshape(B, H, L // GROUP, GROUP, d).transpose(-1, -2)  # (B,H,G,d,64)
    raise ValueError(layout)


def _ungroup(g: torch.Tensor, layout: str, shape) -> torch.Tensor:
    B, H, L, d = shape
    if layout == "token":
        return g.reshape(B, H, L, d)
    return g.transpose(-1, -2).reshape(B, H, L, d)


def pack_tensor(x: torch.Tensor, bits: int, layout: str) -> PackedTensor:
    codes, scale, offset = quantize_groups(_group_view(x, layout), bits)
    return PackedTensor(pack_bits(codes, bits), scale, offset, bits, layout, tuple(x.shape))


def unpack_tensor(p: PackedTensor, dtype=torch.float16) -> torch.Tensor:
    codes = unpack_bits(p.codes, p.bits)
    return _ungroup(dequantize_groups(codes, p.scale, p.offset, dtype), p.layout, p.shape)


def layout_pair(name: str) -> Tuple[str, str]:
    """Cache layout name -> (key layout, value layout)."""
    return {"cktv": ("channel", "token"), "tt": ("token", "token")}[name]


# ============================================================================ byte formulas
@dataclass
class CacheShape:
    n_layers: int
    n_kv_heads: int
    head_dim: int
    batch: int = 1

    @property
    def per_token_layer_fp16(self) -> int:       # K and V of one position in one layer
        return 2 * self.batch * self.n_kv_heads * self.head_dim * 2

    def fp16_bytes(self, L: int) -> int:
        return self.n_layers * self.per_token_layer_fp16 * L

    def quant_bytes(self, L: int, bits: int) -> int:
        """Formula M_b(L) (uniform b-bit cache with the FP16 trailing rule)."""
        G, r = divmod(L, GROUP)
        return 2 * self.batch * self.n_layers * self.n_kv_heads * self.head_dim * (
            G * (GROUP * bits // 8 + 4) + 2 * r)

    def lowbit_block_bytes(self, bits: int) -> int:
        """Bytes of one complete 64-token block (K and V) in one layer at `bits`."""
        return 2 * self.batch * self.n_kv_heads * self.head_dim * (GROUP * bits // 8 + 4)


def cache_shape_from_config(config, batch: int = 1) -> CacheShape:
    hd = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return CacheShape(config.num_hidden_layers, config.num_key_value_heads, hd, batch)


def evict_keep_count(budget: int, cs: CacheShape, L: int, per_layer_indices: bool) -> int:
    """Largest number of FP16 positions per layer whose bytes (+ indices) fit the budget."""
    if per_layer_indices:
        per = cs.n_layers * (cs.per_token_layer_fp16 + INDEX_BYTES)
        n = budget // per
    else:
        n = (budget - RANGE_BYTES) // (cs.n_layers * cs.per_token_layer_fp16)
    return int(min(L, max(0, n)))


def hybrid_bytes(f: int, L: int, cs: CacheShape, bits: int = 2) -> Dict[str, int]:
    """Bytes of a hybrid cache with f FP16 positions per layer and L - f low-bit positions
    (L - f must be a multiple of 64). FP16 positions are stored with explicit int16 indices."""
    q = L - f
    assert q % GROUP == 0 and q >= 0
    fp16 = cs.n_layers * cs.per_token_layer_fp16 * f
    low = cs.n_layers * (q // GROUP) * cs.lowbit_block_bytes(bits)
    idx = cs.n_layers * INDEX_BYTES * f * cs.batch
    return {"fp16_payload": fp16, "lowbit_payload_and_meta": low, "indices": idx, "total": fp16 + low + idx,
            "fp16_positions": f, "lowbit_positions": q}


def hybrid_fp16_count(budget: int, L: int, cs: CacheShape, bits: int = 2, min_fp16: int = SINK + RECENT) -> int:
    """Largest f = L - 64m (complete low-bit groups, residual kept FP16) whose total fits the budget."""
    best = None
    for m in range(0, L // GROUP + 1):
        f = L - GROUP * m
        if f < min(min_fp16, L):
            break
        if hybrid_bytes(f, L, cs, bits)["total"] <= budget:
            best = f
            break
    if best is None:
        raise ValueError("hybrid cannot satisfy the budget with the mandatory FP16 safeguards")
    return best


# ============================================================================ cache helpers
def make_cache(kv: Sequence[Tuple[torch.Tensor, torch.Tensor]]):
    from transformers import DynamicCache
    c = DynamicCache()
    for i, (k, v) in enumerate(kv):
        c.update(k, v, i)
    return c


def cache_from_tensors(kv: Sequence[Tuple[torch.Tensor, torch.Tensor]]):
    """DynamicCache whose layers reference the given tensors without copying them."""
    c = make_cache([(k[:, :, :1], v[:, :, :1]) for k, v in kv])
    for layer, (k, v) in zip(c.layers, kv):
        layer.keys, layer.values = k, v
    return c


def cache_kv(cache) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    return [(layer.keys, layer.values) for layer in cache.layers]


def clone_cache(cache):
    return make_cache(cache_kv(cache))  # DynamicLayer.update concatenates -> new storage


# ============================================================================ selection
def sink_recent_indices(L: int, keep: int, sink: int = SINK) -> torch.Tensor:
    keep = min(keep, L)
    s = min(sink, keep)
    recent = keep - s
    idx = list(range(s)) + list(range(max(s, L - recent), L))
    return torch.tensor(sorted(set(idx)), dtype=torch.long)


def topk_with_safeguards(scores: torch.Tensor, L: int, keep: int, sink: int = SINK,
                         recent: int = RECENT) -> torch.Tensor:
    """scores (L,) for one layer -> sorted indices: sinks + most recent + highest-ranked others."""
    keep = min(keep, L)
    forced = torch.zeros(L, dtype=torch.bool, device=scores.device)
    forced[:min(sink, L)] = True
    forced[max(0, L - recent):] = True
    n_forced = int(forced.sum())
    extra = max(0, keep - n_forced)
    s = scores.clone().float()
    s[forced] = float("-inf")
    chosen = forced.clone()
    if extra > 0:
        chosen[s.topk(extra).indices] = True
    return chosen.nonzero().squeeze(-1).cpu()


# ============================================================================ compressed caches
@dataclass
class Compressed:
    """A compressed context cache ready for decoding plus its byte accounting."""
    method: str
    cache: object                                  # transformers DynamicCache (FP16 tensors)
    context_len: int                               # original number of context positions L
    physical_len: int                              # number of positions in the cache
    bytes: Dict[str, int]
    kept: Optional[List[torch.Tensor]] = None      # per-layer original positions kept in FP16
    tracker: Optional["QuantTracker"] = None
    info: Dict[str, object] = field(default_factory=dict)


class QuantTracker:
    """Keeps quantised-cache semantics while decoding: appended tokens stay FP16 until a complete
    64-token block forms, which is then quantised (pack -> unpack round trip) in place."""

    def __init__(self, bits: int, layout: str, q_end: List[int], packed_bytes: int):
        self.bits = bits
        self.layout = layout
        self.q_end = list(q_end)
        self.packed_bytes = packed_bytes       # bytes of all packed blocks so far
        self.groups_added = 0

    def after_step(self, cache) -> None:
        kl, vl = layout_pair(self.layout)
        for i, layer in enumerate(cache.layers):
            Lp = layer.keys.shape[-2]
            while Lp - self.q_end[i] >= GROUP:
                a, b = self.q_end[i], self.q_end[i] + GROUP
                pk = pack_tensor(layer.keys[:, :, a:b], self.bits, kl)
                pv = pack_tensor(layer.values[:, :, a:b], self.bits, vl)
                layer.keys[:, :, a:b] = unpack_tensor(pk, layer.keys.dtype)
                layer.values[:, :, a:b] = unpack_tensor(pv, layer.values.dtype)
                self.packed_bytes += pk.nbytes + pv.nbytes
                self.q_end[i] = b
                self.groups_added += 1

    def live_bytes(self, cache) -> Dict[str, int]:
        fp16 = sum((layer.keys.shape[-2] - self.q_end[i]) * layer.keys[:, :, :1].numel() * 2 * 2
                   for i, layer in enumerate(cache.layers))
        return {"packed": self.packed_bytes, "fp16_residual": fp16, "total": self.packed_bytes + fp16}

    def copy(self) -> "QuantTracker":
        return copy.deepcopy(self)


def compress_fp16(kv, L: int, cs: CacheShape) -> Compressed:
    return Compressed("fp16", make_cache(kv), L, L, {"total": cs.fp16_bytes(L), "fp16_payload": cs.fp16_bytes(L)})


def compress_evict(kv, L: int, cs: CacheShape, budget: int, rule: str,
                   scores: Optional[List[torch.Tensor]] = None) -> Compressed:
    """FP16 token eviction. rule = 'sink_recent' (shared across layers and heads; kept set given by
    two ranges) or 'question' (selected per layer, shared by the KV heads of that layer; positions
    stored as int16 per layer)."""
    per_layer = rule == "question"
    keep = evict_keep_count(budget, cs, L, per_layer_indices=per_layer)
    if rule == "sink_recent":
        idx = sink_recent_indices(L, keep)
        kept = [idx] * len(kv)
    elif rule == "question":
        assert scores is not None
        kept = [topk_with_safeguards(scores[i], L, keep) for i in range(len(kv))]
    else:
        raise ValueError(rule)
    dev = kv[0][0].device
    new = [(k.index_select(2, ix.to(dev)), v.index_select(2, ix.to(dev))) for (k, v), ix in zip(kv, kept)]
    n_keep = len(kept[0])
    fp16 = cs.n_layers * cs.per_token_layer_fp16 * n_keep
    idx_bytes = cs.n_layers * INDEX_BYTES * n_keep * cs.batch if per_layer else RANGE_BYTES
    actual = sum(k.numel() + v.numel() for k, v in new) * 2       # stored as FP16 (2 bytes/element)
    assert actual == fp16
    total = fp16 + idx_bytes
    assert total <= budget, (total, budget)
    return Compressed(f"evict_{rule}", make_cache(new), L, n_keep,
                      {"fp16_payload": fp16, "indices": idx_bytes, "total": total}, kept=kept,
                      info={"keep_per_layer": n_keep, "selection": "per-layer (shared over KV heads)"
                            if per_layer else "shared over all layers and heads"})


def compress_quant(kv, L: int, cs: CacheShape, bits: int, layout: str) -> Compressed:
    """Uniform b-bit quantisation of complete 64-token blocks; trailing L mod 64 kept FP16."""
    kl, vl = layout_pair(layout)
    Lq = (L // GROUP) * GROUP
    new, packed_bytes, fp16_bytes = [], 0, 0
    for k, v in kv:
        if Lq > 0:
            pk, pv = pack_tensor(k[:, :, :Lq], bits, kl), pack_tensor(v[:, :, :Lq], bits, vl)
            packed_bytes += pk.nbytes + pv.nbytes
            k2 = torch.cat([unpack_tensor(pk, k.dtype), k[:, :, Lq:]], 2)
            v2 = torch.cat([unpack_tensor(pv, v.dtype), v[:, :, Lq:]], 2)
        else:
            k2, v2 = k.clone(), v.clone()
        fp16_bytes += (k[:, :, Lq:].numel() + v[:, :, Lq:].numel()) * 2
        new.append((k2, v2))
    total = packed_bytes + fp16_bytes
    assert total == cs.quant_bytes(L, bits), (total, cs.quant_bytes(L, bits))
    tracker = QuantTracker(bits, layout, [Lq] * len(kv), packed_bytes)
    return Compressed(f"int{bits}_{layout}", make_cache(new), L, L,
                      {"packed_payload_and_meta": packed_bytes, "fp16_residual": fp16_bytes, "total": total},
                      tracker=tracker, info={"quantized_positions": Lq, "fp16_trailing": L - Lq})


def compress_hybrid(kv, L: int, cs: CacheShape, budget: int, scores: List[torch.Tensor],
                    bits: int = 2, layout: str = "cktv") -> Compressed:
    """FP16 for sinks + recent + highest-ranked positions (per layer); the remaining positions are
    gathered in original order and stored as complete 64-token low-bit groups (cktv). Positions are
    not moved: dequantised values are scattered back, so the physical cache keeps all L positions."""
    f = hybrid_fp16_count(budget, L, cs, bits)
    acct = hybrid_bytes(f, L, cs, bits)
    kl, vl = layout_pair(layout)
    dev = kv[0][0].device
    new, kept, packed_bytes = [], [], 0
    for i, (k, v) in enumerate(kv):
        fp_idx = topk_with_safeguards(scores[i], L, f)
        mask = torch.ones(L, dtype=torch.bool)
        mask[fp_idx] = False
        low_idx = mask.nonzero().squeeze(-1).to(dev)
        k2, v2 = k.clone(), v.clone()
        if len(low_idx) > 0:
            pk = pack_tensor(k.index_select(2, low_idx), bits, kl)
            pv = pack_tensor(v.index_select(2, low_idx), bits, vl)
            packed_bytes += pk.nbytes + pv.nbytes
            k2.index_copy_(2, low_idx, unpack_tensor(pk, k.dtype))
            v2.index_copy_(2, low_idx, unpack_tensor(pv, v.dtype))
        new.append((k2, v2))
        kept.append(fp_idx)
    assert packed_bytes == acct["lowbit_payload_and_meta"], (packed_bytes, acct)
    assert acct["total"] <= budget
    return Compressed(f"hybrid_int{bits}_{layout}", make_cache(new), L, L, acct, kept=kept,
                      info={"fp16_per_layer": f, "lowbit_per_layer": L - f, "safeguards": SINK + RECENT,
                            "extra_selected": f - min(L, SINK + RECENT),
                            "selection": "per-layer (shared over KV heads)"})


# ============================================================================ question-aware scores
@torch.no_grad()
def question_scores(model, cache, suffix_ids: torch.Tensor, L: int, pool: int = 7) -> Tuple[List[torch.Tensor], object]:
    """SnapKV-inspired importance: run the question suffix through the working (SDPA) model on the
    full context cache, capture each layer's q_proj output, apply the rotary embedding at the
    suffix's absolute positions, and compute masked FP32 softmax attention against the cached
    rotary-positioned keys (context + causal suffix). Score_l(j) = sum over query heads and suffix
    queries of the attention probability on context position j, smoothed by 1-D average pooling.
    The cache is cropped back to L afterwards. Returns per-layer scores (L,) and the last logits."""
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv
    layers = model.model.layers
    caps: Dict[int, torch.Tensor] = {}
    hooks = [layer.self_attn.q_proj.register_forward_hook(
        lambda m, a, o, i=i: caps.__setitem__(i, o.detach())) for i, layer in enumerate(layers)]
    S = suffix_ids.shape[1]
    dev = suffix_ids.device
    pos = torch.arange(L, L + S, device=dev)[None]
    try:
        out = model(input_ids=suffix_ids, past_key_values=cache, use_cache=True, position_ids=pos,
                    cache_position=torch.arange(L, L + S, device=dev), logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    cfg = model.config
    Hq, hd = cfg.num_attention_heads, getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    cos, sin = model.model.rotary_emb(caps[0], pos)
    scores = []
    allow = torch.ones(S, L + S, dtype=torch.bool, device=dev)
    allow[:, L:] = torch.ones(S, S, dtype=torch.bool, device=dev).tril()
    for i, layer in enumerate(cache.layers):
        q = caps[i].view(1, S, Hq, hd).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        k = repeat_kv(layer.keys, Hq // layer.keys.shape[1]).float()        # (1,Hq,L+S,hd)
        s = torch.matmul(q.float(), k.transpose(-1, -2)) / math.sqrt(hd)
        s = s.masked_fill(~allow, float("-inf"))
        p = torch.softmax(s, dim=-1)[..., :L]                               # (1,Hq,S,L)
        sc = p.sum(dim=(0, 1, 2))
        if pool > 1:
            sc = F.avg_pool1d(sc[None, None], pool, stride=1, padding=pool // 2, count_include_pad=False)[0, 0]
        scores.append(sc)
    cache.crop(L)
    return scores, out.logits[0, -1].float()
