"""Unit tests for Task 2 (python -m pytest task2/tests -q). CPU only, no checkpoint download:
Part C uses a tiny randomly initialised Qwen2 model."""
import math

import numpy as np
import pytest
import torch

from task2.attention import (attended_pairs, dense_attention, gather_pattern_attention, head_offsets,
                             linear_attention_chunked, linear_attention_parallel, linear_attention_recurrent,
                             local_offsets, masked_attention, pattern_mask, sdpa_attention, tiled_attention,
                             tiled_attention_fa, topk_attention, window_mask)
from task2.kvcache import (GROUP, CacheShape, QuantTracker, cache_kv, clone_cache, compress_evict, compress_fp16,
                           compress_hybrid, compress_quant, dequantize_groups, hybrid_bytes, hybrid_fp16_count,
                           make_cache, pack_bits, pack_tensor, quantize_groups, question_scores, unpack_bits,
                           unpack_tensor)
from task2.models import MQARModel, ModelConfig, n_params, receptive_distances, theoretical_costs

torch.manual_seed(0)


def qkv(B=2, H=3, L=200, d=16, dtype=torch.float64, grad=False):
    g = torch.Generator().manual_seed(1)
    return [torch.randn(B, H, L, d, generator=g, dtype=dtype).requires_grad_(grad) for _ in range(3)]


def naive(q, k, v):
    L = q.shape[-2]
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    s = s.masked_fill(torch.ones(L, L, dtype=torch.bool).triu(1), float("-inf"))
    return torch.softmax(s, -1) @ v


# ============================================================================ Part A
@pytest.mark.parametrize("bq,bk", [(16, 16), (32, 48), (64, 200), (7, 13)])
def test_tiled_forward_backward_matches_dense(bq, bk):
    q, k, v = qkv(grad=True)
    ref = naive(q, k, v)
    g = torch.randn_like(ref)
    gref = torch.autograd.grad(ref, (q, k, v), g)
    for fn in (tiled_attention, tiled_attention_fa):
        o = fn(q, k, v, causal=True, block_q=bq, block_k=bk)
        torch.testing.assert_close(o, ref, atol=1e-5, rtol=1e-5)
        gr = torch.autograd.grad(o, (q, k, v), g)
        for a, b in zip(gr, gref):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_dense_and_sdpa_match_reference():
    q, k, v = qkv()
    ref = naive(q, k, v)
    torch.testing.assert_close(dense_attention(q, k, v), ref)
    torch.testing.assert_close(sdpa_attention(q, k, v), ref)


def test_causality_future_perturbation():
    q, k, v = qkv(dtype=torch.float32)
    t = 120
    k2, v2 = k.clone(), v.clone()
    k2[:, :, t + 1:] += 5
    v2[:, :, t + 1:] -= 3
    for fn in (dense_attention, lambda a, b, c: tiled_attention(a, b, c, block_q=32, block_k=32),
               lambda a, b, c: tiled_attention_fa(a, b, c, block_q=32, block_k=32), sdpa_attention):
        a, b = fn(q, k, v), fn(q, k2, v2)
        assert torch.equal(a[:, :, :t + 1], b[:, :, :t + 1])
        assert not torch.allclose(a[:, :, t + 1:], b[:, :, t + 1:])


def test_all_masked_rows_zero_and_extreme_scores_finite():
    q, k, v = qkv(dtype=torch.float32)
    key_valid = torch.ones(2, 1, 200, dtype=torch.bool)
    key_valid[0, :, :10] = False
    d = dense_attention(q, k, v, mask=key_valid[:, :, None, :])
    t = tiled_attention(q, k, v, key_mask=key_valid, block_q=16, block_k=16)
    assert d[0, :, :10].abs().max() == 0 and t[0, :, :10].abs().max() == 0
    torch.testing.assert_close(d, t, atol=1e-5, rtol=1e-5)
    qx = (q * 1000).half()
    assert torch.isfinite(dense_attention(qx, k.half(), v.half())).all()
    assert torch.isfinite(tiled_attention(qx, k.half(), v.half())).all()
    assert not torch.isfinite(dense_attention(qx, k.half(), v.half(), stable=False, softmax_fp32=False)).all()


def test_linear_attention_forms_agree():
    q, k, v = qkv(L=150)
    a = linear_attention_parallel(q, k, v)    # all forms compute in fp32 internally
    tol = dict(atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(linear_attention_chunked(q, k, v, chunk=32), a, **tol)
    torch.testing.assert_close(linear_attention_chunked(q, k, v, chunk=64), a, **tol)
    torch.testing.assert_close(linear_attention_recurrent(q, k, v), a, **tol)
    # fp16 state rounding is a small perturbation
    b = linear_attention_chunked(q.float(), k.float(), v.float(), chunk=64, state_dtype=torch.float16)
    assert (b.double() - a).abs().max() < 1e-2


def test_gather_pattern_matches_mask():
    q, k, v = qkv(H=4, L=300, dtype=torch.float32)
    for offs in ([local_offsets(64)] * 4, head_offsets("dilated_mixed", 4)):
        a = gather_pattern_attention(q, k, v, offs)
        b = masked_attention(q, k, v, pattern_mask(300, offs))
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_topk_full_equals_dense_and_pair_counts():
    q, k, v = qkv(dtype=torch.float32)
    torch.testing.assert_close(topk_attention(q, k, v, 200), naive(q, k, v), atol=1e-5, rtol=1e-5)
    assert attended_pairs(256) == 256 * 257 // 2
    assert attended_pairs(256, W=64) == int(window_mask(256, 64).sum())


# ============================================================================ Part B
@pytest.mark.parametrize("kind", ["dense", "window", "dilated_mixed", "linear", "hybrid"])
def test_model_forward_and_step(kind):
    torch.manual_seed(0)
    m = MQARModel(ModelConfig(attn=kind))
    tok = torch.randint(2, 256, (3, 256))
    qpos = torch.tensor([[40, 100, 200]] * 3)
    y = torch.randint(0, 64, (3, 3))
    out = m(tok, qpos)
    assert out.shape == (3, 3, 64)
    loss = torch.nn.functional.cross_entropy(out.reshape(-1, 64), y.reshape(-1))
    loss.backward()
    m.eval()
    with torch.no_grad():
        assert torch.isfinite(m(tok, qpos)).all()


def test_window_model_is_causal_and_local():
    torch.manual_seed(0)
    m = MQARModel(ModelConfig(attn="window")).eval()
    tok = torch.randint(2, 256, (1, 256))
    tok2 = tok.clone()
    tok2[0, 10] = (tok[0, 10] + 1) % 256
    with torch.no_grad():
        a, b = m.hidden(tok), m.hidden(tok2)
    diff = (a - b).abs().amax(-1)[0]
    assert diff[:10].max() == 0                   # causal
    assert diff[10 + 2 * 63 + 1:].max() == 0      # two-layer receptive field = 2(W-1) = 126
    assert diff[10:10 + 127].max() > 0


def test_resources_and_b3_matching():
    lin, hyb = MQARModel(ModelConfig(attn="linear")), MQARModel(ModelConfig(attn="hybrid"))
    assert abs(n_params(hyb) / n_params(lin) - 1) <= 0.05
    tl = theoretical_costs(ModelConfig(attn="linear"))["state_bytes_per_layer"]
    th = theoretical_costs(ModelConfig(attn="hybrid"))["state_bytes_per_layer"]
    assert th <= tl
    assert receptive_distances(ModelConfig(attn="window"))["max_distance"] == 126
    assert receptive_distances(ModelConfig(attn="dilated_mixed"))["all_distances_reachable"]


def test_eval_override_window_on_dense():
    torch.manual_seed(0)
    m = MQARModel(ModelConfig(attn="dense")).eval()
    tok = torch.randint(2, 256, (2, 256))
    w = MQARModel(ModelConfig(attn="window")).eval()
    w.load_state_dict(m.state_dict())
    m.set_override({"kind": "window", "W": 64})
    with torch.no_grad():
        torch.testing.assert_close(m.hidden(tok), w.hidden(tok))


# ============================================================================ Part C: quantiser
@pytest.mark.parametrize("bits", [2, 4, 8])
def test_pack_roundtrip(bits):
    c = torch.randint(0, 2 ** bits, (3, 5, 64), dtype=torch.uint8)
    p = pack_bits(c, bits)
    assert p.shape[-1] == 64 * bits // 8
    assert torch.equal(unpack_bits(p, bits), c)
    if bits == 4:  # little-endian nibble order
        assert p[0, 0, 0] == (c[0, 0, 0] | (c[0, 0, 1] << 4))


@pytest.mark.parametrize("layout", ["token", "channel"])
@pytest.mark.parametrize("bits", [2, 4])
def test_quant_error_and_bytes(layout, bits):
    x = torch.randn(1, 2, 128, 128).half()
    p = pack_tensor(x, bits, layout)
    xh = unpack_tensor(p)
    groups = x.numel() // 64
    assert p.nbytes == groups * (64 * bits // 8 + 4)
    # error bounded by half a quantisation step (+ fp16 rounding)
    codes, scale, off = quantize_groups(x.reshape(-1, 64) if layout == "token" else
                                        x.reshape(1, 2, 2, 64, 128).transpose(-1, -2).reshape(-1, 64), bits)
    assert (xh.float() - x.float()).abs().max() <= scale.float().max() * 0.5 + 1e-2


def test_layouts_group_different_axes():
    x = torch.zeros(1, 1, 64, 128)
    x[0, 0, :, 0] = torch.arange(64).float()      # varies along tokens in channel 0
    pc, pt = pack_tensor(x.half(), 2, "channel"), pack_tensor(x.half(), 2, "token")
    assert pc.scale.shape == (1, 1, 1, 128, 1) and pt.scale.shape == (1, 1, 64, 2, 1)


# ============================================================================ Part C: cache editing on tiny Qwen2
def tiny_qwen(attn="sdpa"):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=101, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                      attn_implementation=attn)
    m = Qwen2ForCausalLM(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def fwd(m, cache, ids, abs_pos, keep=None):
    phys = cache.get_seq_length()
    n = ids.shape[1]
    return m(input_ids=ids, past_key_values=cache, use_cache=True,
             position_ids=torch.arange(abs_pos, abs_pos + n)[None],
             cache_position=torch.arange(phys, phys + n), logits_to_keep=keep or n).logits[0]


CS = CacheShape(2, 2, 64)


@torch.no_grad()
def test_split_prefill_and_full_retention_match_full_forward():
    m = tiny_qwen()
    ids = torch.randint(0, 101, (1, 230))
    L = 200
    full = m(input_ids=ids).logits[0, L:]
    cache = m(input_ids=ids[:, :L], use_cache=True).past_key_values
    edited = make_cache([(k.index_select(2, torch.arange(L)), v.index_select(2, torch.arange(L)))
                         for k, v in cache_kv(cache)])
    torch.testing.assert_close(fwd(m, edited, ids[:, L:], L), full, atol=1e-4, rtol=1e-4)
    c2 = clone_cache(cache)
    step = torch.cat([fwd(m, c2, ids[:, L + j:L + j + 1], L + j) for j in range(30)])
    torch.testing.assert_close(step, full, atol=1e-4, rtol=1e-4)


@torch.no_grad()
def test_eviction_equals_masked_full_forward():
    """Evicting context positions E after prefill == full forward in which the suffix queries cannot
    attend to E (context hidden states were computed with full context in both cases). Requires the
    original absolute rotary positions to be kept for the suffix."""
    m = tiny_qwen("eager")
    ids = torch.randint(0, 101, (1, 180))
    L, S = 150, 30
    keep = torch.tensor(sorted(set(range(8)) | set(range(40, 70)) | set(range(110, L))))
    allow = torch.ones(S + L, S + L, dtype=torch.bool).tril()
    evicted = torch.ones(L, dtype=torch.bool)
    evicted[keep] = False
    allow[L:, :L] &= ~evicted
    mask4d = torch.zeros(1, 1, L + S, L + S).masked_fill(~allow, torch.finfo(torch.float32).min)
    ref = m(input_ids=ids, attention_mask=mask4d).logits[0, L:]
    cache = m(input_ids=ids[:, :L], use_cache=True).past_key_values
    ev = make_cache([(k[:, :, keep], v[:, :, keep]) for k, v in cache_kv(cache)])
    got = fwd(m, ev, ids[:, L:], L)
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)
    ev2 = make_cache([(k[:, :, keep], v[:, :, keep]) for k, v in cache_kv(cache)])
    wrong = fwd(m, ev2, ids[:, L:], len(keep))  # positions restarted at physical length
    assert (wrong - ref).abs().max() > 1e-3


@torch.no_grad()
def test_compression_policies_respect_budget():
    m = tiny_qwen()
    ids = torch.randint(0, 101, (1, 730))
    L = 700          # hybrid needs room for 72 FP16 safeguards + residual within the INT4 budget
    cache = m(input_ids=ids[:, :L], use_cache=True).past_key_values
    kv = cache_kv(cache)
    ref = compress_quant(kv, L, CS, 4, "cktv")
    budget = ref.bytes["total"]
    assert budget == CS.quant_bytes(L, 4) and ref.info["fp16_trailing"] == L % 64
    scores, _ = question_scores(m, cache, ids[:, L:], L)
    assert cache.get_seq_length() == L and len(scores) == 2 and scores[0].shape == (L,)
    kv = cache_kv(cache)
    for comp in (compress_evict(kv, L, CS, budget, "sink_recent"), compress_evict(kv, L, CS, budget, "question", scores),
                 compress_quant(kv, L, CS, 4, "tt"), compress_hybrid(kv, L, CS, budget, scores)):
        assert comp.bytes["total"] <= budget, comp.method
        assert torch.isfinite(fwd(m, comp.cache, ids[:, L:], L, keep=1)).all()
    ev = compress_evict(kv, L, CS, budget, "question", scores)
    for ix in ev.kept:
        s = set(ix.tolist())
        assert set(range(8)) <= s and set(range(L - 64, L)) <= s
    hy = compress_hybrid(kv, L, CS, budget, scores)
    assert (L - hy.info["fp16_per_layer"]) % GROUP == 0
    # one more 64-block would exceed the budget
    f = hy.info["fp16_per_layer"]
    if f + GROUP <= L:
        assert hybrid_bytes(f + GROUP, L, CS)["total"] > budget


@torch.no_grad()
def test_quant_tracker_quantizes_complete_new_groups():
    m = tiny_qwen()
    ids = torch.randint(0, 101, (1, 260))
    L = 150                                              # 2 full groups + 22 FP16
    cache = m(input_ids=ids[:, :L], use_cache=True).past_key_values
    comp = compress_quant(cache_kv(cache), L, CS, 4, "cktv")
    assert comp.tracker.q_end == [128, 128]
    fwd(m, comp.cache, ids[:, L:L + 41], L)              # 22 + 41 = 63 FP16 -> no new group
    comp.tracker.after_step(comp.cache)
    assert comp.tracker.q_end == [128, 128]
    before = comp.cache.layers[0].keys[:, :, 128:191].clone()
    fwd(m, comp.cache, ids[:, L + 41:L + 42], L + 41)    # 64th -> quantise [128, 192)
    k_fp = comp.cache.layers[0].keys[:, :, 128:192].clone()
    assert torch.equal(k_fp[:, :, :63], before)
    comp.tracker.after_step(comp.cache)
    assert comp.tracker.q_end == [192, 192]
    k_q = comp.cache.layers[0].keys[:, :, 128:192]
    err = (k_q - k_fp).abs()
    assert err.max() > 0
    rng = k_fp.amax(2, keepdim=True) - k_fp.amin(2, keepdim=True)   # channel-wise groups
    assert (err <= rng / 15 * 0.5 + 1e-3).all()
