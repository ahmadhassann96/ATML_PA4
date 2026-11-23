"""Unit tests for Task 1 (run: python -m pytest task1/tests -q).

They use a tiny randomly initialised Qwen2 model so no checkpoint download is needed.
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from task1.common import (ELIGIBLE, InputStats, check_inventory, collect_layer_stats, capture_layer0_inputs,
                          eligible_modules, get_proj, parameter_inventory, quad_error, run_layer, sequential_pass)
from task1.prune import (error_equalization_allocation, exact_zero_counts, make_prune_layer_fn, nm_mask,
                         row_mask, sparse_storage)
from task1.quant import (AWQ_GROUPS, apply_fold, make_quant_layer_fn, pack_codes, packed_bytes, quantize_tensor,
                         serialize_matrix, unpack_codes)


def tiny_model(tied=True, seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=97, hidden_size=64, intermediate_size=160, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                      tie_word_embeddings=tied, attn_implementation="eager")
    m = Qwen2ForCausalLM(cfg).eval()
    # random non-trivial norm gains / biases so folding is actually exercised
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n or "bias" in n:
                p.add_(0.3 * torch.randn_like(p))
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def run_cfg(gs=32):
    return SimpleNamespace(group_size=gs, awq_grid=[0.0, 0.25, 0.5, 0.75, 1.0], micro_bs=2)


# ----------------------------------------------------------------------------- quantizer
@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("d_in", [128, 200])
def test_quantizer_range_and_error(bits, d_in):
    torch.manual_seed(1)
    W = torch.randn(16, d_in)
    W_hat, codes, scale, zero = quantize_tensor(W, bits, 128, return_codes=True)
    assert codes.max() <= 2 ** bits - 1
    assert zero.max() <= 2 ** bits - 1
    # per-element error bounded by half a step (plus fp16 scale rounding slack) inside each group
    step = scale.float().repeat_interleave(128, dim=1)[:, :d_in]
    assert ((W - W_hat).abs() <= 0.5 * step * 1.01 + 1e-6).all()
    # padding must not change the stored representation size
    pb = packed_bytes(16, d_in, bits, 128)
    ser = serialize_matrix(W, bits, 128)
    assert len(ser["codes"]) == pb["codes"]
    assert len(ser["scales"]) == pb["scales"]
    assert len(ser["zeros"]) == pb["zeros"]


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_pack_roundtrip(bits):
    rng = np.random.default_rng(0)
    x = rng.integers(0, 2 ** bits, size=1001).astype(np.uint8)
    buf = pack_codes(x, bits)
    assert len(buf) == math.ceil(1001 * bits / 8)
    assert (unpack_codes(buf, bits, 1001) == x).all()


def test_quantizer_8bit_near_lossless():
    W = torch.randn(32, 256)
    assert (W - quantize_tensor(W, 8, 128)).abs().max() < 0.02


# ----------------------------------------------------------------------------- pruning masks
def test_row_mask_exact():
    s = torch.rand(10, 40)
    for nz in (0, 7, 100, 205, 399):
        m = row_mask(s, nz)
        assert int((~m).sum()) == nz
        per_row = (~m).sum(1)
        assert per_row.max() - per_row.min() <= 1
    m = row_mask(s, 200)
    # pruned entries are the lowest-scoring in each row
    for r in range(10):
        assert s[r][~m[r]].max() <= s[r][m[r]].min()


def test_nm_mask():
    s = torch.rand(8, 32)
    m = nm_mask(s, 2, 4)
    assert (m.view(8, 8, 4).sum(-1) == 2).all()
    assert int((~m).sum()) == 8 * 32 // 2


def test_exact_zero_counts():
    rng = np.random.default_rng(0)
    numels = {f"u{i}": int(rng.integers(1000, 50000)) for i in range(30)}
    raw = {k: float(rng.uniform(0.0, 1.0)) for k in numels}
    for t in (0.5, 0.75):
        z = exact_zero_counts(numels, raw, t, 0.10, 0.85)
        assert sum(z.values()) == int(round(t * sum(numels.values())))
        for k in numels:
            assert math.ceil(0.10 * numels[k]) <= z[k] <= math.floor(0.85 * numels[k])


def test_error_equalization_budget_and_order():
    numels = {"a": 1000, "b": 1000}
    grid = [round(0.1 + 0.05 * i, 2) for i in range(16)]
    curves = {"a": {g: g ** 2 for g in grid}, "b": {g: 10 * g ** 2 for g in grid}}
    s = error_equalization_allocation(curves, numels, {"a": 1, "b": 1}, 0.5, 0.10, 0.85)
    assert abs(sum(numels[k] * s[k] for k in s) - 0.5 * 2000) < 1e-6
    assert s["a"] > s["b"]  # less sensitive unit pruned more


def test_quad_error_matches_activations():
    X = torch.randn(300, 24)
    dW = torch.randn(7, 24)
    G = X.t() @ X
    assert abs(quad_error(dW, G) - float((X @ dW.t()).pow(2).sum())) / float((X @ dW.t()).pow(2).sum()) < 1e-4


# ----------------------------------------------------------------------------- model-level
def test_inventory_tied_counted_once():
    m = tiny_model(tied=True)
    inv = check_inventory(m)
    assert inv["tied_embeddings"]
    names = [r["name"] for r in parameter_inventory(m)["other"]]
    assert sum(("embed_tokens" in n) or ("lm_head" in n) for n in names) == 1
    assert len(parameter_inventory(m)["eligible"]) == 7 * 2
    m2 = tiny_model(tied=False)
    assert not check_inventory(m2)["tied_embeddings"]


def test_awq_folds_preserve_function():
    m = tiny_model()
    ids = torch.randint(0, 97, (2, 16))
    ref = m(ids).logits
    torch.manual_seed(3)
    for layer in m.model.layers:
        for gname, key, projs, _ in AWQ_GROUPS:
            d = get_proj(layer, projs[0]).weight.shape[1]
            s = torch.rand(d) + 0.5
            if gname == "o":  # GQA-shared scale
                cfg = m.config
                hd = cfg.hidden_size // cfg.num_attention_heads
                rep = cfg.num_attention_heads // cfg.num_key_value_heads
                base = torch.rand(cfg.num_key_value_heads, 1, hd) + 0.5
                s = base.expand(-1, rep, -1).reshape(-1)
            apply_fold(layer, gname, s, m.config)
    out = m(ids).logits
    assert torch.allclose(ref, out, atol=1e-4, rtol=1e-4)


def test_sequential_pruning_and_storage():
    m = tiny_model()
    calib = torch.randint(0, 97, (4, 32))
    numels = {k: v.weight.numel() for k, v in eligible_modules(m).items()}
    zeros = {k: v // 2 for k, v in numels.items()}
    infos = sequential_pass(m, calib, make_prune_layer_fn("wanda", zeros), micro_bs=2, verbose=False)
    st = sparse_storage(m)
    assert abs(st["achieved_sparsity"] - 0.5) < 1e-3
    assert all(0 <= p["rel_output_error"] for l in infos for p in l["proj"].values())
    assert all("block_rel_error" in l for l in infos)
    expect = sum(math.ceil(n / 8) + 2 * (n - zeros[k]) for k, n in numels.items())
    assert st["eligible_sparse_bytes"] == expect


def test_wanda_uses_activation_norm():
    # if one input channel has huge activations, Wanda should never prune it while
    # magnitude pruning might
    W = torch.ones(4, 8) * 0.1
    W[:, 0] = 0.01
    st = InputStats(torch.diag(torch.tensor([1e6] + [1.0] * 7)), torch.ones(8), 10)
    from task1.prune import score_matrix
    keep_w = row_mask(score_matrix(W, "wanda", st), 8)
    keep_m = row_mask(score_matrix(W, "magnitude", st), 8)
    assert keep_w[:, 0].all() and not keep_m[:, 0].any()


def test_sequential_awq_quant():
    m = tiny_model()
    calib = torch.randint(0, 97, (4, 32))
    bits = {k: 4 for k in eligible_modules(m)}
    infos = sequential_pass(m, calib, make_quant_layer_fn(m, bits, True, run_cfg(32)), micro_bs=2,
                            propagate="dense", verbose=False)
    for l in infos:
        assert l["fp_rescale_check"]["rel_l2_error"] < 1e-4
        assert set(l["alpha"]) == {"qkv", "o", "gate_up", "down"}
    # every eligible matrix now has at most 2^4 distinct values per group of 32
    for lin in eligible_modules(m).values():
        g = lin.weight.view(lin.weight.shape[0], -1, 32)
        assert max(len(torch.unique(g[r, j])) for r in range(2) for j in range(g.shape[1])) <= 16


def test_awq_not_worse_than_rtn_on_calibration():
    m1, m2 = tiny_model(seed=5), tiny_model(seed=5)
    calib = torch.randint(0, 97, (4, 32))
    bits = {k: 3 for k in eligible_modules(m1)}
    rtn = sequential_pass(m1, calib, make_quant_layer_fn(m1, bits, False, run_cfg(32)), micro_bs=2,
                          propagate="dense", verbose=False)
    awq = sequential_pass(m2, calib, make_quant_layer_fn(m2, bits, True, run_cfg(32)), micro_bs=2,
                          propagate="dense", verbose=False)
    # alpha=0 is in the grid, so the searched loss can only go down. o_proj/down_proj are
    # not touched by later folds, so their final error equals the searched loss.
    for p in ("o_proj", "down_proj"):
        for lr, la in zip(rtn, awq):
            assert la["proj"][p]["abs_output_error"] <= lr["proj"][p]["abs_output_error"] * (1 + 1e-4) + 1e-9


def test_q3_allocation_budget():
    from task1.allocate import q3_allocation
    shapes = {f"layers.{i}.{p}": (64, 128) for i in range(3) for p in ELIGIBLE}
    rng = np.random.default_rng(0)
    probe = {"proj": {k: {"awq_err": {2: rng.uniform(0.1, 1), 3: rng.uniform(0.03, 0.1),
                                      4: rng.uniform(0.005, 0.03), 8: 1e-5}} for k in shapes}}
    budget = sum(packed_bytes(64, 128, 3, 128)["total"] for _ in shapes)
    a = q3_allocation("knap_w1", probe, shapes, budget, 128)
    assert a["packed_bytes"] <= budget
    assert set(a["bits"].values()) <= {2, 3, 4, 8}


def test_course_data_loader(tmp_path):
    import gzip, json
    from task1 import data as D

    def w(name, rows):
        with gzip.open(tmp_path / name, "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    w(D.FILES["calib"], [{"source_row": i, "token_offset": 0, "token_ids": [1] * 512} for i in range(128)])
    w(D.FILES["dev"], [{"source_row": 1000 + i, "token_offset": 0, "token_ids": [2] * 512} for i in range(32)])
    wins, left, row = [], 50000, 0
    while left:
        n = min(511, left, 300 if row % 3 == 0 else 511)
        wins.append({"source": "x", "source_row": row, "token_offset": 0, "token_ids": list(range(n + 1)),
                     "score_target_offsets": [1, n + 1], "scored_tokens": n})
        left -= n
        row += 1
    w(D.FILES["wikitext2"], wins)
    w(D.FILES["c4"], wins)
    ex = {"ctx_a": "A man sits.", "ctx_b": "he", "activity_label": "Sitting", "endings": ["a [title] b", "c", "d", "e"],
          "label": "2", "ind": 5}
    w(D.FILES["hellaswag"], [{"order": 1999 - i, "source_row_index": 1999 - i, "example": ex} for i in range(2000)])
    assert tuple(D.load_token_sequences(tmp_path, "calib").shape) == (128, 512)
    assert tuple(D.load_token_sequences(tmp_path, "dev").shape) == (32, 512)
    ws = D.load_eval_windows(tmp_path, "wikitext2")
    assert sum(len(x["input_ids"]) - 1 for x in ws) == 50000
    hs = D.load_hellaswag(tmp_path, 512)
    assert len(hs) == 512 and hs[0]["id"] == 0 and hs[0]["gold"] == 2      # sorted by order
    assert hs[0]["query"] == "Sitting: A man sits. He" and hs[0]["choices"][0] == "a. b"


def test_perplexity_matches_manual():
    from task1.evaluate import perplexity
    m = tiny_model()
    wins = [{"id": "a", "input_ids": torch.randint(0, 97, (20,)).tolist()},
            {"id": "b", "input_ids": torch.randint(0, 97, (9,)).tolist()}]
    r = perplexity(m, wins, bs=2)
    assert r["n_scored_tokens"] == 19 + 8
    tot = 0.0
    for w in wins:
        ids = torch.tensor([w["input_ids"]])
        lp = torch.log_softmax(m(ids).logits[0, :-1].float(), -1)
        tot -= float(lp.gather(-1, ids[0, 1:, None]).sum())
    assert abs(r["mean_nll"] - tot / 27) < 1e-4
