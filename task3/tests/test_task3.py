"""Unit tests for Task 3 (python -m pytest task3/tests -q). CPU only, no checkpoint download: tiny randomly
initialised Qwen2 models stand in for the target and draft."""
import math

import pytest
import torch

from task3.data import (BANK_STRATA, PromptSchedule, bank_positions, bank_records, extract_math, group_bank,
                        score_answer)
from task3.distill import forward_kl, train_run
from task3.lora import (adapter_state, apply_lora, load_adapter_state, lora_parameters, merge_lora,
                        set_lora_enabled)
from task3.specdec import (MarkovToy, chi2_gof, chi2_sf, run_toy_check, speculative_generate, target_generate,
                           verify_proposals)

V = 48


def tiny(seed, layers=2, vocab=V):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      attn_implementation="sdpa", tie_word_embeddings=False)
    m = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():  # sharpen the distributions a little so sampled sequences are not uniform noise
        m.lm_head.weight.mul_(8)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@pytest.fixture(scope="module")
def models():
    return tiny(1, layers=3), tiny(2, layers=1)


PROMPT = [3, 7, 11, 5, 2, 9]


# ============================================================================ verify / toy
def test_verify_paths():
    g = torch.Generator().manual_seed(0)
    p = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    q = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    toks, n, ex, eos, path = verify_proposals(p, q, [1, 2], g)          # identical -> bonus from p[2]
    assert toks == [1, 2, 0] and n == 2 and ex == 2 and path == "bonus" and not eos
    q2 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])                 # x1 = 0 has p = 0 -> rejected
    toks, n, ex, eos, path = verify_proposals(p, q2, [0, 2], g)
    assert toks == [1] and n == 0 and ex == 1 and path == "reject"       # residual [p - q]+ = e_1
    toks, n, ex, eos, path = verify_proposals(p, q, [1, 2], g, eos_ids=[1])  # accepted EOS stops the round
    assert toks == [1] and n == 1 and ex == 1 and eos and path == "eos"
    toks, n, ex, eos, path = verify_proposals(p[:1], q[:0], [], g)        # gamma_eff = 0 -> one target sample
    assert toks == [1] and n == 0 and ex == 0 and path == "bonus"


def test_single_round_law_exact():
    """One round, gamma = 1: P(first token = y) must equal p(y) (accept + residual mass)."""
    g = torch.Generator().manual_seed(1)
    p = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    q = torch.tensor([0.1, 0.1, 0.8], dtype=torch.float64)
    counts = torch.zeros(3)
    n = 40000
    for _ in range(n):
        x = int(torch.multinomial(q, 1, generator=g))
        toks, *_ = verify_proposals(torch.stack([p, p]), q[None], [x], g)
        counts[toks[0]] += 1
    assert torch.allclose(counts / n, p.float(), atol=0.01)


def test_chi2_sf_reference_values():
    assert abs(chi2_sf(26.0, 26) - 0.4624) < 2e-3        # median-ish value of chi2(26)
    assert abs(chi2_sf(45.642, 26) - 0.01) < 1e-3        # 99th percentile of chi2(26)


def test_toy_markov_check_small():
    r = run_toy_check(n=20000, gammas=(2, 4))
    by = {(x["residual"], x["gamma"]): x for x in r["runs"]}
    assert not by[("positive", 2)]["rejected_at_0.01"]
    assert not by[("positive", 4)]["rejected_at_0.01"]
    assert by[("target", 2)]["rejected_at_0.01"]
    assert all(x["min_expected"] >= 10 for x in r["runs"])
    assert abs(sum(MarkovToy.default().joint("p", 3).values()) - 1) < 1e-12


# ============================================================================ real-model sampler on tiny Qwen2
@torch.inference_mode()
def fresh_probs(model, prompt, tokens):
    seq = prompt + tokens
    logits = model(input_ids=torch.tensor([seq])).logits[0].float()
    return torch.softmax(logits[len(prompt) - 1:len(seq) - 1], -1)


@pytest.mark.parametrize("gamma,max_new", [(1, 9), (2, 17), (4, 23), (4, 1), (3, 2), (5, 40)])
def test_spec_cache_rollback_matches_fresh_forward(models, gamma, max_new):
    target, draft = models
    res = speculative_generate(target, draft, PROMPT, gamma, max_new, torch.Generator().manual_seed(gamma),
                               record_probs=True, profile=False)
    assert len(res.tokens) == max_new and res.truncated and not res.hit_eos
    rec = torch.stack(res.target_probs)
    assert torch.allclose(rec, fresh_probs(target, PROMPT, res.tokens), atol=2e-5)
    assert res.accepted + res.rounds == len(res.tokens)           # n_accepted + 1 emitted per round
    assert all(ge <= gamma for ge in res.gamma_eff_per_round)
    assert res.draft_passes == res.proposed == sum(res.gamma_eff_per_round)


def test_target_generate_matches_fresh_forward(models):
    target, _ = models
    res = target_generate(target, PROMPT, 15, torch.Generator().manual_seed(0), record_probs=True, profile=False)
    assert len(res.tokens) == 15 and res.rounds == 15
    assert torch.allclose(torch.stack(res.target_probs), fresh_probs(target, PROMPT, res.tokens), atol=2e-5)


def test_self_speculation_accepts_everything(models):
    target, _ = models
    res = speculative_generate(target, target, PROMPT, 4, 25, torch.Generator().manual_seed(0), profile=False)
    assert res.accepted == res.examined == res.proposed
    assert res.rounds == math.ceil(25 / 5) and res.paths.get("bonus") == res.rounds


def test_eos_handling(models):
    target, draft = models
    res = speculative_generate(target, draft, PROMPT, 4, 30, torch.Generator().manual_seed(0),
                               eos_ids=list(range(V)), profile=False)
    assert len(res.tokens) == 1 and res.hit_eos and not res.truncated
    base = speculative_generate(target, draft, PROMPT, 3, 40, torch.Generator().manual_seed(5), profile=False)
    eos_tok = base.tokens[len(base.tokens) // 2]
    first = base.tokens.index(eos_tok)
    res = speculative_generate(target, draft, PROMPT, 3, 40, torch.Generator().manual_seed(5), eos_ids=[eos_tok],
                               profile=False)
    assert res.tokens == base.tokens[:first + 1] and res.hit_eos      # same randomness up to the first EOS
    ign = speculative_generate(target, draft, PROMPT, 3, 40, torch.Generator().manual_seed(5), eos_ids=[eos_tok],
                               ignore_eos=True, profile=False)
    assert ign.tokens == base.tokens


def test_spec_distribution_two_tokens(models):
    """Empirical law of the first two tokens under speculative sampling vs the exact target law (small vocab)."""
    target, draft = tiny(11, layers=2, vocab=4), tiny(12, layers=1, vocab=4)
    prompt = [1, 2, 3, 0]
    with torch.inference_mode():
        p1 = torch.softmax(target(input_ids=torch.tensor([prompt])).logits[0, -1].float(), -1)
        joint = {}
        for a in range(4):
            p2 = torch.softmax(target(input_ids=torch.tensor([prompt + [a]])).logits[0, -1].float(), -1)
            for b in range(4):
                joint[(a, b)] = float(p1[a] * p2[b])
    g = torch.Generator().manual_seed(3)
    counts, n = {}, 3000
    for _ in range(n):
        t = tuple(speculative_generate(target, draft, prompt, 2, 2, g, profile=False).tokens)
        counts[t] = counts.get(t, 0) + 1
    keep = {k: v for k, v in joint.items() if v * n >= 5}
    s = sum(keep.values())
    sub = {k: v / s for k, v in keep.items()}
    r = chi2_gof({k: counts.get(k, 0) for k in keep}, sub, sum(counts.get(k, 0) for k in keep))
    assert r["p_value"] > 1e-3


# ============================================================================ LoRA
def test_lora_identity_merge_and_counts():
    m = tiny(3)
    x = torch.tensor([PROMPT])
    ref = m(input_ids=x).logits
    wrapped = apply_lora(m, seed=6304)
    assert len(wrapped) == 4 * 2
    assert torch.allclose(m(input_ids=x).logits, ref, atol=1e-6)        # B = 0 -> identical start
    per_layer = 8 * (32 + 32) + 2 * 8 * (32 + 16) + 8 * (32 + 32)        # q,o: 32->32 ; k,v: 32->16 (GQA)
    assert sum(p.numel() for p in lora_parameters(m)) == 2 * per_layer
    with torch.no_grad():
        for p in lora_parameters(m):
            p.normal_(0, 0.2)
    st = adapter_state(m)
    unmerged = m(input_ids=x).logits
    set_lora_enabled(m, False)
    assert torch.allclose(m(input_ids=x).logits, ref, atol=1e-6)
    set_lora_enabled(m, True)
    m2 = tiny(3)
    apply_lora(m2, seed=1)
    load_adapter_state(m2, st)
    assert torch.allclose(m2(input_ids=x).logits, unmerged, atol=1e-6)
    assert merge_lora(m2) == 8
    assert torch.allclose(m2(input_ids=x).logits, unmerged, atol=1e-4)
    a1, a2 = tiny(3), tiny(3)
    apply_lora(a1, 7)
    apply_lora(a2, 7)
    assert all(torch.equal(u, v) for u, v in zip(lora_parameters(a1), lora_parameters(a2)))  # seeded init


# ============================================================================ distillation
def test_forward_kl():
    t = torch.randn(5, 11)
    s = torch.randn(5, 11)
    p, q = t.softmax(-1), s.softmax(-1)
    ref = (p * (p.log() - q.log())).sum(-1)
    assert torch.allclose(forward_kl(t, s), ref, atol=1e-6)
    assert torch.allclose(forward_kl(t, t), torch.zeros(5), atol=1e-6)


def _pool():
    pool = []
    for i in range(6):
        pool.append(dict(source_id=f"m{i}", category="math", text="", ids=[1, 2 + i, 3, 4]))
    for i in range(4):
        pool.append(dict(source_id=f"s{i}", category="short", text="", ids=[5, 6 + i]))
    return pool


def test_schedule_round_robin_and_quota():
    s = PromptSchedule(_pool(), seed=6304, quota={"math": 50, "short": 20})
    seen = []
    while not s.done():
        p = s.next()
        seen.append(p["source_id"])
        s.consume(p["category"], 7)
    assert s.scored == {"math": 50, "short": 20}
    maths = [x for x in seen if x.startswith("m")]
    assert len(maths) > 6 and maths[6:] == maths[:len(maths) - 6]           # cycles one fixed permutation
    assert sorted(maths[:6]) == [f"m{i}" for i in range(6)]
    s2 = PromptSchedule(_pool(), seed=6304, quota={"math": 50, "short": 20})
    assert s2.next()["source_id"] == seen[0]


@pytest.mark.parametrize("method", ["off", "on"])
def test_train_run_token_accounting(tmp_path, method):
    teacher, student = tiny(21, layers=2), tiny(22, layers=1)
    apply_lora(student, seed=6304)
    quota = {"math": 300, "short": 70}
    summ = train_run(method, 6304, teacher, student, _pool(), eos=[0], out_dir=tmp_path, quota=quota,
                     caps={"math": 40, "short": 6}, tokens_per_update=64, lr=1e-2, log=lambda *a: None)
    assert summ["teacher_scored_tokens"] == quota
    assert summ["updates"] == math.ceil(370 / 64)
    assert summ["skipped_updates"] == 0
    assert summ["final_kl"] < summ["first_kl"]
    import json
    ups = [json.loads(l) for l in open(tmp_path / "updates.jsonl")]
    assert [u["tokens"] for u in ups] == [64] * 5 + [370 - 5 * 64]
    assert all(u["tokens_math"] + u["tokens_short"] == u["tokens"] for u in ups)


# ============================================================================ data
def test_bank_positions_match_course_sampler():
    import random
    pos = bank_positions("GSM8K-0003", "teacher", 150)
    rng = random.Random("PA4-banks-v1:6304:GSM8K-0003:teacher")
    ref = []
    for lo, hi, n in BANK_STRATA:
        c = list(range(lo, min(hi, 150) + 1))
        ref.extend(sorted(rng.sample(c, min(n, len(c)))))
    assert pos == ref and len(pos) == 8 + 8 + 16 + 16
    short = bank_positions("SHORT-familiar-0000", "teacher", 3)
    assert short == [1, 2, 3]
    recs = bank_records({"prompt_id": "x", "domain": "math", "text": "q"}, "teacher", list(range(100, 250)), 1)
    g = next(group_bank(recs))
    assert g["longest"] == list(range(100, 100 + max(r["position"] for r in recs) - 1))


def test_answer_extraction():
    assert extract_math("so 3 + 4 = 7.\n#### 1,234") == 1234
    assert extract_math("The answer is \\boxed{18}.") == 18
    assert extract_math("costs $5.50 total") == 5.5
    assert extract_math("no digits") is None
    item = {"domain": "short", "answer": "February"}
    assert score_answer(item, "February", True)["format_compliant"]
    r = score_answer(item, "**february.**", True)
    assert r["correct"] and not r["format_compliant"]
    r = score_answer({"domain": "math", "answer": "18"}, "... \\boxed{18}", False)
    assert r["correct"] and r["truncated"]
