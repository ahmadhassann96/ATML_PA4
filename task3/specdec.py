"""Exact speculative sampling (Leviathan et al., 2023) and the matching target-only sampler.

Cache convention (both samplers, both models): the KV cache holds every token of the current sequence except
the last one, which is fed at the next step. Hence
  * prefill = forward over prompt[:-1] (identical for target-only and speculative decoding);
  * one speculative round feeds the draft the not-yet-cached tokens (1, or 2 after a fully accepted round),
    samples gamma proposals autoregressively, then feeds the target [last, x_1..x_gamma] in ONE verification
    pass, which yields the gamma+1 target distributions p(.|seq), p(.|seq,x_1), ..., p(.|seq,x_1..x_gamma);
  * after accepting n proposals and emitting one more token y (residual or bonus), the target cache is cropped
    to len(seq)+n and the draft cache to min(its length, len(seq)+n): exactly the returned continuation minus
    its last token. Rolled-back entries never influence a later distribution (tested against a fresh forward).

Acceptance: x_i ~ q is accepted iff u_i < p(x_i)/q(x_i) (u_i ~ U[0,1)), i.e. with prob min(1, p/q). On the
first rejection, y ~ normalised [p - q]_+ ; if all gamma proposals are accepted, a bonus y ~ p(.|seq,x_1..x_g).
Final-token truncation: gamma_eff = min(gamma, remaining - 1), so a round never overshoots max_new
(gamma_eff = 0 degenerates to one exact target step). EOS: generation stops at the first emitted EOS
(accepted proposal, residual or bonus); proposals after it are not examined.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .common import sync

RESIDUAL_MODES = ("positive", "target")  # "target" = deliberately incorrect negative control (residual := p)


def probs(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Temperature-adjusted distribution in FP32 (top-p = 1, no top-k)."""
    return torch.softmax(logits.float() / temperature, dim=-1)


def _sample(p: torch.Tensor, generator: Optional[torch.Generator]) -> int:
    return int(torch.multinomial(p, 1, generator=generator).item())


def verify_proposals(p: torch.Tensor, q: torch.Tensor, drafts: Sequence[int], generator: Optional[torch.Generator],
                     eos_ids: Sequence[int] = (), residual: str = "positive") -> Tuple[List[int], int, int, bool, str]:
    """Exact accept/reject for one round.

    p: [g+1, V] target probabilities at the g+1 verification positions; q: [g, V] draft probabilities;
    drafts: the g proposed tokens (x_i ~ q[i]). Returns (emitted tokens, n_accepted, n_examined, hit_eos, path)
    where path is 'reject' | 'bonus' | 'eos'. Always emits >= 1 token. Draws g uniforms per round in one call.
    """
    g = len(drafts)
    assert p.shape[0] == g + 1 and (g == 0 or q.shape[0] == g)
    eos = set(eos_ids)
    out: List[int] = []
    if g:
        idx = torch.arange(g, device=p.device)
        x = torch.tensor(list(drafts), device=p.device)
        pd = p[idx, x].tolist()
        qd = q[idx, x].tolist()
        u = torch.rand(g, generator=generator, device=p.device).tolist()
        for i in range(g):
            if u[i] * qd[i] < pd[i]:                    # accept with probability min(1, p/q)
                out.append(int(drafts[i]))
                if drafts[i] in eos:
                    return out, i + 1, i + 1, True, "eos"
                continue
            if residual == "positive":
                r = (p[i] - q[i]).clamp_min(0)
                tot = float(r.sum())
                r = r / tot if tot > 0 else p[i]          # tot == 0 only if p == q, where rejection has prob 0
            elif residual == "target":
                r = p[i]
            else:
                raise ValueError(residual)
            y = _sample(r, generator)
            out.append(y)
            return out, i, i + 1, y in eos, "reject"
    y = _sample(p[g], generator)
    out.append(y)
    return out, g, g, y in eos, "bonus"


# ----------------------------------------------------------------------------- timing
class PhaseTimer:
    """Accumulates CUDA-synchronised wall time per named phase."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.t: Dict[str, float] = {}
        self._name = None

    def __call__(self, name: str):
        self._name = name
        return self

    def __enter__(self):
        if self.enabled:
            sync()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.enabled:
            sync()
        self.t[self._name] = self.t.get(self._name, 0.0) + time.perf_counter() - self._t0


@dataclass
class GenResult:
    tokens: List[int]
    hit_eos: bool
    truncated: bool                       # stopped at max_new without EOS
    mode: str                             # 'spec' | 'target'
    gamma: int = 0
    rounds: int = 0                       # target verification passes (excl. prefill) == target decode passes
    draft_passes: int = 0                 # draft forward calls (excl. prefill)
    proposed: int = 0                     # proposals drafted (sum of gamma_eff)
    examined: int = 0                     # proposals that reached the accept test
    accepted: int = 0
    accepted_per_round: List[int] = field(default_factory=list)
    gamma_eff_per_round: List[int] = field(default_factory=list)
    paths: Dict[str, int] = field(default_factory=dict)
    times: Dict[str, float] = field(default_factory=dict)  # seconds per phase
    total_s: float = 0.0
    target_probs: Optional[List[torch.Tensor]] = None       # debug: target dist. used for each emitted token

    def summary(self) -> Dict:
        d = asdict(self)
        d.pop("target_probs")
        d["n_tokens"] = len(self.tokens)
        decode = self.total_s - self.times.get("prefill_target", 0.0) - self.times.get("prefill_draft", 0.0)
        d["decode_s"] = decode
        d["host_other_s"] = self.total_s - sum(self.times.values())
        d["tokens_per_s"] = len(self.tokens) / self.total_s if self.total_s > 0 else None
        d["target_passes_per_token"] = self.rounds / max(1, len(self.tokens))
        d["mean_accepted_prefix"] = self.accepted / self.rounds if self.rounds else None
        return d


def _forward(model, ids: Sequence[int], cache, keep: int) -> torch.Tensor:
    """Feed `ids` after the cached tokens. Positions follow the (cropped) cache length."""
    x = torch.tensor([list(ids)], dtype=torch.long, device=model.device)
    return model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=keep).logits[0]


def _new_cache():
    from transformers import DynamicCache
    return DynamicCache()


# ----------------------------------------------------------------------------- target-only
@torch.inference_mode()
def target_generate(model, prompt_ids: Sequence[int], max_new: int, generator: Optional[torch.Generator],
                    eos_ids: Sequence[int] = (), temperature: float = 1.0, ignore_eos: bool = False,
                    profile: bool = True, record_probs: bool = False) -> GenResult:
    """Ordinary ancestral sampling with a KV cache (same prefill convention as the speculative sampler)."""
    assert len(prompt_ids) >= 2 and max_new >= 1
    eos = () if ignore_eos else tuple(eos_ids)
    T = PhaseTimer(profile)
    sync()
    t_start = time.perf_counter()
    cache = _new_cache()
    with T("prefill_target"):
        _forward(model, prompt_ids[:-1], cache, 1)
    seq = list(prompt_ids)
    out: List[int] = []
    res = GenResult(tokens=out, hit_eos=False, truncated=False, mode="target")
    rec = [] if record_probs else None
    while len(out) < max_new:
        with T("target_forward"):
            p = probs(_forward(model, seq[-1:], cache, 1)[-1], temperature)
        with T("sample"):
            y = _sample(p, generator)
        res.rounds += 1
        if rec is not None:
            rec.append(p.cpu())
        out.append(y)
        seq.append(y)
        if y in eos:
            res.hit_eos = True
            break
    sync()
    res.total_s = time.perf_counter() - t_start
    res.truncated = not res.hit_eos
    res.times = T.t
    res.target_probs = rec
    return res


# ----------------------------------------------------------------------------- speculative
@torch.inference_mode()
def speculative_generate(target, draft, prompt_ids: Sequence[int], gamma: int, max_new: int,
                         generator: Optional[torch.Generator], eos_ids: Sequence[int] = (), temperature: float = 1.0,
                         ignore_eos: bool = False, profile: bool = True, record_probs: bool = False,
                         residual: str = "positive") -> GenResult:
    """Exact speculative sampling with KV-cache rollback/advancement. See the module docstring."""
    assert len(prompt_ids) >= 2 and max_new >= 1 and gamma >= 1
    eos = () if ignore_eos else tuple(eos_ids)
    T = PhaseTimer(profile)
    sync()
    t_start = time.perf_counter()
    t_cache, d_cache = _new_cache(), _new_cache()
    with T("prefill_target"):
        _forward(target, prompt_ids[:-1], t_cache, 1)
    with T("prefill_draft"):
        _forward(draft, prompt_ids[:-1], d_cache, 1)
    seq = list(prompt_ids)
    n_prompt = len(seq)
    d_len = n_prompt - 1                     # tokens held by the draft cache (always a prefix of seq)
    res = GenResult(tokens=[], hit_eos=False, truncated=False, mode="spec", gamma=gamma)
    rec = [] if record_probs else None
    while len(seq) - n_prompt < max_new:
        remaining = max_new - (len(seq) - n_prompt)
        g = min(gamma, remaining - 1)
        drafts: List[int] = []
        qs: List[torch.Tensor] = []
        with T("draft"):
            feed = seq[d_len:]
            for _ in range(g):
                q = probs(_forward(draft, feed, d_cache, 1)[-1], temperature)
                d_len += len(feed)
                x = _sample(q, generator)
                drafts.append(x)
                qs.append(q)
                feed = [x]
        with T("verify"):
            p = probs(_forward(target, [seq[-1]] + drafts, t_cache, g + 1), temperature)
        with T("accept"):
            q_mat = torch.stack(qs) if qs else p.new_zeros((0, p.shape[-1]))
            toks, n_acc, n_exam, hit_eos, path = verify_proposals(p, q_mat, drafts, generator, eos, residual)
        with T("cache"):
            t_cache.crop(len(seq) + n_acc)
            keep = min(d_len, len(seq) + n_acc)
            if keep < d_len:
                d_cache.crop(keep)
                d_len = keep
        if rec is not None:
            rec.extend(p[j].cpu() for j in range(len(toks)))
        res.rounds += 1
        res.draft_passes += g
        res.proposed += g
        res.examined += n_exam
        res.accepted += n_acc
        res.accepted_per_round.append(n_acc)
        res.gamma_eff_per_round.append(g)
        res.paths[path] = res.paths.get(path, 0) + 1
        seq.extend(toks)
        if hit_eos:
            res.hit_eos = True
            break
    sync()
    res.total_s = time.perf_counter() - t_start
    res.tokens = seq[n_prompt:]
    res.truncated = not res.hit_eos
    res.times = T.t
    res.target_probs = rec
    return res


# ----------------------------------------------------------------------------- toy (exact joint law)
def toy_speculative_sample(p_next: Callable[[Tuple[int, ...]], torch.Tensor],
                           q_next: Callable[[Tuple[int, ...]], torch.Tensor], length: int, gamma: int,
                           generator: torch.Generator, residual: str = "positive") -> Tuple[int, ...]:
    """The same round structure and verify_proposals() on explicit categorical models (no caches)."""
    seq: Tuple[int, ...] = ()
    while len(seq) < length:
        g = min(gamma, length - len(seq) - 1)
        drafts: List[int] = []
        qs = []
        for _ in range(g):
            q = q_next(seq + tuple(drafts))
            drafts.append(_sample(q, generator))
            qs.append(q)
        p = torch.stack([p_next(seq + tuple(drafts[:j])) for j in range(g + 1)])
        q_mat = torch.stack(qs) if qs else p.new_zeros((0, p.shape[-1]))
        toks, *_ = verify_proposals(p, q_mat, drafts, generator, (), residual)
        seq = seq + tuple(toks)
    return seq


class MarkovToy:
    """Three-symbol first-order Markov target and draft with a closed-form joint law over length-L strings."""

    def __init__(self, p0, P, q0, Q):
        self.p0, self.P = torch.tensor(p0, dtype=torch.float64), torch.tensor(P, dtype=torch.float64)
        self.q0, self.Q = torch.tensor(q0, dtype=torch.float64), torch.tensor(Q, dtype=torch.float64)

    @classmethod
    def default(cls):
        return cls(p0=[0.5, 0.3, 0.2], P=[[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5]],
                   q0=[0.2, 0.3, 0.5], Q=[[0.2, 0.3, 0.5], [0.5, 0.2, 0.3], [0.3, 0.5, 0.2]])

    def p_next(self, prefix):
        return self.p0 if not prefix else self.P[prefix[-1]]

    def q_next(self, prefix):
        return self.q0 if not prefix else self.Q[prefix[-1]]

    def joint(self, which: str, length: int) -> Dict[Tuple[int, ...], float]:
        import itertools
        f = self.p_next if which == "p" else self.q_next
        out = {}
        for s in itertools.product(range(3), repeat=length):
            pr = 1.0
            for t in range(length):
                pr *= float(f(s[:t])[s[t]])
            out[s] = pr
        return out


def chi2_sf(stat: float, df: int) -> float:
    """Upper tail of the chi-square distribution: Q(df/2, stat/2) (regularised upper incomplete gamma)."""
    return float(torch.special.gammaincc(torch.tensor(df / 2, dtype=torch.float64),
                                         torch.tensor(stat / 2, dtype=torch.float64)))


def chi2_gof(counts: Dict[Tuple[int, ...], int], expected_p: Dict[Tuple[int, ...], float], n: int) -> Dict:
    cells = sorted(expected_p)
    exp = [n * expected_p[c] for c in cells]
    obs = [counts.get(c, 0) for c in cells]
    stat = sum((o - e) ** 2 / e for o, e in zip(obs, exp))
    df = len(cells) - 1
    return {"chi2": stat, "df": df, "p_value": chi2_sf(stat, df), "min_expected": min(exp),
            "cells": [{"seq": "".join(map(str, c)), "target_prob": expected_p[c], "empirical_freq": o / n,
                       "observed": o, "expected": e} for c, o, e in zip(cells, obs, exp)]}


def run_toy_check(n: int = 100_000, length: int = 3, gammas=(1, 2, 4), seed: int = 6304,
                  negative_gamma: int = 2) -> Dict:
    toy = MarkovToy.default()
    target = toy.joint("p", length)
    out = {"n": n, "length": length, "seed": seed, "alpha": 0.01,
           "target_p0": toy.p0.tolist(), "target_P": toy.P.tolist(), "draft_q0": toy.q0.tolist(),
           "draft_Q": toy.Q.tolist(), "draft_joint": {"".join(map(str, k)): v for k, v in toy.joint("q", length).items()},
           "runs": []}
    configs = [("positive", g) for g in gammas] + [("target", negative_gamma)]
    for residual, g in configs:
        gen = torch.Generator().manual_seed(seed + 17 * g + (0 if residual == "positive" else 1000))
        counts: Dict[Tuple[int, ...], int] = {}
        t0 = time.perf_counter()
        for _ in range(n):
            s = toy_speculative_sample(toy.p_next, toy.q_next, length, g, gen, residual)
            counts[s] = counts.get(s, 0) + 1
        r = chi2_gof(counts, target, n)
        r.update({"residual": residual, "gamma": g, "seconds": time.perf_counter() - t0,
                  "correct_sampler": residual == "positive",
                  "rejected_at_0.01": r["p_value"] < 0.01,
                  "max_abs_freq_error": max(abs(c["empirical_freq"] - c["target_prob"]) for c in r["cells"])})
        r["passes"] = (not r["rejected_at_0.01"]) if residual == "positive" else r["rejected_at_0.01"]
        out["runs"].append(r)
    out["all_pass"] = all(r["passes"] for r in out["runs"]) and all(r["min_expected"] >= 10 for r in out["runs"])
    return out
