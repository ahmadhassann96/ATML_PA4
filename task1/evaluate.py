"""Quality evaluation shared by every condition.

* Perplexity over fixed, independently evaluated windows (no state carried across
  windows). Per-window NLL sums and token counts are saved so that paired bootstrap
  intervals can resample whole windows and recompute the pooled NLL.
* Zero-shot HellaSwag: conditional log-likelihood of all four endings given the same
  context, with the lm-evaluation-harness request construction (continuation = " " +
  ending, context/continuation split on the concatenated encoding). acc_norm divides
  the log-likelihood by the character length of the ending (harness convention).
"""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def _batched_token_nll(model, seqs: List[List[int]], bs: int) -> List[float]:
    """Sum of next-token NLL for each sequence (all positions after the first)."""
    dev = next(model.parameters()).device
    out = []
    for b in range(0, len(seqs), bs):
        chunk = seqs[b:b + bs]
        L = max(len(s) for s in chunk)
        ids = torch.zeros(len(chunk), L, dtype=torch.long)
        mask = torch.zeros(len(chunk), L, dtype=torch.long)
        for j, s in enumerate(chunk):
            ids[j, :len(s)] = torch.tensor(s)
            mask[j, :len(s)] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        for j, s in enumerate(chunk):
            n = len(s)
            lp = F.cross_entropy(logits[j, :n - 1].float(), ids[j, 1:n], reduction="sum")
            out.append(float(lp))
        del logits
    return out


def perplexity(model, windows: List[Dict], bs: int = 4) -> Dict:
    seqs = [w["input_ids"] for w in windows]
    nll = _batched_token_nll(model, seqs, bs)
    counts = [len(s) - 1 for s in seqs]
    N = int(sum(counts))
    mean_nll = float(sum(nll) / N)
    return {
        "n_scored_tokens": N, "n_windows": len(windows), "mean_nll": mean_nll, "ppl": math.exp(mean_nll),
        "per_window": [{"id": w["id"], "nll_sum": v, "n": c} for w, v, c in zip(windows, nll, counts)],
    }


def dev_perplexity(model, dev_ids: torch.Tensor, bs: int = 4) -> Dict:
    seqs = dev_ids.tolist()
    nll = _batched_token_nll(model, seqs, bs)
    N = sum(len(s) - 1 for s in seqs)
    return {"n_scored_tokens": N, "mean_nll": sum(nll) / N, "ppl": math.exp(sum(nll) / N)}


# ----------------------------------------------------------------------------- HellaSwag
def _encode_pair(tok, context: str, continuation: str):
    # lm_eval.api.model.TemplateLM._encode_pair
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = tok(context + continuation, add_special_tokens=False)["input_ids"]
    ctx = tok(context, add_special_tokens=False)["input_ids"]
    return ctx, whole[len(ctx):]


@torch.no_grad()
def hellaswag(model, tok, examples: List[Dict]) -> Dict:
    dev = next(model.parameters()).device
    per = []
    for ex in examples:
        reqs = [_encode_pair(tok, ex["query"], " " + c) for c in ex["choices"]]
        full = [c + k for c, k in reqs]
        L = max(len(f) for f in full) - 1
        ids = torch.zeros(4, L, dtype=torch.long)
        mask = torch.zeros(4, L, dtype=torch.long)
        for j, f in enumerate(full):
            ids[j, :len(f) - 1] = torch.tensor(f[:-1])
            mask[j, :len(f) - 1] = 1
        logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False).logits.float()
        lls = []
        for j, (c, k) in enumerate(reqs):
            pos = torch.arange(len(c) - 1, len(c) - 1 + len(k), device=dev)
            lp = torch.log_softmax(logits[j, pos], -1)
            lls.append(float(lp.gather(-1, torch.tensor(k, device=dev)[:, None]).sum()))
        lens = [len(c) for c in ex["choices"]]
        pred = int(np.argmax(lls))
        pred_norm = int(np.argmax(np.array(lls) / np.array(lens)))
        per.append({"id": ex["id"], "loglik": lls, "char_len": lens, "n_cont_tokens": [len(k) for _, k in reqs],
                    "gold": ex["gold"], "pred": pred, "pred_norm": pred_norm,
                    "correct": int(pred == ex["gold"]), "correct_norm": int(pred_norm == ex["gold"])})
    n = len(per)
    return {
        "n": n,
        "acc": sum(p["correct"] for p in per) / n,
        "acc_norm": sum(p["correct_norm"] for p in per) / n,
        "prompt_format": "query = preprocess(activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize()); "
                         "continuation = ' ' + preprocess(ending); zero-shot, no few-shot examples",
        "per_example": per,
    }


@torch.no_grad()
def continuations(model, tok, prompts: List[str], max_new_tokens: int = 32) -> List[Dict]:
    """Greedy continuations of fixed prompts for qualitative comparison."""
    dev = next(model.parameters()).device
    out = []
    for p in prompts:
        ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
        g = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                           pad_token_id=tok.eos_token_id)
        out.append({"prompt": p, "continuation": tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)})
    return out


QUALITATIVE_PROMPTS = [
    "The capital of France is",
    "In 1905, Albert Einstein published",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "The three primary colors are",
]
