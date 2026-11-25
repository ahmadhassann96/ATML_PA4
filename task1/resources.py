"""Resource accounting.

Storage numbers are *calculated serialized sizes* (packed codes + metadata, or the
specified mask+values sparse format); they are not GPU allocations. All compressed
models in this task are executed as dense FP16 PyTorch modules (pruned weights are
explicit zeros, quantized weights are reconstructed to FP16), so measured latency and
peak memory are expected to match the FP16 baseline: no sparse or low-bit kernel is
used.
"""
from __future__ import annotations

import statistics
import time
from typing import Dict, Optional

import torch

from .common import SEED, eligible_modules, parameter_inventory


def model_storage(model, eligible_bytes: Optional[int] = None, representation: str = "dense_fp16") -> Dict:
    """Total serialized model bytes = eligible-weight bytes (in the given representation)
    + every other unique parameter in FP16 (embeddings counted once when tied)."""
    inv = parameter_inventory(model)
    other = 2 * inv["n_other"]
    dense_elig = 2 * inv["n_eligible"]
    elig = dense_elig if eligible_bytes is None else int(eligible_bytes)
    nonzero = sum(int((m.weight != 0).sum()) for m in eligible_modules(model).values())
    return {
        "representation": representation,
        "eligible_numel": inv["n_eligible"],
        "eligible_nonzero": nonzero,
        "eligible_sparsity": 1 - nonzero / inv["n_eligible"],
        "eligible_bytes": elig,
        "eligible_dense_fp16_bytes": dense_elig,
        "other_fp16_bytes": other,
        "total_bytes": elig + other,
        "total_dense_fp16_bytes": dense_elig + other,
        "tied_embeddings_counted_once": inv["tied_embeddings"],
    }


@torch.no_grad()
def measure_latency(model, prefill_lens=(512, 2048), decode_prompt: int = 512, decode_tokens: int = 64,
                    reps: int = 5, warmup: int = 2) -> Dict:
    """Prefill: one forward over a fixed random prompt (batch 1, use_cache=False,
    logits for the last position only). Decode: after a 512-token prefill with cache,
    64 greedy single-token steps; only the 64 steps are timed. CUDA is synchronized
    around every timed region; inputs are identical across conditions (seed 6304)."""
    dev = next(model.parameters()).device
    vocab = model.config.vocab_size
    g = torch.Generator(device="cpu").manual_seed(SEED)
    res = {"unit": "ms", "reps": reps, "warmup": warmup, "batch_size": 1, "execution": "dense FP16 (PyTorch)"}
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        res["weights_allocated_bytes"] = torch.cuda.memory_allocated()

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    for L in prefill_lens:
        ids = torch.randint(0, vocab, (1, L), generator=g).to(dev)
        for _ in range(warmup):
            model(ids, use_cache=False, logits_to_keep=1)
        times = []
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        for _ in range(reps):
            sync()
            t0 = time.perf_counter()
            model(ids, use_cache=False, logits_to_keep=1)
            sync()
            times.append(1000 * (time.perf_counter() - t0))
        res[f"prefill_{L}"] = _summ(times)
        if dev.type == "cuda":
            res[f"prefill_{L}"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()

    prompt = torch.randint(0, vocab, (1, decode_prompt), generator=g).to(dev)

    def decode_once():
        out = model(prompt, use_cache=True, logits_to_keep=1)
        pkv = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)
        sync()
        t0 = time.perf_counter()
        for _ in range(decode_tokens):
            out = model(nxt, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            nxt = out.logits[:, -1:].argmax(-1)
        sync()
        return 1000 * (time.perf_counter() - t0)

    for _ in range(warmup):
        decode_once()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    times = [decode_once() for _ in range(reps)]
    res[f"decode_{decode_tokens}"] = _summ(times)
    res[f"decode_{decode_tokens}"]["ms_per_token_mean"] = statistics.mean(times) / decode_tokens
    if dev.type == "cuda":
        res[f"decode_{decode_tokens}"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    return res


def _summ(times):
    med = statistics.median(times)
    return {"mean": statistics.mean(times), "std": statistics.stdev(times) if len(times) > 1 else 0.0,
            "median": med, "min": min(times), "max": max(times), "all": times,
            # a repetition far above the median indicates an external stall (e.g. system sleep)
            "n_outliers_gt_2x_median": sum(t > 2 * med for t in times)}
