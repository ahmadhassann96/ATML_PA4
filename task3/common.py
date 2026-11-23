"""Shared Task 3 utilities: paths, pinned checkpoints, model/tokenizer loading, chat encoding, EOS set,
deterministic seeds. Generic IO / timing / bootstrap helpers are re-exported from task2.common."""
from __future__ import annotations

import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from task2.common import (DATA_DIR, DATA_REPO, ROOT, SEED, Timer, _json_default, bootstrap_diff,  # noqa: F401
                          environment_info, free_cuda, is_oom, load_json, peak_stats, read_jsonl, reset_peak,
                          save_json, set_seed, source_revisions, sync, time_fn, write_jsonl)

TRAIN_SEEDS = (6304, 6305)
METHODS = ("off", "on")
GAMMAS = (2, 4)
TEMPERATURE = 1.0

TARGET_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DRAFT_ID = "Qwen/Qwen2.5-0.5B-Instruct"

RESULTS_DIR = ROOT / "results" / "task3"
CKPT_DIR = RESULTS_DIR / "checkpoints"      # adapters (small) + merged FP16 drafts (large, git-ignored)


def run_name(method: str, seed: int) -> str:
    return f"{method}_s{seed}"


def all_runs() -> List[str]:
    return [run_name(m, s) for m in METHODS for s in TRAIN_SEEDS]


def derived_seed(*parts) -> int:
    """Deterministic 31-bit seed from arbitrary parts (stable across Python processes, unlike hash())."""
    return zlib.crc32(":".join(map(str, parts)).encode("utf-8")) & 0x7FFFFFFF


def pinned_revision(key: str) -> Optional[str]:
    rev = source_revisions()
    return rev["revisions"].get(key) if rev else None


def target_revision() -> Optional[str]:
    return pinned_revision("model_target")


def draft_revision() -> Optional[str]:
    return pinned_revision("model_draft")


def load_tokenizer(revision: Optional[str] = None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TARGET_ID, revision=revision or target_revision())


def load_causal_lm(model_id_or_path, revision: Optional[str] = None, device: str = "cuda", dtype=torch.float16):
    """FP16 + SDPA, eval mode, all parameters frozen. Returns (model, load_seconds)."""
    from transformers import AutoModelForCausalLM
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_id_or_path, revision=revision, torch_dtype=dtype,
                                                 attn_implementation="sdpa").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    sync()
    return model, time.perf_counter() - t0


def load_target(device: str = "cuda"):
    return load_causal_lm(TARGET_ID, target_revision(), device)


def load_original_draft(device: str = "cuda"):
    return load_causal_lm(DRAFT_ID, draft_revision(), device)


def eos_ids(tok) -> List[int]:
    """Fixed EOS treatment for every condition: <|im_end|> (chat turn end) and <|endoftext|>."""
    ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    return sorted(i for i in ids if i is not None and i >= 0)


def chat_ids(tok, user_text: str) -> List[int]:
    """The single prompt format used everywhere (same as the course prefix-bank script): one user turn,
    the tokenizer's default (non-thinking) Qwen2.5 system prompt, add_generation_prompt=True."""
    return list(tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=True,
                                        add_generation_prompt=True))


def n_params(module: torch.nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in module.parameters() if (p.requires_grad or not trainable_only))


def model_environment(extra: Optional[Dict] = None) -> Dict:
    info = environment_info(extra)
    info.update({"target": TARGET_ID, "target_revision": target_revision(), "draft": DRAFT_ID,
                 "draft_revision": draft_revision(), "precision": "fp16 weights, fp32 softmax/probabilities",
                 "attn_implementation": "sdpa"})
    return info


def token_tensor(ids: Sequence[int], device) -> torch.Tensor:
    return torch.tensor([list(ids)], dtype=torch.long, device=device)
