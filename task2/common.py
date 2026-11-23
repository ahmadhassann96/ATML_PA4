"""Shared Task 2 utilities: paths, seeding, JSON IO, CUDA timing and memory helpers,
environment record."""
from __future__ import annotations

import gzip
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import torch

SEED = 6304
SEEDS = (6304, 6305, 6306)

ROOT = Path(__file__).resolve().parent.parent
DATA_REPO = ROOT / "atml-pa4-datasets"
DATA_DIR = DATA_REPO / "data"
RESULTS_DIR = ROOT / "results" / "task2"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- IO
def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_json_default)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path) -> List[Dict]:
    path = Path(path)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows: Iterable[Dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=_json_default) + "\n")


def source_revisions() -> Optional[Dict]:
    p = DATA_DIR / "local_source_revisions.json"
    return load_json(p) if p.exists() else None


# ----------------------------------------------------------------------------- timing / memory
def sync(device=None) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)


class Timer:
    """Wall-clock timer with CUDA synchronisation on entry and exit."""

    def __enter__(self):
        sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sync()
        self.seconds = time.perf_counter() - self.t0


def time_fn(fn: Callable[[], object], reps: int = 10, warmup: int = 3) -> Dict[str, float]:
    """Run `fn` `warmup` times, then time `reps` CUDA-synchronised repetitions (milliseconds)."""
    for _ in range(warmup):
        fn()
    sync()
    times = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - t0) * 1e3)
    return {"median_ms": statistics.median(times), "mean_ms": statistics.fmean(times),
            "min_ms": min(times), "max_ms": max(times),
            "std_ms": statistics.pstdev(times), "reps": reps, "warmup": warmup, "all_ms": times}


def reset_peak() -> int:
    """Reset CUDA peak statistics; return the currently allocated bytes (the baseline)."""
    if not torch.cuda.is_available():
        return 0
    sync()
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated()


def peak_stats(baseline: int = 0) -> Dict[str, int]:
    if not torch.cuda.is_available():
        return {"peak_allocated": None, "peak_reserved": None, "peak_allocated_above_baseline": None}
    sync()
    pa = torch.cuda.max_memory_allocated()
    return {"peak_allocated": pa, "peak_reserved": torch.cuda.max_memory_reserved(),
            "peak_allocated_above_baseline": pa - baseline}


def is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def free_cuda() -> None:
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- environment
def environment_info(extra: Optional[Dict] = None) -> Dict[str, object]:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "seed": SEED,
        "argv": sys.argv,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except Exception:
        pass
    try:
        import huggingface_hub
        info["huggingface_hub"] = huggingface_hub.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        info["cuda_device"] = torch.cuda.get_device_name(0)
        info["cuda_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
        info["cuda_runtime"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        info["total_memory"] = torch.cuda.get_device_properties(0).total_memory
    if extra:
        info.update(extra)
    return info


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n_resamples: int = 2000, seed: int = SEED,
                   alpha: float = 0.05) -> Dict[str, float]:
    """Paired bootstrap over examples for mean(a) - mean(b)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1
    rng = np.random.default_rng(seed)
    d = a - b
    idx = rng.integers(0, len(d), size=(n_resamples, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_two_sided": float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))),
            "n": int(len(d)), "resamples": n_resamples}
