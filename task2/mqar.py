"""Part B data: the course MQAR generator and frozen development / test files.

* Training streams use the supplied deterministic generator `make_example('train', K, regime, i)`.
  A run with seed s uses indices [(s-6304)*N, (s-6304+1)*N) with N = 32 * 4500, so the three
  seeds see disjoint training examples while every architecture at the same seed sees exactly
  the same stream. Streams are materialised once to results/task2/mqar_cache/*.npz.
* Development (2,304) and test (9,216) records are read unchanged from the data repository.
* Every query keeps its recorded source position, query position, answer and distance.
"""
from __future__ import annotations

import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from .common import DATA_DIR, DATA_REPO, RESULTS_DIR, SEED, read_jsonl

sys.path.insert(0, str(DATA_REPO / "scripts"))
import mqar_generator as G  # noqa: E402  (course-supplied generator)

T = G.T
KS = (4, 8, 16)
REGIMES = ("near", "far", "mixed")
DIST_BINS = [(0, 32), (32, 64), (64, 128), (128, 256)]
BATCH, UPDATES = 32, 4500
CACHE_DIR = RESULTS_DIR / "mqar_cache"


def verify_generator(n_per_cell: int = 1024) -> Dict[str, object]:
    """Run the supplied invariant checks and the extra regime constraints required by the manual;
    also confirm the frozen test file is reproduced exactly by the generator."""
    stats = {}
    for regime in REGIMES:
        for k in KS:
            d_all = []
            for i in range(n_per_cell):
                ex = G.make_example("test", k, regime, i)
                d = ex["distances"]
                d_all += d
                assert len(set(ex["query_positions"])) == k
                assert all(ex["tokens"][s] == ex["tokens"][p] for s, p in zip(ex["source_positions"], ex["query_positions"]))
                # answers never appear in filler positions
                vals = set(ex["answer_ids"])
                pair_pos = set(range(2 * k))
                assert not any(t in vals for j, t in enumerate(ex["tokens"]) if j not in pair_pos)
                if regime == "near":
                    assert max(d) < 64
                if regime == "far":
                    assert min(d) >= 128 and max(d) <= 250
            d_all = np.array(d_all)
            stats[f"{regime}_K{k}"] = {"n": int(len(d_all)), "min": int(d_all.min()), "max": int(d_all.max()),
                                      "mean": float(d_all.mean()),
                                      "frac_not_div4": float((d_all % 4 != 0).mean()),
                                      "frac_eq_128": float((d_all == 128).mean())}
    frozen = read_jsonl(DATA_DIR / "mqar" / "mqar_test.jsonl.gz")
    mism = 0
    for r in frozen[:: max(1, len(frozen) // 512)]:
        idx = int(r["id"].rsplit("-", 1)[1])
        ex = G.make_example("test", r["K"], r["regime"], idx)
        mism += int(ex["tokens"] != r["tokens"] or ex["query_positions"] != r["query_positions"])
    stats["frozen_test_regenerated_mismatches_in_sample"] = mism
    return stats


# ----------------------------------------------------------------------------- arrays
def _encode(ex: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (np.asarray(ex["tokens"], dtype=np.uint8), np.asarray(ex["query_positions"], dtype=np.int16),
            np.asarray(ex["answer_ids"], dtype=np.uint8), np.asarray(ex["source_positions"], dtype=np.int16),
            np.asarray(ex["distances"], dtype=np.int16))


def _make(i, k, regime):
    return _encode(G.make_example("train", k, regime, i))


def train_stream(k: int, regime: str, seed: int, n: int = BATCH * UPDATES, workers: int = 4) -> Dict[str, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"train_K{k}_{regime}_seed{seed}_n{n}.npz"
    if path.exists():
        z = np.load(path)
        return {key: z[key] for key in z.files}
    start = (seed - SEED) * n
    idx = range(start, start + n)
    fn = partial(_make, k=k, regime=regime)
    if workers > 1:
        with Pool(workers) as pool:
            rows = pool.map(fn, idx, chunksize=2048)
    else:
        rows = [fn(i) for i in idx]
    arr = {name: np.stack([r[j] for r in rows]) for j, name in
           enumerate(("tokens", "qpos", "answers", "src", "dist"))}
    arr["indices"] = np.array([start, start + n])
    np.savez_compressed(path, **arr)
    return arr


def frozen_split(split: str) -> List[Dict]:
    name = {"test": "mqar_test.jsonl.gz", "development": "mqar_development.jsonl.gz"}[split]
    return read_jsonl(DATA_DIR / "mqar" / name)


def group_records(records: List[Dict]) -> Dict[Tuple[int, str], Dict[str, np.ndarray]]:
    """Group frozen records by (K, regime) into arrays; order within a cell = file order."""
    cells: Dict[Tuple[int, str], List] = {}
    for r in records:
        cells.setdefault((r["K"], r["regime"]), []).append(r)
    out = {}
    for key, rs in sorted(cells.items()):
        enc = [_encode(r) for r in rs]
        out[key] = {name: np.stack([e[j] for e in enc]) for j, name in
                    enumerate(("tokens", "qpos", "answers", "src", "dist"))}
        out[key]["ids"] = np.array([r["id"] for r in rs])
    return out


def to_batch(arr: Dict[str, np.ndarray], sl, device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tok = torch.from_numpy(arr["tokens"][sl].astype(np.int64)).to(device)
    qpos = torch.from_numpy(arr["qpos"][sl].astype(np.int64)).to(device)
    y = torch.from_numpy(arr["answers"][sl].astype(np.int64) - 128).to(device)
    return tok, qpos, y


def dist_bin(d: np.ndarray) -> np.ndarray:
    out = np.full(d.shape, -1)
    for b, (lo, hi) in enumerate(DIST_BINS):
        out[(d >= lo) & (d < hi)] = b
    return out
