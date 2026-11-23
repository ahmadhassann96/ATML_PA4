"""Task 1 data: readers for the course data repository (atml-pa4-datasets).

The data are prepared once with the course script, which pins every Hugging Face
source revision in data/local_source_revisions.json:

    cd atml-pa4-datasets
    pip install -r requirements-public.txt
    python scripts/setup_data.py --public
    python scripts/check_setup.py

It writes gzip JSONL files to atml-pa4-datasets/data/public_locked/. This module only
reads them; it never re-selects rows.

  c4_calibration_locked.jsonl.gz      128 x {source_row, token_offset, token_ids[512], raw_text_sha256}
  c4_development_locked.jsonl.gz       32 x same (disjoint C4-train rows)
  wikitext2_test_windows_locked.jsonl.gz / c4_validation_windows_locked.jsonl.gz
      {source, source_row, token_offset, token_ids, score_target_offsets=[1, n+1], scored_tokens=n}
      every window is evaluated independently; targets are positions 1..n, so the first
      token is context only; the totals add up to exactly 50,000 per suite.
  hellaswag_val_locked.jsonl.gz      2000 x {order, source_row_index, example, source_sha256};
      the first 512 (by `order`) form the diagnostic subset.
"""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import torch

from .common import ROOT

DATA_REPO = ROOT / "atml-pa4-datasets"
DEFAULT_DATA_DIR = DATA_REPO / "data" / "public_locked"
REVISION_LOCK = DATA_REPO / "data" / "local_source_revisions.json"

SEQ_LEN = 512
N_CALIB = 128
N_DEV = 32
N_SCORED = 50_000
N_HELLASWAG = 2000
N_HELLASWAG_DIAG = 512
HELLASWAG_TASK_VERSION = "lm-evaluation-harness `hellaswag` task, version 1.0 formatting"

FILES = {
    "calib": "c4_calibration_locked.jsonl.gz",
    "dev": "c4_development_locked.jsonl.gz",
    "wikitext2": "wikitext2_test_windows_locked.jsonl.gz",
    "c4": "c4_validation_windows_locked.jsonl.gz",
    "hellaswag": "hellaswag_val_locked.jsonl.gz",
}


def read_jsonl(path: Path) -> List[Dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/setup_data.py --public` inside "
                                f"the atml-pa4-datasets repository first.")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_token_sequences(data_dir, which: str) -> torch.Tensor:
    """which in {'calib', 'dev'} -> LongTensor [N, 512] in file order."""
    rows = read_jsonl(Path(data_dir) / FILES[which])
    expected = N_CALIB if which == "calib" else N_DEV
    assert len(rows) == expected, f"{which}: {len(rows)} sequences, expected {expected}"
    ids = torch.tensor([r["token_ids"] for r in rows], dtype=torch.long)
    assert ids.shape == (expected, SEQ_LEN)
    return ids


def sequence_ids(data_dir, which: str) -> List[int]:
    return [r["source_row"] for r in read_jsonl(Path(data_dir) / FILES[which])]


def load_eval_windows(data_dir, suite: str) -> List[Dict]:
    """suite in {'wikitext2', 'c4'} -> [{'id', 'input_ids', ...}] in file order."""
    rows = read_jsonl(Path(data_dir) / FILES[suite])
    wins = []
    for r in rows:
        n = r["scored_tokens"]
        ids = r["token_ids"]
        # the evaluator scores positions 1..len-1; make sure that matches the manifest
        assert r["score_target_offsets"] == [1, n + 1] and len(ids) == n + 1, r.get("source_row")
        wins.append({"id": f"{r['source']}-{r['source_row']}-{r['token_offset']}", "source_row": r["source_row"],
                     "token_offset": r["token_offset"], "input_ids": ids})
    total = sum(len(w["input_ids"]) - 1 for w in wins)
    assert total == N_SCORED, f"{suite}: {total} scored tokens, expected {N_SCORED}"
    return wins


def load_hellaswag(data_dir, n: Optional[int] = None) -> List[Dict]:
    """Formatted HellaSwag examples (lm-eval-harness preprocessing) in manifest order;
    ``n`` keeps only the first n (n=512 is the diagnostic subset)."""
    rows = sorted(read_jsonl(Path(data_dir) / FILES["hellaswag"]), key=lambda r: r["order"])
    assert len(rows) == N_HELLASWAG and [r["order"] for r in rows] == list(range(N_HELLASWAG))
    if n is not None:
        rows = rows[:n]
    return [format_hellaswag(r["example"], r["source_row_index"]) for r in rows]


def _hs_preprocess(text: str) -> str:
    # identical to lm_eval/tasks/hellaswag/utils.py::preprocess
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def format_hellaswag(doc: Dict, idx: int) -> Dict:
    ctx = doc["ctx_a"] + " " + doc["ctx_b"].capitalize()
    return {
        "id": idx,
        "ind": doc.get("ind"),
        "query": _hs_preprocess(doc["activity_label"] + ": " + ctx),
        "choices": [_hs_preprocess(e) for e in doc["endings"]],
        "gold": int(doc["label"]),
    }


def source_revisions() -> Optional[Dict]:
    """Pinned upstream commits written by the course setup script (None if absent)."""
    if REVISION_LOCK.exists():
        return json.loads(REVISION_LOCK.read_text(encoding="utf-8"))
    return None


def data_provenance(data_dir) -> Dict:
    """Selected IDs and source revisions to store alongside results."""
    return {
        "data_dir": str(data_dir),
        "source_revisions": source_revisions(),
        "calibration_source_rows": sequence_ids(data_dir, "calib"),
        "development_source_rows": sequence_ids(data_dir, "dev"),
        "hellaswag_row_indices": [r["source_row_index"] for r in
                                  sorted(read_jsonl(Path(data_dir) / FILES["hellaswag"]), key=lambda r: r["order"])],
        "hellaswag_task_version": HELLASWAG_TASK_VERSION,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Check that the course Task 1 files load correctly.")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    a = ap.parse_args()
    print("calib", tuple(load_token_sequences(a.data_dir, "calib").shape))
    print("dev", tuple(load_token_sequences(a.data_dir, "dev").shape))
    for s in ("wikitext2", "c4"):
        w = load_eval_windows(a.data_dir, s)
        print(s, len(w), "windows,", sum(len(x["input_ids"]) - 1 for x in w), "scored tokens")
    print("hellaswag", len(load_hellaswag(a.data_dir)))
    cal, dev = set(sequence_ids(a.data_dir, "calib")), set(sequence_ids(a.data_dir, "dev"))
    print("calib/dev overlap:", len(cal & dev))
    print("source revisions:", (source_revisions() or {}).get("revisions"))
