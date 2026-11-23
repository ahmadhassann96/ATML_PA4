"""Task 3 data: the 800-prompt training pool, the 120 held-out prompts, the seeded round-robin prompt
schedule, answer extraction, and prefix-bank IO.

Prompt text is passed verbatim as the single user turn (GSM8K `question`, short-form `input`), exactly as in
the course prefix-bank script, so bank prefixes, training rollouts and benchmarks share one format.
"""
from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

from .common import DATA_DIR, RESULTS_DIR, read_jsonl

PUBLIC = DATA_DIR / "public_locked"
SHORT = DATA_DIR / "short_form"
COURSE_BANK = DATA_DIR / "prefix_banks" / "prefix_banks_locked.jsonl.gz"
BANK_DIR = RESULTS_DIR / "banks"

QUOTA = {"math": 30_000, "short": 10_000}
CAPS = {"math": 192, "short": 32}            # training response caps
EVAL_CAPS = {"math": 512, "short": 32}       # standalone answer-quality caps
SPEED_CAP = 64                               # primary EOS-aware speed benchmark
N_FIXED64 = 24                               # math prompts in the ignore-EOS throughput diagnostic

# position strata of the course bank script: (lo, hi, n samples)
BANK_STRATA = [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]
POS_BINS = [(1, 16), (17, 32), (33, 64), (65, 192)]


# ----------------------------------------------------------------------------- prompts
def _gsm_rows(split: str) -> List[Dict]:
    rows = read_jsonl(PUBLIC / f"gsm8k_{split}_locked.jsonl.gz")
    return sorted(rows, key=lambda r: r["order"])


def gsm_gold(answer_text: str) -> str:
    return answer_text.split("####")[-1].strip().replace(",", "")


def train_pool() -> List[Dict]:
    """500 GSM8K training questions + 300 short-form training instructions (no test material)."""
    pool = [dict(source_id=f"GSM8K-train-{r['order']:04d}", category="math", text=r["example"]["question"],
                 answer=gsm_gold(r["example"]["answer"]), split="train", family=None,
                 source_row_index=r["source_row_index"]) for r in _gsm_rows("train")]
    pool += [dict(source_id=r["id"], category="short", text=r["input"], answer=r["answer"], split=r["split"],
                  family=r["family"]) for r in read_jsonl(SHORT / "short_train.jsonl")]
    assert sum(p["category"] == "math" for p in pool) == 500 and len(pool) == 800
    return pool


def test_prompts() -> List[Dict]:
    """The 120 held-out prompts with the same IDs as the course prefix banks: 60 GSM8K (`GSM8K-0000`..) and
    60 short-form (30 familiar-template, 30 shifted-template)."""
    out = [dict(prompt_id=f"GSM8K-{r['order']:04d}", domain="math", workload="math", text=r["example"]["question"],
                answer=gsm_gold(r["example"]["answer"]), family=None, source_row_index=r["source_row_index"])
           for r in _gsm_rows("test")]
    out += [dict(prompt_id=r["id"], domain="short", workload=f"short_{r['split']}", text=r["input"],
                 answer=r["answer"], family=r["family"]) for r in read_jsonl(SHORT / "short_test.jsonl")]
    assert len(out) == 120
    return out


def check_disjoint(pool: List[Dict], test: List[Dict]) -> Dict:
    train_text = {p["text"] for p in pool}
    overlap = [t["prompt_id"] for t in test if t["text"] in train_text]
    train_rows = {p.get("source_row_index") for p in pool if p["category"] == "math"}
    return {"text_overlap": overlap, "n_overlap": len(overlap),
            "note": "GSM8K train/test come from different HF splits; row indices are split-local",
            "n_train_math_rows": len(train_rows)}


# ----------------------------------------------------------------------------- schedule
class PromptSchedule:
    """Fixed, seeded round-robin over each quota category.

    Each category has one permutation (seeded by the training seed) that is cycled; a category is re-used from
    the start once exhausted. The next presentation comes from the category with the smallest fraction of its
    teacher-scored quota consumed (ties -> math), so both categories progress proportionally; a category whose
    quota is complete is never chosen again. Identical for off- and on-policy runs of one seed."""

    def __init__(self, pool: List[Dict], seed: int, quota: Optional[Dict[str, int]] = None):
        self.quota = dict(quota or QUOTA)
        self.by_cat = {c: [p for p in pool if p["category"] == c] for c in self.quota}
        self.perm = {}
        for c, items in self.by_cat.items():
            idx = list(range(len(items)))
            random.Random(f"PA4-task3-schedule:{seed}:{c}").shuffle(idx)
            self.perm[c] = idx
        self.cursor = {c: 0 for c in self.quota}
        self.visits: Dict[str, int] = {}
        self.scored = {c: 0 for c in self.quota}

    def done(self) -> bool:
        return all(self.scored[c] >= self.quota[c] for c in self.quota)

    def remaining(self, cat: str) -> int:
        return self.quota[cat] - self.scored[cat]

    def next(self) -> Optional[Dict]:
        open_cats = [c for c in self.quota if self.scored[c] < self.quota[c]]
        if not open_cats:
            return None
        cat = min(open_cats, key=lambda c: (self.scored[c] / self.quota[c], c != "math"))
        items = self.by_cat[cat]
        p = items[self.perm[cat][self.cursor[cat] % len(items)]]
        self.cursor[cat] += 1
        visit = self.visits.get(p["source_id"], 0)
        self.visits[p["source_id"]] = visit + 1
        return dict(p, visit=visit)

    def consume(self, cat: str, n: int) -> int:
        """Record n scored tokens (already clipped to the remaining quota)."""
        n = min(n, self.remaining(cat))
        self.scored[cat] += n
        return n


# ----------------------------------------------------------------------------- answers
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_BOX = re.compile(r"\\boxed\{([^{}]*)\}")


def _to_number(s: str) -> Optional[float]:
    m = _NUM.findall(s.replace("$", ""))
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def extract_math(text: str) -> Optional[float]:
    """Fixed extractor: last \\boxed{...} if present, else text after the last '####', else the last number."""
    boxed = _BOX.findall(text)
    if boxed:
        v = _to_number(boxed[-1])
        if v is not None:
            return v
    if "####" in text:
        v = _to_number(text.split("####")[-1])
        if v is not None:
            return v
    return _to_number(text)


def _norm(s: str) -> str:
    s = s.strip().strip("*`\"' ").rstrip(".").strip("*`\"' ")
    return s.casefold()


def score_answer(item: Dict, text: str, hit_eos: bool) -> Dict:
    if item["domain"] == "math":
        pred = extract_math(text)
        gold = float(item["answer"])
        return {"pred": pred, "correct": pred is not None and abs(pred - gold) < 1e-6,
                "unextractable": pred is None, "truncated": not hit_eos}
    strict = text.strip() == item["answer"]
    norm = _norm(text) == _norm(item["answer"])
    contains = item["answer"].casefold() in text.casefold()
    return {"pred": text.strip()[:80], "correct": norm, "format_compliant": strict, "contains_answer": contains,
            "unextractable": not contains, "truncated": not hit_eos}


# ----------------------------------------------------------------------------- prefix banks
def pos_bin(pos: int) -> str:
    for lo, hi in POS_BINS:
        if lo <= pos <= hi:
            return f"{lo}-{hi}"
    return "other"


def bank_positions(prompt_id: str, which: str, seq_len: int) -> List[int]:
    """Identical position sampler to the course script (`PA4-banks-v1:6304:{pid}:{which}`)."""
    rng = random.Random(f"PA4-banks-v1:6304:{prompt_id}:{which}")
    positions: List[int] = []
    for lo, hi, n in BANK_STRATA:
        cand = list(range(lo, min(hi, seq_len) + 1))
        positions.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return positions


def bank_records(prompt: Dict, which: str, seq: Sequence[int], seed: int, extra: Optional[Dict] = None) -> List[Dict]:
    out = []
    for pos in bank_positions(prompt["prompt_id"], which, len(seq)):
        r = dict(prompt_id=prompt["prompt_id"], domain=prompt["domain"], bank=which, position=pos,
                 prompt=prompt["text"], response_prefix_token_ids=list(seq[:pos - 1]), source_length=len(seq),
                 source_generation_seed=seed)
        if extra:
            r.update(extra)
        out.append(r)
    return out


def bank_path(which: str) -> Path:
    return BANK_DIR / f"{which}.jsonl.gz"


def load_bank(which: str) -> List[Dict]:
    """teacher / original_draft: the course file if it exists, else our regenerated copy (same schema, seeds and
    position sampler). Every other bank is generated by this package."""
    if which in ("teacher", "original_draft") and COURSE_BANK.exists():
        return [r for r in read_jsonl(COURSE_BANK) if r["bank"] == which]
    p = bank_path(which)
    if not p.exists():
        raise FileNotFoundError(f"bank {which!r} not found at {p}; run python -m task3.banks --steps generate")
    return read_jsonl(p)


def group_bank(records: List[Dict]) -> Iterator[Dict]:
    """Group a bank by prompt: all saved prefixes of one prompt come from one generated response, so a single
    forward pass over the longest prefix scores every saved position. Verified here."""
    by: Dict[str, List[Dict]] = {}
    for r in records:
        by.setdefault(r["prompt_id"], []).append(r)
    for pid, rs in by.items():
        rs = sorted(rs, key=lambda r: r["position"])
        longest = rs[-1]["response_prefix_token_ids"]
        for r in rs:
            n = r["position"] - 1
            assert len(r["response_prefix_token_ids"]) == n, (pid, r["position"])
            assert longest[:n] == r["response_prefix_token_ids"], f"{pid}: prefixes do not share one response"
        yield {"prompt_id": pid, "prompt": rs[0]["prompt"], "domain": rs[0]["domain"], "records": rs,
               "longest": longest}
