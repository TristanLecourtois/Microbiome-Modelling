"""
data.py - Longitudinal transition dataset for the Microbiome-JEPA.

Builds, per subject, a time-ordered timeline of community states
(subject, age_at_collection) -> set of OTUs, then emits consecutive
(state_t, state_{t+1}) transitions together with an action/context vector
describing the interval (dt, feeding type, country, cohort, ...).

Reuses the existing DIABIMMUNE loaders in scripts/diabimmune/utils.py and the
shared MicrobeAtlas OTU mapping in scripts/utils.py, so it stays consistent
with the rest of the repo (same SRS->OTU resolution, same metadata files).
"""

import csv
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np

from scripts import utils as shared_utils
from scripts.diabimmune.utils import (
    load_run_data,
    collect_micro_to_otus,
)

SAMPLES_TABLE = "data/diabimmune/samples.csv"
MILK_TABLE = "data/diabimmune/milk.csv"


def _safe_float(x) -> Optional[float]:
    try:
        return float(str(x).strip())
    except Exception:
        return None


def parse_samples_table(path: str = SAMPLES_TABLE) -> Dict[str, dict]:
    """sampleID -> row dict (age_at_collection, country, cohort, gid_*, ...)."""
    rows: Dict[str, dict] = {}
    with open(path) as f:
        header = None
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            pieces = line.split(",")
            if header is None:
                header = pieces
                header[0] = header[0].lstrip("﻿")
                continue
            row = dict(zip(header, pieces))
            sid = row.get("sampleID", "").strip()
            if sid:
                rows[sid] = row
    return rows


def parse_milk_labels(path: str = MILK_TABLE) -> Dict[str, str]:
    """subjectID -> milk_first_three_days (raw label). Optional file."""
    labels: Dict[str, str] = {}
    if not os.path.exists(path):
        return labels
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            subj = (row.get("subjectID") or row.get("subject") or "").strip()
            lab = (row.get("milk_first_three_days") or "").strip()
            if subj and lab:
                labels[subj] = lab
    return labels


@dataclass
class Timepoint:
    subject: str
    srs: str
    age: float
    otus: List[str]
    meta: dict = field(default_factory=dict)


@dataclass
class Transition:
    subject: str
    otus_t: List[str]
    otus_tp1: List[str]
    age_t: float
    age_tp1: float
    dt: float
    meta_t: dict = field(default_factory=dict)


TIMELINE_CACHE = "data/diabimmune/jepa_timelines_cache.pkl"


def build_timelines(
    *,
    samples_path: str = SAMPLES_TABLE,
    milk_path: str = MILK_TABLE,
    min_otus: int = 1,
    cache_path: Optional[str] = TIMELINE_CACHE,
    use_cache: bool = True,
) -> Dict[str, List[Timepoint]]:
    """
    Returns subject -> time-ordered list of Timepoint.

    A timepoint needs: an SRS with OTUs, a resolvable subject, and an
    age_at_collection. Multiple SRS at the exact same (subject, age) are merged
    (OTU union) into a single state.

    Cached to `cache_path` to avoid re-streaming the ~19GB MicrobeAtlas mapped
    file on every run (delete the file or pass use_cache=False to rebuild).
    """
    import pickle

    if use_cache and cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            print(f"[timelines] loaded from cache {cache_path}")
            return pickle.load(f)

    run_rows, SRA_to_micro, gid_to_sample, micro_to_subject, micro_to_sample = load_run_data()
    micro_to_otus = collect_micro_to_otus(SRA_to_micro, micro_to_subject)
    samples_table = parse_samples_table(samples_path)
    milk_labels = parse_milk_labels(milk_path)

    # (subject, age) -> aggregated state
    agg: Dict[Tuple[str, float], dict] = {}
    for srs, otus in micro_to_otus.items():
        if len(otus) < min_otus:
            continue
        subject = micro_to_subject.get(srs)
        if not subject:
            continue
        sample_info = micro_to_sample.get(srs)
        sample_id = sample_info.get("sample") if sample_info else None
        rec = samples_table.get(sample_id, {}) if sample_id else {}
        age = _safe_float(rec.get("age_at_collection", ""))
        if age is None:
            continue
        key = (subject, age)
        entry = agg.setdefault(key, {"otus": set(), "srs": srs, "rec": rec})
        entry["otus"].update(otus)

    timelines: Dict[str, List[Timepoint]] = defaultdict(list)
    for (subject, age), entry in agg.items():
        rec = entry["rec"]
        meta = {
            "country": (rec.get("country", "") or "").strip(),
            "cohort": (rec.get("cohort", "") or "").strip(),
            "milk": milk_labels.get(subject, ""),
            "age": age,
        }
        timelines[subject].append(
            Timepoint(
                subject=subject,
                srs=entry["srs"],
                age=age,
                otus=sorted(entry["otus"]),
                meta=meta,
            )
        )

    for subject in timelines:
        timelines[subject].sort(key=lambda tp: tp.age)
    result = dict(timelines)

    if cache_path:
        import pickle
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(result, f)
        print(f"[timelines] cached to {cache_path}")
    return result


def build_transitions(
    timelines: Dict[str, List[Timepoint]],
    *,
    max_gap: Optional[float] = None,
    consecutive_only: bool = True,
) -> List[Transition]:
    """
    Consecutive (t -> t+1) transitions per subject.

    max_gap: drop transitions whose age gap exceeds this (e.g. avoid bridging
             a huge sampling hole). None = keep all.
    consecutive_only: if False, also emit all forward (i<j) pairs within a
                      subject (more data, looser dynamics assumption).
    """
    transitions: List[Transition] = []
    for subject, tps in timelines.items():
        n = len(tps)
        if n < 2:
            continue
        pairs = (
            [(i, i + 1) for i in range(n - 1)]
            if consecutive_only
            else [(i, j) for i in range(n) for j in range(i + 1, n)]
        )
        for i, j in pairs:
            a, b = tps[i], tps[j]
            dt = b.age - a.age
            if dt <= 0:
                continue
            if max_gap is not None and dt > max_gap:
                continue
            transitions.append(
                Transition(
                    subject=subject,
                    otus_t=a.otus,
                    otus_tp1=b.otus,
                    age_t=a.age,
                    age_tp1=b.age,
                    dt=dt,
                    meta_t=a.meta,
                )
            )
    return transitions


class ActionVectorizer:
    """
    Turns a transition's interval metadata into a fixed-length action vector.

    Numeric features (dt) are passed through (standardized); categorical
    features (country, cohort, milk) are one-hot encoded over the vocabulary
    observed at fit time. Unknown categories at transform time map to all-zeros.
    """

    NUMERIC = ["dt"]
    CATEGORICAL = ["country", "cohort", "milk"]

    def __init__(self):
        self.vocab: Dict[str, List[str]] = {}
        self.dt_mean = 0.0
        self.dt_std = 1.0
        self.dim = 0
        self._fitted = False

    def fit(self, transitions: List[Transition]) -> "ActionVectorizer":
        dts = np.array([t.dt for t in transitions], dtype=np.float64)
        if len(dts):
            self.dt_mean = float(dts.mean())
            self.dt_std = float(dts.std() + 1e-6)
        for cat in self.CATEGORICAL:
            seen = sorted({(t.meta_t.get(cat, "") or "") for t in transitions if (t.meta_t.get(cat, "") or "")})
            self.vocab[cat] = seen
        self.dim = len(self.NUMERIC) + sum(len(self.vocab[c]) for c in self.CATEGORICAL)
        self._fitted = True
        return self

    def transform_one(self, t: Transition) -> np.ndarray:
        assert self._fitted, "Call fit() first"
        feats = [(t.dt - self.dt_mean) / self.dt_std]
        for cat in self.CATEGORICAL:
            vocab = self.vocab[cat]
            onehot = [0.0] * len(vocab)
            val = (t.meta_t.get(cat, "") or "")
            if val in vocab:
                onehot[vocab.index(val)] = 1.0
            feats.extend(onehot)
        return np.asarray(feats, dtype=np.float32)

    def transform(self, transitions: List[Transition]) -> np.ndarray:
        return np.stack([self.transform_one(t) for t in transitions], axis=0)


def subject_split(
    transitions: List[Transition],
    *,
    val_frac: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Transition], List[Transition]]:
    """Split by SUBJECT (no leakage of a subject across train/val)."""
    subjects = sorted({t.subject for t in transitions})
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)
    n_val = max(1, int(round(len(subjects) * val_frac)))
    val_subjects = set(subjects[:n_val])
    train = [t for t in transitions if t.subject not in val_subjects]
    val = [t for t in transitions if t.subject in val_subjects]
    return train, val


if __name__ == "__main__":
    # Quick standalone profiling (requires data/ present).
    timelines = build_timelines()
    n_subjects = len(timelines)
    lengths = [len(v) for v in timelines.values()]
    transitions = build_transitions(timelines)
    av = ActionVectorizer().fit(transitions)
    print(f"subjects with timeline: {n_subjects}")
    print(f"timepoints/subject: min={min(lengths)} median={int(np.median(lengths))} max={max(lengths)}")
    print(f"subjects with >=2 timepoints: {sum(1 for l in lengths if l >= 2)}")
    print(f"consecutive transitions: {len(transitions)}")
    print(f"action vector dim: {av.dim}  (vocab sizes: {{c: len(av.vocab[c]) for c in av.CATEGORICAL}})")
