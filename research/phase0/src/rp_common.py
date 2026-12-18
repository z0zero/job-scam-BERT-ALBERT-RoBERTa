"""Helpers for the reviewer-probe reproduction (task R3, scripts 20-29).

The v1 review (``docs/research/job-scam-novelty/v2/data/v1-review-records.json``)
contains numbers that reviewers computed on EMSCAD and other data with scripts
that were later lost or overwritten.  Scripts ``20_*`` to ``28_*`` re-implement
those probes from the written definitions; ``29_reviewer_probes_report.py``
compares every claimed number with the reproduced one.

Conventions (same as ``common.py``):

* paths are relative to ``research/phase0``; no wall-clock values in results;
* every random draw uses a seed written in the script;
* heavy or per-unit intermediate files go to ``artifacts/reviewer_probes/``,
  small outputs to ``results/rp*.json``;
* per-unit checkpoints: a unit (for example one split seed) is written as one
  JSON file as soon as it is finished, keyed by a hash of the probe
  parameters, and is reused on the next run only if the key matches.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402  (pins thread pools before numpy is imported)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (average_precision_score, f1_score,  # noqa: E402
                             precision_score, recall_score, roc_auc_score)
from sklearn.svm import LinearSVC  # noqa: E402

RP_ARTIFACTS = C.ARTIFACTS_DIR / "reviewer_probes"
RP_DATA = C.DATA_DIR
REVIEW_RECORDS = C.ROOT.parents[1] / "docs" / "research" / "job-scam-novelty" / "v2" / "data" / "v1-review-records.json"


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
_CACHE: dict = {}


def dataset():
    """(frame, normalised concatenated text, labels), loaded once per process."""
    if "d" not in _CACHE:
        frame = C.load_dataset()
        _CACHE["d"] = (frame, C.concat_text(frame), frame["fraudulent"].values.astype(int))
    return _CACHE["d"]


def neighbours():
    """The harness word12 neighbour cache (pairs with cosine >= 0.5, best fraud/legit neighbour)."""
    if "nn" not in _CACHE:
        _, text, y = dataset()
        _CACHE["nn"] = C.cached_neighbours("word12", text, y)
    return _CACHE["nn"]


def clusters(threshold: float) -> np.ndarray:
    """word12 single-linkage lexical similarity clusters at ``threshold`` (canonical labels)."""
    key = f"cl{threshold}"
    if key not in _CACHE:
        frame, _, _ = dataset()
        nn = neighbours()
        _CACHE[key] = C.similarity_clusters(len(frame), nn["rows"], nn["cols"], nn["vals"], threshold)
    return _CACHE[key]


def full_corpus_tfidf():
    """word12 TF-IDF fitted on all rows (float32): the matrix the reviewers called ``Xall``.

    Used (a) for similarity look-ups and (b) where a reviewer probe trained a
    classifier on it (transductive vocabulary/idf; the reviewer stated this as a
    caveat).  Returned together with the fitted vectoriser.
    """
    if "xall" not in _CACHE:
        _, text, _ = dataset()
        vec = C.word12_vectoriser(np.float32)
        X = vec.fit_transform(text).tocsr().astype(np.float32)
        _CACHE["xall"] = (X, vec)
    return _CACHE["xall"]


# --------------------------------------------------------------------------
# models and metrics
# --------------------------------------------------------------------------
def svc(X, y, sample_weight=None) -> LinearSVC:
    """TF-IDF + LinearSVC as in every reviewer probe (balanced, C=1), seeded."""
    return LinearSVC(class_weight="balanced", C=1.0, random_state=C.SVC_RANDOM_STATE).fit(
        X, y, sample_weight=sample_weight)


def metrics_at0(y_true, score) -> dict:
    pred = (score > 0).astype(int)
    return dict(
        f1=float(f1_score(y_true, pred, zero_division=0)),
        prec=float(precision_score(y_true, pred, zero_division=0)),
        rec=float(recall_score(y_true, pred, zero_division=0)),
        prauc=float(average_precision_score(y_true, score)),
        rocauc=float(roc_auc_score(y_true, score)) if 0 < y_true.sum() < len(y_true) else None,
    )


def paired_bootstrap(diff, n_boot: int = 5000, seed: int = 0) -> dict:
    """Mean, sd and percentile CI of a paired difference, as the reviewers computed it
    (``RandomState(0)``, 5,000 resamples of the split-level differences)."""
    diff = np.asarray(diff, float)
    rng = np.random.RandomState(seed)
    boots = [rng.choice(diff, len(diff)).mean() for _ in range(n_boot)]
    return dict(n=int(len(diff)), mean=float(diff.mean()), sd=float(diff.std(ddof=1)) if len(diff) > 1 else None,
                ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                frac_pos=float((diff > 0).mean()), min=float(diff.min()), max=float(diff.max()))


def describe(values) -> dict:
    v = np.asarray(values, float)
    return dict(n=int(len(v)), mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                min=float(v.min()), max=float(v.max()))


# --------------------------------------------------------------------------
# checkpoints
# --------------------------------------------------------------------------
def param_key(params: dict) -> str:
    blob = json.dumps(params, sort_keys=True, default=str).encode()
    blob += C.EXPECTED_SHA256.encode()
    return hashlib.sha256(blob).hexdigest()[:16]


class Checkpoint:
    """Per-unit JSON checkpoints under ``artifacts/reviewer_probes/<probe>/``.

    A stored unit is reused only if its parameter key matches, so a change of
    definition can never pick up a stale result.
    """

    def __init__(self, probe: str, params: dict):
        self.key = param_key(params)
        self.dir = RP_ARTIFACTS / probe / self.key
        self.dir.mkdir(parents=True, exist_ok=True)
        C.write_json(self.dir / "_params.json", params)

    def get(self, unit: str):
        path = self.dir / f"{unit}.json"
        if path.exists():
            return C.read_json(path)
        return None

    def put(self, unit: str, payload) -> None:
        tmp = self.dir / f"{unit}.json.tmp"
        C.write_json(tmp, payload)
        tmp.replace(self.dir / f"{unit}.json")


def write_result(name: str, payload) -> Path:
    path = C.RESULTS_DIR / name
    C.write_json(path, payload)
    size = path.stat().st_size
    if size > 400_000:
        raise RuntimeError(f"{path} is {size} bytes; results files must stay under ~400 KB")
    return path


def log(*parts) -> None:
    print(*parts, flush=True)
