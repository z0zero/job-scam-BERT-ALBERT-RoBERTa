"""Shared code for the Phase 0 (gate G0) reproduction harness.

Everything here is deterministic: no wall-clock values, no unseeded random
numbers, and paths are resolved relative to the ``research/phase0`` directory
so that every script can be run as ``python src/NN_name.py`` from there.

Two different uses of TF-IDF must not be confused:

* ``similarity_matrix`` fits TF-IDF on the FULL corpus.  It is used ONLY to
  define the similarity structure of the corpus (nearest neighbours, lexical
  similarity clusters, "has a near-duplicate in train" flags).  It is
  unsupervised: the labels are never passed to it.
* ``classifier_vectoriser`` returns an unfitted vectoriser that the model
  scripts fit on TRAINING rows only.
"""

from __future__ import annotations

import os

# Pin native thread pools before numpy / scikit-learn are imported so that
# floating-point reductions do not depend on the number of cores.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import hashlib
import json
import multiprocessing
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
RESULTS_DIR = ROOT / "results"
DATA_FILE = DATA_DIR / "fake_job_postings.csv"

EXPECTED_SHA256 = "59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60"
EXPECTED_BYTES = 50_061_601
EXPECTED_SHAPE = (17_880, 18)
EXPECTED_FRAUD = 866
EXPECTED_COLUMNS = [
    "job_id", "title", "location", "department", "salary_range",
    "company_profile", "description", "requirements", "benefits",
    "telecommuting", "has_company_logo", "has_questions", "employment_type",
    "required_experience", "required_education", "industry", "function",
    "fraudulent",
]

TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
SIM_THRESHOLDS = (0.8, 0.9, 0.95)
EDGE_MIN = 0.5          # directed pairs with cosine >= EDGE_MIN are cached
NN_BATCH = 400
NN_WORKERS = 4
SEEDS = (42, 43, 44)
SVC_RANDOM_STATE = 0    # v1 left LinearSVC unseeded; see README "Known deviations"

_WS = re.compile(r"\s+")


# --------------------------------------------------------------------------
# files and JSON
# --------------------------------------------------------------------------
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return None if value != value else value
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    return value


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, indent=1, ensure_ascii=False)
        handle.write("\n")


def read_json(path: Path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
class DataIntegrityError(RuntimeError):
    """The local dataset does not match the pinned EMSCAD (Kaggle) release."""


def verify_dataset_file(path: Path = DATA_FILE) -> dict:
    """Check size and sha256 of the local CSV; raise on any mismatch."""
    if not path.exists():
        raise DataIntegrityError(f"{path} is missing; run `python src/00_fetch_data.py` first")
    size = path.stat().st_size
    digest = sha256_file(path)
    if size != EXPECTED_BYTES or digest != EXPECTED_SHA256:
        raise DataIntegrityError(
            f"{path}: size {size} sha256 {digest} does not match the pinned "
            f"release ({EXPECTED_BYTES} bytes, sha256 {EXPECTED_SHA256})"
        )
    return {"bytes": size, "sha256": digest}


def verify_dataset_frame(frame: pd.DataFrame) -> dict:
    """Check shape, columns and fraud count; raise on any mismatch."""
    problems = []
    if frame.shape != EXPECTED_SHAPE:
        problems.append(f"shape {frame.shape} != {EXPECTED_SHAPE}")
    if list(frame.columns) != EXPECTED_COLUMNS:
        problems.append(f"columns {list(frame.columns)} != expected")
    elif int(frame["fraudulent"].sum()) != EXPECTED_FRAUD:
        problems.append(f"fraudulent {int(frame['fraudulent'].sum())} != {EXPECTED_FRAUD}")
    if problems:
        raise DataIntegrityError("; ".join(problems))
    return {
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "fraudulent": int(frame["fraudulent"].sum()),
        "legitimate": int((frame["fraudulent"] == 0).sum()),
    }


def load_dataset() -> pd.DataFrame:
    """Load the verified dataset (checksum and shape are checked on every call)."""
    verify_dataset_file(DATA_FILE)
    frame = pd.read_csv(DATA_FILE)
    verify_dataset_frame(frame)
    return frame


# --------------------------------------------------------------------------
# text
# --------------------------------------------------------------------------
def normalise_text(value) -> str:
    """Lower-case, collapse all whitespace runs to one space, strip."""
    if not isinstance(value, str):
        return ""
    return _WS.sub(" ", value.lower()).strip()


def concat_text(frame: pd.DataFrame, fields=TEXT_FIELDS) -> np.ndarray:
    """Join the given fields with a single space (missing -> empty) and normalise.

    Identical to the v1 pilot: ``frame[fields].fillna('').agg(' '.join, axis=1)``
    followed by lower-casing, whitespace collapsing and stripping.
    """
    parts = [frame[name].fillna("").astype(object).tolist() for name in fields]
    joined = [" ".join(row) for row in zip(*parts)]
    return np.array([normalise_text(text) for text in joined], dtype=object)


# --------------------------------------------------------------------------
# representations
# --------------------------------------------------------------------------
def word12_vectoriser(dtype=np.float32) -> TfidfVectorizer:
    """Word 1-2 gram TF-IDF (min_df=2, sublinear tf)."""
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=dtype)


def char5_vectoriser(dtype=np.float32) -> TfidfVectorizer:
    """Character 5-gram TF-IDF (min_df=2, sublinear tf, 300k most frequent)."""
    return TfidfVectorizer(analyzer="char", ngram_range=(5, 5), min_df=2,
                           sublinear_tf=True, max_features=300_000, dtype=dtype)


REPRESENTATIONS = {"word12": word12_vectoriser, "char5": char5_vectoriser}


def similarity_matrix(texts, representation: str = "word12") -> sp.csr_matrix:
    """L2-normalised TF-IDF of ``texts`` fitted on ALL of ``texts`` (float32).

    Similarity structure only.  Unsupervised: no labels are involved.  Never
    use the returned matrix as classifier input.
    """
    matrix = REPRESENTATIONS[representation](np.float32).fit_transform(texts)
    # Deliberately NOT calling sort_indices(): the order of the stored entries
    # fixes the float32 summation order of the sparse products, and the v1
    # pilot used the matrix exactly as scikit-learn returns it.
    return matrix.tocsr().astype(np.float32)


def classifier_vectoriser(ngram_range=(1, 2)) -> TfidfVectorizer:
    """Unfitted vectoriser for classifiers; fit it on training rows only."""
    return TfidfVectorizer(ngram_range=ngram_range, min_df=2, sublinear_tf=True)


# --------------------------------------------------------------------------
# nearest neighbours (sparse, batched)
# --------------------------------------------------------------------------
_NN_STATE: dict = {}


def _nn_batch(start: int):
    X, XT, fraud, legit = (_NN_STATE[k] for k in ("X", "XT", "fraud", "legit"))
    n = X.shape[0]
    stop = min(start + NN_BATCH, n)
    idx = np.arange(start, stop)
    local = np.arange(len(idx))
    S = (X[start:stop] @ XT).toarray()
    S[local, idx] = -1.0                      # exclude self-similarity
    Sf = S[:, fraud]
    Sl = S[:, legit]
    af = Sf.argmax(1)
    al = Sl.argmax(1)
    r, c = np.where(S >= EDGE_MIN)
    return (idx, Sf[local, af], fraud[af], Sl[local, al], legit[al],
            idx[r].astype(np.int32), c.astype(np.int32), S[r, c])


def nn_search(X: sp.csr_matrix, y: np.ndarray, workers: int = NN_WORKERS) -> dict:
    """Exact cosine nearest neighbours of every row of ``X`` (rows L2-normalised).

    For each row: best fraud neighbour and best legit neighbour (self excluded),
    plus every directed pair with cosine >= ``EDGE_MIN``.  All arithmetic is
    float32, as in the v1 pilot.  Batches are independent, so the result does
    not depend on ``workers``.
    """
    n = X.shape[0]
    _NN_STATE.update(X=X, XT=X.T.tocsr(), fraud=np.where(y == 1)[0], legit=np.where(y == 0)[0])
    starts = list(range(0, n, NN_BATCH))
    try:
        if workers > 1:
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                parts = pool.map(_nn_batch, starts, chunksize=1)
        else:
            parts = [_nn_batch(s) for s in starts]
    finally:
        _NN_STATE.clear()
    out = dict(best_f=np.zeros(n, np.float32), arg_f=np.zeros(n, np.int64),
               best_l=np.zeros(n, np.float32), arg_l=np.zeros(n, np.int64))
    for idx, bf, af, bl, al, _, _, _ in parts:
        out["best_f"][idx] = bf
        out["arg_f"][idx] = af
        out["best_l"][idx] = bl
        out["arg_l"][idx] = al
    out["rows"] = np.concatenate([p[5] for p in parts])
    out["cols"] = np.concatenate([p[6] for p in parts])
    out["vals"] = np.concatenate([p[7] for p in parts]).astype(np.float32)
    return out


def cached_neighbours(representation: str, texts, y, cache_tag: str = "fulltext") -> dict:
    """``nn_search`` on the full-corpus similarity matrix, cached in artifacts/.

    The cache key includes a hash of the input texts, the labels and the
    search parameters, so a stale cache can never be picked up silently.
    """
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")
    digest.update(np.asarray(y, np.int8).tobytes())
    digest.update(f"{representation}|{EDGE_MIN}|{NN_BATCH}".encode())
    key = digest.hexdigest()[:16]
    path = ARTIFACTS_DIR / f"nn_{representation}_{cache_tag}_{key}.npz"
    if path.exists():
        with np.load(path) as stored:
            return {name: stored[name] for name in stored.files}
    X = similarity_matrix(texts, representation)
    result = nn_search(X, np.asarray(y))
    np.savez(path, **result)
    return result


def max_similarity(X: sp.csr_matrix, query_idx, reference_idx) -> np.ndarray:
    """Max cosine of each query row to any reference row (0 if no overlap)."""
    if len(query_idx) == 0:
        return np.zeros(0, np.float32)
    if len(reference_idx) == 0:
        return np.zeros(len(query_idx), np.float32)
    S = X[query_idx] @ X[reference_idx].T
    return np.asarray(S.max(axis=1).todense()).ravel()


# --------------------------------------------------------------------------
# lexical similarity clusters
# --------------------------------------------------------------------------
def similarity_clusters(n: int, rows, cols, vals, threshold: float) -> np.ndarray:
    """Connected components of the undirected graph of pairs with cosine >= threshold.

    Single linkage: two postings share a cluster if a chain of >= threshold
    pairs connects them.  Labels are canonical: clusters are numbered by their
    smallest row index, so they do not depend on edge order.
    """
    if threshold < EDGE_MIN:
        raise ValueError(f"threshold {threshold} is below the cached EDGE_MIN {EDGE_MIN}")
    keep = vals >= np.float32(threshold)
    graph = sp.coo_matrix((np.ones(int(keep.sum()), np.int8), (rows[keep], cols[keep])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    first = np.full(labels.max() + 1, n, np.int64)
    np.minimum.at(first, labels, np.arange(n))
    rank = np.empty_like(first)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    return rank[labels]


def cluster_stats(labels: np.ndarray, y: np.ndarray) -> dict:
    size = np.bincount(labels)
    fraud = np.bincount(labels, weights=y)
    multi = size > 1
    mixed = (fraud > 0) & (fraud < size)
    return dict(
        n_components=int(len(size)),
        multi_components=int(multi.sum()),
        rows_in_multi=int(size[multi].sum()),
        largest=int(size.max()),
        top5=[int(v) for v in np.sort(size)[-5:][::-1]],
        mixed_label_components=int(mixed.sum()),
        fraud_rows_in_mixed=int(fraud[mixed].sum()),
        fraud_rows_in_multi=int(fraud[multi].sum()),
    )


# --------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------
def split_random(y: np.ndarray, seed: int):
    """Row-level stratified 70/15/15 split (train, validation, test)."""
    idx = np.arange(len(y))
    train, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
    return train, val, test


def split_group(labels: np.ndarray, y: np.ndarray, seed: int):
    """Cluster-level 70/15/15 split: every cluster goes whole to one side.

    Stratified over clusters by "cluster contains at least one fraud row".
    Row counts and fraud rates of the three parts are therefore not fixed.
    """
    group_y = pd.DataFrame({"g": labels, "y": y}).groupby("g").y.max()
    gid, gy = group_y.index.values, group_y.values
    pos = np.arange(len(gid))
    train, rest = train_test_split(pos, test_size=0.30, stratify=gy, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=gy[rest], random_state=seed)
    rows_of = lambda part: np.where(np.isin(labels, gid[part]))[0]
    return rows_of(train), rows_of(val), rows_of(test)
