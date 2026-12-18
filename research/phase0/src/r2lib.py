"""Shared code for task R2 (controlled linear experiment), scripts 10-15.

Builds on ``common.py`` (data loading, normalisation, splits, clusters).
Everything is deterministic: random draws come from ``numpy.random.default_rng``
seeded with a tuple derived from (partition seed, condition, tau, draw).
"""

from __future__ import annotations

import json
import os
import zlib

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.svm import LinearSVC

import common as C

R2_DIR = C.ARTIFACTS_DIR / "r2"
COUNTS = {
    "exact": R2_DIR / "counts_word12_exact.npz",
    "hash": R2_DIR / "counts_word12_hash.npz",
    "char35": R2_DIR / "counts_char35_hash.npz",
}
EDGE_MIN_R2 = 0.6
TAUS = (0.6, 0.7, 0.8, 0.9, 0.95)
MAIN_TAU = 0.8
VAL_PURGE_TAU = 0.8          # clean-validation model drops training rows >= this to any VAL row
K_PARTITIONS = 30
SEED0 = 42
N_DRAWS_R = 5
N_DRAWS_N_MAIN = 3
MIN_DF = 2
SVC_C = 1.0
FPR_LEVELS = (0.01, 0.05)

CONDITION_CODES = {
    "FULL": 1, "EXACT-DEDUP-T": 2, "EXACT-DEDUP-G": 3, "PURGED": 4, "PURGED-TV": 5,
    "CONTROL-R": 6, "CONTROL-N": 7, "CONTROL-M": 8, "FULL-eq": 9, "CONTROL-R-eq": 10,
    "PURGED-eq": 11, "EXACT-DEDUP-T-eq": 12, "PURGED-char5": 13, "CONTROL-R-char5": 14,
    "PERMUTED": 15, "ROWORDER": 16,
}
FIVE_CONDITIONS = ("FULL", "EXACT-DEDUP-T", "PURGED@0.8", "CONTROL-R@0.8", "CONTROL-M@0.8")


def partition_seeds(k: int = K_PARTITIONS):
    return [SEED0 + p for p in range(k)]


def rng_for(seed: int, condition: str, tau: float | None = None, draw: int = 0):
    tau_code = 0 if tau is None else int(round(tau * 100))
    return np.random.default_rng([seed, CONDITION_CODES[condition], tau_code, draw])


def tau_key(tau: float) -> str:
    return f"{tau:g}"


# --------------------------------------------------------------------------
# base data
# --------------------------------------------------------------------------
def load_base():
    frame = C.load_dataset()
    texts = C.concat_text(frame)
    y = frame["fraudulent"].to_numpy().astype(np.int64)
    return texts, y


def load_edges(representation: str = "word12"):
    path = R2_DIR / f"edges_{representation}_06.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python src/10_r2_similarity.py` first")
    with np.load(path) as stored:
        return {k: stored[k] for k in ("rows", "cols", "vals")}


def neighbour_mask(edge, n: int, query_mask, candidate_mask, tau: float) -> np.ndarray:
    """Boolean mask of candidate rows having cosine >= tau to at least one query row."""
    keep = (edge["vals"] >= np.float32(tau)) & query_mask[edge["cols"]] & candidate_mask[edge["rows"]]
    out = np.zeros(n, bool)
    out[edge["rows"][keep]] = True
    return out


def mask_of(idx, n: int) -> np.ndarray:
    out = np.zeros(n, bool)
    out[idx] = True
    return out


# --------------------------------------------------------------------------
# features: per-condition min_df + TF-IDF fitted on training rows only
# --------------------------------------------------------------------------
_COUNTS_CACHE: dict = {}


def load_counts(name: str) -> sp.csr_matrix:
    if name not in _COUNTS_CACHE:
        _COUNTS_CACHE[name] = sp.load_npz(COUNTS[name]).tocsr()
    return _COUNTS_CACHE[name]


def tfidf_features(counts: sp.csr_matrix, train_idx, apply_idx_list, min_df: int = MIN_DF):
    """Drop columns with training df < min_df, fit TfidfTransformer on training rows.

    Returns (X_train, [X_apply...], info).  Only ``train_idx`` rows influence
    the kept columns and the idf weights.
    """
    Xt = counts[train_idx]
    df = np.bincount(Xt.indices, minlength=counts.shape[1])
    cols = np.flatnonzero(df >= min_df)
    Xt = Xt[:, cols].astype(np.float64)
    transformer = TfidfTransformer(sublinear_tf=True)
    X_train = transformer.fit_transform(Xt)
    applied = [transformer.transform(counts[idx][:, cols].astype(np.float64)) for idx in apply_idx_list]
    info = dict(n_features=int(len(cols)), n_fit_rows=int(len(train_idx)),
                min_train_df_kept=int(df[cols].min()) if len(cols) else None,
                idf_max=float(transformer.idf_.max()),
                idf_max_expected=float(np.log((1 + len(train_idx)) / (1 + min_df)) + 1.0))
    return X_train, applied, info


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
def fit_score(model: str, X_train, y_train, X_apply_list):
    """Fit model kind on X_train; return scores for each matrix in X_apply_list."""
    if model in ("M1", "M3"):
        clf = LinearSVC(class_weight="balanced", C=SVC_C, random_state=C.SVC_RANDOM_STATE).fit(X_train, y_train)
        return [clf.decision_function(X) for X in X_apply_list]
    if model == "M2":
        # C = 1 (the default; passing C explicitly is deprecated in scikit-learn 1.10)
        clf = LogisticRegression(class_weight="balanced", solver="lbfgs", max_iter=1000).fit(X_train, y_train)
        return [clf.predict_proba(X)[:, 1] for X in X_apply_list]
    if model == "M4":
        fraud = X_train[y_train == 1]
        legit = X_train[y_train == 0]
        return [nn_lookup(X, fraud) - nn_lookup(X, legit) for X in X_apply_list]
    raise ValueError(model)


def nn_lookup(X_query, X_ref, batch: int = 500) -> np.ndarray:
    """Max cosine of each query row to any reference row (rows are L2-normalised)."""
    out = np.zeros(X_query.shape[0])
    if X_ref.shape[0] == 0:
        return out
    ref_t = X_ref.T.tocsc()
    for start in range(0, X_query.shape[0], batch):
        block = X_query[start:start + batch] @ ref_t
        out[start:start + batch] = np.asarray(block.max(axis=1).todense()).ravel()
    return out


def default_threshold(model: str) -> tuple[float, bool]:
    """(threshold, strict): predict fraud if score > t (strict) or score >= t."""
    return (0.5, False) if model == "M2" else (0.0, True)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def prf(y, pred):
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return f1, precision, recall


def best_f1_threshold(y, scores):
    """Threshold t (a distinct score) maximising F1 of `score >= t`; first maximiser ascending."""
    values = np.unique(scores)                       # ascending
    order = np.argsort(-scores, kind="stable")
    s_sorted = scores[order]
    y_sorted = y[order]
    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)
    # number of rows with score >= v: position of last occurrence of v in descending order
    count_ge = len(scores) - np.searchsorted(np.sort(scores), values, side="left")
    tp = tp_cum[count_ge - 1]
    fp = fp_cum[count_ge - 1]
    n_pos = int((y == 1).sum())
    f1 = 2 * tp / (tp + fp + n_pos)
    best = int(np.argmax(f1))                        # first maximiser in ascending order
    return float(values[best]), float(f1[best])


def recall_at_fpr(y, scores, fpr: float):
    neg = np.sort(scores[y == 0])[::-1]
    k = int(np.floor(fpr * len(neg)))
    threshold = neg[k]
    return float((scores[y == 1] > threshold).mean()), float(threshold)


def evaluate(model: str, y_val, s_val, y_test, s_test, s_val_clean, s_test_clean):
    """All metrics and threshold policies for one fitted condition."""
    out = {
        "ap": float(average_precision_score(y_test, s_test)),
        "roc_auc": float(roc_auc_score(y_test, s_test)),
    }
    for q in FPR_LEVELS:
        out[f"rec_fpr{int(q * 100)}"] = recall_at_fpr(y_test, s_test, q)[0]
    t_def, strict = default_threshold(model)
    pred = s_test > t_def if strict else s_test >= t_def
    out["default_f1"], out["default_prec"], out["default_rec"] = prf(y_test, pred)
    pred_val = s_val > t_def if strict else s_val >= t_def
    out["default_val_f1"] = prf(y_val, pred_val)[0]
    # (c) leaky validation
    t_c, val_f1_c = best_f1_threshold(y_val, s_val)
    out["leakyval_f1"], out["leakyval_prec"], out["leakyval_rec"] = prf(y_test, s_test >= t_c)
    out["leakyval_val_f1"] = val_f1_c
    out["leakyval_optimism"] = val_f1_c - out["leakyval_f1"]
    out["leakyval_threshold"] = t_c
    # (d) clean validation (second model without VAL neighbours picks the threshold)
    t_d, val_f1_d = best_f1_threshold(y_val, s_val_clean)
    out["cleanval_f1"], out["cleanval_prec"], out["cleanval_rec"] = prf(y_test, s_test >= t_d)
    out["cleanval_val_f1"] = val_f1_d
    out["cleanval_optimism"] = val_f1_d - out["cleanval_f1"]
    out["cleanval_threshold"] = t_d
    out["cleanval_secondmodel_test_f1"] = prf(y_test, s_test_clean >= t_d)[0]
    # (e) oracle on TEST (upper reference only)
    t_e, f1_e = best_f1_threshold(y_test, s_test)
    pred_e = s_test >= t_e
    out["oracle_f1"] = f1_e
    _, out["oracle_prec"], out["oracle_rec"] = prf(y_test, pred_e)
    return out


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def write_json_atomic(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    C.write_json(tmp, payload)
    os.replace(tmp, path)


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def array_crc(values) -> int:
    return int(zlib.crc32(np.ascontiguousarray(values).tobytes()))
