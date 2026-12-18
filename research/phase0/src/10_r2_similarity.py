"""R2 step 1 - similarity structure and count matrices (computed once, cached).

Unsupervised: labels are never used to build anything in this script (they
are only passed to the harness neighbour cache, which keys its file on them
and stores per-class best neighbours; the edge list taken from it does not
depend on labels).

Outputs (artifacts/r2/, git-ignored):
  edges_word12_06.npz   directed pairs (i, j, cos) with word12 cosine >= 0.6, i != j
  edges_char5_06.npz    the same for character 5-grams (sensitivity analysis)
  exact_groups.npy      id of the identical-normalised-text group of every row
  clusters_word12_t80.npy / clusters_char5_t80.npy   lexical similarity clusters at 0.8
  counts_word12_exact.npz  CountVectorizer(1,2) token counts, index over all rows
  counts_word12_hash.npz   HashingVectorizer(1,2), 2**21, alternate_sign=False, norm=None
  counts_char35_hash.npz   HashingVectorizer(char_wb, 3-5), 2**21, alternate_sign=False, norm=None
Small summary: results/r2_similarity.json
"""

from __future__ import annotations

import hashlib

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer

import common as C
import r2lib as R


def text_digest(texts) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def edges(representation, texts, y):
    path = R.R2_DIR / f"edges_{representation}_06.npz"
    if path.exists():
        with np.load(path) as stored:
            if str(stored["text_sha256"]) == text_digest(texts):
                return {k: stored[k] for k in ("rows", "cols", "vals")}
    nn = C.cached_neighbours(representation, texts, y)   # chunked sparse products, pairs >= 0.5
    keep = nn["vals"] >= np.float32(R.EDGE_MIN_R2)
    out = {"rows": nn["rows"][keep].astype(np.int32), "cols": nn["cols"][keep].astype(np.int32),
           "vals": nn["vals"][keep].astype(np.float32)}
    order = np.lexsort((out["cols"], out["rows"]))
    out = {k: v[order] for k, v in out.items()}
    np.savez(path, text_sha256=np.array(text_digest(texts)), **out)
    return out


def check_edges_independently(representation, texts, edge, n_rows=600, seed=0):
    """Recompute a random block of rows with a plain sparse product and compare."""
    X = C.similarity_matrix(texts, representation)
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(X.shape[0], n_rows, replace=False))
    S = (X[rows] @ X.T).toarray()
    S[np.arange(n_rows), rows] = -1.0
    r, c = np.where(S >= np.float32(R.EDGE_MIN_R2))
    recomputed = set(zip(rows[r].tolist(), c.tolist()))
    mask = np.isin(edge["rows"], rows)
    cached = set(zip(edge["rows"][mask].tolist(), edge["cols"][mask].tolist()))
    sym = sp.coo_matrix((np.ones(len(edge["rows"])), (edge["rows"], edge["cols"])), shape=(X.shape[0],) * 2)
    asym = abs(sym - sym.T).sum()
    # pairs at the exact threshold can differ by float32 summation order: count those separately
    diff = recomputed ^ cached
    near = sum(1 for (i, j) in diff if abs(float(S[np.searchsorted(rows, i), j]) - R.EDGE_MIN_R2) < 1e-5)
    return dict(rows_checked=n_rows, pairs_recomputed=len(recomputed), pairs_cached=len(cached),
                symmetric_difference=len(diff), of_which_within_1e5_of_threshold=near,
                edge_list_symmetric=bool(asym == 0))


def main():
    R.R2_DIR.mkdir(parents=True, exist_ok=True)
    frame = C.load_dataset()
    texts = C.concat_text(frame)
    y = frame["fraudulent"].to_numpy()
    n = len(texts)
    summary = {"rows": n, "text_sha256": text_digest(texts), "edge_min": R.EDGE_MIN_R2}

    for representation in ("word12", "char5"):
        edge = edges(representation, texts, y)
        info = {"directed_pairs_ge_0.6": int(len(edge["vals"]))}
        for tau in R.TAUS:
            info[f"directed_pairs_ge_{tau}"] = int((edge["vals"] >= np.float32(tau)).sum())
        info["independent_check"] = check_edges_independently(representation, texts, edge)
        labels = C.similarity_clusters(n, edge["rows"], edge["cols"], edge["vals"], 0.8)
        np.save(R.R2_DIR / f"clusters_{representation}_t80.npy", labels)
        info["clusters_t80"] = C.cluster_stats(labels, y)
        summary[representation] = info
        print(representation, info, flush=True)

    # exact duplicates: identical normalised text
    _, groups = np.unique(texts, return_inverse=True)
    np.save(R.R2_DIR / "exact_groups.npy", groups.astype(np.int64))
    sizes = np.bincount(groups)
    summary["exact"] = {"distinct_texts": int(len(sizes)), "rows_in_duplicate_groups": int(sizes[sizes > 1].sum()),
                        "duplicate_groups": int((sizes > 1).sum())}

    # count matrices (stateless with respect to labels and splits)
    if not R.COUNTS["exact"].exists():
        counts = CountVectorizer(ngram_range=(1, 2), dtype=np.int32).fit_transform(texts).tocsr()
        sp.save_npz(R.COUNTS["exact"], counts, compressed=False)
    if not R.COUNTS["hash"].exists():
        counts = HashingVectorizer(ngram_range=(1, 2), n_features=2 ** 21, alternate_sign=False,
                                   norm=None, dtype=np.float64).transform(texts).tocsr()
        sp.save_npz(R.COUNTS["hash"], counts.astype(np.int32), compressed=False)
    if not R.COUNTS["char35"].exists():
        counts = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2 ** 21,
                                   alternate_sign=False, norm=None, dtype=np.float32).transform(texts).tocsr()
        sp.save_npz(R.COUNTS["char35"], counts.astype(np.int32), compressed=False)
    for name, path in R.COUNTS.items():
        matrix = sp.load_npz(path)
        summary[f"counts_{name}"] = {"shape": list(matrix.shape), "nnz": int(matrix.nnz),
                                     "columns_used": int(len(np.unique(matrix.indices)))}
        print(name, summary[f"counts_{name}"], flush=True)
    C.write_json(C.RESULTS_DIR / "r2_similarity.json", summary)


if __name__ == "__main__":
    main()
