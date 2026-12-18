"""Step 01 - exact duplicates, near-duplicates and lexical similarity clusters.

Reproduces section 1 of the v1 pilot (p1_dups.py).  Text = title +
company_profile + description + requirements + benefits, lower-cased,
whitespace collapsed.  Near-duplicate = cosine to the nearest OTHER posting on
TF-IDF fitted on the full corpus (similarity structure only; labels are used
afterwards, only to tabulate the counts).

Outputs
    artifacts/nn_<representation>_fulltext_<key>.npz   neighbour cache
    artifacts/clusters_<representation>_t80.npy        cluster label per row
    results/pilot_duplicates.json
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import common as C

REPORT_THRESHOLDS = (0.8, 0.9, 0.95, 0.999)


def exact_duplicates(texts: np.ndarray, y: np.ndarray) -> dict:
    frame = pd.DataFrame({"t": texts, "y": y})
    groups = frame.groupby("t", sort=False).y.agg(["size", "sum"])
    dup = groups[groups["size"] > 1]
    cross = (dup["sum"] > 0) & (dup["sum"] < dup["size"])
    all_fraud = dup["sum"] == dup["size"]
    all_legit = dup["sum"] == 0
    return dict(
        rows_in_dup_groups=int(dup["size"].sum()),
        redundant_rows=int((dup["size"] - 1).sum()),
        dup_groups=int(len(dup)),
        groups_all_legit=int(all_legit.sum()),
        groups_all_fraud=int(all_fraud.sum()),
        groups_cross_label=int(cross.sum()),
        fraud_rows_in_dup_groups=int(dup["sum"].sum()),
        legit_rows_in_dup_groups=int((dup["size"] - dup["sum"]).sum()),
        fraud_rows_in_cross_groups=int(dup[cross]["sum"].sum()),
        redundant_fraud=int((dup["sum"] - (dup["sum"] > 0)).clip(lower=0).sum()),
        # additional detail, not in v1
        rows_after_exact_dedup=int(len(groups)),
        fraud_rows_after_exact_dedup=int((groups["sum"] > 0).sum()),
        largest_dup_group=int(dup["size"].max()),
    )


def near_duplicate_counts(nn: dict, y: np.ndarray) -> dict:
    best_f, best_l = nn["best_f"], nn["best_l"]
    same = np.where(y == 1, best_f, best_l)
    cross = np.where(y == 1, best_l, best_f)
    best = np.maximum(best_f, best_l)
    out = {}
    for th in REPORT_THRESHOLDS:
        t = np.float32(th)
        out[str(th)] = dict(
            any_all=int((best >= t).sum()),
            fraud_with_fraud_nn=int((same[y == 1] >= t).sum()),
            legit_with_legit_nn=int((same[y == 0] >= t).sum()),
            fraud_with_legit_nn=int((cross[y == 1] >= t).sum()),
            legit_with_fraud_nn=int((cross[y == 0] >= t).sum()),
            fraud_any_nn=int((best[y == 1] >= t).sum()),
            fraud_legit_nn_is_top=int(((best_l >= t) & (best_l >= best_f))[y == 1].sum()),
        )
    return out


def main() -> None:
    frame = C.load_dataset()
    y = frame["fraudulent"].values
    texts = C.concat_text(frame)
    n = len(frame)

    result = dict(n=n, n_fraud=int(y.sum()),
                  empty_concat=int(sum(len(t) < 20 for t in texts)),
                  exact=exact_duplicates(texts, y))
    print("exact", result["exact"])

    for name in ("word12", "char5"):
        nn = C.cached_neighbours(name, texts, y)
        block = near_duplicate_counts(nn, y)
        labels = C.similarity_clusters(n, nn["rows"], nn["cols"], nn["vals"], 0.8)
        np.save(C.ARTIFACTS_DIR / f"clusters_{name}_t80.npy", labels)
        block["cc80"] = C.cluster_stats(labels, y)
        block["directed_pairs_ge_0.8"] = int((nn["vals"] >= np.float32(0.8)).sum())
        block["directed_pairs_cached_ge_%s" % C.EDGE_MIN] = int(len(nn["vals"]))
        # asymmetry check: pairs present in one direction only at the 0.8 cut
        keep = nn["vals"] >= np.float32(0.8)
        fwd = set(zip(nn["rows"][keep].tolist(), nn["cols"][keep].tolist()))
        block["one_directional_pairs_at_0.8"] = int(sum((c, r) not in fwd for r, c in fwd))
        result[name] = block
        print(name, {k: v for k, v in block.items() if k != "cc80"}, block["cc80"])

    C.write_json(C.RESULTS_DIR / "pilot_duplicates.json", result)
    print("[ok] wrote results/pilot_duplicates.json")


if __name__ == "__main__":
    main()
