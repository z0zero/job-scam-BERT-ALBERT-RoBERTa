"""R2 step 2 - check the cheap per-condition features against per-condition TfidfVectorizer.

Partitions 0-2 (split seeds 42, 43, 44 = the v1 random splits), FULL condition,
M1 (LinearSVC).  Three feature back-ends:

  tfidfvec : common.classifier_vectoriser() fitted on the training rows (v1)
  hash     : hashed counts (2**21) + per-condition min_df + TfidfTransformer
  exact    : CountVectorizer index over all rows + per-condition min_df + TfidfTransformer

The rule written in results/controlled_experiment_plan.md picks the back-end
for the primary model; the choice is written to results/r2_feature_check.json
and read by the later R2 scripts.

Output: results/r2_feature_check.json
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

import common as C
import r2lib as R


def main():
    texts, y = R.load_base()
    pilot = {r["seed"]: r for r in C.read_json(C.RESULTS_DIR / "pilot_models.json")["split"] if r["split"] == "random"}
    rows = []
    for seed in R.partition_seeds(3):
        train, val, test = C.split_random(y, seed)
        vec = C.classifier_vectoriser((1, 2))
        A_ref = vec.fit_transform(texts[train])
        B_ref = vec.transform(texts[test])
        s_ref = R.fit_score("M1", A_ref, y[train], [B_ref])[0]
        entry = dict(seed=seed, tfidfvec_ap=float(average_precision_score(y[test], s_ref)),
                     tfidfvec_f1=float(f1_score(y[test], s_ref > 0)),
                     tfidfvec_n_features=int(len(vec.vocabulary_)),
                     v1_pilot_ap=pilot[seed]["prauc"], v1_pilot_f1=pilot[seed]["f1"])
        for backend in ("hash", "exact"):
            A, (B,), info = R.tfidf_features(R.load_counts(backend), train, [test])
            s = R.fit_score("M1", A, y[train], [B])[0]
            entry[f"{backend}_ap"] = float(average_precision_score(y[test], s))
            entry[f"{backend}_f1"] = float(f1_score(y[test], s > 0))
            entry[f"{backend}_n_features"] = info["n_features"]
            entry[f"{backend}_ap_minus_tfidfvec"] = entry[f"{backend}_ap"] - entry["tfidfvec_ap"]
            entry[f"{backend}_f1_minus_tfidfvec"] = entry[f"{backend}_f1"] - entry["tfidfvec_f1"]
            entry[f"{backend}_max_abs_score_diff"] = float(np.abs(s - s_ref).max())
            if A.shape == A_ref.shape:
                entry[f"{backend}_max_abs_train_entry_diff"] = float(abs(A - A_ref).max())
                entry[f"{backend}_max_abs_test_entry_diff"] = float(abs(B - B_ref).max())
            else:
                entry[f"{backend}_max_abs_train_entry_diff"] = None
                entry[f"{backend}_max_abs_test_entry_diff"] = None
        entry["tfidfvec_equals_v1_pilot"] = bool(entry["tfidfvec_ap"] == entry["v1_pilot_ap"]
                                                 and entry["tfidfvec_f1"] == entry["v1_pilot_f1"])
        rows.append(entry)
        print(entry, flush=True)

    exact_identical = all(r["exact_max_abs_train_entry_diff"] is not None
                          and r["exact_max_abs_train_entry_diff"] < 1e-12
                          and r["exact_max_abs_test_entry_diff"] < 1e-12 for r in rows)
    hash_ok = all(abs(r["hash_ap_minus_tfidfvec"]) <= 0.005 for r in rows)
    backend = "exact" if exact_identical else ("hash" if hash_ok else "tfidfvec")
    C.write_json(C.RESULTS_DIR / "r2_feature_check.json", dict(
        partitions=rows,
        rule="exact if its matrices equal TfidfVectorizer's (max abs entry diff < 1e-12); "
             "else hash if |AP diff| <= 0.005 on all 3 partitions; else per-condition TfidfVectorizer",
        exact_matrices_identical=exact_identical,
        hash_within_0p005_ap=hash_ok,
        hash_max_abs_ap_diff=max(abs(r["hash_ap_minus_tfidfvec"]) for r in rows),
        hash_max_abs_f1_diff=max(abs(r["hash_f1_minus_tfidfvec"]) for r in rows),
        primary_backend=backend,
    ))
    print("primary backend:", backend)


if __name__ == "__main__":
    main()
