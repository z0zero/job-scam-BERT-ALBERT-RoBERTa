"""R5 step 32 - Naude fraud types x lexical near-duplicate structure x linear detector recall.  EXPLORATORY.

Uses the per-row mapping of step 31 (``artifacts/naude/mapping.npz``; primary
threshold 0.5, sensitivity 0.7) and the harness word12 neighbour cache
(full-corpus TF-IDF, pairs with cosine >= 0.5; used for similarity structure
only).

(a) types across lexical similarity clusters at 0.8 (word12, single linkage):
    clusters per type, cluster-size distribution, type purity;
(b) near-duplicate structure per type: share with another fraud row >= 0.8,
    with a legitimate neighbour >= 0.8, with an exact duplicate;
(c) detector recall by type x exposure on K = 30 partitions
    (``common.split_random`` with seeds 42..71, as in R2): TF-IDF word 1-2
    grams fitted on training rows + LinearSVC (balanced, C=1, as in
    ``src/03_pilot_models.py``), trained on
      FULL     - the 70% training pool,
      PURGED   - FULL minus every training row with cosine >= 0.8 to any TEST row,
      CONTROL  - FULL minus the same number of fraud and of legitimate rows as
                 PURGED removed, drawn uniformly at random within class
                 (``default_rng([seed, 32, 80, 0])``);
    exposure l = the test fraud item has a FULL-training neighbour (either
    class) with cosine >= 0.8.  Recall at the default threshold (score > 0)
    and at FPR 1% (threshold = the 1%-quantile of the TEST legitimate scores of
    the same model, as ``r2lib.recall_at_fpr``), pooled over partitions, with a
    cluster bootstrap that resamples 0.8 clusters (the pooled partitions overlap:
    every fraud item is a test item in about 15% of them);
(d) metadata profile per type.

Per-partition checkpoints: ``artifacts/naude/runs/<key>/part_<seed>.npz``;
a rerun reuses a partition only if its definition key matches.

    python src/32_types_exposure.py              # one worker process
    python src/32_types_exposure.py --workers 2

Output: artifacts/naude/types_exposure.json (aggregates only; no per-row labels), merged by
step 33 into results/naude_types.json and results/naude_types.md.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import multiprocessing
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

TAU = 0.8
K_PARTITIONS = 30
SEED0 = 42
CONDITIONS = ("FULL", "PURGED", "CONTROL")
FPR = 0.01
N_BOOT = 2000
BOOT_SEED = 20230
TYPES = {1: "identity theft", 2: "corporate identity theft", 3: "multi-level marketing", -1: "fraud, no type"}
RUN_VERSION = "naude-types-runs-v1"
RUNS_DIR = C.ARTIFACTS_DIR / "naude" / "runs"
_STATE: dict = {}


def _module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, C.ROOT / "src" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_key() -> str:
    text = "|".join([RUN_VERSION, C.EXPECTED_SHA256, str(TAU), str(SEED0), "split_random 70/15/15",
                     "word12 train-only min_df2 sublinear", "LinearSVC balanced C1 rs0", "control default_rng([seed,32,80,0])"])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------
# similarity structure
# --------------------------------------------------------------------------
def adjacency(nn, n: int, tau: float) -> sp.csr_matrix:
    """Symmetric boolean adjacency of pairs with cosine >= tau (either direction)."""
    keep = nn["vals"] >= np.float32(tau)
    r, c = nn["rows"][keep], nn["cols"][keep]
    A = sp.coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.int8).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    return A


def has_neighbour(A: sp.csr_matrix, ref_mask: np.ndarray) -> np.ndarray:
    """For every row: does it have a >= tau neighbour (other than itself) among the ref rows?"""
    return np.asarray(A @ ref_mask.astype(np.int8)).ravel() > 0


# --------------------------------------------------------------------------
# model runs (checkpointed per partition)
# --------------------------------------------------------------------------
def fit_scores(text, y, train, apply_sets):
    vec = C.classifier_vectoriser()
    X = vec.fit_transform(text[train])
    model = LinearSVC(class_weight="balanced", C=1.0, random_state=C.SVC_RANDOM_STATE).fit(X, y[train])
    return [model.decision_function(vec.transform(text[idx])) for idx in apply_sets]


def run_partition(seed: int):
    text, y, A = _STATE["text"], _STATE["y"], _STATE["A"]
    path = RUNS_DIR / _STATE["key"] / f"part_{seed}.npz"
    if path.exists():
        return seed, 0.0, True
    t0 = time.time()
    n = len(y)
    train, val, test = (np.sort(p) for p in C.split_random(y, seed))
    m_train = np.zeros(n, bool)
    m_train[train] = True
    m_test = np.zeros(n, bool)
    m_test[test] = True
    near_test = has_neighbour(A, m_test)
    purge = train[near_test[train]]
    purged = np.setdiff1d(train, purge)
    rng = np.random.default_rng([seed, 32, 80, 0])
    drop = []
    for cls in (1, 0):
        k = int((y[purge] == cls).sum())
        drop.append(rng.choice(train[y[train] == cls], k, replace=False))
    control = np.setdiff1d(train, np.concatenate(drop))
    out = dict(train=train, val=val, test=test, purge=purge, control=control)
    for name, rows in (("FULL", train), ("PURGED", purged), ("CONTROL", control)):
        s_test, s_val = fit_scores(text, y, rows, [test, val])
        out[f"s_test_{name}"] = s_test
        out[f"s_val_{name}"] = s_val
        out[f"n_train_{name}"] = np.array([len(rows), int(y[rows].sum())])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, key=np.array(_STATE["key"]), seed=np.array(seed), **out)
    tmp.replace(path)
    return seed, time.time() - t0, False


def load_partition(seed: int) -> dict:
    with np.load(RUNS_DIR / _STATE["key"] / f"part_{seed}.npz") as stored:
        if str(stored["key"]) != _STATE["key"]:
            raise RuntimeError("stale partition file")
        return {k: stored[k] for k in stored.files}


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def boot_weights(n_clusters: int) -> np.ndarray:
    rng = np.random.default_rng(BOOT_SEED)
    return rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=N_BOOT).astype(np.float64)


def cluster_ci(num_by_cluster: np.ndarray, den_by_cluster: np.ndarray, W: np.ndarray):
    """Percentile 95% CI of sum(num)/sum(den) when clusters are resampled (weights W: B x K)."""
    num = W @ num_by_cluster
    den = W @ den_by_cluster
    ok = den > 0
    if not ok.any():
        return None
    vals = num[ok] / den[ok]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def share_table(groups: dict, flags: dict, clusters: np.ndarray, W_cache: dict):
    """Share of rows with each flag, per group, with a cluster-bootstrap CI (clusters of the group's rows)."""
    out = {}
    for gname, rows in groups.items():
        cl = clusters[rows]
        uniq, inv = np.unique(cl, return_inverse=True)
        key = len(uniq)
        if key not in W_cache:
            W_cache[key] = boot_weights(key)
        W = W_cache[key]
        den = np.bincount(inv, minlength=len(uniq)).astype(float)
        row = {"n": int(len(rows)), "clusters": int(len(uniq))}
        for fname, flag in flags.items():
            f = flag[rows].astype(float)
            num = np.bincount(inv, weights=f, minlength=len(uniq))
            row[fname] = {"count": int(f.sum()), "share": float(f.mean()) if len(rows) else None,
                          "ci95_cluster": cluster_ci(num, den, W) if len(rows) else None}
        out[gname] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    workers = max(1, min(args.workers, 2))

    mapper = _module("naude_map", "31_map_naude.py")
    mapping = mapper.load_mapping()
    frame = C.load_dataset()
    text = C.concat_text(frame)
    y = frame["fraudulent"].to_numpy().astype(np.int64)
    if not np.array_equal(mapping["job_id"], frame["job_id"].to_numpy()):
        raise RuntimeError("mapping rows are not aligned with the dataset")
    n = len(y)
    typ = {"T0.5": mapping["type"], "T0.7": mapping["type_t70"]}
    for arr in typ.values():
        arr[(y == 1) & (arr <= 0)] = -1           # fraud row without a type
        arr[y == 0] = 0
    nn = C.cached_neighbours("word12", text, y)
    clusters = C.similarity_clusters(n, nn["rows"], nn["cols"], nn["vals"], TAU)
    A = adjacency(nn, n, TAU)
    fraud_m = y == 1
    legit_m = y == 0
    nb_fraud = has_neighbour(A, fraud_m)
    nb_legit = has_neighbour(A, legit_m)
    _, inv_text, text_count = np.unique(text, return_inverse=True, return_counts=True)
    exact_dup = text_count[inv_text] > 1
    fraud_text = np.zeros(len(text_count), np.int64)
    np.add.at(fraud_text, inv_text, fraud_m.astype(np.int64))
    exact_dup_fraud = (fraud_text[inv_text] - fraud_m.astype(np.int64)) > 0
    cl_size = np.bincount(clusters)
    cl_legit = np.bincount(clusters, weights=legit_m.astype(float))

    W_cache: dict = {}
    t = typ["T0.5"]
    groups = {TYPES[k]: np.flatnonzero(t == k) for k in (1, 2, 3, -1)}
    groups["all fraud"] = np.flatnonzero(fraud_m)
    groups["legitimate"] = np.flatnonzero(legit_m)

    # ---------------- (a) clusters ----------------
    size_bins = [(1, 1), (2, 4), (5, 19), (20, 10**9)]
    part_a = {"by_type": {}}
    for gname, rows in groups.items():
        if gname == "legitimate":
            continue
        cl = clusters[rows]
        sizes = cl_size[cl]
        uniq, cnt = np.unique(cl, return_counts=True)
        part_a["by_type"][gname] = {
            "rows": int(len(rows)),
            "clusters": int(len(uniq)),
            "rows_per_cluster_mean": float(len(rows) / len(uniq)) if len(uniq) else None,
            "rows_by_cluster_size": {f"{lo}-{hi}" if hi < 10**9 else f">={lo}": int(((sizes >= lo) & (sizes <= hi)).sum())
                                     for lo, hi in size_bins},
            "largest_cluster_rows_of_this_type": int(cnt.max()) if len(cnt) else 0,
            "top3_clusters_rows_of_this_type": [int(v) for v in np.sort(cnt)[::-1][:3]],
            "rows_in_clusters_with_a_legit_row": int((cl_legit[cl] > 0).sum()),
        }
    typed = np.flatnonzero(t > 0)
    df = pd.DataFrame({"cl": clusters[typed], "t": t[typed]})
    per_cl = df.groupby("cl")["t"].agg(["size", "nunique"])
    multi = per_cl[per_cl["size"] >= 2]
    mixed_cl = multi.index[multi["nunique"] > 1]
    part_a["purity"] = {
        "clusters_with_typed_fraud_rows": int(len(per_cl)),
        "clusters_with_2plus_typed_rows": int(len(multi)),
        "pure_clusters": int((multi["nunique"] == 1).sum()),
        "mixed_type_clusters": int(len(mixed_cl)),
        "typed_rows_in_2plus_clusters": int(multi["size"].sum()),
        "typed_rows_in_mixed_type_clusters": int(multi.loc[mixed_cl, "size"].sum()),
        "mixed_cluster_compositions": [
            {"cluster_size": int(cl_size[c]), "typed_rows_by_type": {TYPES[k]: int(v) for k, v in
                                                                     df[df.cl == c]["t"].value_counts().sort_index().items()}}
            for c in sorted(mixed_cl, key=lambda c: -cl_size[c])],
        "share_of_typed_rows_in_2plus_clusters_whose_cluster_is_pure":
            float(multi.loc[multi["nunique"] == 1, "size"].sum() / multi["size"].sum()) if len(multi) else None,
    }

    # ---------------- (b) near-duplicate structure ----------------
    flags_b = {"another_fraud_row_ge_0_8": nb_fraud, "legit_neighbour_ge_0_8": nb_legit,
               "exact_duplicate_any_row": exact_dup, "exact_duplicate_of_a_fraud_row": exact_dup_fraud}
    part_b = share_table(groups, flags_b, clusters, W_cache)

    # ---------------- (d) metadata ----------------
    def empty(col):
        return frame[col].fillna("").astype(str).str.strip().eq("").to_numpy()
    flags_d = {"empty_company_profile": empty("company_profile"),
               "no_company_logo": frame["has_company_logo"].to_numpy() == 0,
               "salary_range_present": ~empty("salary_range"),
               "telecommuting": frame["telecommuting"].to_numpy() == 1,
               "no_screening_questions": frame["has_questions"].to_numpy() == 0}
    part_d = share_table(groups, flags_d, clusters, W_cache)

    # ---------------- (c) models ----------------
    _STATE.update(text=text, y=y, A=A, key=run_key())
    seeds = [SEED0 + p for p in range(K_PARTITIONS)]
    todo = [s for s in seeds if not (RUNS_DIR / _STATE["key"] / f"part_{s}.npz").exists()]
    print(f"partitions: {len(seeds)}, to run: {len(todo)}", flush=True)
    if todo:
        if workers > 1:
            with multiprocessing.get_context("fork").Pool(workers) as pool:
                for seed, secs, _ in pool.imap_unordered(run_partition, todo):
                    print(f"partition {seed} done in {secs:.0f}s", flush=True)
        else:
            for seed in todo:
                print(f"partition {run_partition(seed)[0]} done", flush=True)

    obs = []
    per_partition = []
    r2_check = []
    for seed in seeds:
        P = load_partition(seed)
        test, train = P["test"], P["train"]
        m_train = np.zeros(n, bool)
        m_train[train] = True
        exposed = has_neighbour(A, m_train)
        exposed_f = has_neighbour(A, m_train & fraud_m)
        yt = y[test]
        rec = {"seed": seed, "n_test": int(len(test)), "test_fraud": int(yt.sum()),
               "purged_removed": int(len(P["purge"])), "purged_removed_fraud": int(y[P["purge"]].sum())}
        hits = {}
        for c in CONDITIONS:
            s = P[f"s_test_{c}"]
            neg = np.sort(s[yt == 0])[::-1]
            thr = neg[int(np.floor(FPR * len(neg)))]
            hits[(c, "default")] = s > 0
            hits[(c, "fpr1")] = s > thr
            rec[c] = {"n_train": int(P[f"n_train_{c}"][0]), "n_train_fraud": int(P[f"n_train_{c}"][1]),
                      "ap": float(average_precision_score(yt, s)),
                      "recall_default": float((s[yt == 1] > 0).mean()), "recall_fpr1": float((s[yt == 1] > thr).mean()),
                      "fpr_default": float((s[yt == 0] > 0).mean())}
        per_partition.append(rec)
        for cond, r2_name in (("FULL", "FULL"), ("PURGED", "PURGED_at_0.8")):
            r2_path = C.ARTIFACTS_DIR / "r2" / "runs" / "M1" / str(seed) / f"{r2_name}.npz"
            if r2_path.exists():          # optional cross-check against task R2 (same split, same model)
                with np.load(r2_path) as st:
                    r2_rec = json.loads(str(st["record"]))
                r2_check.append((cond, abs(r2_rec["ap"] - rec[cond]["ap"]), r2_rec["n_train"] == rec[cond]["n_train"]))
        for j in np.flatnonzero(yt == 1):
            row = test[j]
            obs.append([seed, row, t[row], typ["T0.7"][row], int(exposed[row]), int(exposed_f[row]), clusters[row]]
                       + [int(hits[(c, th)][j]) for c in CONDITIONS for th in ("default", "fpr1")])
    cols = ["seed", "row", "type", "type_t70", "exposed", "exposed_fraud", "cluster"] + \
           [f"{c}_{th}" for c in CONDITIONS for th in ("default", "fpr1")]
    O = pd.DataFrame(obs, columns=cols)
    ucl, O["cl_idx"] = np.unique(O["cluster"], return_inverse=True)
    W = boot_weights(len(ucl))

    def cell_stats(mask: np.ndarray) -> dict:
        sub = O[mask]
        idx = sub["cl_idx"].to_numpy()
        den = np.bincount(idx, minlength=len(ucl)).astype(float)
        out = {"obs": int(len(sub)), "items": int(sub["row"].nunique()), "clusters": int(sub["cluster"].nunique()),
               "partitions_with_obs": int(sub["seed"].nunique()),
               "median_cluster_size_of_obs": float(np.median(cl_size[sub["cluster"].to_numpy()])) if len(sub) else None}
        if len(sub) == 0:
            return out
        for th in ("default", "fpr1"):
            nums = {}
            for c in CONDITIONS:
                h = sub[f"{c}_{th}"].to_numpy().astype(float)
                nums[c] = np.bincount(idx, weights=h, minlength=len(ucl))
                out[f"{c}_{th}"] = {"hits": int(h.sum()), "recall": float(h.mean()),
                                    "ci95_cluster": cluster_ci(nums[c], den, W)}
            for a, b in (("CONTROL", "PURGED"), ("FULL", "PURGED"), ("FULL", "CONTROL")):
                d = nums[a] - nums[b]
                out[f"{a}_minus_{b}_{th}"] = {"diff": float((nums[a].sum() - nums[b].sum()) / den.sum()),
                                              "ci95_cluster": cluster_ci(d, den, W)}
        return out

    type_col = {"T0.5": O["type"].to_numpy(), "T0.7": O["type_t70"].to_numpy()}
    exp = O["exposed"].to_numpy()
    part_c = {"cells": {}, "margins": {}, "sensitivity_T0.7": {}, "exposure_to_fraud_neighbour": {}}
    tt = type_col["T0.5"]
    for k in (1, 2, 3, -1):
        for e in (0, 1):
            part_c["cells"][f"{TYPES[k]} | l={e}"] = cell_stats((tt == k) & (exp == e))
        part_c["margins"][f"{TYPES[k]} | all"] = cell_stats(tt == k)
    for e in (0, 1):
        part_c["margins"][f"all fraud | l={e}"] = cell_stats(exp == e)
    part_c["margins"]["all fraud | all"] = cell_stats(np.ones(len(O), bool))
    t7 = type_col["T0.7"]
    for k in (1, 2, 3, -1):
        for e in (0, 1):
            part_c["sensitivity_T0.7"][f"{TYPES[k]} | l={e}"] = cell_stats((t7 == k) & (exp == e))
    ef = O["exposed_fraud"].to_numpy()
    for k in (1, 2, 3):
        for e in (0, 1):
            part_c["exposure_to_fraud_neighbour"][f"{TYPES[k]} | lf={e}"] = cell_stats((tt == k) & (ef == e))

    summ = {c: {m: C_describe([r[c][m] for r in per_partition]) for m in ("n_train", "n_train_fraud", "ap", "recall_default", "recall_fpr1", "fpr_default")}
            for c in CONDITIONS}
    def sens_by_cluster(mask: np.ndarray, th: str):
        sub = O[mask]
        idx = sub["cl_idx"].to_numpy()
        den = np.bincount(idx, minlength=len(ucl)).astype(float)
        d = (np.bincount(idx, weights=sub[f"CONTROL_{th}"].to_numpy().astype(float), minlength=len(ucl))
             - np.bincount(idx, weights=sub[f"PURGED_{th}"].to_numpy().astype(float), minlength=len(ucl)))
        return d, den

    def contrast(mask_a: np.ndarray, mask_b: np.ndarray, th: str) -> dict:
        """(CONTROL - PURGED recall) in cells a minus the same in cells b; joint cluster bootstrap."""
        da, na = sens_by_cluster(mask_a, th)
        db, nb = sens_by_cluster(mask_b, th)
        point = da.sum() / na.sum() - db.sum() / nb.sum()
        Na, Nb = W @ na, W @ nb
        ok = (Na > 0) & (Nb > 0)
        boot = (W @ da)[ok] / Na[ok] - (W @ db)[ok] / Nb[ok]
        return {"diff_of_sensitivity": float(point),
                "ci95_cluster": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "share_of_resamples_above_0": float((boot > 0).mean())}

    contrasts = {}
    for th in ("fpr1", "default"):
        for k in (1, 2, 3):
            contrasts[f"{TYPES[k]}: l=1 minus l=0 | {th}"] = contrast((tt == k) & (exp == 1), (tt == k) & (exp == 0), th)
        contrasts[f"all fraud: l=1 minus l=0 | {th}"] = contrast(exp == 1, exp == 0, th)
        for a, b in ((1, 2), (1, 3), (2, 3)):
            contrasts[f"l=1: {TYPES[a]} minus {TYPES[b]} | {th}"] = contrast((tt == a) & (exp == 1), (tt == b) & (exp == 1), th)
            contrasts[f"all: {TYPES[a]} minus {TYPES[b]} | {th}"] = contrast(tt == a, tt == b, th)
    part_c["contrasts_of_sensitivity"] = contrasts
    part_c["per_condition_over_partitions"] = summ
    part_c["purged_removed"] = C_describe([r["purged_removed"] for r in per_partition])
    part_c["purged_removed_fraud"] = C_describe([r["purged_removed_fraud"] for r in per_partition])
    part_c["fraud_test_observations"] = int(len(O))
    part_c["distinct_fraud_items"] = int(O["row"].nunique())
    part_c["mean_partitions_per_item"] = float(len(O) / O["row"].nunique())
    part_c["bootstrap"] = {"unit": "word12 lexical similarity cluster at 0.8 (all fraud test observations of the "
                                   "resampled cluster, over all partitions, enter together)",
                           "clusters": int(len(ucl)), "resamples": N_BOOT, "seed": BOOT_SEED}
    part_c["cross_check_r2_m1"] = {
        cond: {"partitions_compared": sum(1 for c, _, _ in r2_check if c == cond),
               "max_abs_ap_diff": max((d for c, d, _ in r2_check if c == cond), default=None),
               "same_n_train": sum(1 for c, _, same in r2_check if c == cond and same)}
        for cond in ("FULL", "PURGED")}

    meta = C.read_json(C.RESULTS_DIR / "naude_mapping.json")
    payload = {
        "label": "EXPLORATORY",
        "inputs": {"emscad_sha256": C.EXPECTED_SHA256, "naude_mapping": "results/naude_mapping.json",
                   "mapping_threshold_primary": meta["rule"]["primary_threshold"], "mapping_threshold_sensitivity": 0.7},
        "design": {"tau": TAU, "representation": "word12 full-corpus TF-IDF (similarity only)",
                   "partitions": seeds, "split": "common.split_random 70/15/15 (stratified, row level)",
                   "model": "TF-IDF word 1-2 gram (train rows only, min_df=2, sublinear) + LinearSVC(balanced, C=1, random_state=0)",
                   "conditions": {"FULL": "70% training pool",
                                  "PURGED": "FULL minus training rows with cosine >= 0.8 to any test row",
                                  "CONTROL": "FULL minus as many fraud and legitimate rows as PURGED removed, uniform within class, default_rng([seed,32,80,0])"},
                   "exposure_l": "test fraud item has a FULL-training neighbour (either class) with cosine >= 0.8",
                   "exposure_lf": "test fraud item has a FULL-training FRAUD neighbour with cosine >= 0.8",
                   "thresholds": {"default": "decision score > 0",
                                  "fpr1": "score > the floor(0.01 * n_legit)-th highest TEST legitimate score of the same model"}},
        "a_clusters": part_a,
        "b_near_duplicate_structure": part_b,
        "c_recall_type_x_exposure": part_c,
        "d_metadata": part_d,
    }
    path = C.ARTIFACTS_DIR / "naude" / "types_exposure.json"
    C.write_json(path, payload)
    print(json.dumps({k: {c: round(v[f"{c}_fpr1"]["recall"], 3) for c in CONDITIONS} if v["obs"] else None
                      for k, v in part_c["cells"].items()}, indent=1))


def C_describe(values) -> dict:
    v = np.asarray(values, float)
    return {"n": int(len(v)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "min": float(v.min()), "max": float(v.max())}


if __name__ == "__main__":
    main()
