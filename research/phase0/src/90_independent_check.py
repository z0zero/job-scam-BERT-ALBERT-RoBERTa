"""R4 - independent minimal re-implementation of the R2 primary contrast (does NOT import src/).

    python src/90_independent_check.py            # 10 partitions (task B), resumes from artifacts/replication/
    python src/90_independent_check.py --k 30     # all 30 R2 partitions (run_all.sh; about 45 minutes)

Written by the R4 replicator from the plan text only (results/controlled_experiment_plan.md),
not from the R2 code.  Per partition p (split seed 42 + p, stratified 70/15/15 as in the plan):
FULL, PURGED(0.8) (pool rows with full-corpus word 1-2 gram TF-IDF cosine >= 0.8 to any TEST row
removed), CONTROL-R(0.8) (same per-class counts removed at random; 5 draws, own seeds) and one
extra condition the plan does not have, NEXT-NEAREST(0.8): the same per-class counts removed
from the pool rows that are NOT test neighbours at 0.8 but are the most similar to TEST among
those (highest max cosine < 0.8).  NEXT-NEAREST asks whether the effect is specific to
near-duplicates or appears whenever the most TEST-similar training rows are removed.
Classifier: TfidfVectorizer(1-2, min_df=2, sublinear_tf) fitted per condition on its training
rows + LinearSVC(balanced, C=1, random_state=0).  Recall at FPR 1% is computed from roc_curve
(largest TPR with FPR <= 0.01), a different route from R2's, and also split by exposure (TEST
fraud items with / without a FULL-pool row at cosine >= 0.8, same threshold).  For partitions 0-2 the R2
condition files (artifacts/r2/conditions/part_<seed>.npz, read as data) are checked against
this script's own splits, purge sets and counts.  Output: results/replication_independent.json
"""
import argparse, hashlib, json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

HERE = Path(__file__).resolve().parents[1]
CSV = HERE / "data" / "fake_job_postings.csv"
SHA = "59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60"
CKPT = HERE / "artifacts" / "replication"
OUT = HERE / "results" / "replication_independent.json"
FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
TAU = np.float32(0.8)


def load():
    if hashlib.sha256(CSV.read_bytes()).hexdigest() != SHA:
        sys.exit("dataset checksum mismatch")
    df = pd.read_csv(CSV)
    raw = df[FIELDS].fillna("").astype(str).agg(" ".join, axis=1)
    text = np.array([re.sub(r"\s+", " ", t.lower()).strip() for t in raw], dtype=object)
    return text, df["fraudulent"].to_numpy()


def split(y, seed):
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.3, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)


def rec_at_fpr(y, s, q=0.01):
    """(recall, threshold): largest TPR with FPR <= q, predicting fraud when score >= threshold."""
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    ok = np.flatnonzero(fpr <= q + 1e-12)
    best = ok[np.argmax(tpr[ok])]
    return float(tpr[best]), float(thr[best])


def fit_eval(text, y, train, test, exposed):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xtr = vec.fit_transform(text[train])
    clf = LinearSVC(class_weight="balanced", C=1.0, random_state=0).fit(Xtr, y[train])
    s = clf.decision_function(vec.transform(text[test]))
    rec, t = rec_at_fpr(y[test], s)
    fr = y[test] == 1
    return dict(ap=float(average_precision_score(y[test], s)), rec_fpr1=rec,
                rec_fpr1_exposed=float((s[fr & exposed] >= t).mean()),
                rec_fpr1_unexposed=float((s[fr & ~exposed] >= t).mean()))


def conditions(seed, y, S, pool):
    """S: dense (len(pool) x n_test) float32 cosine of pool rows to TEST rows."""
    mx = S.max(axis=1)
    nb = mx >= TAU
    conds = {"FULL": pool, "PURGED": pool[~nb]}
    counts = {c: int((nb & (y[pool] == c)).sum()) for c in (0, 1)}
    rng = np.random.default_rng(10_000 + seed)        # own seeds, unrelated to R2's
    for d in range(5):
        drop = np.concatenate([rng.choice(pool[y[pool] == c], counts[c], replace=False) for c in (0, 1)])
        conds[f"CONTROL-R#{d}"] = np.setdiff1d(pool, drop)
    drop = []
    for c in (0, 1):
        cand = np.flatnonzero(~nb & (y[pool] == c))
        drop.append(pool[cand[np.argsort(-mx[cand], kind="stable")[:counts[c]]]])
    conds["NEXT-NEAREST"] = np.setdiff1d(pool, np.concatenate(drop))
    nn_band = [float(mx[np.isin(pool, d)].min()) for d in drop]
    return conds, counts, nb, mx, nn_band


def verify_r2(seed, y, pool, val, test, conds, S, counts):
    """Check the R2 condition file of this partition against our own construction."""
    path = HERE / "artifacts" / "r2" / "conditions" / f"part_{seed}.npz"
    if not path.exists():
        return {"available": False}
    z = np.load(path)
    rows = {k: z[f"cond::{k}"] for k in [str(k) for k in z["keys"]]}
    pos = {r: i for i, r in enumerate(pool)}
    out = {"available": True, "same_pool_val_test": bool(np.array_equal(z["pool"], pool) and
                                                        np.array_equal(z["val"], val) and np.array_equal(z["test"], test)),
           "purged_identical_to_ours": bool(np.array_equal(rows["PURGED@0.8"], conds["PURGED"]))}
    p = rows["PURGED@0.8"]
    out["r2_purged_max_cos_to_test"] = float(S[[pos[r] for r in p]].max())
    out["r2_purged_rows_ge_0.8"] = int((S[[pos[r] for r in p]].max(axis=1) >= TAU).sum())
    out["r2_purged_n_by_class"] = [int((y[p] == 1).sum()), int((y[p] == 0).sum())]
    ok, overlap = True, 0
    for k, r in rows.items():
        overlap += int(np.isin(r, np.concatenate([val, test])).sum())
        if k.startswith("CONTROL-R@0.8#") or k.startswith("CONTROL-N@0.8#") or k.startswith("CONTROL-M@0.8#"):
            ok &= [int((y[r] == 1).sum()), int((y[r] == 0).sum())] == out["r2_purged_n_by_class"]
    out["r2_controls_at_0.8_match_purged_counts"] = bool(ok)
    out["r2_any_test_or_val_row_in_any_training_set"] = overlap
    draws = [rows[f"CONTROL-R@0.8#{d}"] for d in range(5)]
    out["r2_control_r_draws_distinct"] = len({hash(d.tobytes()) for d in draws}) == 5
    out["r2_control_r_mean_rows_shared_with_purged"] = float(np.mean([np.isin(d, p).mean() for d in draws]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    k = ap.parse_args().k
    text, y = load()
    Xs = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32).fit_transform(text)
    CKPT.mkdir(parents=True, exist_ok=True)
    per = []
    for seed in range(42, 42 + k):
        ck = CKPT / f"part_{seed}.json"
        if ck.exists():
            per.append(json.loads(ck.read_text()))
            continue
        pool, val, test = split(y, seed)
        S = (Xs[pool] @ Xs[test].T).toarray()
        conds, counts, nb, mx, band = conditions(seed, y, S, pool)
        rec = dict(seed=seed, removed_by_class={"legit": counts[0], "fraud": counts[1]},
                   next_nearest_min_cos={"legit": band[0], "fraud": band[1]},
                   n_train={k2: [int((y[v] == 1).sum()), int((y[v] == 0).sum())] for k2, v in conds.items()})
        if seed < 45:
            rec["verify_r2"] = verify_r2(seed, y, pool, val, test, conds, S, counts)
            X64 = Xs.astype(np.float64)
            S64 = (X64[pool] @ X64[test].T).toarray().max(axis=1)
            rec["float64_purge_set_differs_by"] = int(((S64 >= 0.8) != nb).sum())
        exposed = S.max(axis=0) >= TAU          # TEST item has a FULL-pool row with cosine >= 0.8
        rec["n_test_fraud_exposed"] = int((exposed & (y[test] == 1)).sum())
        rec["metrics"] = {name: fit_eval(text, y, rows, test, exposed) for name, rows in conds.items()}
        ck.write_text(json.dumps(rec, indent=1))
        per.append(rec)
        print(seed, {n: round(m["ap"], 4) for n, m in rec["metrics"].items()}, flush=True)
    summary = {}
    for metric in ("ap", "rec_fpr1", "rec_fpr1_exposed", "rec_fpr1_unexposed"):
        f = np.array([r["metrics"]["FULL"][metric] for r in per])
        p = np.array([r["metrics"]["PURGED"][metric] for r in per])
        c = np.array([np.mean([r["metrics"][f"CONTROL-R#{d}"][metric] for d in range(5)]) for r in per])
        n = np.array([r["metrics"]["NEXT-NEAREST"][metric] for r in per])
        summary[metric] = {name: dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), share_gt0=float((v > 0).mean()))
                           for name, v in (("delta_total", f - p), ("delta_size", f - c), ("delta_leak_R", c - p),
                                           ("delta_next_nearest", f - n), ("purged_minus_next_nearest", n - p),
                                           ("FULL", f), ("PURGED", p), ("CONTROL-R", c), ("NEXT-NEAREST", n))}
    payload = dict(script="src/90_independent_check.py", k=len(per), seeds=[r["seed"] for r in per],
                   summary=summary, partitions=per)
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
