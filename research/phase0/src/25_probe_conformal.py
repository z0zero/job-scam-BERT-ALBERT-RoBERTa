"""R3 probe 25: the attack-7.0 and attack-7.1 reviewers' conformal / quantile threshold probes.

Re-implemented from the surviving reviewer scripts ``adv/cp_check.py``
(attack 7.0) and ``pilot/scripts/p4_conformal.py`` (attack 7.1).  Model in
both: word12 TF-IDF fitted on training rows + LinearSVC (balanced, C=1); the
score is the decision function.  "Auto-clear" means score below a threshold
set on the fraud postings of a calibration set:

* conformal: the k-th smallest calibration fraud score with
  k = floor(alpha * (n_cal_fraud + 1)) (minus infinity if k = 0);
* naive quantile: ``np.quantile(calibration fraud scores, alpha)``.

The controlled quantity is the class-conditional miss rate
P(auto-clear | fraud) on the test set.

Part 7.0 (seeds 42/43/44): calibration = validation part of the same split;
random split, random split scored only on test rows without a training
neighbour at cosine >= 0.8 (full-corpus word12 TF-IDF, similarity only), and
cluster-disjoint split; alpha 0.05 and 0.10.

Part 7.1 (seeds 42..51): A random split; B cluster-disjoint split (calibration
on held-out clusters); C cluster-disjoint test with a calibration set drawn at
random from the training clusters (train and calibration share clusters);
alpha 0.01 / 0.05 / 0.10 / 0.20; review workload and subgroup miss rates
(employment type, logo).

Output: ``results/rp25_conformal.json``.  Checkpoints per seed in
``artifacts/reviewer_probes/25_conformal/``.  Runtime: about 6 minutes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import common as C
import rp_common as R

SEEDS_70 = (42, 43, 44)
SEEDS_71 = tuple(range(42, 52))
ALPHAS_71 = (0.01, 0.05, 0.10, 0.20)
PARAMS = dict(probe="25", seeds_70=SEEDS_70, seeds_71=SEEDS_71, alphas_71=ALPHAS_71, model="LinearSVC balanced C1 rs0",
              features="word12 train-only")


def scores(text, y, tr, others):
    v = C.classifier_vectoriser()
    m = R.svc(v.fit_transform(text[tr]), y[tr])
    return [m.decision_function(v.transform(text[o])) for o in others]


def cp_low(cal_fraud, alpha):
    s = np.sort(cal_fraud)
    k = int(np.floor(alpha * (len(s) + 1)))
    return -np.inf if k < 1 else s[k - 1]


def naive_low(cal_fraud, alpha):
    return np.quantile(cal_fraud, alpha)


def cp_high(cal_legit, beta):
    s = np.sort(cal_legit)[::-1]
    k = int(np.floor(beta * (len(s) + 1)))
    return np.inf if k < 1 else s[k - 1]


def part_70(seed, text, y, lab, X):
    rows = []
    for kind in ("random", "group"):
        tr, va, te = C.split_random(y, seed) if kind == "random" else C.split_group(lab, y, seed)
        sv, st = scores(text, y, tr, [va, te])
        conds = [(kind, np.ones(len(te), bool))]
        if kind == "random":
            conds.append(("random_cal_unseen_test_rows", C.max_similarity(X, te, tr) < 0.8))
        for alpha in (0.05, 0.10):
            t = cp_low(sv[y[va] == 1], alpha)
            for name, msk in conds:
                yt, s = y[te][msk], st[msk]
                clear = s < t
                rows.append(dict(seed=seed, cond=name, alpha=alpha, n_cal_fraud=int((y[va] == 1).sum()),
                                 n_test_fraud=int(yt.sum()), miss=float(clear[yt == 1].mean()),
                                 legit_not_cleared=float((~clear[yt == 0]).mean()), share_cleared=float(clear.mean()),
                                 fraud_rate_among_cleared=float(yt[clear].mean()) if clear.sum() else None,
                                 base_rate=float(yt.mean())))
    return rows


def part_71(seed, text, y, lab, et, logo):
    conds = {"A_random": C.split_random(y, seed)}
    gtr, gva, gte = C.split_group(lab, y, seed)
    conds["B_group"] = (gtr, gva, gte)
    pool = np.concatenate([gtr, gva])
    ptr, pca = train_test_split(pool, test_size=len(gva) / len(pool), stratify=y[pool], random_state=seed)
    conds["C_shift"] = (ptr, pca, gte)
    rows = []
    for name, (a, c, t) in conds.items():
        sc, st = scores(text, y, a, [c, t])
        yc, yt = y[c], y[t]
        for alpha in ALPHAS_71:
            for meth, fn in (("conformal", cp_low), ("naive_quantile", naive_low)):
                tl = fn(sc[yc == 1], alpha)
                th = cp_high(sc[yc == 0], 0.01)
                clear = st < tl
                flag = st > max(th, tl)
                r = dict(seed=seed, cond=name, alpha=alpha, method=meth, n_cal_fraud=int((yc == 1).sum()),
                         n_cal_fraud_clusters=int(len(set(lab[c][yc == 1]))), n_test=int(len(t)), n_test_fraud=int(yt.sum()),
                         fnr=float(clear[yt == 1].mean()), auto_clear_frac=float(clear.mean()),
                         not_cleared_frac=float((~clear).mean()),
                         FOR=float(yt[clear].mean()) if clear.sum() else 0.0,
                         review_frac_3way=float((~clear & ~flag).mean()), flag_frac=float(flag.mean()))
                if meth == "conformal" and alpha in (0.05, 0.10):
                    for gname, gm in (("Contract", et[t] == "Contract"), ("Part-time", et[t] == "Part-time"),
                                      ("Full-time", et[t] == "Full-time"), ("et_missing", et[t] == "MISSING"),
                                      ("no_logo", logo[t] == 0), ("logo", logo[t] == 1)):
                        f = gm & (yt == 1)
                        r[f"fnr_{gname}"] = float(clear[f].mean()) if f.sum() else None
                        r[f"nfraud_{gname}"] = int(f.sum())
                        r[f"ncleared_{gname}"] = int((clear & f).sum())
                rows.append(r)
    return rows


def main() -> None:
    frame, text, y = R.dataset()
    lab = R.clusters(0.8)
    X, _ = R.full_corpus_tfidf()
    et = frame["employment_type"].fillna("MISSING").values
    logo = frame["has_company_logo"].values
    ck = R.Checkpoint("25_conformal", PARAMS)
    rows70, rows71 = [], []
    for seed in SEEDS_70:
        r = ck.get(f"p70_{seed}")
        if r is None:
            r = part_70(seed, text, y, lab, X)
            ck.put(f"p70_{seed}", r)
            R.log("7.0", seed)
        rows70 += r
    for seed in SEEDS_71:
        r = ck.get(f"p71_{seed}")
        if r is None:
            r = part_71(seed, text, y, lab, et, logo)
            ck.put(f"p71_{seed}", r)
            R.log("7.1", seed)
        rows71 += r

    d70 = pd.DataFrame(rows70)
    s70 = {}
    for (cond, alpha), g in d70.groupby(["cond", "alpha"]):
        s70[f"{cond}|{alpha}"] = {c: R.describe(g[c]) for c in ("miss", "legit_not_cleared", "share_cleared",
                                                                "fraud_rate_among_cleared", "n_test_fraud", "base_rate")}
    d71 = pd.DataFrame(rows71)
    s71 = {}
    for (cond, alpha, meth), g in d71.groupby(["cond", "alpha", "method"]):
        key = f"{cond}|{alpha}|{meth}"
        s71[key] = {c: R.describe(g[c]) for c in ("n_cal_fraud", "n_cal_fraud_clusters", "n_test_fraud", "fnr",
                                                  "auto_clear_frac", "not_cleared_frac", "FOR", "review_frac_3way")}
        s71[key]["share_of_seeds_fnr_above_alpha"] = float((g.fnr > alpha).mean())
        if meth == "conformal" and alpha in (0.05, 0.10):
            for gname in ("Contract", "Part-time", "Full-time", "et_missing", "no_logo", "logo"):
                s71[key][f"pooled_{gname}"] = dict(cleared=int(g[f"ncleared_{gname}"].sum()),
                                                   fraud=int(g[f"nfraud_{gname}"].sum()),
                                                   mean_fnr=float(g[f"fnr_{gname}"].dropna().mean()))
    R.write_result("rp25_conformal.json", dict(params=PARAMS, part_70_rows=rows70, part_70=s70, part_71=s71,
                                               part_71_rows=rows71))
    for k, v in s71.items():
        if k.endswith("conformal"):
            R.log(k, round(v["fnr"]["mean"], 3), round(v["fnr"]["sd"], 3), round(v["auto_clear_frac"]["mean"], 3))


if __name__ == "__main__":
    main()
