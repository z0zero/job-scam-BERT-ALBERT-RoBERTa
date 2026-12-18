"""R3 probe 22: the attack-3.1 reviewer's "fixed test set, purged train, size-matched control".

This is the reviewer's SIMPLER version, implemented independently of the
controlled experiment R2 (``src/10_*``, not read here) so that the two can be
cross-checked later.

Definition recovered from the surviving reviewer output (``a2.json``: 10 seeds,
12,516 training rows, 130 test fraud) and confirmed by matching its seed-0
FULL scores exactly:

* for split seed s in 0..9: test = stratified 15% of all rows
  (``train_test_split(test_size=0.15, stratify=y, random_state=s)``); of the
  rest, a stratified 15/85 share is set aside as validation (unused), the
  remaining 12,516 rows are FULL training data;
* PURGED(t): remove from FULL training every row whose word12 lexical
  similarity cluster at cosine threshold t (single linkage, full-corpus TF-IDF)
  contains at least one test row; t in {0.6, 0.8, 0.9};
* CONTROL(t): remove from FULL training, at random, the same number of
  legitimate and of fraudulent rows as PURGED(t) removed (the reviewer's draw
  was not recorded; here ``RandomState(1000 + s)``, legit first, then fraud);
* model: TF-IDF word 1-2 grams fitted on the training rows only + LinearSVC
  (balanced, C=1), threshold 0; PR-AUC from the decision function;
* "uniq" metrics: test rows deduplicated to the first row of each 0.8 cluster.

Because the reviewer's CONTROL draw is unknown, four further CONTROL draws per
seed and threshold (``RandomState(1000 + 100000*k + s)``, k = 1..4) are run;
the spread of the 10-seed means over the five draws shows how much of any
difference from the reviewer's CONTROL numbers is draw-to-draw variation.

The quantity the reviewer called "leakage-attributable drop" is
CONTROL(t) - PURGED(t), paired by seed.  Here it is called the sensitivity to
near-duplicate removal; nothing in this design shows memorisation.

Output: ``results/rp22_purge.json``.  Checkpoints: one file per seed in
``artifacts/reviewer_probes/22_purge/<key>/``.  Runtime: about 25 minutes for the
main design plus about 40 minutes for the extra CONTROL draws, one process.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import common as C
import rp_common as R

SEEDS = list(range(10))
THRESHOLDS = (0.6, 0.8, 0.9)
PARAMS = dict(probe="22_purge", seeds=SEEDS, thresholds=THRESHOLDS, split="test-first 15%, val 15/85 of rest",
              vectoriser="word12 train-only min_df2 sublinear", model="LinearSVC balanced C1 rs0", control_rng="RandomState(1000+seed)")
CONTROL_DRAWS = (1, 2, 3, 4)
PARAMS_DRAWS = dict(PARAMS, probe="22_purge_control_draws", draws=CONTROL_DRAWS, control_rng="RandomState(1000+100000*k+seed)")


def split_test_first(y, seed):
    idx = np.arange(len(y))
    rest, te = train_test_split(idx, test_size=0.15, stratify=y, random_state=seed)
    tr, va = train_test_split(rest, test_size=0.15 / 0.85, stratify=y[rest], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)


def fit_score(text, y, tr, te, uniq):
    vec = C.classifier_vectoriser()
    model = R.svc(vec.fit_transform(text[tr]), y[tr])
    s = model.decision_function(vec.transform(text[te]))
    out = R.metrics_at0(y[te], s)
    u = R.metrics_at0(y[te][uniq], s[uniq])
    out.update({f"{k}_uniq": v for k, v in u.items()})
    out.update(n_train=int(len(tr)), n_train_fraud=int(y[tr].sum()), nfraud_uniq=int(y[te][uniq].sum()))
    return out


def control_rows(tr, y, purge, rng):
    removed_l = int((purge & (y[tr] == 0)).sum())
    removed_f = int((purge & (y[tr] == 1)).sum())
    drop_l = rng.choice(tr[y[tr] == 0], removed_l, replace=False)
    drop_f = rng.choice(tr[y[tr] == 1], removed_f, replace=False)
    return np.setdiff1d(tr, np.concatenate([drop_l, drop_f]))


def run_draw(seed, k, text, y, labels):
    """Extra CONTROL draw k for one seed: CONTROL(t) for every threshold, metrics only."""
    tr, va, te = split_test_first(y, seed)
    _, first = np.unique(labels[0.8][te], return_index=True)
    uniq = np.zeros(len(te), bool)
    uniq[first] = True
    out = {}
    for t in THRESHOLDS:
        purge = np.isin(labels[t][tr], np.unique(labels[t][te]))
        ctrl = control_rows(tr, y, purge, np.random.RandomState(1000 + 100000 * k + seed))
        out[f"control_{t}"] = fit_score(text, y, ctrl, te, uniq)
    return out


def run_seed(seed, text, y, labels):
    tr, va, te = split_test_first(y, seed)
    l80 = labels[0.8]
    _, first = np.unique(l80[te], return_index=True)
    uniq = np.zeros(len(te), bool)
    uniq[first] = True
    res = dict(seed=seed, n_test=int(len(te)), test_fraud=int(y[te].sum()),
               test_fraud_clusters=int(len(set(l80[te][y[te] == 1]))))
    res["full"] = fit_score(text, y, tr, te, uniq)
    for t in THRESHOLDS:
        lab = labels[t]
        purge = np.isin(lab[tr], np.unique(lab[te]))
        keep = tr[~purge]
        removed_l = int((purge & (y[tr] == 0)).sum())
        removed_f = int((purge & (y[tr] == 1)).sum())
        res[f"purged_{t}"] = fit_score(text, y, keep, te, uniq)
        res[f"purged_{t}"].update(removed=int(purge.sum()), removed_fraud=removed_f)
        ctrl = control_rows(tr, y, purge, np.random.RandomState(1000 + seed))
        res[f"control_{t}"] = fit_score(text, y, ctrl, te, uniq)
    return res


def main() -> None:
    _, text, y = R.dataset()
    labels = {t: R.clusters(t) for t in THRESHOLDS}
    ck = R.Checkpoint("22_purge", PARAMS)
    rows = []
    for seed in SEEDS:
        res = ck.get(f"seed{seed}")
        if res is None:
            res = run_seed(seed, text, y, labels)
            ck.put(f"seed{seed}", res)
            R.log("seed", seed, {k: round(v["f1"], 3) for k, v in res.items() if isinstance(v, dict)})
        rows.append(res)

    summary = {"conditions": {}, "paired": {}}
    conds = ["full"] + [f"{p}_{t}" for t in THRESHOLDS for p in ("purged", "control")]
    for c in conds:
        summary["conditions"][c] = {m: R.describe([r[c][m] for r in rows])
                                    for m in ("f1", "prec", "rec", "prauc", "f1_uniq", "prauc_uniq", "rec_uniq", "n_train_fraud")}
    for t in THRESHOLDS:
        for m in ("f1", "prauc", "f1_uniq", "prauc_uniq"):
            summary["paired"][f"control_minus_purged_{t}_{m}"] = R.paired_bootstrap(
                [r[f"control_{t}"][m] - r[f"purged_{t}"][m] for r in rows])
            summary["paired"][f"full_minus_purged_{t}_{m}"] = R.paired_bootstrap(
                [r["full"][m] - r[f"purged_{t}"][m] for r in rows])
            summary["paired"][f"full_minus_control_{t}_{m}"] = R.paired_bootstrap(
                [r["full"][m] - r[f"control_{t}"][m] for r in rows])
        raw = np.mean([r["full"]["f1"] - r[f"purged_{t}"]["f1"] for r in rows])
        size = np.mean([r["full"]["f1"] - r[f"control_{t}"]["f1"] for r in rows])
        summary["paired"][f"share_of_raw_f1_drop_from_size_{t}"] = float(size / raw)
    summary["test_fraud_clusters"] = R.describe([r["test_fraud_clusters"] for r in rows])

    ck_d = R.Checkpoint("22_purge_control_draws", PARAMS_DRAWS)
    draws = {0: [{f"control_{t}": r[f"control_{t}"] for t in THRESHOLDS} for r in rows]}
    for k in CONTROL_DRAWS:
        draws[k] = []
        for seed in SEEDS:
            d = ck_d.get(f"seed{seed}_draw{k}")
            if d is None:
                d = run_draw(seed, k, text, y, labels)
                ck_d.put(f"seed{seed}_draw{k}", d)
                R.log("control draw", k, "seed", seed, {c: round(v["f1"], 3) for c, v in d.items()})
            draws[k].append(d)
    cd = {}
    for t in THRESHOLDS:
        for m in ("f1", "prauc"):
            ctrl_means = [float(np.mean([d[f"control_{t}"][m] for d in draws[k]])) for k in sorted(draws)]
            ctrl_sds = [float(np.std([d[f"control_{t}"][m] for d in draws[k]], ddof=1)) for k in sorted(draws)]
            drop_means = [float(np.mean([d[f"control_{t}"][m] - r[f"purged_{t}"][m] for d, r in zip(draws[k], rows)]))
                          for k in sorted(draws)]
            drop_sds = [float(np.std([d[f"control_{t}"][m] - r[f"purged_{t}"][m] for d, r in zip(draws[k], rows)], ddof=1))
                        for k in sorted(draws)]
            within = [float(np.std([draws[k][i][f"control_{t}"][m] for k in sorted(draws)], ddof=1)) for i in range(len(rows))]
            cd[f"{t}_{m}"] = dict(draws=sorted(draws), control_mean_by_draw=ctrl_means, control_sd_by_draw=ctrl_sds,
                                  drop_mean_by_draw=drop_means, drop_sd_by_draw=drop_sds,
                                  control_mean_range=[min(ctrl_means), max(ctrl_means)],
                                  control_sd_range=[min(ctrl_sds), max(ctrl_sds)],
                                  drop_mean_range=[min(drop_means), max(drop_means)],
                                  drop_sd_range=[min(drop_sds), max(drop_sds)],
                                  within_seed_sd_across_draws_mean=float(np.mean(within)))
        raws = np.mean([r["full"]["f1"] - r[f"purged_{t}"]["f1"] for r in rows])
        shares = [float(np.mean([r["full"]["f1"] - d[f"control_{t}"]["f1"] for d, r in zip(draws[k], rows)]) / raws)
                  for k in sorted(draws)]
        cd[f"{t}_share_of_raw_f1_drop_from_size"] = dict(by_draw=shares, range=[min(shares), max(shares)])
    summary["control_draws"] = cd
    R.write_result("rp22_purge.json", dict(params=PARAMS, params_draws=PARAMS_DRAWS, per_seed=rows, summary=summary))
    for t in THRESHOLDS:
        p = summary["paired"][f"control_minus_purged_{t}_f1"]
        R.log(f"t={t}: control - purged F1 {p['mean']:.3f} +/- {p['sd']:.3f}")


if __name__ == "__main__":
    main()
