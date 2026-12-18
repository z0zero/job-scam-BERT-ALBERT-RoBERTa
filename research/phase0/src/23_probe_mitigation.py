"""R3 probe 23: the attack-2.1 reviewer's mitigation arms and random-vs-grouped runs.

Two parts, re-implemented from the surviving reviewer scripts
(``scratchpad/adv_tmg/tmg_a.py`` = ``adv/scripts/a1_arms.py``, and
``tmg_b.py``); definitions are kept, only the solver seed is added.

Part A (30 cluster-disjoint splits, seeds 0..29, ``common.split_group`` on the
word12 0.8 clusters).  Features: word12 TF-IDF fitted on the FULL corpus (the
reviewer's choice, stated by them as a transductive caveat).  LinearSVC
(balanced, C=1), threshold 0.  Arms, each compared with A0 paired by split:

* A0 baseline; A1 one posting per cluster (first row of each training cluster);
* A2 cluster-balanced sample weights 1/size; A2b 1/sqrt(size);
* A3 keep only features present in >= 3 deduplicated training rows;
* A3b drop features with positive A0 weight present in < 3 training fraud clusters;
* A4 (seeds 0..9) payload augmentation: 600 legitimate training postings with
  one payload sentence appended (families fee / messaging / easy money,
  sentence variants 0-1) relabelled fraud.  Probe on 300 test legitimate
  postings: share flagged after appending a training-string sentence (variant
  0), a held-out paraphrase (variant 2), the held-out family (bank, variants 0
  and 2), and two benign warnings.

Part B (20 seeds 0..19, random split and cluster-disjoint split).  Features:
word12 TF-IDF fitted on training rows only.  F1 at threshold 0, F1 at the
validation-tuned threshold (best F1 on validation), oracle F1, PR-AUC, recall
at precision 0.9; the same for a model trained on one posting per cluster.

Output: ``results/rp23_mitigation.json``.  Checkpoints per seed in
``artifacts/reviewer_probes/23_mitigation_{a,b}/``.  Runtime: about 20 minutes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import f1_score, precision_recall_curve

import common as C
import rp_common as R

SEEDS_A = list(range(30))
SEEDS_A4 = list(range(10))
SEEDS_B = list(range(20))

PAY = {
    "fee": ["to secure your position you must pay a registration and training fee of $50 before your start date.",
            "a refundable deposit of $75 for your uniform and starter kit is required before onboarding.",
            "selected candidates are asked to purchase the training materials for $40 in advance."],
    "messaging": ["to apply, do not use this site; contact our hiring manager directly on whatsapp or telegram to continue the interview.",
                  "interviews are held only by text chat, add our recruiter on telegram to get started.",
                  "message the hr team on whatsapp with your full name to receive the offer letter."],
    "bank": ["please send your bank account details and a copy of your id so we can set up direct deposit before the interview.",
             "email a photo of your passport and your account number to complete the application.",
             "we need your social security number and online banking login to verify your identity before hiring."],
    "easy": ["earn $500 per day working from home, no experience required, start immediately, wire transfer payments weekly.",
             "make thousands every week from your phone, no skills or interview needed, get paid daily.",
             "guaranteed income of $3000 a week for two hours of simple tasks a day, anyone can do it."],
}
BENIGN = ["we will never ask you to pay a fee, share bank account details or contact us on whatsapp or telegram; report any such request.",
          "note: legitimate recruiters from our company do not request payment, deposits, passport photos or banking logins at any stage."]

PARAMS_A = dict(probe="23a", seeds=SEEDS_A, seeds_a4=SEEDS_A4, features="word12 full-corpus", model="LinearSVC balanced C1 rs0",
                pay=PAY, benign=BENIGN, a4_rng="RandomState(seed)")
PARAMS_B = dict(probe="23b", seeds=SEEDS_B, features="word12 train-only", model="LinearSVC balanced C1 rs0",
                threshold="best F1 on validation (precision_recall_curve)")


def ev(s, yt):
    m = R.metrics_at0(yt, s)
    return {k: m[k] for k in ("f1", "prec", "rec", "prauc")}


def part_a_seed(seed, X, vec, text, y, lab):
    tr, va, te = C.split_group(lab, y, seed)
    yt, Xte = y[te], X[te]
    r = dict(seed=seed, n_te=int(len(te)), fraud_te=int(yt.sum()), fraud_tr=int(y[tr].sum()),
             fraud_clusters_tr=int(len(set(lab[tr][y[tr] == 1]))))
    m0 = R.svc(X[tr], y[tr])
    r["A0"] = ev(m0.decision_function(Xte), yt)
    _, first = np.unique(lab[tr], return_index=True)
    tr1 = tr[first]
    r["n_tr_dedup"], r["fraud_tr_dedup"] = int(len(tr1)), int(y[tr1].sum())
    r["A1"] = ev(R.svc(X[tr1], y[tr1]).decision_function(Xte), yt)
    cnt = pd.Series(lab[tr]).map(pd.Series(lab[tr]).value_counts()).values
    r["A2"] = ev(R.svc(X[tr], y[tr], sample_weight=1.0 / cnt).decision_function(Xte), yt)
    r["A2b"] = ev(R.svc(X[tr], y[tr], sample_weight=1.0 / np.sqrt(cnt)).decision_function(Xte), yt)
    keep = np.asarray((X[tr1] > 0).sum(axis=0)).ravel() >= 3
    r["A3"] = ev(R.svc(X[tr][:, keep], y[tr]).decision_function(Xte[:, keep]), yt)
    r["A3_features_kept"] = int(keep.sum())
    frc = tr[y[tr] == 1]
    _, ff = np.unique(lab[frc], return_index=True)
    fcl = np.asarray((X[frc[ff]] > 0).sum(axis=0)).ravel()
    drop = (m0.coef_.ravel() > 0) & (fcl < 3)
    r["A3b"] = ev(R.svc(X[tr][:, ~drop], y[tr]).decision_function(Xte[:, ~drop]), yt)
    r["A3b_features_dropped"] = int(drop.sum())
    if seed in SEEDS_A4:
        rng = np.random.RandomState(seed)
        leg = tr[y[tr] == 0]
        pick = rng.choice(leg, 600, replace=False)
        fam_in = ["fee", "messaging", "easy"]
        aug = [text[i] + " " + PAY[fam_in[j % 3]][rng.randint(2)] for j, i in enumerate(pick)]
        Xtr4 = sp.vstack([X[tr], vec.transform(aug)]).tocsr()
        y4 = np.r_[y[tr], np.ones(len(aug), int)]
        m4 = R.svc(Xtr4, y4)
        r["A4"] = ev(m4.decision_function(Xte), yt)
        samp = rng.choice(te[yt == 0], 300, replace=False)
        probe = {}
        for name, mm in (("base", m0), ("cad", m4)):
            probe[f"{name}_fp_clean"] = float((mm.decision_function(X[samp]) > 0).mean())
            for fam in PAY:
                for vi, tag in ((0, "seenstr"), (2, "heldout_paraphrase")):
                    sx = mm.decision_function(vec.transform([text[i] + " " + PAY[fam][vi] for i in samp]))
                    probe[f"{name}_{fam}_{tag}"] = float((sx > 0).mean())
            for bi, bt in enumerate(BENIGN):
                sx = mm.decision_function(vec.transform([text[i] + " " + bt for i in samp]))
                probe[f"{name}_benign{bi}_fp"] = float((sx > 0).mean())
        r["A4_probe"] = probe
    return r


def best_thr(s, yy):
    p, rc, t = precision_recall_curve(yy, s)
    f = 2 * p * rc / np.maximum(p + rc, 1e-12)
    return t[min(int(np.argmax(f[:-1])), len(t) - 1)]


def rec_at_prec(s, yy, P=0.9):
    p, rc, _ = precision_recall_curve(yy, s)
    ok = p[:-1] >= P
    return float(rc[:-1][ok].max()) if ok.any() else 0.0


def part_b_seed(seed, text, y, lab):
    out = {}
    for kind in ("random", "group"):
        tr, va, te = C.split_random(y, seed) if kind == "random" else C.split_group(lab, y, seed)
        res = dict(fraud_te=int(y[te].sum()))
        for tag, rows in (("", tr), ("dd_", tr[np.unique(lab[tr], return_index=True)[1]])):
            v = C.classifier_vectoriser()
            m = R.svc(v.fit_transform(text[rows]), y[rows])
            sv, st = m.decision_function(v.transform(text[va])), m.decision_function(v.transform(text[te]))
            th = best_thr(sv, y[va])
            res.update({f"{tag}f1_thr0": float(f1_score(y[te], st > 0)), f"{tag}f1_valthr": float(f1_score(y[te], st >= th)),
                        f"{tag}prauc": R.metrics_at0(y[te], st)["prauc"], f"{tag}rec_at_p90": rec_at_prec(st, y[te])})
            if not tag:
                res.update(f1_oracle=float(f1_score(y[te], st >= best_thr(st, y[te]))), thr=float(th))
        out[kind] = res
    return out


def main() -> None:
    _, text, y = R.dataset()
    lab = R.clusters(0.8)
    X, vec = R.full_corpus_tfidf()

    ck = R.Checkpoint("23_mitigation_a", PARAMS_A)
    rows_a = []
    for seed in SEEDS_A:
        r = ck.get(f"seed{seed}")
        if r is None:
            r = part_a_seed(seed, X, vec, text, y, lab)
            ck.put(f"seed{seed}", r)
            R.log("A", seed, {k: round(v["f1"], 3) for k, v in r.items() if isinstance(v, dict) and "f1" in v})
        rows_a.append(r)

    ck_b = R.Checkpoint("23_mitigation_b", PARAMS_B)
    rows_b = []
    for seed in SEEDS_B:
        r = ck_b.get(f"seed{seed}")
        if r is None:
            r = part_b_seed(seed, text, y, lab)
            ck_b.put(f"seed{seed}", r)
            R.log("B", seed, {k: round(v["f1_thr0"], 3) for k, v in r.items()})
        rows_b.append(dict(seed=seed, **r))

    sa = {"A0": {m: R.describe([r["A0"][m] for r in rows_a]) for m in ("f1", "prec", "rec", "prauc")},
          "A0_first20": {m: R.describe([r["A0"][m] for r in rows_a[:20]]) for m in ("f1", "prauc")}}
    for arm in ("A1", "A2", "A2b", "A3", "A3b", "A4"):
        sub = [r for r in rows_a if arm in r]
        for m in ("f1", "prec", "rec", "prauc"):
            sa[f"{arm}_{m}"] = dict(mean_arm=float(np.mean([r[arm][m] for r in sub])),
                                    **R.paired_bootstrap([r[arm][m] - r["A0"][m] for r in sub]))
    sa["meta"] = {k: R.describe([r[k] for r in rows_a]) for k in
                  ("n_te", "fraud_te", "fraud_tr", "fraud_clusters_tr", "n_tr_dedup", "fraud_tr_dedup",
                   "A3_features_kept", "A3b_features_dropped")}
    probes = [r["A4_probe"] for r in rows_a if "A4_probe" in r]
    sa["A4_probe_mean"] = {k: float(np.mean([p[k] for p in probes])) for k in probes[0]}
    sa["A4_probe_range"] = {k: [float(np.min([p[k] for p in probes])), float(np.max([p[k] for p in probes]))] for k in probes[0]}

    sb = {}
    for kind in ("random", "group"):
        cols = [c for c in rows_b[0][kind]]
        sb[kind] = {c: R.describe([r[kind][c] for r in rows_b]) for c in cols}
    for a, b in (("dd_f1_valthr", "f1_valthr"), ("dd_prauc", "prauc"), ("dd_rec_at_p90", "rec_at_p90"), ("dd_f1_thr0", "f1_thr0")):
        sb[f"group_paired_{a}_minus_{b}"] = R.paired_bootstrap([r["group"][a] - r["group"][b] for r in rows_b])
    for c in ("f1_thr0", "f1_valthr", "prauc", "rec_at_p90"):
        sb[f"gap_random_minus_group_{c}"] = float(sb["random"][c]["mean"] - sb["group"][c]["mean"])
    sb["vocab_effect_group_f1_thr0_trainonly_minus_fullcorpus_seeds0_19"] = float(
        sb["group"]["f1_thr0"]["mean"] - sa["A0_first20"]["f1"]["mean"])

    R.write_result("rp23_mitigation.json", dict(params_a=PARAMS_A, params_b=PARAMS_B, part_a_per_seed=rows_a,
                                                part_b_per_seed=rows_b, part_a=sa, part_b=sb))
    R.log({k: round(v["mean"], 4) for k, v in sa.items() if isinstance(v, dict) and "mean" in v})


if __name__ == "__main__":
    main()
