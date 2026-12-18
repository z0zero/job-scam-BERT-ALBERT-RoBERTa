"""Phase 0 (gate G0) - simulation-based power / precision analysis for the revised design.

    python src/40_power_sim.py        # about 4 minutes on one CPU; writes results/power_sim.{json,md}

No model is trained and no label of any kind is created.  Human evidence labels in parts C-E are
SIMULATED: nothing here estimates how many EMSCAD postings carry human-observable textual evidence.

Inputs (all produced earlier by the harness; the script stops if one is missing):
  data/fake_job_postings.csv                via common.load_dataset (size and sha256 checked)
  artifacts/r2/clusters_word12_t80.npy      lexical similarity clusters (word 1-2 gram cosine >= 0.8), step 10
  artifacts/r2/exact_groups.npy             identical-normalised-text groups, step 10
  artifacts/r2/conditions/part_<seed>.npz   pool / TEST rows and training rows of each condition, step 12
  artifacts/r2/runs/M1/<seed>/*.npz         saved TEST scores of M1 (TF-IDF + LinearSVC), step 13:
                                            FULL, PURGED@0.8 and CONTROL-R@0.8 draws 0-4
  results/replication_independent.json      per-partition metrics incl. NEXT-NEAREST, step 90

Parts (section numbers of results/power_sim.md):
  A  real structure used by the simulations: chaining diagnostics of the lexical similarity clusters,
     training similarity of TEST fraud items, recall at FPR 1% by similarity to the condition's own
     training rows under FULL / PURGED / CONTROL-R (EXPLORATORY, post hoc), strata, item consistency
  B  C1: cluster-level uncertainty of the R2 30-partition means (global cluster bootstrap of the saved
     scores), Nadeau-Bengio and cluster-level MDE, equivalence margins, the revised primary (component
     specific to near-duplicates, relative to NEXT-NEAREST), encoder planning (5-fold)
  C  C2: precision of pi0 (share of fraud texts without human-observable textual evidence) by number of
     annotated texts, sampling design and annotator agreement
  D  C2 gate: operating characteristics of a pilot kappa gate
  E  C3: power of H3.1 / H3.2 (evidence x training similarity on detection) by effect size, evidence
     prevalence, misclassification and annotation design, on the real partition / item / cluster structure
  F  C4 / C5: binomial precision tables
Deterministic: fixed seeds (numpy default_rng with fixed integer tuples), native thread pools pinned to 1,
no timestamps or paths in the outputs.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import sys

import numpy as np
import scipy.sparse as sp
from scipy import stats

import common as C

R2_DIR = C.ARTIFACTS_DIR / "r2"
RUNS = R2_DIR / "runs" / "M1"
SEEDS = list(range(42, 72))
OUT_JSON = C.RESULTS_DIR / "power_sim.json"
OUT_MD = C.RESULTS_DIR / "power_sim.md"
SIM_BINS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
LOW_CUT = 0.3          # C3 low-similarity stratum: s_full < 0.3 (fixed before any evidence label exists)
FPR = 0.01
N_TEST = 2682

# replicate counts (chosen so that a power of 0.5 has Monte Carlo SE <= 0.025)
B_GLOBAL = 2000        # global cluster bootstrap (part B)
B_LOCAL = 2000         # within-partition check (part B)
R_C2 = 1000            # part C
R_GATE = 4000          # part D
R_C3 = 500             # part E

SEED_CODE = {"B_local": 1, "B_global": 2, "C2": 3, "GATE": 4, "C3": 5, "C3_boot": 6}


def rng_for(*parts):
    return np.random.default_rng([int(p) for p in parts])


def need(path):
    if not path.exists():
        sys.exit(f"missing input {path}: run the R2 steps (src/10-13) and src/90 first")
    return path


# =====================================================================================================
# helpers: weighted AP / recall at FPR (vectorised over bootstrap replicates)
# =====================================================================================================
def sort_info(scores):
    order = np.argsort(-scores, kind="stable")
    s_sorted = scores[order]
    ends = np.flatnonzero(np.r_[s_sorted[1:] != s_sorted[:-1], True])   # last index of each tie group
    return order, ends


def weighted_ap(W, y, scores, info=None):
    """Average precision (sklearn's step definition, tie-aware) for each row of weights W (B x n)."""
    order, ends = info if info is not None else sort_info(scores)
    Ws = W[:, order]
    ys = y[order].astype(np.float64)
    tp = np.cumsum(Ws * ys, axis=1)[:, ends]
    fp = np.cumsum(Ws * (1.0 - ys), axis=1)[:, ends]
    denom = tp + fp
    prec = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    total = tp[:, -1:]
    rec = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
    drec = np.diff(rec, axis=1, prepend=0.0)
    return (drec * prec).sum(axis=1)


def weighted_rec_fpr(W, y, scores, q=FPR):
    """R2's recall at FPR q with weights: threshold = first negative (descending) where the cumulative
    negative weight exceeds floor(q * total negative weight); recall = weighted share of positives
    with score strictly above it.  Equal to r2lib.recall_at_fpr for unit weights."""
    neg = np.flatnonzero(y == 0)
    pos = np.flatnonzero(y == 1)
    order = neg[np.argsort(-scores[neg], kind="stable")]
    s_neg = scores[order]
    cw = np.cumsum(W[:, order], axis=1)
    k = np.floor(q * cw[:, -1])
    first = np.argmax(cw > k[:, None], axis=1)
    thr = s_neg[first]
    Wp = W[:, pos]
    hit = scores[pos][None, :] > thr[:, None]
    return (Wp * hit).sum(axis=1) / Wp.sum(axis=1)


def recall_at_fpr(y, scores, q=FPR):
    neg = np.sort(scores[y == 0])[::-1]
    thr = neg[int(np.floor(q * len(neg)))]
    return float((scores[y == 1] > thr).mean()), float(thr)


# =====================================================================================================
# helpers: statistics
# =====================================================================================================
def nb_se(sd, k, n_train, n_test=N_TEST):
    return float(np.sqrt((1.0 / k + n_test / n_train) * sd ** 2))


def mde_t(se, df, alpha=0.05, power=0.8):
    return float((stats.t.ppf(1 - alpha / 2, df) + stats.t.ppf(power, df)) * se)


def mde_z(se, alpha=0.05, power=0.8):
    return float((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * se)


def tost_margin_t(se, df, alpha=0.05, power=0.8):
    """Smallest equivalence margin for which TOST (90% CI inside +/- margin) has the given power at a
    true effect of 0."""
    return float((stats.t.ppf(1 - alpha, df) + stats.t.ppf(1 - (1 - power) / 2, df)) * se)


def tost_margin_z(se, alpha=0.05, power=0.8):
    return float((stats.norm.ppf(1 - alpha) + stats.norm.ppf(1 - (1 - power) / 2)) * se)


def power_t(effect, se, df, alpha=0.05):
    crit = stats.t.ppf(1 - alpha / 2, df)
    ncp = effect / se
    val = float(stats.nct.sf(crit, df, ncp) + stats.nct.cdf(-crit, df, ncp))
    if not np.isfinite(val):                     # numerical failure far in the tail: normal approximation
        val = float(stats.norm.sf(crit - ncp) + stats.norm.cdf(-crit - ncp))
    return min(val, 1.0)


def wilson_halfwidth(p, n, z=1.959963984540054):
    denom = 1 + z * z / n
    return float(z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom)


def clopper_pearson_upper(x, n, conf=0.95):
    return float(stats.beta.ppf(1 - (1 - conf) / 2, x + 1, n - x)) if x < n else 1.0


def latent_icc(p, pair_icc):
    """Latent (tetrachoric) correlation rho such that two N(0,1) variables with correlation rho,
    thresholded at the same probit cut, reproduce the binary pairwise correlation pair_icc."""
    if not np.isfinite(pair_icc) or pair_icc <= 0:
        return 0.0
    t = stats.norm.ppf(p)
    target = pair_icc * p * (1 - p) + p * p          # P(both = 1)
    lo, hi = 0.0, 0.999
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p11 = stats.multivariate_normal(mean=[0, 0], cov=[[1, mid], [mid, 1]]).cdf([t, t])
        if p11 < target:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def pairwise_icc(values, groups, extra=None):
    """Binary pairwise correlation of `values` over all pairs within the same group (optionally the
    same group AND a different `extra` id).  Returns (icc, n_pairs)."""
    order = np.lexsort((groups,))
    v, g = values[order], groups[order]
    e = extra[order] if extra is not None else None
    p = values.mean()
    s11, npairs = 0.0, 0
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    stops = np.r_[starts[1:], len(g)]
    for a, b in zip(starts, stops):
        if b - a < 2:
            continue
        vv = v[a:b]
        if e is None:
            ones = vv.sum()
            s11 += ones * (ones - 1) / 2
            npairs += (b - a) * (b - a - 1) // 2
        else:
            ee = e[a:b]
            same = ee[:, None] == ee[None, :]
            iu = np.triu_indices(b - a, 1)
            keep = ~same[iu]
            s11 += float((vv[iu[0]] * vv[iu[1]])[keep].sum())
            npairs += int(keep.sum())
    if npairs < 100 or p in (0, 1):
        return float("nan"), int(npairs)          # too few pairs for a usable correlation
    return float((s11 / npairs - p * p) / (p * (1 - p))), int(npairs)


def kappa_accuracy(kappa, prev):
    """Symmetric annotator accuracy a (Se = Sp = a, conditionally independent raters) that gives
    Cohen's kappa `kappa` at true prevalence `prev` of the coded category."""
    if kappa >= 1:
        return 1.0

    def kap(a):
        p = prev * a + (1 - prev) * (1 - a)
        return prev * (1 - prev) * (2 * a - 1) ** 2 / (p * (1 - p))

    lo, hi = 0.5, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if kap(mid) < kappa:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def compact(rows):
    """List of (possibly nested) dicts -> {"columns": [...], "rows": [[...], ...]} with dotted column names."""
    def flat(d, prefix=""):
        out = {}
        for k, v in d.items():
            if isinstance(v, dict):
                out.update(flat(v, f"{prefix}{k}."))
            else:
                out[f"{prefix}{k}"] = v
        return out
    flats = [flat(x) for x in rows]
    cols = list(flats[0].keys())
    return {"columns": cols, "rows": [[f.get(c) for c in cols] for f in flats]}


def expand(table):
    """Inverse of compact, nested keys restored."""
    rows = []
    for vals in table["rows"]:
        d = {}
        for c, v in zip(table["columns"], vals):
            parts = c.split(".")
            cur = d
            for p_ in parts[:-1]:
                cur = cur.setdefault(p_, {})
            cur[parts[-1]] = v
        rows.append(d)
    return rows


def r(x, nd=4):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)


# =====================================================================================================
# part A: real structure
# =====================================================================================================
def part_a(texts, y, clusters, exact, X, frame):
    out = {}
    n = len(y)
    # ---- chaining diagnostics -------------------------------------------------------------------
    size = np.bincount(clusters)
    fraud_in = np.bincount(clusters, weights=y)
    top = np.argsort(-size, kind="stable")[:5]
    top_rows = []
    for c in top:
        m = np.flatnonzero(clusters == c)
        S = (X[m] @ X[m].T).toarray()
        top_rows.append(dict(size=int(size[c]), fraud=int(fraud_in[c]), min_pairwise_cos=r(S.min()),
                             share_pairs_below_0_8=r((S[np.triu_indices(len(m), 1)] < 0.8).mean())))
    multi = np.flatnonzero(size > 1)
    mins_all = []
    for c in multi:
        m = np.flatnonzero(clusters == c)
        S = (X[m] @ X[m].T).toarray()
        mins_all.append(S.min())
    mins_all = np.array(mins_all)
    fraud_clusters = np.unique(clusters[y == 1])
    fmins, fsizes = [], []
    for c in fraud_clusters:
        m = np.flatnonzero((clusters == c) & (y == 1))
        fsizes.append(len(m))
        if len(m) > 1:
            S = (X[m] @ X[m].T).toarray()
            fmins.append(S.min())
    fmins = np.array(fmins)
    fsizes = np.array(fsizes)
    out["chaining"] = dict(
        clusters_total=int(len(size)), multi_row_clusters=int(len(multi)),
        largest_components=top_rows,
        multi_row_min_pairwise_cos_quantiles={q: r(np.quantile(mins_all, float(q))) for q in ("0", "0.01", "0.05", "0.5")},
        multi_row_clusters_with_a_pair_below={str(t): int((mins_all < t).sum()) for t in (0.8, 0.7, 0.6, 0.5)},
        fraud_clusters=int(len(fraud_clusters)),
        fraud_rows_per_fraud_cluster={"1": int((fsizes == 1).sum()), "2-4": int(((fsizes >= 2) & (fsizes <= 4)).sum()),
                                      "5-19": int(((fsizes >= 5) & (fsizes <= 19)).sum()), ">=20": int((fsizes >= 20).sum()),
                                      "max": int(fsizes.max())},
        fraud_clusters_with_legit_rows=int((size[fraud_clusters] > fraud_in[fraud_clusters]).sum()),
        multi_fraud_clusters=int(len(fmins)),
        multi_fraud_min_pairwise_cos_quantiles={q: r(np.quantile(fmins, float(q))) for q in ("0", "0.05", "0.1", "0.25", "0.5")},
        multi_fraud_clusters_with_a_pair_below={str(t): int((fmins < t).sum()) for t in (0.8, 0.7, 0.6)},
    )
    # ---- texts and clusters of fraud ------------------------------------------------------------
    fraud_rows = np.flatnonzero(y == 1)
    texts_f, inv = np.unique(exact[fraud_rows], return_inverse=True)
    text_cluster = np.full(len(texts_f), -1)
    text_mult = np.bincount(inv)
    split_groups = 0
    for t in range(len(texts_f)):
        cs = np.unique(clusters[fraud_rows[inv == t]])
        split_groups += int(len(cs) > 1)
        text_cluster[t] = cs[0]
    words = np.array([len(t.split()) for t in texts])
    out["texts"] = dict(fraud_rows=int(len(fraud_rows)), unique_fraud_texts=int(len(texts_f)),
                        exact_groups_spanning_clusters=split_groups,
                        median_words_fraud_unique_texts=r(np.median(words[fraud_rows[np.unique(inv, return_index=True)[1]]]), 1),
                        median_words_legit_rows=r(np.median(words[y == 0]), 1))
    # ---- observation table: TEST fraud items x partitions ----------------------------------------
    S_all = (X[fraud_rows] @ X.T).toarray()          # 866 x 17,880 float32
    row_pos = np.full(n, -1)
    row_pos[fraud_rows] = np.arange(len(fraud_rows))
    fraud_mask = (y == 1)
    obs = {k: [] for k in ("p", "item", "text", "cluster", "s_full", "sf_full", "s_purged", "exposed08",
                           "d_full", "d_purged", "d_ctrl_mean", "words", "empty_profile")}
    obs_ctrl = {k: [] for k in ("p", "item", "text", "cluster", "s", "d")}
    checks = dict(rec_fpr1_max_abs_diff=0.0, ap_unit_weight_max_abs_diff=0.0, units_checked=0,
                  exposure_flag_disagreements=0)
    scores = {}
    empty_profile = frame["company_profile"].isna().to_numpy()
    for p_idx, seed in enumerate(SEEDS):
        z = np.load(need(R2_DIR / "conditions" / f"part_{seed}.npz"))
        test = z["test"]
        yt = y[test]
        tf = test[yt == 1]
        cond_rows = {"FULL": z["cond::FULL"], "PURGED": z["cond::PURGED@0.8"]}
        for d in range(5):
            cond_rows[f"CONTROL-R#{d}"] = z[f"cond::CONTROL-R@0.8#{d}"]
        exp08 = z["exp::test_exposed@0.8"][yt == 1]
        files = {"FULL": "FULL", "PURGED": "PURGED_at_0.8"}
        files.update({f"CONTROL-R#{d}": f"CONTROL-R_at_0.8_d{d}" for d in range(5)})
        det, sim = {}, {}
        scores[seed] = {}
        for name, fname in files.items():
            unit = np.load(need(RUNS / str(seed) / f"{fname}.npz"))
            st = unit["s_test"]
            record = json.loads(str(unit["record"]))
            rec, thr = recall_at_fpr(yt, st)
            ap1 = weighted_ap(np.ones((1, len(st))), yt, st)[0]
            checks["rec_fpr1_max_abs_diff"] = max(checks["rec_fpr1_max_abs_diff"], abs(rec - record["rec_fpr1"]))
            checks["ap_unit_weight_max_abs_diff"] = max(checks["ap_unit_weight_max_abs_diff"], abs(ap1 - record["ap"]))
            checks["units_checked"] += 1
            det[name] = (st[yt == 1] > thr).astype(np.int8)
            rows = cond_rows[name]
            sim[name] = S_all[row_pos[tf]][:, rows].max(axis=1)
            scores[seed][name] = st
        sf = S_all[row_pos[tf]][:, cond_rows["FULL"][fraud_mask[cond_rows["FULL"]]]].max(axis=1)
        checks["exposure_flag_disagreements"] += int(((sim["FULL"] >= np.float32(0.8)) != exp08).sum())
        k = len(tf)
        obs["p"].append(np.full(k, p_idx))
        obs["item"].append(tf)
        obs["text"].append(inv[row_pos[tf]])
        obs["cluster"].append(clusters[tf])
        obs["s_full"].append(sim["FULL"])
        obs["sf_full"].append(sf)
        obs["s_purged"].append(sim["PURGED"])
        obs["exposed08"].append(exp08)
        obs["d_full"].append(det["FULL"])
        obs["d_purged"].append(det["PURGED"])
        obs["d_ctrl_mean"].append(np.mean([det[f"CONTROL-R#{d}"] for d in range(5)], axis=0))
        obs["words"].append(words[tf])
        obs["empty_profile"].append(empty_profile[tf])
        for d in range(5):
            obs_ctrl["p"].append(np.full(k, p_idx))
            obs_ctrl["item"].append(tf)
            obs_ctrl["text"].append(inv[row_pos[tf]])
            obs_ctrl["cluster"].append(clusters[tf])
            obs_ctrl["s"].append(sim[f"CONTROL-R#{d}"])
            obs_ctrl["d"].append(det[f"CONTROL-R#{d}"])
    obs = {k: np.concatenate(v) for k, v in obs.items()}
    obs_ctrl = {k: np.concatenate(v) for k, v in obs_ctrl.items()}
    out["score_checks"] = {k: (r(v, 12) if isinstance(v, float) else v) for k, v in checks.items()}

    # ---- recall by similarity to the condition's own training rows (EXPLORATORY) ----------------
    def by_bins(s, d):
        idx = np.digitize(s, SIM_BINS) - 1
        rows = []
        for b in range(len(SIM_BINS) - 1):
            m = idx == b
            rows.append(dict(n=int(m.sum()), recall=r(d[m].mean()) if m.any() else None))
        return rows

    labels = [f"[{SIM_BINS[b]:g}, {min(SIM_BINS[b + 1], 1.0):g}{')' if b < len(SIM_BINS) - 2 else ']'}" for b in range(len(SIM_BINS) - 1)]
    out["recall_by_train_similarity"] = dict(
        bins=labels,
        definition="s = max word12 cosine (full-corpus TF-IDF) of a TEST fraud item to the training rows of the same condition; "
                   "recall at FPR 1% with the threshold from that condition's TEST negatives; obs = item x partition (x draw for CONTROL-R)",
        FULL=by_bins(obs["s_full"], obs["d_full"]),
        PURGED=by_bins(obs["s_purged"], obs["d_purged"]),
        CONTROL_R=by_bins(obs_ctrl["s"], obs_ctrl["d"]),
        FULL_by_fraud_neighbour_similarity=by_bins(obs["sf_full"], obs["d_full"]),
    )
    # largest between-condition difference in bins with >= 100 obs in every condition
    diffs = []
    for b in range(len(labels)):
        vals = [out["recall_by_train_similarity"][c][b] for c in ("FULL", "PURGED", "CONTROL_R")]
        if all(v["n"] >= 100 for v in vals):
            rec = [v["recall"] for v in vals]
            diffs.append((labels[b], max(rec) - min(rec)))
    out["recall_by_train_similarity"]["max_between_condition_range_bins_n_ge_100"] = (
        {"bin": max(diffs, key=lambda t: t[1])[0], "range": r(max(d for _, d in diffs))} if diffs else None)

    # ---- strata on s_full ---------------------------------------------------------------------
    stratum = np.where(obs["exposed08"], 2, np.where(obs["s_full"] < LOW_CUT, 0, 1))
    obs["stratum"] = stratum
    strata = {}
    for code, name in ((0, "low (s_full < 0.3)"), (1, "mid (0.3 <= s_full < 0.8)"), (2, "high (exposed at 0.8)")):
        m = stratum == code
        items = np.unique(obs["item"][m])
        strata[name] = dict(obs=int(m.sum()), obs_per_partition=r(m.sum() / len(SEEDS), 1), items=int(len(items)),
                            texts=int(len(np.unique(obs["text"][m]))), clusters=int(len(np.unique(obs["cluster"][m]))),
                            recall_full=r(obs["d_full"][m].mean()), recall_purged=r(obs["d_purged"][m].mean()),
                            recall_control_r=r(obs["d_ctrl_mean"][m].mean()),
                            median_words_items=r(np.median(words[items]), 1),
                            empty_profile_share_items=r(empty_profile[items].mean(), 3))
    moves = []
    for it in np.unique(obs["item"]):
        st_i = stratum[obs["item"] == it]
        if len(st_i) > 1:
            moves.append(len(np.unique(st_i)) > 1)
    out["strata"] = dict(definition="per item x partition; high = R2 exposure flag at 0.8 (FULL pool, any label); "
                                    "low/mid split of the rest at s_full = 0.3", table=strata,
                         share_items_changing_stratum_across_partitions=r(np.mean(moves), 3),
                         overall_recall_full=r(obs["d_full"].mean()), overall_recall_purged=r(obs["d_purged"].mean()),
                         exposed_recall_full=r(obs["d_full"][stratum == 2].mean()),
                         unexposed_recall_full=r(obs["d_full"][stratum < 2].mean()))
    # ---- item and cluster consistency --------------------------------------------------------------
    cons = {}
    for name, m, d in (("FULL_low_same_item", stratum == 0, obs["d_full"]),
                       ("FULL_unexposed_same_item", stratum < 2, obs["d_full"]),
                       ("PURGED_high_same_item", stratum == 2, obs["d_purged"])):
        icc, npairs = pairwise_icc(d[m].astype(float), obs["item"][m])
        cons[name] = dict(p=r(d[m].mean()), pairwise_icc=r(icc), pairs=npairs)
    m = stratum == 2
    key = obs["cluster"][m] * 1000 + obs["p"][m]
    icc, npairs = pairwise_icc(obs["d_purged"][m].astype(float), key, extra=obs["text"][m])
    cons["PURGED_high_same_cluster_same_partition_other_text"] = dict(p=r(obs["d_purged"][m].mean()), pairwise_icc=r(icc), pairs=npairs)
    m = stratum == 0
    key = obs["cluster"][m] * 1000 + obs["p"][m]
    icc, npairs = pairwise_icc(obs["d_full"][m].astype(float), key, extra=obs["text"][m])
    cons["FULL_low_same_cluster_same_partition_other_text"] = dict(p=r(obs["d_full"][m].mean()), pairwise_icc=r(icc), pairs=npairs)
    out["consistency"] = cons
    pop = dict(text_cluster=text_cluster, text_mult=text_mult, n_texts=len(texts_f))
    return out, obs, scores, pop


# =====================================================================================================
# part B: C1
# =====================================================================================================
def part_b(y, clusters, scores, repl):
    out = {}
    conds = ["FULL", "PURGED"] + [f"CONTROL-R#{d}" for d in range(5)]
    tests = {}
    for seed in SEEDS:
        z = np.load(R2_DIR / "conditions" / f"part_{seed}.npz")
        tests[seed] = z["test"]
    # unit-weight per-partition values (equal to the R2 records, checked in part A)
    unit = {m: {c: [] for c in conds} for m in ("ap", "rec")}
    infos = {}
    for seed in SEEDS:
        yt = y[tests[seed]]
        for c in conds:
            s = scores[seed][c]
            infos[(seed, c)] = sort_info(s)
            unit["ap"][c].append(weighted_ap(np.ones((1, len(s))), yt, s, infos[(seed, c)])[0])
            unit["rec"][c].append(weighted_rec_fpr(np.ones((1, len(s))), yt, s)[0])
    contr = {}
    for m in ("ap", "rec"):
        F = np.array(unit[m]["FULL"])
        P = np.array(unit[m]["PURGED"])
        Cm = np.mean([unit[m][f"CONTROL-R#{d}"] for d in range(5)], axis=0)
        contr[m] = {"delta_total": F - P, "delta_size": F - Cm, "delta_leak_R": Cm - P}
    # ---- within-partition cluster bootstrap, partition 42 (check against R2 section 9) -------------
    seed = 42
    test = tests[seed]
    yt = y[test]
    cl = clusters[test]
    ucl, cinv = np.unique(cl, return_inverse=True)
    rng = rng_for(SEED_CODE["B_local"], seed)
    W = rng.multinomial(len(ucl), np.full(len(ucl), 1.0 / len(ucl)), size=B_LOCAL)[:, cinv].astype(np.float64)
    apP = weighted_ap(W, yt, scores[seed]["PURGED"], infos[(seed, "PURGED")])
    apC = np.mean([weighted_ap(W, yt, scores[seed][f"CONTROL-R#{d}"], infos[(seed, f"CONTROL-R#{d}")]) for d in range(5)], axis=0)
    out["within_partition_bootstrap_check"] = dict(
        seed=seed, test_clusters=int(len(ucl)), point=r(contr["ap"]["delta_leak_R"][0]), boot_sd=r((apC - apP).std(ddof=1)),
        percentile_95=[r(np.quantile(apC - apP, 0.025)), r(np.quantile(apC - apP, 0.975))],
        r2_reported_boot_sd=0.0188, note="different random draws from R2 step 15; agreement to about 0.001 is expected")
    # ---- global cluster bootstrap of the 30-partition mean -----------------------------------------
    ucl_all, inv_all = np.unique(clusters, return_inverse=True)
    G = len(ucl_all)
    names = ["delta_total", "delta_size", "delta_leak_R"]
    boots = {m: {k: [] for k in names} for m in ("ap", "rec")}
    chunk = 200
    rng = rng_for(SEED_CODE["B_global"], 0)
    for start in range(0, B_GLOBAL, chunk):
        counts = rng.multinomial(G, np.full(G, 1.0 / G), size=chunk).astype(np.float64)
        acc = {m: {k: np.zeros(chunk) for k in names} for m in ("ap", "rec")}
        for seed in SEEDS:
            test = tests[seed]
            yt = y[test]
            Wp = counts[:, inv_all[test]]
            vals = {"ap": {}, "rec": {}}
            for c in conds:
                s = scores[seed][c]
                vals["ap"][c] = weighted_ap(Wp, yt, s, infos[(seed, c)])
                vals["rec"][c] = weighted_rec_fpr(Wp, yt, s)
            for m in ("ap", "rec"):
                Cm = np.mean([vals[m][f"CONTROL-R#{d}"] for d in range(5)], axis=0)
                acc[m]["delta_total"] += vals[m]["FULL"] - vals[m]["PURGED"]
                acc[m]["delta_size"] += vals[m]["FULL"] - Cm
                acc[m]["delta_leak_R"] += Cm - vals[m]["PURGED"]
        for m in ("ap", "rec"):
            for k in names:
                boots[m][k].append(acc[m][k] / len(SEEDS))
    n_train_purged = float(np.mean([sum(p["n_train"]["PURGED"]) for p in repl["partitions"]]))
    tab = {}
    for m in ("ap", "rec"):
        for k in names:
            bvals = np.concatenate(boots[m][k])
            vals = contr[m][k]
            sd = vals.std(ddof=1)
            se_nb = nb_se(sd, len(SEEDS), n_train_purged)
            se_cl = bvals.std(ddof=1)
            tab[f"{k}|{m}"] = dict(mean=r(vals.mean()), sd_partitions=r(sd), se_nb=r(se_nb), se_cluster=r(se_cl),
                                   ratio_cluster_to_nb=r(se_cl / se_nb, 2),
                                   cluster_percentile_95=[r(np.quantile(bvals, 0.025)), r(np.quantile(bvals, 0.975))],
                                   se_combined=r(np.hypot(se_nb, se_cl)))
    out["global_cluster_bootstrap"] = dict(
        B=B_GLOBAL, clusters_resampled=G,
        definition="multinomial cluster weights over all 0.8 lexical similarity clusters of the corpus, shared by all 30 "
                   "partitions in a replicate; TEST rows weighted by their cluster's count; trained models held fixed "
                   "(test-population uncertainty of the 30-partition mean; training-set variation is not included)",
        n_train_for_nb=r(n_train_purged, 1), table=tab)
    # ---- decomposition with NEXT-NEAREST (replication_independent.json, src/90) --------------------
    parts = repl["partitions"]

    def per_part(metric):
        F = np.array([p["metrics"]["FULL"][metric] for p in parts])
        P = np.array([p["metrics"]["PURGED"][metric] for p in parts])
        Cm = np.array([np.mean([p["metrics"][f"CONTROL-R#{d}"][metric] for d in range(5)]) for p in parts])
        NN = np.array([p["metrics"]["NEXT-NEAREST"][metric] for p in parts])
        return {"total (FULL - PURGED)": F - P, "size (FULL - CONTROL-R)": F - Cm,
                "net of random removal (CONTROL-R - PURGED)": Cm - P,
                "generic TEST-similarity (CONTROL-R - NEXT-NEAREST)": Cm - NN,
                "near-duplicate-specific (NEXT-NEAREST - PURGED)": NN - P}

    # cluster / NB SE ratio from the global bootstrap: own ratio for total, size and net of random removal
    # (the same contrasts, own CONTROL-R draws in src/90); the net-of-random ratio for the two NEXT-NEAREST
    # contrasts (ASSUMPTION: no saved NEXT-NEAREST scores)
    ratio_src = {"total (FULL - PURGED)": "delta_total", "size (FULL - CONTROL-R)": "delta_size",
                 "net of random removal (CONTROL-R - PURGED)": "delta_leak_R",
                 "generic TEST-similarity (CONTROL-R - NEXT-NEAREST)": "delta_leak_R",
                 "near-duplicate-specific (NEXT-NEAREST - PURGED)": "delta_leak_R"}
    sesoi = {"ap": 0.03, "rec_fpr1": 0.05}
    full_sd = {"ap": float(np.std([p["metrics"]["FULL"]["ap"] for p in parts], ddof=1)),
               "rec_fpr1": float(np.std([p["metrics"]["FULL"]["rec_fpr1"] for p in parts], ddof=1))}
    k = len(parts)
    dec = {}
    for metric, mkey in (("ap", "ap"), ("rec_fpr1", "rec")):
        rows = {}
        for name, vals in per_part(metric).items():
            sd = float(vals.std(ddof=1))
            se = nb_se(sd, k, n_train_purged)
            ratio = tab[f"{ratio_src[name]}|{mkey}"]["ratio_cluster_to_nb"]
            se_cl = se * ratio
            se_comb = float(np.hypot(se, se_cl))
            rows[name] = dict(
                mean=r(vals.mean()), sd=r(sd), share_gt0=r((vals > 0).mean(), 3),
                nb_se=r(se), nb_95=[r(vals.mean() - stats.t.ppf(0.975, k - 1) * se), r(vals.mean() + stats.t.ppf(0.975, k - 1) * se)],
                mde80_nb_k30=r(mde_t(se, k - 1)),
                mde80_nb_k_infinite=r(mde_z(np.sqrt(N_TEST / n_train_purged) * sd)),
                tost_margin80_nb=r(tost_margin_t(se, k - 1)),
                power_at_sesoi_nb=r(power_t(sesoi[metric], se, k - 1), 3),
                cluster_ratio_from=ratio_src[name], se_cluster_scaled=r(se_cl),
                se_combined_assumed=r(se_comb), mde80_combined=r(mde_z(se_comb)),
                tost_margin80_combined=r(tost_margin_z(se_comb)),
                ci95_combined=[r(vals.mean() - 1.96 * se_comb), r(vals.mean() + 1.96 * se_comb)])
        dec[metric] = rows
    out["decomposition_next_nearest"] = dict(
        source="results/replication_independent.json (src/90; own CONTROL-R draws; K = 30)",
        sesoi=sesoi, sesoi_basis_full_sd_across_partitions={k2: r(v) for k2, v in full_sd.items()},
        cluster_se_assumption="se_cluster = se_nb x (se_cluster / se_nb of the matching R2 contrast in the global cluster "
                              "bootstrap, same metric): own ratio for total, size and net of random removal; the "
                              "net-of-random ratio for the generic and near-duplicate-specific contrasts, because "
                              "NEXT-NEAREST scores are not saved (ASSUMPTION)",
        table=dec)
    # ---- encoder planning (5-fold cross-validation; corrected repeated-CV factor) -----------------
    enc = []
    sd_spec = {"ap": dec["ap"]["near-duplicate-specific (NEXT-NEAREST - PURGED)"]["sd"],
               "rec_fpr1": dec["rec_fpr1"]["near-duplicate-specific (NEXT-NEAREST - PURGED)"]["sd"]}
    sd_net = {"ap": dec["ap"]["net of random removal (CONTROL-R - PURGED)"]["sd"],
              "rec_fpr1": dec["rec_fpr1"]["net of random removal (CONTROL-R - PURGED)"]["sd"]}
    for runs, label in ((5, "1 x 5-fold"), (15, "3 x 5-fold")):
        for mult in (1.0, 1.5, 2.0):
            row = dict(design=label, runs=runs, sd_multiplier_vs_linear=mult)
            for metric in ("ap", "rec_fpr1"):
                for nm, sdv in (("specific", sd_spec[metric]), ("net_of_random", sd_net[metric])):
                    se = float(np.sqrt((1.0 / runs + 0.25) * (mult * sdv) ** 2))
                    row[f"mde80_{nm}_{metric}"] = r(mde_t(se, runs - 1))
            enc.append(row)
    out["encoder_planning"] = dict(
        note="factor 1/runs + n_test/n_train with n_test/n_train = 1/4 for 5-fold CV (Nadeau-Bengio / Bouckaert-Frank "
             "correction); SD of an encoder contrast is unknown and is set to 1, 1.5 or 2 times the linear SD",
        table=enc)
    return out


# =====================================================================================================
# part C: C2 precision of pi0
# =====================================================================================================
def latent_binary(rng, R, n_clusters, text_cluster, prev, rho):
    """Binary with marginal P(=1) = prev and latent within-cluster correlation rho (Gaussian copula)."""
    g = rng.standard_normal((R, n_clusters))
    h = rng.standard_normal((R, len(text_cluster)))
    latent = np.sqrt(rho) * g[:, text_cluster] + np.sqrt(1 - rho) * h
    return latent < stats.norm.ppf(prev)


def noisy(rng, truth, a):
    return truth ^ (rng.random(truth.shape) >= a)


def cluster_robust_mean(x, mask, M):
    """Mean and cluster-robust SE of x over mask (R x n), clusters given by sparse indicator M (n x G)."""
    n = mask.sum(axis=1)
    mean = (x * mask).sum(axis=1) / n
    resid = (x - mean[:, None]) * mask
    tot = np.asarray((M.T @ resid.T).T)
    G = (np.asarray((M.T @ mask.astype(np.float64).T).T) > 0).sum(axis=1)
    var = (G / (G - 1)) * (tot ** 2).sum(axis=1) / n ** 2
    return mean, np.sqrt(var)


def cluster_representatives(rng, R, tcl):
    """R x G matrix: one uniformly chosen text per cluster in each replicate."""
    order = np.argsort(tcl, kind="stable")
    sizes = np.bincount(tcl)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    u = rng.random((R, len(sizes)))
    return order[starts[None, :] + np.floor(u * sizes[None, :]).astype(np.int64)]


def part_c(pop):
    tc = pop["text_cluster"]
    _, tcl = np.unique(tc, return_inverse=True)
    G = tcl.max() + 1
    nT = len(tcl)
    M = sp.csr_matrix((np.ones(nT), (np.arange(nT), tcl)), shape=(nT, G))
    kappas = [0.03, 0.27, 0.31, 0.45, 0.6, 0.8, 0.92, 1.0]
    pi0s = [0.3, 0.5, 0.7]
    rhos = [0.5, 0.9]
    designs = [("census", nT)] + [("texts_srs", n) for n in (100, 200, 300, 500)] + [("cluster_reps", n) for n in (100, 200, 300, G)]
    rows = []
    for i_pi, pi0 in enumerate(pi0s):
        for i_k, kap in enumerate(kappas):
            a = kappa_accuracy(kap, pi0)
            a_adj = a ** 3 + 3 * a ** 2 * (1 - a)
            for i_r, rho in enumerate(rhos):
                for i_d, (design, n) in enumerate(designs):
                    if design == "cluster_reps" and i_r > 0:
                        continue      # one text per cluster: rho does not matter
                    rng = rng_for(SEED_CODE["C2"], i_pi, i_k, i_r, i_d)
                    Z = latent_binary(rng, R_C2, G, tcl, pi0, rho)              # True = no textual evidence
                    A = noisy(rng, Z, a)
                    B = noisy(rng, Z, a)
                    J = noisy(rng, Z, a)
                    adj = np.where(A == B, A, J)
                    lo_ = A & B                                                # 'none' only if both say none
                    hi_ = A | B                                                # 'none' if either says none
                    if design == "census":
                        mask = np.ones((R_C2, nT), bool)
                    elif design == "texts_srs":
                        u = rng.random((R_C2, nT))
                        mask = u <= np.sort(u, axis=1)[:, n - 1:n]
                    else:
                        pick = np.argsort(rng.random((R_C2, G)), axis=1)[:, :n]
                        reps = cluster_representatives(rng, R_C2, tcl)
                        chosen = np.take_along_axis(reps, pick, axis=1)
                        mask = np.zeros((R_C2, nT), bool)
                        np.put_along_axis(mask, chosen, True, axis=1)
                    est = {}
                    for nm, x in (("adj", adj), ("lo", lo_), ("hi", hi_), ("truth", Z)):
                        mean, se = cluster_robust_mean(x.astype(np.float64), mask, M)
                        est[nm] = (mean, se)
                    m_adj, se_adj = est["adj"]
                    cov = np.mean(np.abs(m_adj - pi0) <= 1.96 * se_adj)
                    lo_l = est["lo"][0] - 1.96 * est["lo"][1]
                    hi_u = est["hi"][0] + 1.96 * est["hi"][1]
                    v1_supported = np.mean((lo_l > 0.5) & (est["hi"][0] - 1.96 * est["hi"][1] > 0.5))
                    v1_refuted = np.mean((hi_u < 0.5) & (est["lo"][0] + 1.96 * est["lo"][1] < 0.5))
                    rows.append(dict(
                        pi0=pi0, kappa=kap, annotator_accuracy=r(a, 3), adjudicated_accuracy=r(a_adj, 3),
                        rho=rho if design != "cluster_reps" else None, design=design, n=n,
                        expected_adjudicated=r(pi0 * a_adj + (1 - pi0) * (1 - a_adj), 3),
                        bias_adj=r(np.mean(m_adj) - pi0, 3), rmse_adj=r(np.sqrt(np.mean((m_adj - pi0) ** 2)), 3),
                        halfwidth_adj=r(1.96 * np.mean(se_adj), 3), coverage_adj=r(cov, 3),
                        halfwidth_truth_labels=r(1.96 * np.mean(est["truth"][1]), 3),
                        band_width=r(np.mean(est["hi"][0] - est["lo"][0]), 3),
                        p_adj_ci_above_half=r(np.mean(m_adj - 1.96 * se_adj > 0.5), 3),
                        p_adj_ci_below_half=r(np.mean(m_adj + 1.96 * se_adj < 0.5), 3),
                        p_v1_h2_supported=r(v1_supported, 3), p_v1_h2_refuted=r(v1_refuted, 3)))
    return dict(population=dict(unique_fraud_texts=int(nT), clusters=int(G)),
                kappa_sources={"0.03": "Moyo 2024, second round (two experts; trafficking suspicion)",
                               "0.27": "Moyo 2024, first round",
                               "0.31": "Sun et al. 2026 replication package, lowest per-flag kappa (one human vs GPT-4o, 50 postings)",
                               "0.45": "interpolation (no source)",
                               "0.6": "ViReCAX abstract 0.6 / 0.59 (coefficient not confirmed; abnormality classes)",
                               "0.8": "target (no source)",
                               "0.92": "Sun et al. 2026, highest per-flag kappa (one human vs GPT-4o)",
                               "1.0": "perfect agreement (sampling error only)"},
                model="truth Z (no evidence) ~ Gaussian copula with prevalence pi0 and latent within-cluster correlation rho; "
                      "two annotators and one adjudicator, conditionally independent, symmetric accuracy a solved from kappa at "
                      "prevalence pi0; adjudicated label = agreed label, else the adjudicator's; band = [both say none, either "
                      "says none]; CI = mean +/- 1.96 cluster-robust SE (clusters = 0.8 lexical similarity clusters)",
                R=R_C2, table=compact(rows))


# =====================================================================================================
# part D: kappa gate
# =====================================================================================================
def kappa_and_se(n11, n10, n01, n00):
    n = n11 + n10 + n01 + n00
    p = np.stack([n11, n10, n01, n00], axis=-1) / n[..., None]
    p11, p10, p01, p00 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    r1, r0 = p11 + p10, p01 + p00          # rater A marginals
    c1, c0 = p11 + p01, p10 + p00          # rater B marginals
    po = p11 + p00
    pe = r1 * c1 + r0 * c0
    kap = np.divide(po - pe, 1 - pe, out=np.zeros_like(po), where=(1 - pe) > 0)
    # Fleiss, Cohen & Everitt (1969) large-sample variance
    term1 = p11 * (1 - (r1 + c1) * (1 - kap)) ** 2 + p00 * (1 - (r0 + c0) * (1 - kap)) ** 2
    term2 = (1 - kap) ** 2 * (p10 * (c1 + r0) ** 2 + p01 * (c0 + r1) ** 2)
    term3 = (kap - pe * (1 - kap)) ** 2
    var = np.divide(term1 + term2 - term3, n * (1 - pe) ** 2, out=np.full_like(po, np.inf), where=(1 - pe) > 0)
    return kap, np.sqrt(np.maximum(var, 0))


def part_d():
    rows = []
    for i_prev, prev in enumerate((0.35, 0.5)):
        for i_k, kap in enumerate((0.27, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
            a = kappa_accuracy(kap, prev)
            for i_n, n in enumerate((50, 100, 150, 200, 300)):
                rng = rng_for(SEED_CODE["GATE"], i_prev, i_k, i_n)
                T = rng.random((R_GATE, n)) < prev
                A = noisy(rng, T, a)
                B = noisy(rng, T, a)
                n11 = (A & B).sum(1).astype(float)
                n10 = (A & ~B).sum(1).astype(float)
                n01 = (~A & B).sum(1).astype(float)
                n00 = (~A & ~B).sum(1).astype(float)
                k_hat, se = kappa_and_se(n11, n10, n01, n00)
                lower = k_hat - 1.6448536269514722 * se
                rows.append(dict(evidence_prevalence=prev, true_kappa=kap, n=n,
                                 mean_kappa_hat=r(k_hat.mean(), 3), sd_kappa_hat=r(k_hat.std(ddof=1), 3),
                                 p_gate_v1_point_ge_0_6=r(np.mean(k_hat >= 0.6), 3),
                                 p_gate_rev_lower95_ge_0_4=r(np.mean(lower >= 0.4), 3),
                                 p_gate_both=r(np.mean((k_hat >= 0.6) & (lower >= 0.4)), 3)))
    return dict(R=R_GATE, rule_v1="kappa_hat >= 0.60 (v1 H2 prerequisite)",
                rule_revised="one-sided 95% lower bound of kappa (Fleiss-Cohen-Everitt SE) >= 0.40, reported with kappa_hat",
                table=compact(rows))


# =====================================================================================================
# part E: C3 power
# =====================================================================================================
def cr_diff(x, cells, cl, G):
    """Difference of cell means (cell 1 minus cell 0) and its cluster-robust SE (linearisation).
    cells: array of 0/1/-1 (-1 = excluded)."""
    est, z = 0.0, np.zeros(G)
    for cell, sign in ((1, 1.0), (0, -1.0)):
        m = cells == cell
        nk = m.sum()
        if nk == 0:
            return np.nan, np.nan, 0
        mk = x[m].mean()
        est += sign * mk
        z += sign * np.bincount(cl[m], weights=x[m] - mk, minlength=G) / nk
    used = np.unique(cl[cells >= 0])
    g = len(used)
    var = g / (g - 1) * (z[used] ** 2).sum()
    return est, np.sqrt(var), g


def cr_interaction(x, cells_a, cells_b, cl, G):
    """(diff in stratum a) - (diff in stratum b), cluster-robust SE."""
    z = np.zeros(G)
    est = 0.0
    for cells, outer in ((cells_a, 1.0), (cells_b, -1.0)):
        for cell, sign in ((1, 1.0), (0, -1.0)):
            m = cells == cell
            nk = m.sum()
            if nk == 0:
                return np.nan, np.nan
            mk = x[m].mean()
            est += outer * sign * mk
            z += outer * sign * np.bincount(cl[m], weights=x[m] - mk, minlength=G) / nk
    used = np.unique(cl[(cells_a >= 0) | (cells_b >= 0)])
    g = len(used)
    return est, np.sqrt(g / (g - 1) * (z[used] ** 2).sum())


def mu_for(r_target, tau):
    return tau * stats.norm.ppf(np.clip(r_target, 1e-4, 1 - 1e-4))


def calibrate_cells(r_marg, theta, pi1, family, beta=None, tau=1.0):
    """Recall in the two evidence cells (E = 1, E = 0) with marginal r_marg.
    family 'A': gap theta on the recall scale (clipped to [0.001, 0.999]);
    family 'B': a fixed shift beta on the latent probit scale, mu0 solved for the marginal."""
    if family == "A":
        r1 = np.clip(r_marg + (1 - pi1) * theta, 0.001, 0.999)
        r0 = np.clip(r_marg - pi1 * theta, 0.001, 0.999)
        return r1, r0
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        m = pi1 * stats.norm.cdf((mid + beta) / tau) + (1 - pi1) * stats.norm.cdf(mid / tau)
        if m < r_marg:
            lo = mid
        else:
            hi = mid
    mu0 = 0.5 * (lo + hi)
    return stats.norm.cdf((mu0 + beta) / tau), stats.norm.cdf(mu0 / tau)


def part_e(obs, pop, cons):
    tc = pop["text_cluster"]
    _, tcl = np.unique(tc, return_inverse=True)
    G = int(tcl.max() + 1)
    nT = len(tcl)
    o_text = obs["text"]
    o_cl = tcl[o_text]
    stratum = obs["stratum"]
    n_obs = len(o_text)
    low = stratum == 0
    high = stratum == 2
    lowp = obs["s_purged"] < LOW_CUT                 # low training similarity under PURGED@0.8
    hp = np.flatnonzero(high)
    # ---- cells: (condition, FULL stratum, low-similarity flag of that condition) ------------------
    cell_full = stratum.copy()                        # 0 / 1 / 2, low flag = stratum 0
    cell_purged = stratum * 2 + lowp.astype(int)      # 0..5, low flag = lowp
    real = dict(
        full={int(c): float(obs["d_full"][cell_full == c].mean()) for c in np.unique(cell_full)},
        purged={int(c): float(obs["d_purged"][cell_purged == c].mean()) for c in np.unique(cell_purged)},
        control_high=float(obs["d_ctrl_mean"][high].mean()))
    n_cell_p = {int(c): int((cell_purged == c).sum()) for c in np.unique(cell_purged)}
    rho_item = latent_icc(cons["FULL_low_same_item"]["p"], cons["FULL_low_same_item"]["pairwise_icc"])
    rho_cl = latent_icc(cons["PURGED_high_same_cluster_same_partition_other_text"]["p"],
                        cons["PURGED_high_same_cluster_same_partition_other_text"]["pairwise_icc"])
    rho_item_p = latent_icc(cons["PURGED_high_same_item"]["p"], cons["PURGED_high_same_item"]["pairwise_icc"])
    rho_item = max(rho_item, 1e-6)
    lam = float(np.clip(rho_cl / max(rho_item_p, 1e-6), 0.0, 1.0))
    sigma = float(np.sqrt(rho_item / (1 - rho_item)))
    tau = float(np.sqrt(1 + sigma ** 2))
    calib = dict(recall_full_by_stratum={k: r(v) for k, v in real["full"].items()},
                 recall_purged_by_stratum_x_low={k: r(v) for k, v in real["purged"].items()},
                 obs_purged_by_stratum_x_low=n_cell_p,
                 recall_control_high=r(real["control_high"]),
                 latent_item_corr=r(rho_item), latent_item_corr_purged=r(rho_item_p), latent_cluster_corr=r(rho_cl),
                 cluster_share_of_item_latent=r(lam), sigma_item=r(sigma),
                 high_obs_low_under_purged=r(lowp[high].mean(), 3),
                 texts_low_full=int(len(np.unique(o_text[low]))), texts_low_purged=int(len(np.unique(o_text[lowp]))),
                 clusters_low_full=int(len(np.unique(o_cl[low]))), clusters_low_purged=int(len(np.unique(o_cl[lowp]))),
                 obs_low_full=int(low.sum()), obs_low_purged=int(lowp.sum()),
                 recall_low_full=r(obs["d_full"][low].mean()), recall_low_purged=r(obs["d_purged"][lowp].mean()))
    low_texts = np.unique(o_text[low | lowp])

    def labelled_texts(design, rng, E_obs):
        """Per-text analysis labels (-1 = not labelled) and the number of texts a human reads."""
        lab = np.full(nT, -1)
        if design == "census":
            lab[:] = E_obs
            return lab, nT
        if design == "sub300":
            pick = rng.choice(nT, 300, replace=False)
            lab[pick] = E_obs[pick]
            return lab, 300
        reps = cluster_representatives(rng, 1, tcl)[0]
        lab[:] = E_obs[reps[tcl]]                        # propagate the representative's label
        if design == "cluster_reps":
            return lab, G
        lab[low_texts] = E_obs[low_texts]                # targeted: every low-similarity text read itself
        return lab, int(len(np.union1d(reps, low_texts)))

    def cells_for(r_marg, theta, low_flag, pi1, family, beta):
        if family == "A":
            return calibrate_cells(r_marg, theta if low_flag else 0.0, pi1, "A")
        return calibrate_cells(r_marg, None, pi1, "B", beta, tau)

    def one_scenario(theta, pi1, kappa, rho_e, family, design, R, code):
        a = kappa_accuracy(kappa, pi1)
        beta = None
        if family == "B":
            r1, r0 = calibrate_cells(real["full"][0], theta, pi1, "A")
            beta = tau * (stats.norm.ppf(r1) - stats.norm.ppf(r0))
        cf = {c: cells_for(v, theta, c == 0, pi1, family, beta) for c, v in real["full"].items()}
        cp = {c: cells_for(v, theta, c % 2 == 1, pi1, family, beta) for c, v in real["purged"].items()}
        cc = cells_for(real["control_high"], theta, False, pi1, family, beta)
        gap = lambda t: float(t[0] - t[1])
        true = {}
        true["h31"] = gap(cf[0])
        true["int"] = gap(cf[0]) - gap(cf[2])
        w_low = {c: n for c, n in n_cell_p.items() if c % 2 == 1}
        true["h3p"] = sum(gap(cp[c]) * n for c, n in w_low.items()) / sum(w_low.values())
        w_high = {c: n for c, n in n_cell_p.items() if c // 2 == 2}
        gap_p_high = sum(gap(cp[c]) * n for c, n in w_high.items()) / sum(w_high.values())
        true["h32"] = gap_p_high - gap(cc)
        mu_f1 = np.empty(n_obs)
        mu_f0 = np.empty(n_obs)
        mu_p1 = np.empty(n_obs)
        mu_p0 = np.empty(n_obs)
        for c, t in cf.items():
            m = cell_full == c
            mu_f1[m], mu_f0[m] = mu_for(t[0], tau), mu_for(t[1], tau)
        for c, t in cp.items():
            m = cell_purged == c
            mu_p1[m], mu_p0[m] = mu_for(t[0], tau), mu_for(t[1], tau)
        mu_c1, mu_c0 = mu_for(cc[0], tau), mu_for(cc[1], tau)
        keys = ("h31", "h3p", "h32", "int")
        res = {k: [] for k in keys}
        res.update({k + "_se": [] for k in keys})
        res["n_read"] = []
        rng = rng_for(SEED_CODE["C3"], *code)
        cut = stats.norm.ppf(pi1)
        for _ in range(R):
            v = rng.standard_normal(G)
            e = rng.standard_normal(nT)
            w = sigma * (np.sqrt(lam) * v[tcl] + np.sqrt(1 - lam) * e)
            E = (np.sqrt(rho_e) * rng.standard_normal(G)[tcl] + np.sqrt(1 - rho_e) * rng.standard_normal(nT)) < cut
            A = noisy(rng, E, a)
            B = noisy(rng, E, a)
            J = noisy(rng, E, a)
            E_obs = np.where(A == B, A, J).astype(int)
            lab, n_read = labelled_texts(design, rng, E_obs)
            Et = E[o_text]
            wo = w[o_text]
            d_full = (np.where(Et, mu_f1, mu_f0) + wo + rng.standard_normal(n_obs) > 0).astype(np.float64)
            d_p = (np.where(Et, mu_p1, mu_p0) + wo + rng.standard_normal(n_obs) > 0).astype(np.float64)
            d_c = (np.where(Et[hp], mu_c1, mu_c0) + wo[hp] + rng.standard_normal(len(hp)) > 0).astype(np.float64)
            lab_o = lab[o_text]
            has = lab_o >= 0
            cells_low = np.where(low & has, lab_o, -1)
            cells_lowp = np.where(lowp & has, lab_o, -1)
            cells_high = np.where(high & has, lab_o, -1)
            est, se, _ = cr_diff(d_full, cells_low, o_cl, G)
            res["h31"].append(est)
            res["h31_se"].append(se)
            est, se, _ = cr_diff(d_p, cells_lowp, o_cl, G)
            res["h3p"].append(est)
            res["h3p_se"].append(se)
            est, se = cr_interaction(d_full, cells_low, cells_high, o_cl, G)
            res["int"].append(est)
            res["int_se"].append(se)
            # H3.2: (drop | E=0) - (drop | E=1)  ==  -(diff E=1 minus E=0) of x = d_c - d_p
            est, se, _ = cr_diff(d_c - d_p[hp], cells_high[hp], o_cl[hp], G)
            res["h32"].append(-est if np.isfinite(est) else np.nan)
            res["h32_se"].append(se)
            res["n_read"].append(n_read)
        out = dict(theta=theta, pi1=pi1, kappa=kappa, rho_e=rho_e, family=family, design=design,
                   texts_read=r(np.mean(res["n_read"]), 1), annotator_accuracy=r(a, 3))
        for key in keys:
            est = np.array(res[key], float)
            se = np.array(res[key + "_se"], float)
            ok = np.isfinite(est) & np.isfinite(se)
            lo95 = est - 1.959963984540054 * se
            lo975 = est - 2.241402727604947 * se
            up95 = est + 1.959963984540054 * se
            absent = (est - 1.6448536269514722 * se > -0.10) & (est + 1.6448536269514722 * se < 0.10)
            out[key] = dict(
                true=r(true[key], 3),
                power_a05=r(np.mean(ok & (lo95 > 0)), 3), power_a025=r(np.mean(ok & (lo975 > 0)), 3),
                p_reversed=r(np.mean(ok & (up95 < 0)), 3),
                p_reject_two_sided=r(np.mean(ok & ((lo95 > 0) | (up95 < 0))), 3),
                p_absent_sesoi_0_10=r(np.mean(ok & absent), 3),
                mean_estimate=r(np.nanmean(est), 3), mean_halfwidth=r(1.959963984540054 * np.nanmean(se), 3))
        return out

    rows = []
    thetas = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
    pis = (0.2, 0.35, 0.5, 0.65)
    kappas = (1.0, 0.8, 0.6, 0.4, 0.27)
    for i_t, theta in enumerate(thetas):
        for i_p, pi1 in enumerate(pis):
            for i_k, kappa in enumerate(kappas):
                rows.append(one_scenario(theta, pi1, kappa, 0.9, "A", "census", R_C3, (0, i_t, i_p, i_k)))
    side = []
    for i_t, theta in enumerate(thetas):
        for i_k, kappa in enumerate((1.0, 0.6)):
            for i_d, design in enumerate(("cluster_reps", "targeted", "sub300")):
                side.append(one_scenario(theta, 0.35, kappa, 0.9, "A", design, R_C3, (1, i_t, i_k, i_d)))
            side.append(one_scenario(theta, 0.35, kappa, 0.5, "A", "census", R_C3, (2, i_t, i_k)))
            side.append(one_scenario(theta, 0.35, kappa, 0.9, "B", "census", R_C3, (3, i_t, i_k)))
    # linearised SE vs cluster bootstrap (method check, one scenario, 40 replicates x 400 resamples)
    check = linearisation_check(obs, tcl, G, sigma, lam, tau, real["full"], pi1=0.35, theta=0.10)
    # MDE in nominal theta (linear interpolation over the grid) for the main grid
    mde = []
    for pi1 in pis:
        for kappa in kappas:
            for key in ("h31", "h3p", "h32", "int"):
                for alpha_key in ("power_a05", "power_a025"):
                    pw = [next(x for x in rows if x["theta"] == t and x["pi1"] == pi1 and x["kappa"] == kappa)[key][alpha_key]
                          for t in thetas]
                    val = None
                    for j in range(1, len(thetas)):
                        if pw[j] >= 0.8 and pw[j - 1] < 0.8:
                            val = thetas[j - 1] + (0.8 - pw[j - 1]) * (thetas[j] - thetas[j - 1]) / (pw[j] - pw[j - 1])
                            break
                    mde.append(dict(pi1=pi1, kappa=kappa, hypothesis=key, alpha=alpha_key,
                                    mde80=r(val, 3) if val is not None else (">0.30" if pw[-1] < 0.8 else "check")))
    # Type I error at theta = 0.  Two-sided: the 95% CI excludes 0 on either side (nominal 0.05).
    # One-sided (upper tail): only the lower bound > 0, i.e. a false claim in the predicted direction
    # (nominal 0.025).  Earlier versions labelled the one-sided rate as "type I error at nominal 0.05".
    type1, type1_upper = {}, {}
    for key in ("h31", "h3p", "h32", "int"):
        null_rows = [x for x in rows if x["theta"] == 0.0]
        two = [x[key]["p_reject_two_sided"] for x in null_rows]
        one = [x[key]["power_a05"] for x in null_rows]
        type1[key] = dict(min=r(min(two), 3), max=r(max(two), 3), mean=r(float(np.mean(two)), 3), scenarios=len(two),
                          nominal=0.05, max_p_absent_any_theta=r(max(x[key]["p_absent_sesoi_0_10"] for x in rows), 3))
        type1_upper[key] = dict(min=r(min(one), 3), max=r(max(one), 3), mean=r(float(np.mean(one)), 3),
                                scenarios=len(one), nominal=0.025)
    return dict(calibration=calib, type1_error_alpha05_main_grid=type1,
                type1_error_note="type1_error_alpha05_main_grid: two-sided rate (95% CI excludes 0 on either side), "
                                 "nominal 0.05. upper_tail_rate_alpha05_main_grid: one-sided rate (95% CI lower bound "
                                 "> 0 only, a false claim in the predicted direction), nominal 0.025. Versions before "
                                 "this correction reported the one-sided rate under the two-sided label.",
                upper_tail_rate_alpha05_main_grid=type1_upper,
                model="probit threshold model on the real 3,900 TEST-fraud observations (30 partitions x 130 items): "
                      "D_c = 1[mu(c, cell, E) + w_text + eps > 0] for condition c in FULL / PURGED@0.8 (all observations) and "
                      "CONTROL-R@0.8 (exposed observations, one draw), cell = FULL stratum x low-similarity flag of c "
                      "(s_c < 0.3); w_text = sigma (sqrt(lam) v_cluster + sqrt(1-lam) e_text), shared by all conditions; "
                      "cell recalls equal the real M1 recalls; E = evidence present, Gaussian copula with prevalence pi1 "
                      "and latent within-cluster correlation rho_e; labels: two annotators + adjudicator, symmetric accuracy "
                      "from kappa. Family A: recall gap theta in every cell whose training similarity under its own condition "
                      "is low (s_c < 0.3), 0 elsewhere (the reading of the condition-invariant profile in A2); family B: one "
                      "latent shift in every cell (sized to give gap theta in the FULL low stratum)",
                hypotheses={"h31": "FULL, observations with s_full < 0.3: recall(E=1) - recall(E=0)",
                            "h3p": "PURGED@0.8, observations with s_purged < 0.3 (includes formerly exposed texts): recall(E=1) - recall(E=0)",
                            "h32": "exposed observations (R2 flag at 0.8): [CONTROL-R - PURGED recall | E=0] - [same | E=1]",
                            "int": "FULL: [recall gap, s_full < 0.3] - [recall gap, exposed] (derived interaction)"},
                inference="cell means over observations, cluster-robust (linearised) SE with 0.8 lexical similarity clusters; "
                          "supported = 95% CI lower bound > 0 (also at alpha 0.025 = Holm first step for 2 tests); "
                          "absent = 90% CI inside +/- 0.10",
                R=R_C3, linearisation_check=check, main=compact(rows), side=compact(side), mde=compact(mde))


def linearisation_check(obs, tcl, G, sigma, lam, tau, r_full, pi1, theta, reps=40, B=400):
    rng = rng_for(SEED_CODE["C3_boot"], 0)
    o_text = obs["text"]
    o_cl = tcl[o_text]
    low = obs["stratum"] == 0
    nT = len(tcl)
    r1, r0 = calibrate_cells(r_full[0], theta, pi1, "A")
    mu = (mu_for(r1, tau), mu_for(r0, tau))
    idx = np.flatnonzero(low)
    cl_low = o_cl[idx]
    ucl, inv = np.unique(cl_low, return_inverse=True)
    ratios = []
    for _ in range(reps):
        v = rng.standard_normal(G)
        e = rng.standard_normal(nT)
        w = sigma * (np.sqrt(lam) * v[tcl] + np.sqrt(1 - lam) * e)
        E = (np.sqrt(0.9) * rng.standard_normal(G)[tcl] + np.sqrt(0.1) * rng.standard_normal(nT)) < stats.norm.ppf(pi1)
        Et = E[o_text[idx]]
        d = (np.where(Et, mu[0], mu[1]) + w[o_text[idx]] + rng.standard_normal(len(idx)) > 0).astype(float)
        cells = Et.astype(int)
        est, se, _ = cr_diff(d, cells, cl_low, G)
        Wb = rng.multinomial(len(ucl), np.full(len(ucl), 1.0 / len(ucl)), size=B)[:, inv].astype(float)
        n1 = (Wb * Et).sum(1)
        n0 = (Wb * ~Et).sum(1)
        bt = (Wb * (d * Et)).sum(1) / n1 - (Wb * (d * ~Et)).sum(1) / n0
        ratios.append(se / bt.std(ddof=1))
    ratios = np.array(ratios)
    return dict(scenario=dict(theta=theta, pi1=pi1, kappa=1.0, rho_e=0.9, design="census"), reps=reps, B=B,
                mean_ratio_linearised_to_bootstrap_se=r(ratios.mean(), 3),
                range=[r(ratios.min(), 3), r(ratios.max(), 3)])


# =====================================================================================================
# part F: binomial tables for C4 / C5
# =====================================================================================================
def part_f():
    ns = [30, 50, 100, 106, 142, 150, 254, 300, 450, 500]
    ps = [0.02, 0.05, 0.10, 0.20, 0.50]
    wil = [dict(n=n, **{f"p={p:g}": r(wilson_halfwidth(p, n), 3) for p in ps}) for n in ns]
    cp = [dict(n=n, **{f"x={x}": r(clopper_pearson_upper(x, n), 3) for x in (0, 1, 2, 5)}) for n in (50, 100, 150, 300, 450)]
    deff = []
    for m in (3, 4):
        for icc in (0.1, 0.3, 0.5):
            d = 1 + (m - 1) * icc
            deff.append(dict(variants_per_seed=m, icc=icc, design_effect=r(d, 2),
                             effective_n_of_450=r(450 / d, 0), halfwidth_p05_of_450=r(wilson_halfwidth(0.05, 450 / d), 3)))
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
    twop = []
    for n_f in (300, 519, 713):
        for n_l in (150, 300, 500):
            row = dict(n_fraud_effective=n_f, n_legit=n_l)
            for p0 in (0.2, 0.3, 0.5):
                row[f"mde80_at_p={p0:g}"] = r(z * np.sqrt(p0 * (1 - p0) * (1 / n_f + 1 / n_l)), 3)
            twop.append(row)
    return dict(wilson_halfwidth_95=wil, clopper_pearson_upper_95=cp, design_effect=deff,
                two_proportion_mde80=dict(note="normal approximation, alpha 0.05 two-sided, power 0.8, variance at the "
                                               "baseline proportion p in both groups; n_fraud_effective = texts after the "
                                               "cluster design effect (519 = one text per lexical similarity cluster)",
                                          table=twop))


# =====================================================================================================
# report
# =====================================================================================================
def fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, str):
        return x
    return f"{x:.{nd}f}"


def write_md(res):
    L = []
    w = L.append
    A, B, Cc, D, E, F = (res[k] for k in ("A", "B", "C", "D", "E", "F"))
    w("# Simulation-based power and precision analysis for the revised design (Phase 0, G0)")
    w("")
    w("Generated by `src/40_power_sim.py`. No model is trained and no label is created. Evidence labels in sections C-E "
      "are **simulated**; nothing in this file estimates how much EMSCAD fraud carries human-observable textual evidence. "
      "Section A re-analyses saved R2 scores (M1 = TF-IDF word 1-2 gram + LinearSVC); its similarity analysis was done "
      "after R2 and R4 had been seen and is **exploratory**. Vocabulary: *lexical similarity cluster* (connected component "
      "of word 1-2 gram TF-IDF cosine >= 0.8 pairs), *training similarity* s (max cosine of a TEST item to the training rows "
      "of the condition), *sensitivity to near-duplicate removal*. Nothing here is a statement about memorisation.")
    w("")
    w("Machine-readable copy: `results/power_sim.json`. Design document that uses these numbers: "
      "`docs/research/job-scam-novelty/v2/revisi-konstruk-dan-statistik.md`.")
    w("")
    # ---- A
    ch = A["chaining"]
    w("## A. Real structure used by the simulations")
    w("")
    w("### A1. Single-linkage chaining of the 0.8 lexical similarity clusters")
    w("")
    w(f"- Clusters: {ch['clusters_total']:,} in total, {ch['multi_row_clusters']:,} with more than one row; "
      f"{ch['fraud_clusters']} contain fraud ({ch['fraud_clusters_with_legit_rows']} of them also legitimate rows).")
    w("- Largest components (all rows):")
    w("")
    w("| size | fraud rows | min pairwise cosine | share of pairs < 0.8 |")
    w("| ---: | ---: | ---: | ---: |")
    for t in ch["largest_components"]:
        w(f"| {t['size']} | {t['fraud']} | {fmt(t['min_pairwise_cos'])} | {fmt(t['share_pairs_below_0_8'])} |")
    w("")
    q = ch["multi_row_min_pairwise_cos_quantiles"]
    b = ch["multi_row_clusters_with_a_pair_below"]
    w(f"- All {ch['multi_row_clusters']:,} multi-row clusters: minimum pairwise cosine inside the cluster, quantiles "
      f"0 / 1% / 5% / 50% = {q['0']} / {q['0.01']} / {q['0.05']} / {q['0.5']}; clusters containing a pair below "
      f"0.8 / 0.7 / 0.6 / 0.5: {b['0.8']} / {b['0.7']} / {b['0.6']} / {b['0.5']}.")
    fq = ch["multi_fraud_min_pairwise_cos_quantiles"]
    fb = ch["multi_fraud_clusters_with_a_pair_below"]
    fr = ch["fraud_rows_per_fraud_cluster"]
    w(f"- Fraud clusters: fraud rows per cluster 1 / 2-4 / 5-19 / >=20 = {fr['1']} / {fr['2-4']} / {fr['5-19']} / {fr['>=20']} "
      f"clusters (largest {fr['max']} fraud rows). Among the {ch['multi_fraud_clusters']} clusters with two or more fraud "
      f"rows, the minimum pairwise cosine between fraud members has quantiles 0 / 5% / 10% / 25% / 50% = "
      f"{fq['0']} / {fq['0.05']} / {fq['0.1']} / {fq['0.25']} / {fq['0.5']}; {fb['0.8']} contain a pair below 0.8, "
      f"{fb['0.7']} below 0.7, {fb['0.6']} below 0.6.")
    t = A["texts"]
    w(f"- Unique fraud texts (identical normalised text counted once): {t['unique_fraud_texts']} for {t['fraud_rows']} rows; "
      f"exact-duplicate groups spanning two clusters: {t['exact_groups_spanning_clusters']}. Median words: unique fraud texts "
      f"{t['median_words_fraud_unique_texts']}, legitimate rows {t['median_words_legit_rows']}.")
    sc = A["score_checks"]
    w(f"- Check of the saved scores: {sc['units_checked']} units (30 partitions x FULL, PURGED@0.8, 5 CONTROL-R@0.8 draws); "
      f"recall at FPR 1% recomputed here vs the R2 record: max |diff| {sc['rec_fpr1_max_abs_diff']}; weighted AP with unit "
      f"weights vs the R2 record (sklearn): max |diff| {sc['ap_unit_weight_max_abs_diff']}; exposure flag at 0.8 recomputed "
      f"from the dense similarity vs the R2 flag: {sc['exposure_flag_disagreements']} disagreements.")
    w("")
    w("### A2. Recall at FPR 1% by training similarity, per condition (EXPLORATORY, post hoc)")
    w("")
    rb = A["recall_by_train_similarity"]
    w(rb["definition"] + ".")
    w("")
    w("| s bin | FULL n | FULL recall | PURGED@0.8 n | PURGED recall | CONTROL-R@0.8 n (5 draws) | CONTROL-R recall | FULL by fraud-neighbour similarity n | recall |")
    w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for i, lab in enumerate(rb["bins"]):
        f_, p_, c_, ff = rb["FULL"][i], rb["PURGED"][i], rb["CONTROL_R"][i], rb["FULL_by_fraud_neighbour_similarity"][i]
        w(f"| {lab} | {f_['n']} | {fmt(f_['recall'])} | {p_['n']} | {fmt(p_['recall'])} | {c_['n']} | {fmt(c_['recall'])} | {ff['n']} | {fmt(ff['recall'])} |")
    mx = rb["max_between_condition_range_bins_n_ge_100"]
    w("")
    w(f"Largest range of recall between the three conditions in a bin with at least 100 observations in each: "
      f"{fmt(mx['range'])} (bin {mx['bin']}). Reading: within a similarity bin the three conditions give almost the same recall; "
      "the conditions differ mainly in how many TEST fraud items they leave in the low-similarity bins. Observational in s "
      "(items are not assigned to bins at random); one model; recall only (AP not decomposed).")
    w("")
    w("### A3. Strata used for C3 and item consistency")
    w("")
    st = A["strata"]
    w(st["definition"] + ".")
    w("")
    w("| stratum | obs | per partition | items | texts | clusters | recall FULL | PURGED | CONTROL-R | median words | empty profile |")
    w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, v in st["table"].items():
        w(f"| {name} | {v['obs']} | {v['obs_per_partition']} | {v['items']} | {v['texts']} | {v['clusters']} | "
          f"{fmt(v['recall_full'])} | {fmt(v['recall_purged'])} | {fmt(v['recall_control_r'])} | {v['median_words_items']} | {fmt(v['empty_profile_share_items'])} |")
    w("")
    w(f"Items changing stratum between partitions: {fmt(st['share_items_changing_stratum_across_partitions'])}. "
      f"Overall recall FULL {fmt(st['overall_recall_full'])}, PURGED {fmt(st['overall_recall_purged'])}; exposed / unexposed under FULL "
      f"{fmt(st['exposed_recall_full'])} / {fmt(st['unexposed_recall_full'])} (R2 section 8: 0.992 / 0.812).")
    w("")
    w("| consistency (binary pairwise correlation) | p | correlation | pairs |")
    w("| --- | ---: | ---: | ---: |")
    for name, v in A["consistency"].items():
        w(f"| {name} | {fmt(v['p'])} | {fmt(v['pairwise_icc'])} | {v['pairs']} |")
    w("")
    w("Detection of the same item in different partitions is strongly correlated, so the 30 overlapping partitions add little "
      "independent information about items: the effective sample for item-level contrasts is the number of distinct items "
      "and clusters, not the number of item x partition observations.")
    w("")
    # ---- B
    w("## B. C1: cluster-level uncertainty, MDE and equivalence margins")
    w("")
    chk = B["within_partition_bootstrap_check"]
    w(f"Check: within-partition cluster bootstrap of delta_leak_R(0.8) AP for seed {chk['seed']} ({chk['test_clusters']} TEST clusters, "
      f"B = {B_LOCAL}): SD {fmt(chk['boot_sd'], 4)} (R2 section 9: {chk['r2_reported_boot_sd']}), percentile 95% "
      f"[{fmt(chk['percentile_95'][0], 4)}, {fmt(chk['percentile_95'][1], 4)}].")
    w("")
    g = B["global_cluster_bootstrap"]
    w(f"Global cluster bootstrap of the **30-partition mean** (B = {g['B']}, {g['clusters_resampled']:,} clusters): {g['definition']}.")
    w("")
    w("| contrast | metric | mean | SD over partitions | NB SE | cluster SE | cluster / NB | cluster percentile 95% | combined SE |")
    w("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
    for key, v in g["table"].items():
        c, m = key.split("|")
        w(f"| {c} | {'AP' if m == 'ap' else 'recall at FPR 1%'} | {fmt(v['mean'], 4)} | {fmt(v['sd_partitions'], 4)} | {fmt(v['se_nb'], 4)} | "
          f"{fmt(v['se_cluster'], 4)} | {fmt(v['ratio_cluster_to_nb'], 2)} | [{fmt(v['cluster_percentile_95'][0], 4)}, {fmt(v['cluster_percentile_95'][1], 4)}] | {fmt(v['se_combined'], 4)} |")
    w("")
    w("NB SE = Nadeau-Bengio, variance factor 1/30 + 2,682/n_train (n_train = mean PURGED training size "
      f"{g['n_train_for_nb']}). Combined SE = sqrt(NB SE^2 + cluster SE^2): a heuristic upper-side combination of re-split "
      "variation and test-population variation; neither part includes the variation of training sets drawn from a new population.")
    w("")
    dcp = B["decomposition_next_nearest"]
    w(f"Decomposition with the NEXT-NEAREST control ({dcp['source']}). SESOI: AP {dcp['sesoi']['ap']}, recall at FPR 1% "
      f"{dcp['sesoi']['rec_fpr1']} (about twice the SD of FULL over partitions: AP {dcp['sesoi_basis_full_sd_across_partitions']['ap']}, "
      f"recall {dcp['sesoi_basis_full_sd_across_partitions']['rec_fpr1']}). Cluster SE for these contrasts: {dcp['cluster_se_assumption']}.")
    w("")
    w("| metric | component | mean | SD | share > 0 | NB 95% | MDE80 NB K=30 | MDE80 NB K->inf | TOST margin (80%) NB | power at SESOI (NB) | MDE80 combined | TOST margin combined | 95% CI combined |")
    w("| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for metric, rows in dcp["table"].items():
        for name, v in rows.items():
            w(f"| {'AP' if metric == 'ap' else 'rec@FPR1%'} | {name} | {fmt(v['mean'], 4)} | {fmt(v['sd'], 4)} | {fmt(v['share_gt0'], 2)} | "
              f"[{fmt(v['nb_95'][0], 4)}, {fmt(v['nb_95'][1], 4)}] | {fmt(v['mde80_nb_k30'], 4)} | {fmt(v['mde80_nb_k_infinite'], 4)} | "
              f"{fmt(v['tost_margin80_nb'], 4)} | {fmt(v['power_at_sesoi_nb'], 3)} | {fmt(v['mde80_combined'], 4)} | {fmt(v['tost_margin80_combined'], 4)} | "
              f"[{fmt(v['ci95_combined'][0], 4)}, {fmt(v['ci95_combined'][1], 4)}] |")
    w("")
    w("Encoder planning (Phase 1; " + B["encoder_planning"]["note"] + "):")
    w("")
    w("| design | SD multiplier | MDE80 specific AP | MDE80 net-of-random AP | MDE80 specific rec@FPR1% | MDE80 net-of-random rec@FPR1% |")
    w("| --- | ---: | ---: | ---: | ---: | ---: |")
    for v in B["encoder_planning"]["table"]:
        w(f"| {v['design']} | {v['sd_multiplier_vs_linear']} | {fmt(v['mde80_specific_ap'])} | {fmt(v['mde80_net_of_random_ap'])} | "
          f"{fmt(v['mde80_specific_rec_fpr1'])} | {fmt(v['mde80_net_of_random_rec_fpr1'])} |")
    w("")
    # ---- C
    ctab = expand(Cc["table"])
    w("## C. C2: precision of pi0 (share of fraud texts without human-observable textual evidence)")
    w("")
    w(f"Population: {Cc['population']['unique_fraud_texts']} unique fraud texts in {Cc['population']['clusters']} lexical similarity "
      f"clusters. Model: {Cc['model']}. R = {Cc['R']} per scenario. The census and text-sample designs estimate the "
      "text-weighted share; the cluster-representative design estimates the cluster-weighted share (each cluster counted once). "
      "In the simulation both have expectation pi0; in real data they can differ.")
    w("")
    w("Kappa scenarios and their sources (see the agent records cited in the design document): " +
      "; ".join(f"{k}: {v}" for k, v in Cc["kappa_sources"].items()) + ".")
    w("")
    w("Census of all unique fraud texts, rho = 0.9:")
    w("")
    w("| pi0 | kappa | annotator acc. | E[adjudicated] | bias | RMSE | half-width | coverage of pi0 | half-width with true labels | band width | P(CI > 0.5) | P(CI < 0.5) | P(v1 H2 supported) | P(v1 H2 refuted) |")
    w("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for v in ctab:
        if v["design"] == "census" and v["rho"] == 0.9:
            w(f"| {v['pi0']} | {v['kappa']} | {fmt(v['annotator_accuracy'])} | {fmt(v['expected_adjudicated'])} | {fmt(v['bias_adj'])} | {fmt(v['rmse_adj'])} | "
              f"{fmt(v['halfwidth_adj'])} | {fmt(v['coverage_adj'])} | {fmt(v['halfwidth_truth_labels'])} | {fmt(v['band_width'])} | "
              f"{fmt(v['p_adj_ci_above_half'])} | {fmt(v['p_adj_ci_below_half'])} | {fmt(v['p_v1_h2_supported'])} | {fmt(v['p_v1_h2_refuted'])} |")
    w("")
    w("Sampling design and size at pi0 = 0.5 and pi0 = 0.7 (kappa 1.0 = sampling error only):")
    w("")
    w("| pi0 | design | n | rho | kappa | bias | half-width | coverage | RMSE |")
    w("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for v in ctab:
        if v["pi0"] in (0.5, 0.7) and v["kappa"] in (1.0, 0.6, 0.27):
            w(f"| {v['pi0']} | {v['design']} | {v['n']} | {v['rho'] if v['rho'] is not None else '-'} | {v['kappa']} | {fmt(v['bias_adj'])} | "
              f"{fmt(v['halfwidth_adj'])} | {fmt(v['coverage_adj'])} | {fmt(v['rmse_adj'])} |")
    w("")
    # ---- D
    w("## D. C2 gate: pilot kappa")
    w("")
    w(f"R = {D['R']}. v1 rule: {D['rule_v1']}. Revised rule: {D['rule_revised']}. Items independent (one per cluster).")
    w("")
    w("| evidence prevalence | true kappa | n | mean kappa_hat | SD | P(kappa_hat >= 0.6) | P(lower95 >= 0.4) | P(both) |")
    w("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for v in expand(D["table"]):
        w(f"| {v['evidence_prevalence']} | {v['true_kappa']} | {v['n']} | {fmt(v['mean_kappa_hat'])} | {fmt(v['sd_kappa_hat'])} | "
          f"{fmt(v['p_gate_v1_point_ge_0_6'])} | {fmt(v['p_gate_rev_lower95_ge_0_4'])} | {fmt(v['p_gate_both'])} |")
    w("")
    # ---- E
    w("## E. C3: power on the real partition / item / cluster structure")
    w("")
    w("Model: " + E["model"] + ".")
    w("")
    w("Hypotheses: " + "; ".join(f"**{k}** = {v}" for k, v in E["hypotheses"].items()) + ". Inference: " + E["inference"] + ".")
    w("")
    cal = E["calibration"]
    w("Calibration and structure from section A (stratum codes: FULL 0 = s_full < 0.3, 1 = mid, 2 = exposed; PURGED code = "
      "2 x FULL stratum + [s_purged < 0.3]): " + ", ".join(f"{k} {v}" for k, v in cal.items()) + ".")
    w("")
    lc = E["linearisation_check"]
    w(f"Method check: linearised cluster-robust SE / cluster-bootstrap SE (B = {lc['B']}, {lc['reps']} replicates, "
      f"theta {lc['scenario']['theta']}, pi1 {lc['scenario']['pi1']}): mean ratio {fmt(lc['mean_ratio_linearised_to_bootstrap_se'])} "
      f"(range {fmt(lc['range'][0])}-{fmt(lc['range'][1])}).")
    w("")
    w("Type I error over the 20 theta = 0 scenarios of the main grid (Monte Carlo SE about 0.01 per scenario). "
      "Two-sided (95% CI excludes 0 on either side; nominal 0.05), with the largest P(absent) anywhere in the grid: " +
      "; ".join(f"{k} {v['min']}-{v['max']} (mean {v['mean']}), max P(absent) {v['max_p_absent_any_theta']}"
                for k, v in E["type1_error_alpha05_main_grid"].items()) +
      ". One-sided upper tail (lower bound > 0 only, a false claim in the predicted direction; nominal 0.025): " +
      "; ".join(f"{k} {v['min']}-{v['max']} (mean {v['mean']})"
                for k, v in E["upper_tail_rate_alpha05_main_grid"].items()) +
      ". Correction: earlier versions of this report gave the one-sided rates under the label 'type I error at "
      "nominal 0.05'. H3.2 exceeds its nominal level when evidence is rare (sparse cells): its confirmatory use "
      "would need a cluster bootstrap or permutation reference rather than the normal approximation.")
    w("")
    w(f"Main grid (census of unique fraud texts, rho_e = 0.9, family A, R = {E['R']}). Power at alpha 0.05 (two-sided 95% CI "
      "lower bound > 0) / 0.025 (Holm first step of two); true = simulated true recall gap on the recall scale.")
    w("")
    w("| theta | pi1 | kappa | H3.1 true | H3.1 power .05 / .025 | H3.1 half-width | H3.P true | H3.P power .05 / .025 | H3.P half-width | H3.2 true | H3.2 power .05 / .025 | H3.2 half-width | interaction power .05 | P(absent, 0.10) H3.1 / H3.P |")
    w("| ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |")
    for v in expand(E["main"]):
        w(f"| {v['theta']} | {v['pi1']} | {v['kappa']} | {fmt(v['h31']['true'])} | {fmt(v['h31']['power_a05'])} / {fmt(v['h31']['power_a025'])} | "
          f"{fmt(v['h31']['mean_halfwidth'])} | {fmt(v['h3p']['true'])} | {fmt(v['h3p']['power_a05'])} / {fmt(v['h3p']['power_a025'])} | "
          f"{fmt(v['h3p']['mean_halfwidth'])} | {fmt(v['h32']['true'])} | {fmt(v['h32']['power_a05'])} / {fmt(v['h32']['power_a025'])} | "
          f"{fmt(v['h32']['mean_halfwidth'])} | {fmt(v['int']['power_a05'])} | {fmt(v['h31']['p_absent_sesoi_0_10'])} / {fmt(v['h3p']['p_absent_sesoi_0_10'])} |")
    w("")
    w("MDE at 80% power, in nominal theta (linear interpolation over the theta grid; '>0.30' = not reached):")
    w("")
    w("| pi1 | kappa | H3.1 (.05) | H3.1 (.025) | H3.P (.05) | H3.P (.025) | H3.2 (.05) | H3.2 (.025) | interaction (.05) |")
    w("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    mtab = expand(E["mde"])
    for pi1 in (0.2, 0.35, 0.5, 0.65):
        for kappa in (1.0, 0.8, 0.6, 0.4, 0.27):
            g_ = {(x["hypothesis"], x["alpha"]): x["mde80"] for x in mtab if x["pi1"] == pi1 and x["kappa"] == kappa}
            w(f"| {pi1} | {kappa} | {g_[('h31', 'power_a05')]} | {g_[('h31', 'power_a025')]} | {g_[('h3p', 'power_a05')]} | "
              f"{g_[('h3p', 'power_a025')]} | {g_[('h32', 'power_a05')]} | {g_[('h32', 'power_a025')]} | {g_[('int', 'power_a05')]} |")
    w("")
    w("Side scenarios (pi1 = 0.35): annotation designs (cluster_reps = one text per cluster, label propagated to the cluster; "
      "targeted = cluster representatives plus every text that is low-similarity under FULL or PURGED; sub300 = 300 random "
      "texts), rho_e = 0.5, family B.")
    w("")
    w("| theta | kappa | design | texts read | rho_e | family | H3.1 true / power | H3.P true / power | H3.2 true / power | interaction true / power |")
    w("| ---: | ---: | --- | ---: | ---: | --- | --- | --- | --- | --- |")
    for v in expand(E["side"]):
        w(f"| {v['theta']} | {v['kappa']} | {v['design']} | {v['texts_read']} | {v['rho_e']} | {v['family']} | "
          f"{fmt(v['h31']['true'])} / {fmt(v['h31']['power_a05'])} | {fmt(v['h3p']['true'])} / {fmt(v['h3p']['power_a05'])} | "
          f"{fmt(v['h32']['true'])} / {fmt(v['h32']['power_a05'])} | {fmt(v['int']['true'])} / {fmt(v['int']['power_a05'])} |")
    w("")
    # ---- F
    w("## F. C4 / C5: binomial precision")
    w("")
    w("Wilson 95% half-width:")
    w("")
    ps = [k for k in F["wilson_halfwidth_95"][0] if k != "n"]
    w("| n | " + " | ".join(ps) + " |")
    w("| ---: | " + " | ".join("---:" for _ in ps) + " |")
    for v in F["wilson_halfwidth_95"]:
        w(f"| {v['n']} | " + " | ".join(fmt(v[p]) for p in ps) + " |")
    w("")
    w("Clopper-Pearson one-sided-equivalent upper 97.5% bound for x events in n (e.g. false flips on benign look-alikes):")
    w("")
    xs = [k for k in F["clopper_pearson_upper_95"][0] if k != "n"]
    w("| n | " + " | ".join(xs) + " |")
    w("| ---: | " + " | ".join("---:" for _ in xs) + " |")
    for v in F["clopper_pearson_upper_95"]:
        w(f"| {v['n']} | " + " | ".join(fmt(v[x]) for x in xs) + " |")
    w("")
    w("Design effect for variants nested in seed postings (450 variants):")
    w("")
    w("| variants per seed | ICC | design effect | effective n | half-width at p = 0.05 |")
    w("| ---: | ---: | ---: | ---: | ---: |")
    for v in F["design_effect"]:
        w(f"| {v['variants_per_seed']} | {v['icc']} | {v['design_effect']} | {v['effective_n_of_450']} | {fmt(v['halfwidth_p05_of_450'])} |")
    w("")
    tp = F["two_proportion_mde80"]
    w("Two-proportion MDE at 80% power (e.g. share of texts with evidence, fraud versus legitimate; " + tp["note"] + "):")
    w("")
    pcols = [k for k in tp["table"][0] if k.startswith("mde80")]
    w("| effective fraud n | legit n | " + " | ".join(pcols) + " |")
    w("| ---: | ---: | " + " | ".join("---:" for _ in pcols) + " |")
    for v in tp["table"]:
        w(f"| {v['n_fraud_effective']} | {v['n_legit']} | " + " | ".join(fmt(v[c]) for c in pcols) + " |")
    w("")
    w("## Assumptions (all simulations)")
    w("")
    for a_ in res["assumptions"]:
        w(f"- {a_}")
    w("")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


ASSUMPTIONS = [
    "Evidence labels are simulated. Their prevalence (pi0 = 1 - pi1), within-cluster correlation and relation to detection "
    "are scenario parameters, not estimates; the regex no-cue shares reproduced in reviewer_probes.md (RP72 / RP77: 68-79% "
    "of 713 unique fraud texts) and Sun et al.'s LLM 0-flag share (15 of 556 fraud postings) only bracket plausible ranges.",
    "Annotators: two independent annotators and one adjudicator, conditionally independent given the true label, with equal "
    "sensitivity and specificity (a), solved from Cohen's kappa at the scenario prevalence. Real annotators are usually "
    "correlated and asymmetric; correlated errors make kappa look better than accuracy, so these scenarios are optimistic.",
    "Prior kappa values come from other tasks (trafficking suspicion, Vietnamese abnormality classes, one human versus GPT-4o "
    "per flag); none is a human-human agreement on job-fraud textual evidence.",
    "Detection outcomes in part E follow a probit threshold model calibrated to M1 (TF-IDF + LinearSVC) on the R2 partitions: "
    "stratum recall, within-item consistency across partitions and within-cluster consistency are taken from the real data; "
    "the evidence effect is imposed by scenario (family A: recall gap only where training similarity is low; family B: a "
    "constant latent shift). Encoders may behave differently.",
    "The low-similarity stratum cut (s_full < 0.3) was chosen from the FULL recall-by-similarity profile in section A, before "
    "any evidence label exists; it does not use evidence labels, but it is data-informed and must be fixed before annotation.",
    "Power is computed with a linearised cluster-robust SE (checked against a cluster bootstrap); the planned analysis uses a "
    "cluster bootstrap over 0.8 lexical similarity clusters. Overlapping partitions are pooled; their repetition is handled by "
    "clustering, not counted as independent information.",
    "C1 cluster-level SEs for contrasts involving NEXT-NEAREST are scaled from the R2 net-of-random contrast (no saved scores). "
    "The combined SE adds re-split and test-population variance and is a heuristic.",
    "Superpopulation inference: the target is the population of fraud postings (and templates) that EMSCAD samples, not the "
    "866 rows themselves; a census of EMSCAD still has sampling uncertainty under this target.",
]


def main():
    need(C.DATA_FILE)
    for path in (R2_DIR / "clusters_word12_t80.npy", R2_DIR / "exact_groups.npy",
                 C.RESULTS_DIR / "replication_independent.json"):
        need(path)
    frame = C.load_dataset()
    texts = C.concat_text(frame)
    y = frame["fraudulent"].to_numpy().astype(np.int64)
    clusters = np.load(R2_DIR / "clusters_word12_t80.npy")
    exact = np.load(R2_DIR / "exact_groups.npy")
    X = C.similarity_matrix(texts, "word12")
    print("A: structure", flush=True)
    A, obs, scores, pop = part_a(texts, y, clusters, exact, X, frame)
    del X
    repl = C.read_json(C.RESULTS_DIR / "replication_independent.json")
    print("B: C1", flush=True)
    B = part_b(y, clusters, scores, repl)
    print("C: C2 precision", flush=True)
    Cc = part_c(pop)
    print("D: kappa gate", flush=True)
    D = part_d()
    print("E: C3 power", flush=True)
    E = part_e(obs, pop, A["consistency"])
    print("F: binomial tables", flush=True)
    F = part_f()
    res = dict(script="src/40_power_sim.py",
               inputs=["data/fake_job_postings.csv (sha256 checked by common.load_dataset)",
                       "artifacts/r2/clusters_word12_t80.npy", "artifacts/r2/exact_groups.npy",
                       "artifacts/r2/conditions/part_<seed>.npz", "artifacts/r2/runs/M1/<seed>/*.npz",
                       "results/replication_independent.json"],
               replicates=dict(B_global=B_GLOBAL, B_local=B_LOCAL, R_C2=R_C2, R_gate=R_GATE, R_C3=R_C3),
               A=A, B=B, C=Cc, D=D, E=E, F=F, assumptions=ASSUMPTIONS)
    C.write_json(OUT_JSON, res)
    write_md(res)
    print("written", OUT_JSON.name, OUT_JSON.stat().st_size, "bytes;", OUT_MD.name, OUT_MD.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
