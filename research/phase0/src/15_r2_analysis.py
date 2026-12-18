"""R2 steps 6-9 - effects, uncertainty, per-item sensitivity, sanity summary, report.

Reads the step 12/13/14 outputs (no model is fitted here) and writes

  results/controlled_experiment_long.csv.gz   partition x condition x model x policy x metric
  results/controlled_experiment_summary.json
  results/controlled_experiment.md

Positive delta = the second condition of the contrast is worse.
"""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import math

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

import common as C
import r2lib as R

BOOT_DRAWS = 2000
BOOT_PARTITIONS = 5
LONG_LIMIT = 400_000
POLICY_METRICS = {
    "threshold-free": ["ap", "roc_auc", "rec_fpr1", "rec_fpr5"],
    "default": ["default_f1", "default_prec", "default_rec", "default_val_f1"],
    "leakyval": ["leakyval_f1", "leakyval_prec", "leakyval_rec", "leakyval_val_f1", "leakyval_optimism"],
    "cleanval": ["cleanval_f1", "cleanval_prec", "cleanval_rec", "cleanval_val_f1", "cleanval_optimism",
                 "cleanval_secondmodel_test_f1"],
    "oracle": ["oracle_f1", "oracle_prec", "oracle_rec"],
}
METRICS = [m for ms in POLICY_METRICS.values() for m in ms]
POLICY_OF = {m: p for p, ms in POLICY_METRICS.items() for m in ms}
MAIN_METRICS = ["ap", "rec_fpr1", "rec_fpr5", "roc_auc", "default_f1", "leakyval_f1", "cleanval_f1",
                "oracle_f1", "default_rec", "leakyval_rec", "cleanval_rec"]


def _load(path_name, module_name):
    spec = importlib.util.spec_from_file_location(module_name, C.ROOT / "src" / path_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COND = _load("12_r2_conditions.py", "r2_conditions")
MODELS = _load("13_r2_models.py", "r2_models")


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_records():
    MODELS.setup_state()
    tasks = MODELS.all_tasks(["M1", "M2", "M3", "M4"])
    missing = [t for t in tasks if not MODELS.unit_done(*t)]
    if missing:
        raise SystemExit(f"{len(missing)} units missing; run src/13_r2_models.py first (e.g. {missing[:3]})")
    records = [MODELS.load_unit(*t)["record"] for t in tasks]
    frame = pd.DataFrame(records)
    frame["tau"] = frame["base"].str.extract(r"@([0-9.]+)$")[0].astype(float)
    return frame


def per_condition(frame):
    """Mean over random draws within (model, seed, base)."""
    return frame.groupby(["model", "seed", "base"], sort=True)[METRICS + ["n_train", "n_fraud", "n_legit"]].mean()


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def nb_interval(deltas, n_test, n_train, level=0.95):
    deltas = np.asarray(deltas, float)
    k = len(deltas)
    mean = float(deltas.mean())
    sd = float(deltas.std(ddof=1))
    factor = 1.0 / k + n_test / n_train
    se = math.sqrt(factor * sd ** 2)
    tcrit = float(stats.t.ppf(0.5 + level / 2, k - 1))
    t_stat = mean / se if se > 0 else (0.0 if mean == 0 else math.copysign(math.inf, mean))
    p = float(2 * stats.t.sf(abs(t_stat), k - 1)) if se > 0 else (1.0 if mean == 0 else 0.0)
    naive_se = sd / math.sqrt(k)
    return dict(k=k, mean=mean, sd=sd, share_gt0=float((deltas > 0).mean()),
                share_lt0=float((deltas < 0).mean()), median=float(np.median(deltas)),
                nb_lo=mean - tcrit * se, nb_hi=mean + tcrit * se, nb_t=t_stat, nb_p=p,
                naive_lo=mean - tcrit * naive_se, naive_hi=mean + tcrit * naive_se,
                n_test=n_test, n_train=n_train)


def decide(ci, margin):
    lo, hi, mean = ci["nb_lo"], ci["nb_hi"], ci["mean"]
    if lo > 0:
        return "supported"
    if hi < 0:
        return "excludes 0, reversed"
    if lo >= -margin and hi <= margin:
        return "absent"
    return "inconclusive"


def holm(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def contrasts(available):
    out = []
    for tau in R.TAUS:
        t = R.tau_key(tau)
        out += [(f"delta_total@{t}", "FULL", f"PURGED@{t}"),
                (f"delta_size@{t}", "FULL", f"CONTROL-R@{t}"),
                (f"delta_leak_R@{t}", f"CONTROL-R@{t}", f"PURGED@{t}"),
                (f"delta_leak_N@{t}", f"CONTROL-N@{t}", f"PURGED@{t}"),
                (f"delta_leak_M@{t}", f"CONTROL-M@{t}", f"PURGED@{t}")]
    out += [("delta_exact_T", "FULL", "EXACT-DEDUP-T"), ("delta_exact_G", "FULL", "EXACT-DEDUP-G"),
            ("delta_exactT_to_purged@0.8", "EXACT-DEDUP-T", "PURGED@0.8"),
            ("delta_total_TV@0.8", "FULL", "PURGED-TV@0.8"),
            ("delta_TV_vs_T@0.8", "PURGED@0.8", "PURGED-TV@0.8"),
            ("eq_delta_total@0.8", "FULL-eq", "PURGED-eq@0.8"),
            ("eq_delta_leak_R@0.8", "CONTROL-R-eq@0.8", "PURGED-eq@0.8"),
            ("eq_delta_exact_T", "FULL-eq", "EXACT-DEDUP-T-eq"),
            ("char5_delta_leak_R@0.8", "CONTROL-R-char5@0.8", "PURGED-char5@0.8"),
            ("char5_delta_total@0.8", "FULL", "PURGED-char5@0.8")]
    return [c for c in out if c[1] in available and c[2] in available]


def effect_table(cond):
    rows = []
    n_test = 2682
    for model, part in cond.groupby(level="model"):
        part = part.droplevel("model")
        bases = set(part.index.get_level_values("base"))
        for name, a, b in contrasts(bases):
            A = part.xs(a, level="base")
            B = part.xs(b, level="base")
            seeds = A.index.intersection(B.index)
            if len(seeds) < 3:
                continue
            n_train = float(min(A.loc[seeds, "n_train"].mean(), B.loc[seeds, "n_train"].mean()))
            for metric in METRICS:
                d = (A.loc[seeds, metric] - B.loc[seeds, metric]).to_numpy()
                ci = nb_interval(d, n_test, n_train)
                rows.append(dict(model=model, contrast=name, a=a, b=b, metric=metric, policy=POLICY_OF[metric],
                                 a_mean=float(A.loc[seeds, metric].mean()), b_mean=float(B.loc[seeds, metric].mean()),
                                 **ci))
    table = pd.DataFrame(rows)
    # Holm over the secondary family: delta_leak_{R,N,M}(tau), AP, M1
    fam = (table.model == "M1") & (table.metric == "ap") & table.contrast.str.match(r"delta_leak_[RNM]@")
    table["holm_p_secondary_family"] = np.nan
    table.loc[fam, "holm_p_secondary_family"] = holm(table.loc[fam, "nb_p"].to_numpy())
    return table


# --------------------------------------------------------------------------
# bootstrap over TEST lexical clusters
# --------------------------------------------------------------------------
def cluster_bootstrap(y, clusters):
    out = []
    for seed in R.partition_seeds(BOOT_PARTITIONS):
        part = COND.load_partition(seed)
        test = part["test"]
        yt = y[test]
        purged = MODELS.load_unit("M1", seed, "PURGED@0.8")["s_test"]
        controls = [MODELS.load_unit("M1", seed, f"CONTROL-R@0.8#{d}")["s_test"] for d in range(R.N_DRAWS_R)]
        cl = clusters[test]
        uniq, inv = np.unique(cl, return_inverse=True)
        members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
        rng = np.random.default_rng([seed, 2003, BOOT_DRAWS])
        deltas = np.empty(BOOT_DRAWS)
        for b in range(BOOT_DRAWS):
            pick = rng.integers(0, len(uniq), len(uniq))
            idx = np.concatenate([members[g] for g in pick])
            yb = yt[idx]
            ctrl = np.mean([average_precision_score(yb, s[idx]) for s in controls])
            deltas[b] = ctrl - average_precision_score(yb, purged[idx])
        point = np.mean([average_precision_score(yt, s) for s in controls]) - average_precision_score(yt, purged)
        out.append(dict(seed=seed, n_test_clusters=int(len(uniq)), point=float(point),
                        lo=float(np.percentile(deltas, 2.5)), hi=float(np.percentile(deltas, 97.5)),
                        boot_sd=float(deltas.std(ddof=1)), share_gt0=float((deltas > 0).mean())))
    return out


# --------------------------------------------------------------------------
# per-item sensitivity (step 7)
# --------------------------------------------------------------------------
def percentile_among(neg_scores_sorted, values):
    return np.searchsorted(neg_scores_sorted, values, side="left") / len(neg_scores_sorted)


def per_item(y):
    group_rows, item_rows = [], []
    for seed in R.partition_seeds():
        part = COND.load_partition(seed)
        test = part["test"]
        yt = y[test]
        full = MODELS.load_unit("M1", seed, "FULL")["s_test"]
        for tau in R.TAUS:
            t = R.tau_key(tau)
            exposed = part["exposure"][f"test_exposed@{t}"]
            legit_exp = part["exposure"][f"test_legit_exposed_legit@{t}"]
            purged = MODELS.load_unit("M1", seed, f"PURGED@{t}")["s_test"]
            controls = [MODELS.load_unit("M1", seed, f"CONTROL-R@{t}#{d}")["s_test"] for d in range(R.N_DRAWS_R)]
            for name, scores_list in (("FULL", [full]), ("CONTROL-R", controls), ("PURGED", [purged])):
                for l_val in (1, 0):
                    sel = (yt == 1) & (exposed == bool(l_val))
                    if not sel.any():
                        continue
                    r1, rd = [], []
                    for s in scores_list:
                        neg = np.sort(s[yt == 0])[::-1]
                        thr = neg[int(np.floor(0.01 * len(neg)))]
                        r1.append(float((s[sel] > thr).mean()))
                        rd.append(float((s[sel] > 0).mean()))
                    group_rows.append(dict(seed=seed, tau=tau, condition=name, exposure=l_val,
                                           n_items=int(sel.sum()), rec_fpr1=float(np.mean(r1)),
                                           rec_default=float(np.mean(rd))))
            if tau != R.MAIN_TAU:
                continue
            neg_full = np.sort(full[yt == 0])
            pct_full = percentile_among(neg_full, full)
            for target, scores_list in (("PURGED", [purged]), ("CONTROL-R", controls)):
                d_score = np.mean([s - full for s in scores_list], axis=0)
                d_pct = np.mean([percentile_among(np.sort(s[yt == 0]), s) - pct_full for s in scores_list], axis=0)
                flip_off = np.mean([(full > 0) & (s <= 0) for s in scores_list], axis=0)
                flip_on = np.mean([(full <= 0) & (s > 0) for s in scores_list], axis=0)
                for kind, sel in (("fraud", yt == 1), ("legit_with_legit_neighbour", (yt == 0) & legit_exp),
                                  ("legit_without_legit_neighbour", (yt == 0) & ~legit_exp)):
                    for i in np.flatnonzero(sel):
                        item_rows.append(dict(seed=seed, target=target, kind=kind,
                                              exposure=int(exposed[i]) if kind == "fraud" else int(legit_exp[i]),
                                              d_score=float(d_score[i]), d_pct=float(d_pct[i]),
                                              flip_off=float(flip_off[i]), flip_on=float(flip_on[i]),
                                              full_detected=bool(full[i] > 0)))
    groups = pd.DataFrame(group_rows)
    items = pd.DataFrame(item_rows)
    group_summary = (groups.groupby(["tau", "condition", "exposure"])
                     .agg(rec_fpr1=("rec_fpr1", "mean"), rec_fpr1_sd=("rec_fpr1", "std"),
                          rec_default=("rec_default", "mean"), rec_default_sd=("rec_default", "std"),
                          n_items_mean=("n_items", "mean"), partitions=("seed", "nunique"))
                     .reset_index())

    def q(x, p):
        return float(np.percentile(x, p))
    item_summary = []
    for (target, kind, exposure), g in items.groupby(["target", "kind", "exposure"]):
        item_summary.append(dict(target=target, kind=kind, exposure=int(exposure), n_item_partitions=int(len(g)),
                                 d_score_median=q(g.d_score, 50), d_score_q25=q(g.d_score, 25),
                                 d_score_q75=q(g.d_score, 75),
                                 d_pct_median=q(g.d_pct, 50), d_pct_q25=q(g.d_pct, 25), d_pct_q75=q(g.d_pct, 75),
                                 share_flip_off=float(g.flip_off.mean()), share_flip_on=float(g.flip_on.mean()),
                                 share_full_detected=float(g.full_detected.mean())))
    # exposure gap per partition: recall(l=1) - recall(l=0), by condition, tau 0.8
    gap = []
    g8 = groups[groups.tau == R.MAIN_TAU].pivot_table(index=["seed", "condition"], columns="exposure",
                                                      values=["rec_fpr1", "rec_default"])
    for cond_name in ("FULL", "CONTROL-R", "PURGED"):
        sub = g8.xs(cond_name, level="condition")
        for metric in ("rec_fpr1", "rec_default"):
            d = (sub[(metric, 1)] - sub[(metric, 0)]).dropna()
            gap.append(dict(condition=cond_name, metric=metric, mean_gap_exposed_minus_unexposed=float(d.mean()),
                            sd=float(d.std(ddof=1)), share_gt0=float((d > 0).mean()), partitions=int(len(d))))
    return group_summary, pd.DataFrame(item_summary), pd.DataFrame(gap)


# --------------------------------------------------------------------------
# sanity summary
# --------------------------------------------------------------------------
def sanity(frame, cond_json, runs_json):
    checks = {}
    for name, entry in cond_json["sanity_checks"].items():
        checks[name] = dict(passed=entry["passed"] == entry["n"], detail=f"{entry['passed']}/{entry['n']}"
                            + (f"; max similarity seen {entry['max_similarity_seen']:.6f}"
                               if "max_similarity_seen" in entry else ""))
    checks["model_units_no_test_or_val_row_in_train"] = dict(
        passed=bool((frame.train_val_test_overlap == 0).all()),
        detail=f"{int((frame.train_val_test_overlap == 0).sum())}/{len(frame)} units (main and clean-validation models)")
    same = frame.groupby("seed").agg(t=("test_crc", "nunique"), v=("val_crc", "nunique"))
    checks["test_and_val_identical_across_conditions_and_models"] = dict(
        passed=bool((same.t == 1).all() and (same.v == 1).all()),
        detail=f"one TEST and one VAL checksum per partition in {int(((same.t == 1) & (same.v == 1)).sum())}/{len(same)} partitions")
    checks["features_fitted_on_training_rows_only"] = dict(
        passed=bool(frame.idf_check.all() and (frame.min_train_df_kept >= 2).all()),
        detail="every unit: kept columns have training df >= 2 and max idf = ln((1+n_train)/3)+1 "
               f"({int(frame.idf_check.sum())}/{len(frame)})")
    full_m1 = frame[(frame.model == "M1") & (frame.base == "FULL") & frame.seed.isin([42, 43, 44])]
    pilot = {r["seed"]: r for r in C.read_json(C.RESULTS_DIR / "pilot_models.json")["split"] if r["split"] == "random"}
    ok = all(row.ap == pilot[row.seed]["prauc"] and abs(row.default_f1 - pilot[row.seed]["f1"]) < 1e-12
             for row in full_m1.itertuples())
    checks["full_equals_v1_random_split_model"] = dict(
        passed=bool(ok and len(full_m1) == 3),
        detail="M1 FULL of partitions 0-2 (seeds 42-44): AP equal to pilot_models.json bit for bit, F1 within 1e-12")
    eq_same = []
    for seed, g in frame[frame.model == "M1"].groupby("seed"):
        a = g.set_index("condition")
        eq_same.append(a.loc["PURGED-eq@0.8", "ap"] == a.loc["PURGED@0.8", "ap"]
                       and a.loc["CONTROL-R-eq@0.8", "ap"] == a.loc["CONTROL-R@0.8#0", "ap"])
    checks["equalised_purged_and_control_equal_unequalised"] = dict(
        passed=bool(all(eq_same)),
        detail="PURGED-eq/CONTROL-R-eq already have the minimum counts, so they must reproduce PURGED(0.8)/CONTROL-R(0.8) draw 0")
    checks["label_permutation_ap_near_base_rate"] = dict(
        passed=runs_json["label_permutation"]["passed"],
        detail=f"mean permuted AP {runs_json['label_permutation']['mean_ap_permuted']:.4f} vs base rate "
               f"{runs_json['label_permutation']['mean_base_rate']:.4f}")
    row = runs_json["row_order"]
    checks["row_order_invariance"] = dict(
        passed=row["passed"],
        detail="; ".join(f"{r['condition']}: |dAP| {r['ap_abs_diff']:.2e}, max |d score| {r['max_abs_score_diff']:.2e}, "
                         f"default decisions identical {r['default_decisions_identical']}" for r in row["runs"]))
    return checks


# --------------------------------------------------------------------------
# long file
# --------------------------------------------------------------------------
def long_frame(frame):
    rows = frame[["seed", "model", "condition", "base", "draw"] + METRICS].melt(
        id_vars=["seed", "model", "condition", "base", "draw"], var_name="metric", value_name="value")
    rows["policy"] = rows["metric"].map(POLICY_OF)
    rows["partition"] = rows["seed"] - R.SEED0
    rows = rows[["partition", "seed", "model", "condition", "base", "draw", "policy", "metric", "value"]]
    return rows.sort_values(["model", "seed", "condition", "policy", "metric"]).reset_index(drop=True)


def write_gz_csv(frame, path):
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, float_format="%.6g", lineterminator="\n")
    data = buffer.getvalue().encode()
    with open(path, "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as handle:
            handle.write(data)
    return path.stat().st_size


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if isinstance(x, float) else str(x)


def f3(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def eff_row(t, model, contrast, metric):
    sel = t[(t.model == model) & (t.contrast == contrast) & (t.metric == metric)]
    return None if sel.empty else sel.iloc[0]


def md_effect_lines(t, model, names, metrics, label=None):
    lines = ["| Contrast | Metric | K | mean | SD | share > 0 | NB 95% interval | naive 95% interval |",
             "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |"]
    for name in names:
        for metric in metrics:
            r = eff_row(t, model, name, metric)
            if r is None:
                continue
            lines.append(f"| {name} | {metric} | {r.k} | {fmt(r['mean'])} | {f3(r.sd)} | {f3(r.share_gt0, 2)} | "
                         f"[{fmt(r.nb_lo)}, {fmt(r.nb_hi)}] | [{fmt(r.naive_lo)}, {fmt(r.naive_hi)}] |")
    return lines


def report(summary, effects, cond_means, groups, items, gaps, boot, checks, cond_json, feature_json, long_info):
    P = summary["primary"]
    L = []
    w = L.append
    w("# R2 - controlled linear experiment: results")
    w("")
    w("Generated by `src/15_r2_analysis.py` from the outputs of `src/10`-`14`. Pre-specification: "
      "`controlled_experiment_plan.md` (written before any purged or control condition was trained). "
      "Positive delta = the second condition of the contrast is worse. K = number of partitions "
      "(overlapping random 70/15/15 splits, not independent replications). Phase 0 scope: linear and "
      "nearest-neighbour models only.")
    w("")
    w("## 1. Primary result (pre-specified)")
    w("")
    w(f"Primary contrast: delta_leak_R(0.8) = AP(CONTROL-R(0.8), mean of 5 draws) - AP(PURGED(0.8)), M1, K = {P['ap']['k']}.")
    w("")
    w("| Metric | mean | SD | share > 0 | NB corrected 95% interval | margin | decision |")
    w("| --- | ---: | ---: | ---: | --- | ---: | --- |")
    for metric, margin in (("ap", 0.01), ("rec_fpr1", 0.02)):
        r = P[metric]
        w(f"| {metric} | {fmt(r['mean'], 4)} | {f3(r['sd'], 4)} | {f3(r['share_gt0'], 2)} | "
          f"[{fmt(r['nb_lo'], 4)}, {fmt(r['nb_hi'], 4)}] | +/-{margin} | **{r['decision']}** |")
    w("")
    w(f"Overall (intersection-union over the two co-primaries): **{P['overall']}**.")
    w("")
    w("## 2. Method in brief")
    w("")
    fc = feature_json
    w(f"- Features: per-condition `TfidfVectorizer(1-2 gram, min_df=2, sublinear_tf)` fitted on the condition's training rows, "
      f"computed from a fixed count index (back-end `{fc['primary_backend']}`). Step-2 check on partitions 0-2: the exact "
      f"back-end reproduces per-condition `TfidfVectorizer` matrices (max abs entry difference "
      f"{max(r['exact_max_abs_train_entry_diff'] for r in fc['partitions']):.1e}) and the v1 AP/F1 bit for bit; "
      f"the hashed back-end (2**21) differs by at most {fc['hash_max_abs_ap_diff']:.4f} AP and "
      f"{fc['hash_max_abs_f1_diff']:.4f} F1 (within the 0.005 AP tolerance, but not identical), so it was not used.")
    w("- Conditions, models, threshold policies and contrasts exactly as in the plan. M1 = TF-IDF word 1-2 gram + LinearSVC "
      "(all conditions, K = 30); M2 = same features + logistic regression; M3 = hashed char_wb 3-5 gram + LinearSVC (K = 10); "
      "M4 = 1-NN similarity lookup (max cosine to a training fraud row minus max cosine to a training legit row). "
      "M2-M4: FULL, EXACT-DEDUP-T, PURGED(0.8), CONTROL-R(0.8), CONTROL-M(0.8). No model or K was cut.")
    w("- Uncertainty: Nadeau-Bengio corrected resampled t (variance factor 1/K + n_test/n_train, n_train = mean training size "
      "of the smaller condition); the naive paired t interval (factor 1/K) is shown for comparison only: it ignores the "
      "overlap between partitions and is too narrow.")
    w("")
    w("## 3. Sanity checks")
    w("")
    w("| Check | Result | Detail |")
    w("| --- | --- | --- |")
    for name, c in checks.items():
        w(f"| {name} | {'pass' if c['passed'] else 'FAIL'} | {c['detail']} |")
    w("")
    w("## 4. Training sets per condition (means over partitions)")
    w("")
    w("| Condition | n train | n fraud | n legit | prior | fraud lexical clusters (0.8) | mean max cos TEST->train | share TEST with train neighbour >= 0.8 |")
    w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    cs = cond_json["condition_summary"]
    order = ["FULL", "EXACT-DEDUP-T", "EXACT-DEDUP-G"] + [f"PURGED@{R.tau_key(t)}" for t in R.TAUS] + ["PURGED-TV@0.8"] + \
            [f"CONTROL-{x}@{R.tau_key(t)}" for t in R.TAUS for x in "RNM"] + \
            ["FULL-eq", "CONTROL-R-eq@0.8", "PURGED-eq@0.8", "EXACT-DEDUP-T-eq", "PURGED-char5@0.8", "CONTROL-R-char5@0.8"]
    for name in order:
        if name in cs:
            c = cs[name]
            w(f"| {name} | {c['n_train']['mean']:.0f} | {c['n_fraud']['mean']:.1f} | {c['n_legit']['mean']:.0f} | "
              f"{c['prior']['mean']:.4f} | {c['fraud_clusters']['mean']:.1f} | {c['mean_max_sim_test']['mean']:.3f} | "
              f"{c['share_test_ge_0p8']['mean']:.3f} |")
    w("")
    sf = cond_json["shortfalls"]
    w("CONTROL-M shortfall (rows that had to come from the CONTROL-N pool because too few redundant non-neighbour rows "
      "existed; mean per partition, fraud / legit): " + "; ".join(
          f"{k}: {v['shortfall_fraud']['mean']:.1f} / {v['shortfall_legit']['mean']:.0f}"
          for k, v in sf.items() if k.startswith("CONTROL-M")) + ". CONTROL-N shortfall: " + "; ".join(
          f"{k}: {v['shortfall_fraud']['mean']:.1f} / {v['shortfall_legit']['mean']:.0f}"
          for k, v in sf.items() if k.startswith("CONTROL-N")) + ".")
    w("")
    w("## 5. Mean performance per condition (M1, K = 30)")
    w("")
    w("| Condition | AP | ROC-AUC | rec@FPR1% | rec@FPR5% | F1 default | F1 leaky-val | F1 clean-val | F1 oracle |")
    w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    m1 = cond_means.loc["M1"]
    for name in order:
        if name in m1.index:
            r = m1.loc[name]
            w(f"| {name} | {r.ap:.4f} | {r.roc_auc:.4f} | {r.rec_fpr1:.3f} | {r.rec_fpr5:.3f} | {r.default_f1:.3f} | "
              f"{r.leakyval_f1:.3f} | {r.cleanval_f1:.3f} | {r.oracle_f1:.3f} |")
    w("")
    w("Other models (mean over their partitions):")
    w("")
    w("| Model | Condition | K | AP | rec@FPR1% | F1 default | F1 leaky-val | F1 clean-val |")
    w("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for model in ("M2", "M3", "M4"):
        mm = cond_means.loc[model]
        for name in ("FULL", "EXACT-DEDUP-T", "PURGED@0.8", "CONTROL-R@0.8", "CONTROL-M@0.8"):
            r = mm.loc[name]
            w(f"| {model} | {name} | {int(r.k)} | {r.ap:.4f} | {r.rec_fpr1:.3f} | {r.default_f1:.3f} | "
              f"{r.leakyval_f1:.3f} | {r.cleanval_f1:.3f} |")
    w("")
    w("## 6. Effects, M1 (paired within partition)")
    w("")
    w("### 6.1 Threshold-free metrics, tau = 0.8")
    w("")
    names8 = ["delta_total@0.8", "delta_size@0.8", "delta_leak_R@0.8", "delta_leak_N@0.8", "delta_leak_M@0.8",
              "delta_exact_T", "delta_exact_G", "delta_exactT_to_purged@0.8", "delta_total_TV@0.8", "delta_TV_vs_T@0.8"]
    L.extend(md_effect_lines(effects, "M1", names8, ["ap", "rec_fpr1", "rec_fpr5", "roc_auc"]))
    w("")
    w(f"Share of delta_total(0.8) on AP already present under EXACT-DEDUP-T (mean delta_exact_T / mean delta_total): "
      f"{summary['share_exact']['ap']['0.8']:.2f}; on recall at FPR 1%: {summary['share_exact']['rec_fpr1']['0.8']:.2f}.")
    w("")
    w("### 6.2 All thresholds tau, AP and recall at FPR 1%")
    w("")
    w("| tau | metric | delta_total | delta_size | delta_leak_R [NB 95%] | delta_leak_N [NB 95%] | delta_leak_M [NB 95%] | Holm p (leak, AP) R / N / M |")
    w("| --- | --- | ---: | ---: | --- | --- | --- | --- |")
    for tau in R.TAUS:
        t = R.tau_key(tau)
        for metric in ("ap", "rec_fpr1"):
            cells = []
            for name in (f"delta_total@{t}", f"delta_size@{t}"):
                r = eff_row(effects, "M1", name, metric)
                cells.append(fmt(r["mean"]))
            for x in "RNM":
                r = eff_row(effects, "M1", f"delta_leak_{x}@{t}", metric)
                cells.append(f"{fmt(r['mean'])} [{fmt(r.nb_lo)}, {fmt(r.nb_hi)}]")
            if metric == "ap":
                hp = " / ".join(f3(eff_row(effects, "M1", f"delta_leak_{x}@{t}", "ap").holm_p_secondary_family, 3)
                                for x in "RNM")
            else:
                hp = ""
            w(f"| {t} | {metric} | " + " | ".join(cells) + f" | {hp} |")
    w("")
    w("### 6.3 Threshold policies (F1 / recall), tau = 0.8")
    w("")
    L.extend(md_effect_lines(effects, "M1", ["delta_total@0.8", "delta_size@0.8", "delta_leak_R@0.8", "delta_exact_T"],
                             ["default_f1", "leakyval_f1", "cleanval_f1", "oracle_f1", "default_rec", "leakyval_rec",
                              "cleanval_rec"]))
    w("")
    w("### 6.4 Validation optimism (VAL F1 - TEST F1), M1, mean over partitions")
    w("")
    w("| Condition | leaky validation | clean validation | threshold leaky | threshold clean |")
    w("| --- | ---: | ---: | ---: | ---: |")
    thr = summary["thresholds_m1"]
    for name in ["FULL", "EXACT-DEDUP-T", "PURGED@0.8", "PURGED-TV@0.8", "CONTROL-R@0.8", "CONTROL-M@0.8"]:
        r = m1.loc[name]
        w(f"| {name} | {r.leakyval_optimism:+.3f} | {r.cleanval_optimism:+.3f} | {thr[name]['leaky']:+.3f} | {thr[name]['clean']:+.3f} |")
    w("")
    w("### 6.5 EQUALISED design (identical n_fraud and n_legit in all four conditions)")
    w("")
    L.extend(md_effect_lines(effects, "M1", ["eq_delta_total@0.8", "eq_delta_leak_R@0.8", "eq_delta_exact_T"],
                             ["ap", "rec_fpr1", "default_f1", "cleanval_f1"]))
    w("")
    w("### 6.6 Character 5-gram purge definition (sensitivity, partitions 0-9)")
    w("")
    L.extend(md_effect_lines(effects, "M1", ["char5_delta_leak_R@0.8", "char5_delta_total@0.8"], ["ap", "rec_fpr1"]))
    sub = summary["char5_comparison"]
    w("")
    w(f"Same 10 partitions, word12 definition: delta_leak_R(0.8) AP mean {fmt(sub['word12_ap_mean'], 4)}; char5: "
      f"{fmt(sub['char5_ap_mean'], 4)}.")
    w("")
    w("## 7. Other models (secondary)")
    w("")
    for model in ("M2", "M3", "M4"):
        w(f"**{model}**")
        w("")
        L.extend(md_effect_lines(effects, model, ["delta_total@0.8", "delta_size@0.8", "delta_leak_R@0.8",
                                                  "delta_leak_M@0.8", "delta_exact_T"], ["ap", "rec_fpr1", "cleanval_f1"]))
        w("")
    w("## 8. Per-item sensitivity to near-duplicate removal (M1, descriptive)")
    w("")
    w("Exposure l = the TEST fraud item has a FULL-training-pool row (any label) with cosine >= tau. Recall averaged over "
      "partitions; thresholds from all TEST negatives of the same condition (FPR 1%) or 0 (default).")
    w("")
    w("| tau | condition | l | items per partition | rec@FPR1% | rec default |")
    w("| --- | --- | ---: | ---: | ---: | ---: |")
    for row in groups.itertuples():
        w(f"| {row.tau:g} | {row.condition} | {row.exposure} | {row.n_items_mean:.1f} | {row.rec_fpr1:.3f} | {row.rec_default:.3f} |")
    w("")
    w("Exposure gap (recall l=1 minus recall l=0), tau 0.8, per partition:")
    w("")
    w("| condition | metric | mean gap | SD | share > 0 |")
    w("| --- | --- | ---: | ---: | ---: |")
    for row in gaps.itertuples():
        w(f"| {row.condition} | {row.metric} | {row.mean_gap_exposed_minus_unexposed:+.3f} | {row.sd:.3f} | {row.share_gt0:.2f} |")
    w("")
    w("Per-item change from FULL (tau 0.8; item-partition pairs pooled over 30 partitions; an item appears in every "
      "partition whose TEST set contains it, so pairs are not independent). Percentile = share of that partition's "
      "TEST negatives with a lower score.")
    w("")
    w("| FULL -> | items | exposure | n | score change median [IQR] | percentile change median [IQR] | share detected under FULL | flips detected->missed | flips missed->detected |")
    w("| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |")
    for row in items.itertuples():
        w(f"| {row.target} | {row.kind} | {row.exposure} | {row.n_item_partitions} | {row.d_score_median:+.3f} "
          f"[{row.d_score_q25:+.3f}, {row.d_score_q75:+.3f}] | {row.d_pct_median:+.4f} [{row.d_pct_q25:+.4f}, "
          f"{row.d_pct_q75:+.4f}] | {row.share_full_detected:.3f} | {row.share_flip_off:.3f} | {row.share_flip_on:.3f} |")
    w("")
    w("For legit items, 'exposure' = has a legit FULL-training neighbour >= 0.8; 'detected' = scored as fraud (a false "
      "positive).")
    w("")
    w("## 9. Uncertainty: which interval supports which statement")
    w("")
    w("- NB corrected interval (sections 1, 6, 7): statements about the expected effect over random 70/15/15 splits of "
      "this dataset with this model. It is approximate (Nadeau & Bengio's correction is a heuristic for overlapping "
      "training sets) and does not cover other datasets, other time periods or other models.")
    w("- Naive paired t interval: shown only to make visible how much the overlap correction matters; not used for any "
      "statement.")
    w("- Cluster bootstrap over TEST lexical clusters (below): test-sample uncertainty inside one fixed split (training "
      "sets held fixed). It is used only to show how wide one split's uncertainty is, i.e. why a single split cannot "
      "settle the question.")
    w("")
    w("| partition (seed) | TEST clusters | delta_leak_R(0.8) AP | bootstrap 95% | bootstrap SD | share of draws > 0 |")
    w("| --- | ---: | ---: | --- | ---: | ---: |")
    for b in boot:
        w(f"| {b['seed']} | {b['n_test_clusters']} | {fmt(b['point'], 4)} | [{fmt(b['lo'], 4)}, {fmt(b['hi'], 4)}] | "
          f"{b['boot_sd']:.4f} | {b['share_gt0']:.3f} |")
    w("")
    w("## 10. Output files")
    w("")
    w(f"- `controlled_experiment_long.csv.gz`: {long_info['rows']} rows ({long_info['content']}); {long_info['bytes']} bytes.")
    w("- `controlled_experiment_summary.json`: the numbers of this file in machine-readable form (effects for the main "
      "metrics); `controlled_experiment_effects.csv.gz`: every contrast for every model, metric and threshold policy.")
    w("- `r2_conditions.json`, `r2_feature_check.json`, `r2_similarity.json`, `r2_sanity_runs.json`: step outputs.")
    w("")
    w(READING.format(**summary["reading_values"]))
    return "\n".join(L) + "\n"


READING = """## 11. Plain-language reading

**Does the TF-IDF drop survive the controls?** Yes, on this dataset and with these models. Removing every training row
that is a word-1-2-gram near-duplicate (cosine >= 0.8) of a TEST item lowers M1's TEST AP by {total_ap:.4f} on average
(FULL {full_ap:.4f} -> PURGED {purged_ap:.4f}). Removing the same number of training rows per class at random lowers it
by only {size_ap:.4f}. The difference, delta_leak_R(0.8) = {leak_ap:+.4f} AP (NB 95% [{leak_ap_lo:+.4f}, {leak_ap_hi:+.4f}];
{leak_ap_share:.0%} of partitions > 0), is the pre-specified primary contrast: **{primary_decision}**. On recall at FPR 1%
the same contrast is {leak_r1:+.3f} (NB 95% [{leak_r1_lo:+.3f}, {leak_r1_hi:+.3f}]): **{r1_decision}**. The
redundancy-matched control (it removes rows that have a near-duplicate inside training, so it also thins out repeated
templates) gives delta_leak_M(0.8) = {leak_m_ap:+.4f} AP [{leak_m_lo:+.4f}, {leak_m_hi:+.4f}]; in the EQUALISED design
(identical class counts) the contrast is {eq_leak_ap:+.4f} AP, but by construction PURGED-eq = PURGED(0.8) and
CONTROL-R-eq = CONTROL-R(0.8) draw 0, so this is the primary contrast with one draw, not an additional control.
PURGED(0.8) keeps more distinct fraud lexical clusters in training than CONTROL-R(0.8) ({clusters_purged:.0f} vs
{clusters_ctrl:.0f} on average), so the drop is not accompanied by a smaller number of distinct fraud clusters (a crude
diversity count; it does not show which clusters matter for TEST). The sign holds at every tau from 0.6 to 0.95 (delta_leak_R from {leak_min:+.4f} to
{leak_max:+.4f} AP, larger at lower tau because more rows count as neighbours), for logistic regression (M2
{m2_leak:+.4f}), character n-grams (M3 {m3_leak:+.4f}, K = 10), the 1-NN lookup (M4 {m4_leak:+.4f}), and with the
character-5-gram purge definition ({char5_leak:+.4f}, K = 10). The 1-NN lookup alone reaches AP {m4_full:.4f} under FULL
(M1: {full_ap:.4f}), i.e. most of the FULL-condition performance can be obtained by looking up the most similar
training posting.

**How much is exact duplicates?** Removing only training rows whose normalised text is identical to a TEST row
(EXACT-DEDUP-T, about {exact_rows:.0f} rows per partition) lowers AP by {exact_ap:.4f}, i.e. {exact_share:.0%} of
delta_total(0.8); going from EXACT-DEDUP-T to PURGED(0.8) removes a further {exact_to_purged:.4f}. So about one third of
the drop is already present when only exact duplicates of TEST rows are removed (a share that is not net of training-set
size), and the rest appears when non-identical near-duplicates are removed as well. Deduplicating within
training as well (EXACT-DEDUP-G) adds almost nothing ({exact_g_ap:.4f} AP below FULL, against {exact_ap:.4f} for
EXACT-DEDUP-T). Part of the exact-duplicate
effect is training-set size: with equal class counts (EQUALISED) it is {eq_exact_ap:.4f} AP.

**How much is threshold and validation?** The threshold-free contrasts (AP, recall at fixed FPR) already contain the
effect, so it is not a threshold artefact. The fixed default threshold exaggerates it: the F1 contrast delta_leak_R(0.8)
is {leak_f1_def:+.3f} at the default threshold but {leak_f1_leaky:+.3f} with a threshold tuned on VAL (leaky),
{leak_f1_clean:+.3f} with clean validation and {leak_f1_oracle:+.3f} with the TEST-oracle threshold; about a third of
the default-threshold F1 drop is threshold placement (purged models score fraud lower). Validation optimism (VAL F1 -
TEST F1) is {opt_full_leaky:+.3f} for FULL and {opt_purged_leaky:+.3f} for PURGED(0.8) under leaky validation: when
TEST is purged but VAL is not, VAL overstates TEST F1. Clean validation removes that ({opt_purged_clean:+.3f} for
PURGED) but makes FULL look pessimistic ({opt_full_clean:+.3f}), because it validates in the purged regime. Validation
has to mirror the regime of the test set; no single validation policy is right for both.

**Per item.** Under FULL, exposed TEST fraud items (l = 1: a FULL-training row with cosine >= 0.8; about {n_exp:.0f} per
partition) are found at FPR 1% with recall {rec_exp_full:.3f}, unexposed ones (about {n_unexp:.0f}) with
{rec_unexp_full:.3f}. Under PURGED the exposed items fall to {rec_exp_purged:.3f}, close to the unexposed items'
{rec_unexp_purged:.3f}; under CONTROL-R they stay at {rec_exp_ctrl:.3f} (unexposed {rec_unexp_ctrl:.3f}). Of the exposed
items detected at the default threshold under FULL, {flip_exp_purged:.1%} are missed after purging, against
{flip_exp_ctrl:.1%} after random removal; for unexposed items the figures are {flip_unexp_purged:.1%} and
{flip_unexp_ctrl:.1%}. The median score change of exposed items is {dscore_exp_purged:+.3f} under PURGED and
{dscore_exp_ctrl:+.3f} under CONTROL-R. (The rank-percentile change is near 0 for most fraud items because they rank
above almost all TEST negatives in both conditions; it is reported but not informative here.) Legit TEST items barely
move. In short, the FULL-versus-PURGED difference is concentrated in the TEST fraud items that have a near-duplicate in
training; their recall falls to about the level of the unexposed items when those near-duplicates are removed.

**What the data do NOT show.**
- That near-duplicates matter more than other TEST-similar training rows: CONTROL-R removes rows at random, mostly far
  from any TEST item. The R4 replication (`replication_report.md`, NEXT-NEAREST probe, exploratory) removes the same
  number of the most TEST-similar rows below cosine 0.8 instead; that alone lowers AP by about 0.047 (PURGED: 0.088),
  so roughly half of delta_leak_R is a general dependence on TEST-similar training rows and roughly half is specific
  to the near-duplicates.
- No memorisation, copying or other mechanism inside the model is shown. The design measures sensitivity of the
  detectors' TEST performance to removing lexically near-identical training rows, net of training-set size and class
  counts.
- They do not say which estimate is "right". The random-split (FULL) estimate describes performance when about
  {exposed_share:.0%} of TEST postings have a near-duplicate in training; the PURGED estimate describes postings without
  one. Which mix a deployed detector would face is unknown: this release of EMSCAD has no posting dates, so no temporal
  split can be made.
- Nothing about transformers (none was trained in Phase 0) or about paraphrased copies (TF-IDF cosine does not see them).
- Exposure is not randomised at the item level: exposed and unexposed TEST items may differ in other ways (for example
  in length or in how typical their wording is). Per-item differences are descriptive.
- Partitions overlap; the NB interval is an approximate correction. All results are for EMSCAD only.
- Claim C3 (human-observable textual evidence) is untested: it needs human labels, which Phase 0 forbids.
"""


# --------------------------------------------------------------------------
def main():
    _, y = R.load_base()
    frame = load_records()
    cond = per_condition(frame)
    k_per = frame.groupby(["model", "base"]).seed.nunique()
    cond_means = cond.groupby(level=["model", "base"]).mean()
    cond_means["k"] = k_per
    effects = effect_table(cond)

    def eff(contrast, metric, model="M1"):
        return eff_row(effects, model, contrast, metric)

    primary = {}
    for metric, margin in (("ap", 0.01), ("rec_fpr1", 0.02)):
        r = eff("delta_leak_R@0.8", metric)
        primary[metric] = dict(r[["k", "mean", "sd", "share_gt0", "nb_lo", "nb_hi", "nb_t", "nb_p", "n_test", "n_train",
                                  "naive_lo", "naive_hi"]].to_dict(), margin=margin, decision=decide(r, margin))
    if primary["ap"]["decision"] == "supported" and primary["rec_fpr1"]["decision"] == "supported":
        overall = "supported on both co-primaries"
    elif primary["ap"]["decision"] == primary["rec_fpr1"]["decision"]:
        overall = f"{primary['ap']['decision']} on both co-primaries"
    else:
        overall = f"mixed (AP: {primary['ap']['decision']}; recall at FPR 1%: {primary['rec_fpr1']['decision']})"
    primary["overall"] = overall

    share_exact = {}
    for metric in ("ap", "rec_fpr1", "rec_fpr5", "default_f1", "cleanval_f1"):
        share_exact[metric] = {}
        for tau in R.TAUS:
            t = R.tau_key(tau)
            tot = eff(f"delta_total@{t}", metric)["mean"]
            share_exact[metric][t] = eff("delta_exact_T", metric)["mean"] / tot if tot != 0 else None

    m1 = cond_means.loc["M1"]
    thresholds = {name: dict(leaky=float(frame[(frame.model == "M1") & (frame.base == name)].leakyval_threshold.mean()),
                             clean=float(frame[(frame.model == "M1") & (frame.base == name)].cleanval_threshold.mean()))
                  for name in ["FULL", "EXACT-DEDUP-T", "PURGED@0.8", "PURGED-TV@0.8", "CONTROL-R@0.8", "CONTROL-M@0.8"]}

    cond_json = C.read_json(C.RESULTS_DIR / "r2_conditions.json")
    groups, items, gaps = per_item(y)
    clusters = np.load(R.R2_DIR / "clusters_word12_t80.npy")
    boot = cluster_bootstrap(y, clusters)
    runs_json = C.read_json(C.RESULTS_DIR / "r2_sanity_runs.json")
    feature_json = C.read_json(C.RESULTS_DIR / "r2_feature_check.json")
    checks = sanity(frame, cond_json, runs_json)

    seeds10 = R.partition_seeds(10)
    c5 = cond.loc["M1"]
    w12 = (c5.xs("CONTROL-R@0.8", level="base").loc[seeds10, "ap"] - c5.xs("PURGED@0.8", level="base").loc[seeds10, "ap"])
    ch5 = (c5.xs("CONTROL-R-char5@0.8", level="base").loc[seeds10, "ap"]
           - c5.xs("PURGED-char5@0.8", level="base").loc[seeds10, "ap"])
    char5_cmp = dict(word12_ap_mean=float(w12.mean()), char5_ap_mean=float(ch5.mean()),
                     correlation_across_partitions=float(np.corrcoef(w12, ch5)[0, 1]))

    g = groups[groups.tau == R.MAIN_TAU].set_index(["condition", "exposure"])
    it = items.set_index(["target", "kind", "exposure"])
    leak_ap_all = [eff(f"delta_leak_R@{R.tau_key(t)}", "ap")["mean"] for t in R.TAUS]
    rv = dict(
        total_ap=eff("delta_total@0.8", "ap")["mean"], full_ap=m1.loc["FULL", "ap"], purged_ap=m1.loc["PURGED@0.8", "ap"],
        size_ap=eff("delta_size@0.8", "ap")["mean"], leak_ap=primary["ap"]["mean"], leak_ap_lo=primary["ap"]["nb_lo"],
        leak_ap_hi=primary["ap"]["nb_hi"], leak_ap_share=primary["ap"]["share_gt0"],
        primary_decision=primary["ap"]["decision"], leak_r1=primary["rec_fpr1"]["mean"],
        leak_r1_lo=primary["rec_fpr1"]["nb_lo"], leak_r1_hi=primary["rec_fpr1"]["nb_hi"],
        r1_decision=primary["rec_fpr1"]["decision"],
        leak_m_ap=eff("delta_leak_M@0.8", "ap")["mean"], leak_m_lo=eff("delta_leak_M@0.8", "ap").nb_lo,
        leak_m_hi=eff("delta_leak_M@0.8", "ap").nb_hi, eq_leak_ap=eff("eq_delta_leak_R@0.8", "ap")["mean"],
        leak_min=min(leak_ap_all), leak_max=max(leak_ap_all),
        m2_leak=eff("delta_leak_R@0.8", "ap", "M2")["mean"], m3_leak=eff("delta_leak_R@0.8", "ap", "M3")["mean"],
        m4_leak=eff("delta_leak_R@0.8", "ap", "M4")["mean"],
        exact_rows=m1.loc["FULL", "n_train"] - m1.loc["EXACT-DEDUP-T", "n_train"],
        exact_ap=eff("delta_exact_T", "ap")["mean"], exact_share=share_exact["ap"]["0.8"],
        exact_to_purged=eff("delta_exactT_to_purged@0.8", "ap")["mean"], exact_g_ap=eff("delta_exact_G", "ap")["mean"],
        leak_f1_def=eff("delta_leak_R@0.8", "default_f1")["mean"], leak_f1_leaky=eff("delta_leak_R@0.8", "leakyval_f1")["mean"],
        leak_f1_clean=eff("delta_leak_R@0.8", "cleanval_f1")["mean"], leak_f1_oracle=eff("delta_leak_R@0.8", "oracle_f1")["mean"],
        opt_full_leaky=m1.loc["FULL", "leakyval_optimism"], opt_purged_leaky=m1.loc["PURGED@0.8", "leakyval_optimism"],
        opt_full_clean=m1.loc["FULL", "cleanval_optimism"], opt_purged_clean=m1.loc["PURGED@0.8", "cleanval_optimism"],
        n_exp=g.loc[("FULL", 1), "n_items_mean"], n_unexp=g.loc[("FULL", 0), "n_items_mean"],
        rec_exp_full=g.loc[("FULL", 1), "rec_fpr1"], rec_unexp_full=g.loc[("FULL", 0), "rec_fpr1"],
        rec_exp_purged=g.loc[("PURGED", 1), "rec_fpr1"], rec_unexp_purged=g.loc[("PURGED", 0), "rec_fpr1"],
        rec_exp_ctrl=g.loc[("CONTROL-R", 1), "rec_fpr1"], rec_unexp_ctrl=g.loc[("CONTROL-R", 0), "rec_fpr1"],
        pct_exp_purged=it.loc[("PURGED", "fraud", 1), "d_pct_median"],
        pct_exp_ctrl=it.loc[("CONTROL-R", "fraud", 1), "d_pct_median"],
        flip_exp_purged=it.loc[("PURGED", "fraud", 1), "share_flip_off"] / it.loc[("PURGED", "fraud", 1), "share_full_detected"],
        flip_exp_ctrl=it.loc[("CONTROL-R", "fraud", 1), "share_flip_off"] / it.loc[("CONTROL-R", "fraud", 1), "share_full_detected"],
        flip_unexp_purged=it.loc[("PURGED", "fraud", 0), "share_flip_off"] / it.loc[("PURGED", "fraud", 0), "share_full_detected"],
        flip_unexp_ctrl=it.loc[("CONTROL-R", "fraud", 0), "share_flip_off"] / it.loc[("CONTROL-R", "fraud", 0), "share_full_detected"],
        dscore_exp_purged=it.loc[("PURGED", "fraud", 1), "d_score_median"],
        dscore_exp_ctrl=it.loc[("CONTROL-R", "fraud", 1), "d_score_median"],
        clusters_purged=cond_json["condition_summary"]["PURGED@0.8"]["fraud_clusters"]["mean"],
        clusters_ctrl=cond_json["condition_summary"]["CONTROL-R@0.8"]["fraud_clusters"]["mean"],
        char5_leak=eff("char5_delta_leak_R@0.8", "ap")["mean"],
        m4_full=cond_means.loc[("M4", "FULL"), "ap"],
        eq_exact_ap=eff("eq_delta_exact_T", "ap")["mean"],
        exposed_share=cond_json["condition_summary"]["FULL"]["share_test_ge_0p8"]["mean"],
    )
    rv = {k: float(v) if isinstance(v, (np.floating, np.integer, float, int)) and not isinstance(v, bool) else v
          for k, v in rv.items()}

    # long file
    long = long_frame(frame)
    path = C.RESULTS_DIR / "controlled_experiment_long.csv.gz"
    size = write_gz_csv(long, path)
    content = "every unit and every random draw"
    full_path = R.R2_DIR / "controlled_experiment_long_full.csv.gz"
    if size > LONG_LIMIT:
        write_gz_csv(long, full_path)
        draw_mean = cond.reset_index().melt(id_vars=["model", "seed", "base"], value_vars=METRICS,
                                            var_name="metric", value_name="value")
        draw_mean["policy"] = draw_mean["metric"].map(POLICY_OF)
        draw_mean["partition"] = draw_mean["seed"] - R.SEED0
        draw_mean = draw_mean.rename(columns={"base": "condition"})[
            ["partition", "seed", "model", "condition", "policy", "metric", "value"]].sort_values(
            ["model", "seed", "condition", "policy", "metric"]).reset_index(drop=True)
        size = write_gz_csv(draw_mean, path)
        content = ("random draws averaged within partition (CONTROL-R/N/char5); the per-draw file is "
                   "artifacts/r2/controlled_experiment_long_full.csv.gz")
        long = draw_mean
    long_info = dict(rows=int(len(long)), bytes=int(size), content=content)

    summary = dict(
        plan="results/controlled_experiment_plan.md",
        primary=primary,
        share_exact=share_exact,
        thresholds_m1=thresholds,
        char5_comparison=char5_cmp,
        cluster_bootstrap=boot,
        sanity_checks=checks,
        all_sanity_checks_passed=bool(all(c["passed"] for c in checks.values())),
        condition_means={model: {base: {m: float(cond_means.loc[(model, base), m]) for m in MAIN_METRICS + ["n_train"]}
                                 | {"k": int(cond_means.loc[(model, base), "k"])}
                                 for base in cond_means.loc[model].index}
                         for model in cond_means.index.get_level_values(0).unique()},
        effects_file="results/controlled_experiment_effects.csv.gz (every contrast x model x metric)",
        effects_main_metrics=effects[effects.metric.isin(["ap", "rec_fpr1", "rec_fpr5", "roc_auc", "default_f1",
                                                          "leakyval_f1", "cleanval_f1", "oracle_f1"])]
        [["model", "contrast", "a", "b", "metric", "k", "a_mean", "b_mean", "mean", "sd", "share_gt0",
          "nb_lo", "nb_hi", "nb_p", "naive_lo", "naive_hi", "holm_p_secondary_family"]]
        .replace({np.nan: None}).to_dict(orient="records"),
        per_item_groups=groups.to_dict(orient="records"),
        per_item_changes=items.to_dict(orient="records"),
        exposure_gaps=gaps.to_dict(orient="records"),
        long_file=long_info,
        reading_values=rv,
    )
    write_gz_csv(effects, C.RESULTS_DIR / "controlled_experiment_effects.csv.gz")
    C.write_json(C.RESULTS_DIR / "controlled_experiment_summary.json", summary)
    text = report(summary, effects, cond_means, groups, items, gaps, boot, checks, cond_json, feature_json, long_info)
    with open(C.RESULTS_DIR / "controlled_experiment.md", "w", encoding="utf-8") as handle:
        handle.write(text)
    print(json.dumps(primary, indent=1, default=float))
    print("sanity:", {k: v["passed"] for k, v in checks.items()})


if __name__ == "__main__":
    main()
