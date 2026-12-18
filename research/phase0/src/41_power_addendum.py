"""Phase 0 (gate G0) - closed-form power addendum to results/power_sim.json, written after the
independent post-decision verification of 2026-12-18.

    python src/41_power_addendum.py   # under one second; writes results/power_addendum.{json,md}

Trains nothing, reads no dataset row and creates no label.  The only input is results/power_sim.json
(step 40).  Everything here is a normal approximation; the simulation that RV3(e) asks for is NOT done.

Part H2.2 - specificity of human-observable textual evidence (E), estimand P(E=1|fraud) - P(E=1|legit),
SESOI 0.10, census of the 713 unique fraud texts plus n_legit legit texts.
  * Effective fraud n: power_sim.json part C reports the 95% half-width of the estimate of pi0 with
    TRUE labels (halfwidth_truth_labels).  n_eff = p (1 - p) (1.96 / halfwidth)^2 with p = pi0.  The
    half-width is stored rounded to 3 decimals, so n_eff carries a rounding band (n_eff_low / _high).
    Two fraud-arm designs of part C:
      census       all 713 unique fraud texts, text-weighted estimand, cluster-robust SE over the 0.8
                   lexical similarity clusters; n_eff depends on the within-cluster correlation rho;
      cluster_reps one text per lexical similarity cluster (519 texts), label propagated to the cluster,
                   cluster-weighted estimand (a different estimand: share of clusters, not of texts).
  * Legit arm: simple random sample of unique legit texts, design effect 1 (ASSUMPTION; legit
    clustering is not modelled).
  * Label error: symmetric accuracy a of the adjudicated label (part C, adjudicated_accuracy at the
    same pi0 and kappa) in both arms, so the observed difference is (2a - 1) times the true one.
  * MDE80 on the TRUE scale: smallest true difference d with power >= 0.8 of the two-sided level-alpha
    z test, variance taken at the observed-scale proportions p_f = 1 - pi0 (fraud) and p_f - d (legit).
    alpha 0.05 (no correction) and 0.025 (first Holm step of the two-test C2 family).
  * Attainable "absent" margin: the TOST margin m with power 0.8 when the true difference is 0,
    m = (z_{1-alpha} + z_{0.9}) SE at d = 0, for the 90% (alpha 0.05) and 95% (alpha 0.025) interval.
  * Floor: the MDE80 when n_legit is unlimited (fraud arm only).

Part H1.1 - power at the SESOI of the near-duplicate-specific contrast (NEXT-NEAREST - PURGED) of the
linear K = 30 design under the combined SE (Nadeau-Bengio + scaled cluster component) that the test
as specified uses: upper-tail power Phi(SESOI / SE - 1.959964), per metric; the intersection-union
test over both metrics has power <= the smaller one.

Deterministic: no randomness, no timestamps or paths in the outputs.
"""

from __future__ import annotations

import sys

from scipy import stats

import common as C

IN_JSON = C.RESULTS_DIR / "power_sim.json"
OUT_JSON = C.RESULTS_DIR / "power_addendum.json"
OUT_MD = C.RESULTS_DIR / "power_addendum.md"

SESOI_H22 = 0.10
N_LEGIT = [150, 300, 500, 1000, 2000]
ALPHAS = [0.05, 0.025]
KAPPAS = [0.27, 0.31, 0.45, 0.6, 0.8, 1.0]
POWER = 0.8
Z95 = stats.norm.ppf(0.975)


def r(x, nd=4):
    return None if x is None else round(float(x), nd)


def se_two(pf, pl, n_f, n_l):
    return ((pf * (1 - pf)) / n_f + ((pl * (1 - pl)) / n_l if n_l else 0.0)) ** 0.5


def observed(p_true, a):
    return (2 * a - 1) * p_true + (1 - a)


def power_two_sided(d_obs, se, alpha):
    z = stats.norm.ppf(1 - alpha / 2)
    return stats.norm.cdf(d_obs / se - z) + stats.norm.cdf(-d_obs / se - z)


def mde80_true(p_f, a, n_f, n_l, alpha):
    """Smallest true difference d in (0, p_f] with power >= 0.8; None if not reached at d = p_f."""
    def pw(d):
        pf_o, pl_o = observed(p_f, a), observed(p_f - d, a)
        return power_two_sided((2 * a - 1) * d, se_two(pf_o, pl_o, n_f, n_l), alpha)
    if pw(p_f) < POWER:
        return None
    lo, hi = 0.0, p_f
    for _ in range(80):
        mid = (lo + hi) / 2
        if pw(mid) >= POWER:
            hi = mid
        else:
            lo = mid
    return hi


def tost_margin(p_f, a, n_f, n_l, alpha):
    """Attainable equivalence margin on the TRUE scale (power 0.8 at d = 0), interval 1 - 2 alpha."""
    p_o = observed(p_f, a)
    se = se_two(p_o, p_o, n_f, n_l)
    return (stats.norm.ppf(1 - alpha) + stats.norm.ppf(0.9)) * se / (2 * a - 1)


def part_h22(ps):
    c = ps["C"]
    cols = c["table"]["columns"]
    rows = [dict(zip(cols, row)) for row in c["table"]["rows"]]
    census = [row for row in rows if row["design"] == "census"]
    reps = [row for row in rows if row["design"] == "cluster_reps" and row["n"] == 519]
    out_rows = []
    neff = {}
    for row in census + reps:
        if row["kappa"] != 1.0:
            continue
        p, hw = row["pi0"], row["halfwidth_truth_labels"]
        key = (row["design"], p, row["rho"] if row["design"] == "census" else "n/a")
        mid = p * (1 - p) * (Z95 / hw) ** 2
        low = p * (1 - p) * (Z95 / (hw + 0.0005)) ** 2
        high = p * (1 - p) * (Z95 / (hw - 0.0005)) ** 2
        neff[key] = dict(n_texts=row["n"], n_eff=mid, n_eff_low=low, n_eff_high=high, halfwidth_truth_labels=hw)
    acc = {(row["pi0"], row["kappa"]): row["adjudicated_accuracy"] for row in census}
    for (design, pi0, rho), ne in sorted(neff.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2]))):
        p_f = 1 - pi0
        for kappa in KAPPAS:
            a = acc[(pi0, kappa)]
            for alpha in ALPHAS:
                floor = mde80_true(p_f, a, ne["n_eff"], 0, alpha)
                for n_l in N_LEGIT:
                    m = mde80_true(p_f, a, ne["n_eff"], n_l, alpha)
                    out_rows.append(dict(
                        design=design, n_fraud_texts=ne["n_texts"], pi0=pi0, p_fraud_evidence=r(p_f, 2), rho=rho, kappa=kappa, adjudicated_accuracy=a,
                        attenuation_2a_minus_1=r(2 * a - 1, 3), alpha=alpha, n_fraud_eff=r(ne["n_eff"], 1),
                        n_legit=n_l, mde80_true=r(m), mde80_true_n_eff_band=[
                            r(mde80_true(p_f, a, ne["n_eff_high"], n_l, alpha)),
                            r(mde80_true(p_f, a, ne["n_eff_low"], n_l, alpha))],
                        mde80_true_le_sesoi=None if m is None else bool(m <= SESOI_H22),
                        tost_margin80_true=r(tost_margin(p_f, a, ne["n_eff"], n_l, alpha)),
                        floor_mde80_true_unlimited_legit=r(floor)))
    return dict(
        sesoi=SESOI_H22,
        source="results/power_sim.json part C (census rows: halfwidth_truth_labels at kappa 1.0; "
               "adjudicated_accuracy per pi0 and kappa)",
        n_fraud_effective={f"{k[0]}|pi0={k[1]}|rho={k[2]}": {kk: r(vv, 1) if kk not in ("halfwidth_truth_labels", "n_texts") else vv
                                                             for kk, vv in v.items()}
                           for k, v in sorted(neff.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][2])))},
        assumptions=[
            "normal approximation; two-sided z test at alpha; power 0.8",
            "fraud arm: census of 713 unique texts (text-weighted, cluster-robust SE) or one text per lexical "
            "similarity cluster (519 texts, cluster-weighted); effective n from the half-width with true labels",
            "rho (within-cluster correlation of the evidence label) is not measured; 0.5 and 0.9 are part C's grid",
            "legit arm: simple random sample of unique legit texts, design effect 1 (not modelled)",
            "symmetric label error with the adjudicated accuracy of power_sim part C in both arms; "
            "observed difference = (2a - 1) x true difference",
            "variance at the observed-scale proportions 1 - pi0 (fraud) and 1 - pi0 - d (legit)",
            "kappa 0.45 is an interpolation without source in power_sim part C; kappa 0.40 is not on the grid",
        ],
        table=out_rows)


def part_h11(ps):
    t = ps["B"]["decomposition_next_nearest"]["table"]
    sesoi = ps["B"]["decomposition_next_nearest"]["sesoi"]
    name = "near-duplicate-specific (NEXT-NEAREST - PURGED)"
    rows = {}
    for metric in ("ap", "rec_fpr1"):
        v = t[metric][name]
        se = v["se_combined_assumed"]
        rows[metric] = dict(
            sesoi=sesoi[metric], mean=v["mean"], se_combined_assumed=se, mde80_combined=v["mde80_combined"],
            power_upper_tail_at_sesoi_combined=r(stats.norm.cdf(sesoi[metric] / se - Z95), 3),
            power_at_sesoi_nb=v["power_at_sesoi_nb"])
    return dict(
        contrast=name,
        source="results/power_sim.json part B decomposition_next_nearest (linear K = 30)",
        table=rows,
        iut_power_upper_bound=min(x["power_upper_tail_at_sesoi_combined"] for x in rows.values()),
        note="combined SE = Nadeau-Bengio SE (+) scaled cluster SE (ASSUMPTION of power_sim part B); "
             "the intersection-union test over both metrics has power <= the smaller per-metric power")


def fmt(x, nd=3):
    if x is None:
        return "not reached"
    return f"{x:.{nd}f}"


def write_md(res):
    h = res["H2_2"]
    lines = [
        "# Phase 0 - power addendum (closed form)",
        "",
        "Generated by `src/41_power_addendum.py` from `results/power_sim.json`. Nothing is trained, no",
        "dataset row is read and no label is created. Normal approximation only: the simulation that",
        "RV3(e) of the G0 decision asks for has not been run.",
        "",
        "## H2.2 - specificity of the evidence label, SESOI 0.10",
        "",
        "Effective fraud n (from the half-width with true labels, power_sim part C). census = all 713 unique",
        "fraud texts, text-weighted; cluster_reps = one text per lexical similarity cluster (519), cluster-weighted:",
        "",
        "| design | fraud texts annotated | pi0 | rho | half-width (true labels) | n_eff | n_eff band (rounding) |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, v in h["n_fraud_effective"].items():
        design, pi0, rho = key.split("|")
        lines.append(f"| {design} | {v['n_texts']} | {pi0.replace('pi0=', '')} | {rho.replace('rho=', '')} | "
                     f"{v['halfwidth_truth_labels']} | {v['n_eff']:.0f} | {v['n_eff_low']:.0f}-{v['n_eff_high']:.0f} |")
    lines += [
        "",
        "Assumptions: " + "; ".join(h["assumptions"]) + ".",
        "",
        "MDE80 on the true scale (after attenuation by label error) and the attainable equivalence margin,",
        "pi0 = 0.5 (evidence in half of fraud texts):",
        "",
        "| design | rho | kappa | 2a-1 | alpha | n_legit | MDE80 true | band | <= 0.10 | TOST margin | floor (n_legit unlimited) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in h["table"]:
        if row["pi0"] != 0.5 or row["kappa"] not in (0.31, 0.45, 0.6, 1.0):
            continue
        b = row["mde80_true_n_eff_band"]
        lines.append(
            f"| {row['design']} | {row['rho']} | {row['kappa']} | {row['attenuation_2a_minus_1']} | {row['alpha']} | {row['n_legit']} | "
            f"{fmt(row['mde80_true'])} | {fmt(b[0])}-{fmt(b[1])} | "
            f"{'yes' if row['mde80_true_le_sesoi'] else 'no'} | {fmt(row['tost_margin80_true'])} | "
            f"{fmt(row['floor_mde80_true_unlimited_legit'])} |")
    lines += [
        "",
        "Full grid (pi0 0.3 / 0.5 / 0.7, kappa 0.27-1.0, n_legit 150-2000) in `power_addendum.json`.",
        "",
        "## H1.1 - power at the SESOI under the combined SE (linear K = 30)",
        "",
        "| metric | SESOI | mean | SE combined | MDE80 combined | power at SESOI, combined (upper tail) | power at SESOI, NB only |",
        "|---|---|---|---|---|---|---|",
    ]
    for metric, v in res["H1_1"]["table"].items():
        lines.append(f"| {metric} | {v['sesoi']} | {v['mean']} | {v['se_combined_assumed']} | {v['mde80_combined']} | "
                     f"{v['power_upper_tail_at_sesoi_combined']} | {v['power_at_sesoi_nb']} |")
    lines += ["", f"Intersection-union test over both metrics: power <= {res['H1_1']['iut_power_upper_bound']}.",
              "", res["H1_1"]["note"] + ".", ""]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    if not IN_JSON.exists():
        print(f"missing {IN_JSON}; run src/40_power_sim.py first", file=sys.stderr)
        return 1
    ps = C.read_json(IN_JSON)
    res = dict(script="src/41_power_addendum.py", input="results/power_sim.json",
               input_sha256=C.sha256_file(IN_JSON), H2_2=part_h22(ps), H1_1=part_h11(ps))
    C.write_json(OUT_JSON, res)
    write_md(res)
    print(f"wrote {OUT_JSON.name} and {OUT_MD.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
