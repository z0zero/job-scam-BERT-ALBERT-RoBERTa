"""Step 03b - compare the reproduced pilot with every number v1 reported.

Two comparisons are made.

A. Machine-readable: every leaf value of the v1 output files
   (docs/research/job-scam-novelty/pilot/p1.json, p2.json, p3.json) against the
   value at the same position in results/pilot_duplicates.json,
   results/pilot_cross_label.json and results/pilot_models.json.

B. Prose: every number printed in ``pilot.numbers`` (plus the extra figures
   quoted in ``pilot.findings`` and ``pilot.method``) of
   docs/research/job-scam-novelty/v2/data/v1-review-records.json.  The v1
   values are transcribed below by hand; the reproduced value is computed from
   the results files and rounded to the precision v1 printed.

Match labels
    exact             integers / strings / lists equal; floats equal as IEEE
                      doubles (A) or equal at the printed precision (B)
    within tolerance  floats that differ by at most FLOAT_TOLERANCE (A only)
    consistent        v1 gave a range or an approximation and the reproduced
                      value(s) fall inside it (B only)
    MISMATCH          anything else

Outputs: results/pilot_reproduction.json, results/pilot_reproduction.md
"""

from __future__ import annotations

import statistics
from decimal import ROUND_HALF_UP, Decimal

import common as C

V1_DIR = C.ROOT.parents[1] / "docs" / "research" / "job-scam-novelty" / "pilot"
V1_RECORDS = C.ROOT.parents[1] / "docs" / "research" / "job-scam-novelty" / "v2" / "data" / "v1-review-records.json"
FLOAT_TOLERANCE = 1e-4

EXACT, TOL, CONSISTENT, MISMATCH = "exact", "within tolerance", "consistent", "MISMATCH"

# Hand check made on 2026-12-17 (not part of the chain): seed-42 random split,
# LinearSVC(balanced, C=1), unigram TF-IDF with min_df 1 / 3 / 5, without
# sublinear tf, with scikit-learn defaults, with English stop words.
VARIANT_NOTE = ("Six nearby unigram settings tried by hand (min_df 1/3/5, no sublinear tf, defaults, English "
                "stop words) give F1 0.828-0.866 and PR-AUC 0.908-0.931, so no obvious variant produces the "
                "prose pair either.")


# --------------------------------------------------------------------------
# A. leaf-by-leaf comparison of the v1 JSON outputs
# --------------------------------------------------------------------------
def leaves(node, path=()):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from leaves(value, path + (str(key),))
    elif isinstance(node, list) and node and all(isinstance(v, dict) for v in node):
        for item in node:
            tag = f"seed={item['seed']},split={item['split']}" if "seed" in item else str(node.index(item))
            yield from leaves(item, path + (tag,))
    else:
        yield path, node


def lookup(node, path):
    for key in path:
        if isinstance(node, list):
            if "=" in key:
                want = dict(part.split("=") for part in key.split(","))
                node = next(i for i in node if str(i["seed"]) == want["seed"] and i["split"] == want["split"])
            else:
                node = node[int(key)]
        else:
            node = node[key]
    return node


def compare_leaf(v1, new):
    if isinstance(v1, float) or isinstance(new, float):
        if v1 is None or new is None:
            return MISMATCH, None
        diff = abs(float(v1) - float(new))
        if float(v1) == float(new):
            return EXACT, 0.0
        return (TOL if diff <= FLOAT_TOLERANCE else MISMATCH), diff
    return (EXACT if v1 == new else MISMATCH), None


def compare_json(name, v1, new):
    out = []
    for path, value in leaves(v1):
        try:
            reproduced = lookup(new, path)
        except (KeyError, IndexError, StopIteration):
            out.append(dict(file=name, path=".".join(path), v1=value, reproduced="<missing>", match=MISMATCH))
            continue
        match, diff = compare_leaf(value, reproduced)
        out.append(dict(file=name, path=".".join(path), v1=value, reproduced=reproduced, match=match, abs_diff=diff))
    return out


# --------------------------------------------------------------------------
# B. prose numbers
# --------------------------------------------------------------------------
ROWS: list = []


def _decimals(text: str) -> int:
    text = text.replace(",", "").lstrip("+-")
    return len(text.split(".")[1]) if "." in text else 0


def _same_at_precision(printed: str, value: float) -> tuple:
    k = _decimals(printed)
    target = Decimal(printed.replace(",", "").replace("+", ""))
    python_round = Decimal(format(value, f".{k}f"))
    half_up = Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-k), rounding=ROUND_HALF_UP)
    shown = format(value, f".{k}f")
    return (python_round == target or half_up == target), shown


def count(section, quantity, v1: int, reproduced):
    ROWS.append(dict(section=section, quantity=quantity, v1=f"{v1:,}", reproduced=f"{int(reproduced):,}",
                     match=EXACT if int(reproduced) == v1 else MISMATCH))


def number(section, quantity, v1: str, reproduced: float, scale: float = 1.0, unit: str = ""):
    ok, shown = _same_at_precision(v1, reproduced * scale)
    ROWS.append(dict(section=section, quantity=quantity, v1=v1 + unit, reproduced=shown + unit,
                     match=EXACT if ok else MISMATCH))


def percent(section, quantity, v1: str, fraction: float):
    number(section, quantity, v1, fraction, 100.0, "%")


def within(section, quantity, v1_text: str, low: float, high: float, values, digits: int):
    values = list(values)
    rounded = [round(float(v), digits) for v in values]
    ok = all(low <= v <= high for v in rounded)
    shown = ", ".join(format(v, f".{digits}f") for v in values)
    ROWS.append(dict(section=section, quantity=quantity, v1=v1_text, reproduced=shown,
                     match=CONSISTENT if ok else MISMATCH))


def claim(section, quantity, holds: bool, v1_text: str = "stated"):
    ROWS.append(dict(section=section, quantity=quantity, v1=v1_text,
                     reproduced="holds" if holds else "does NOT hold",
                     match=EXACT if holds else MISMATCH))


def note_last(text: str):
    ROWS[-1]["note"] = text


def build_prose_rows(D, X, M):
    n, n_fraud = D["n"], D["n_fraud"]
    n_legit = n - n_fraud
    E = D["exact"]

    s = "0 dataset"
    count(s, "rows", 17880, n)
    count(s, "fraudulent rows", 866, n_fraud)
    count(s, "legitimate rows", 17014, n_legit)
    percent(s, "fraud share", "4.84", n_fraud / n)

    s = "1 exact duplicates"
    count(s, "rows in duplicate groups", 2755, E["rows_in_dup_groups"])
    percent(s, "rows in duplicate groups, share of corpus", "15.4", E["rows_in_dup_groups"] / n)
    count(s, "duplicate groups", 747, E["dup_groups"])
    count(s, "redundant rows", 2008, E["redundant_rows"])
    count(s, "all-legit groups", 707, E["groups_all_legit"])
    count(s, "rows in all-legit groups", 2562, E["legit_rows_in_dup_groups"])
    count(s, "all-fraud groups", 40, E["groups_all_fraud"])
    count(s, "rows in all-fraud groups", 193, E["fraud_rows_in_dup_groups"])
    count(s, "redundant fraud rows", 153, E["redundant_fraud"])
    count(s, "cross-label groups", 0, E["groups_cross_label"])

    v1_near = {
        "word12": {"any_all": (8852, 7183, 6141), "fraud_with_fraud_nn": (472, 387, 342),
                   "legit_with_legit_nn": (8370, 6791, 5797), "fraud_with_legit_nn": (10, 3, 1),
                   "legit_with_fraud_nn": (29, 5, 1)},
        "char5": {"any_all": (8919, 7077, 5954), "fraud_with_fraud_nn": (455, 377, 339),
                  "legit_with_legit_nn": (8454, 6699, 5615), "fraud_with_legit_nn": (8, 1, 0),
                  "legit_with_fraud_nn": (29, 3, 0)},
    }
    labels = {"any_all": "any posting, any neighbour", "fraud_with_fraud_nn": "fraud with fraud neighbour",
              "legit_with_legit_nn": "legit with legit neighbour", "fraud_with_legit_nn": "fraud with LEGIT neighbour",
              "legit_with_fraud_nn": "legit with FRAUD neighbour"}
    for rep, table in v1_near.items():
        s = f"1 near-duplicates ({rep})"
        for key, values in table.items():
            for th, v1 in zip(("0.8", "0.9", "0.95"), values):
                count(s, f"{labels[key]} >= {th}", v1, D[rep][th][key])
    s = "1 clusters at >= 0.8"
    cw, cc = D["word12"]["cc80"], D["char5"]["cc80"]
    count(s, "word12: components", 11244, cw["n_components"])
    count(s, "word12: multi-member components", 2216, cw["multi_components"])
    count(s, "word12: rows in multi-member components", 8852, cw["rows_in_multi"])
    count(s, "word12: largest component", 417, cw["largest"])
    count(s, "word12: mixed-label components", 7, cw["mixed_label_components"])
    count(s, "word12: fraud rows in mixed-label components", 10, cw["fraud_rows_in_mixed"])
    count(s, "char5: largest component", 570, cc["largest"])
    count(s, "char5: mixed-label components", 7, cc["mixed_label_components"])
    count(s, "char5: fraud rows in mixed-label components", 8, cc["fraud_rows_in_mixed"])

    s = "1 findings (derived shares)"
    w8, w9 = D["word12"]["0.8"], D["word12"]["0.9"]
    percent(s, "postings with a near-duplicate >= 0.8 (word12)", "49.5", w8["any_all"] / n)
    percent(s, "postings with a near-duplicate >= 0.9 (word12)", "40", w9["any_all"] / n)
    percent(s, "fraud with another fraud posting >= 0.8", "54.5", w8["fraud_with_fraud_nn"] / n_fraud)
    percent(s, "fraud with another fraud posting >= 0.9", "44.7", w9["fraud_with_fraud_nn"] / n_fraud)
    percent(s, "fraud with a legit neighbour >= 0.8", "1.2", w8["fraud_with_legit_nn"] / n_fraud)

    s = "2 cross-label, field-restricted"
    F = X["field_restricted"]
    v1_fields = {
        "description": ("description only", 817, (25, 16, 8, 5), "0.09", "0.96"),
        "desc+req": ("description+requirements", 845, (16, 12, 7, 3), "0.09", "0.94"),
        "title+desc+req+benefits": ("all text minus profile", 848, (16, 10, 7, 5), "0.09", "0.90"),
    }
    for key, (label, n_ok, counts, med_l, med_f) in v1_fields.items():
        count(s, f"{label}: fraud postings with >= 30 words", n_ok, F[key]["n_fraud_ge30words"])
        for th, v1 in zip((0.7, 0.8, 0.9, 0.95), counts):
            count(s, f"{label}: fraud with legit neighbour >= {th}", v1, F[key][f"legit_nn>={th}"])
        number(s, f"{label}: median fraud->legit cosine", med_l, F[key]["median_legit_nn"])
        number(s, f"{label}: median fraud->fraud cosine", med_f, F[key]["median_fraud_nn"])

    s = "2 illustrative pairs"
    pairs = {(p["fraud_job_id"], p["legit_job_id"]): p for p in X["full_text_pairs_legit_nn_ge_0_8"]}
    for (f, l), cosine in (((17745, 4084), "0.958"), ((9139, 15237), "0.923"), ((17741, 6523), "0.902"),
                           ((8058, 9029), "0.852"), ((5451, 2741), "0.819")):
        if (f, l) in pairs:
            number(s, f"{f} vs {l}: cosine on full text", cosine, pairs[(f, l)]["cosine"])
        else:
            claim(s, f"{f} vs {l}: pair present at >= 0.8", False)
    for c in X["v1_illustrative_pair_claims"]:
        if c["claim"].startswith("narrower reading"):
            continue
        claim(s, f"{c['fraud_job_id']} vs {c['legit_job_id']}: {c['claim']}", c["holds"])
        if not c["holds"] and c["claim"].startswith("client name removed"):
            narrow = next(k for k in X["v1_illustrative_pair_claims"] if k["claim"].startswith("narrower reading"))
            note_last("v1 wrote 'client name ... removed'. Only the header line 'Company: Dyson Corp.' is "
                      "missing from the fraud posting; the client name 'Dyson' still occurs in its "
                      f"description (narrower reading holds: {narrow['holds']}). v1's wording was imprecise.")

    # ---- section 3
    rows = {(r["seed"], r["split"]): r for r in M["split"]}
    seeds = (42, 43, 44)
    col = lambda kind, key: [rows[(sd, kind)][key] for sd in seeds]
    mean, sd = statistics.mean, statistics.stdev
    s = "3 leakage (random split)"
    percent(s, "test fraud with train neighbour >= 0.9, mean", "39.2", mean(col("random", "leak90_test_fraud")))
    number(s, "test fraud with train neighbour >= 0.9, sd (pct points)", "2.3", sd(col("random", "leak90_test_fraud")), 100.0)
    percent(s, "test fraud with train neighbour >= 0.8, mean", "47.9", mean(col("random", "leak80_test_fraud")))
    number(s, "test fraud with train neighbour >= 0.8, sd (pct points)", "1.9", sd(col("random", "leak80_test_fraud")), 100.0)
    percent(s, "all test rows with train neighbour >= 0.9, mean", "35.8", mean(col("random", "leak90_test_all")))
    s = "3 leakage (group-aware split)"
    for key, label in (("leak90_test_fraud", "test fraud with train neighbour >= 0.9"),
                       ("leak80_test_fraud", "test fraud with train neighbour >= 0.8"),
                       ("leak90_test_all", "all test rows with train neighbour >= 0.9")):
        percent(s, f"{label}, all seeds", "0", max(col("group", key)))
    for kind, v1 in (("random", dict(f1=("0.883", "0.032"), prec="0.978", rec="0.805", prauc=("0.940", "0.025"),
                                     f1s=("0.873", "0.918", "0.857"), praucs=("0.943", "0.964", "0.914"))),
                     ("group", dict(f1=("0.704", "0.112"), prec="0.940", rec="0.571", prauc=("0.851", "0.065"),
                                    f1s=("0.583", "0.724", "0.804"), praucs=("0.795", "0.837", "0.922")))):
        s = f"3 TF-IDF + LinearSVC ({kind} split)"
        number(s, "fraud F1, mean of 3 seeds", v1["f1"][0], mean(col(kind, "f1")))
        number(s, "fraud F1, sd", v1["f1"][1], sd(col(kind, "f1")))
        number(s, "precision, mean", v1["prec"], mean(col(kind, "prec")))
        number(s, "recall, mean", v1["rec"], mean(col(kind, "rec")))
        number(s, "PR-AUC, mean", v1["prauc"][0], mean(col(kind, "prauc")))
        number(s, "PR-AUC, sd", v1["prauc"][1], sd(col(kind, "prauc")))
        for seed, f1, prauc in zip(seeds, v1["f1s"], v1["praucs"]):
            number(s, f"fraud F1, seed {seed}", f1, rows[(seed, kind)]["f1"])
            number(s, f"PR-AUC, seed {seed}", prauc, rows[(seed, kind)]["prauc"])
    s = "3 random split, by leak status"
    number(s, "recall on leaked (>= 0.9) test fraud, mean", "0.994", mean(col("random", "rec_fraud_leaked")))
    number(s, "recall on non-leaked test fraud, mean", "0.685", mean(col("random", "rec_fraud_notleaked")))
    number(s, "F1 on test rows with no train neighbour >= 0.8, mean", "0.779", mean(col("random", "f1_test_nonleak80")))
    number(s, "PR-AUC on test rows with no train neighbour >= 0.8, mean", "0.861", mean(col("random", "prauc_test_nonleak80")))
    within(s, "rows in that subset ('about 1,500')", "about 1,500", 1450, 1550, col("random", "n_test_nonleak80"), 0)
    within(s, "fraud rows in that subset ('65-70')", "65-70", 65, 70, col("random", "fraud_test_nonleak80"), 0)
    s = "3 group test sets"
    for seed, n_test, n_f in zip(seeds, (2897, 2630, 2629), (133, 112, 180)):
        count(s, f"seed {seed}: test rows", n_test, rows[(seed, "group")]["n_test"])
        count(s, f"seed {seed}: test fraud rows", n_f, rows[(seed, "group")]["test_fraud"])
    s = "3 findings (rounded restatements)"
    within(s, "precision 'stays around 0.94-0.98' (random and group means)", "0.94-0.98", 0.94, 0.98,
           [mean(col("random", "prec")), mean(col("group", "prec"))], 2)
    number(s, "recall random -> group: random", "0.81", mean(col("random", "rec")))
    number(s, "recall random -> group: group", "0.57", mean(col("group", "rec")))
    number(s, "recall on leaked fraud (rounded)", "0.99", mean(col("random", "rec_fraud_leaked")))
    number(s, "recall on the rest (rounded)", "0.68", mean(col("random", "rec_fraud_notleaked")))
    number(s, "non-leaked subset F1 (rounded)", "0.78", mean(col("random", "f1_test_nonleak80")))
    percent(s, "test fraud with >= 0.9 train near-duplicate (rounded)", "39", mean(col("random", "leak90_test_fraud")))
    percent(s, "test fraud with >= 0.8 train near-duplicate (rounded)", "48", mean(col("random", "leak80_test_fraud")))

    # ---- section 4
    R = M["shortcut_rates"]
    s = "4 shortcut rates"
    for label, key, level, rate, fraud, total in (
            ("company_profile empty", "empty_company_profile", "1", "17.7", 587, 3308),
            ("company_profile not empty", "empty_company_profile", "0", "1.9", 279, 14572),
            ("has_company_logo = 0", "has_company_logo", "0", "15.9", 583, 3660),
            ("has_company_logo = 1", "has_company_logo", "1", "2.0", 283, 14220),
            ("has_questions = 0", "has_questions", "0", "6.8", 616, 9088),
            ("has_questions = 1", "has_questions", "1", "2.8", 250, 8792),
            ("telecommuting = 1", "telecommuting", "1", "8.3", 64, 767),
            ("telecommuting = 0", "telecommuting", "0", "4.7", 802, 17113),
            ("salary_range present", "empty_salary_range", "0", "7.8", 223, 2868),
            ("salary_range empty", "empty_salary_range", "1", "4.3", 643, 15012),
            ("profile empty AND no logo", "empty_profile_x_logo", "(1, 0)", "21.8", 572, 2622)):
        percent(s, f"{label}: fraud rate", rate, R[key][level]["fraud_rate"])
        count(s, f"{label}: fraud rows", fraud, R[key][level]["fraud"])
        count(s, f"{label}: rows", total, R[key][level]["n"])
    others = [R["empty_profile_x_logo"][k]["fraud_rate"] * 100 for k in ("(0, 0)", "(0, 1)", "(1, 1)")]
    within(s, "other three profile/logo combinations: fraud rate %", "1.1-2.2%", 1.1, 2.2, others, 1)
    percent(s, "share of all fraud covered by 'profile empty AND no logo'", "66",
            R["empty_profile_x_logo"]["(1, 0)"]["fraud"] / n_fraud)

    mrows = {(r["seed"], r["split"]): r for r in M["meta_only"]}
    mcol = lambda kind, key: [mrows[(sd_, kind)][key] for sd_ in seeds]
    s = "4 metadata-only models (mean of 3 seeds)"
    for key, label, v_random, v_group in (
            ("lr_f1", "logistic regression F1", "0.262", "0.286"),
            ("lr_prauc", "logistic regression PR-AUC", "0.210", "0.225"),
            ("gb_f1_valthr", "gradient boosting F1 (validation threshold)", "0.406", "0.347"),
            ("gb_prauc", "gradient boosting PR-AUC", "0.401", "0.357"),
            ("rule_f1", "rule (empty profile AND no logo) F1", "0.323", "0.347"),
            ("rule_prec", "rule precision", "0.21", "0.23"),
            ("rule_rec", "rule recall", "0.65", "0.68")):
        number(s, f"{label}, random", v_random, mean(mcol("random", key)))
        number(s, f"{label}, group", v_group, mean(mcol("group", key)))
    within(s, "findings: metadata-only F1 '0.26-0.41' (LR and GB means, both splits)", "0.26-0.41", 0.26, 0.41,
           [mean(mcol(k, key)) for key in ("lr_f1", "gb_f1_valthr") for k in ("random", "group")], 2)
    within(s, "findings: metadata-only PR-AUC '0.21-0.40' (LR and GB means, both splits)", "0.21-0.40", 0.21, 0.40,
           [mean(mcol(k, key)) for key in ("lr_prauc", "gb_prauc") for k in ("random", "group")], 2)
    number(s, "findings: base rate", "0.048", mean(mcol("random", "base_rate")))
    number(s, "findings: rule F1 (random, rounded)", "0.32", mean(mcol("random", "rule_f1")))

    # ---- section 5
    P = M["payload"]
    s = "5 payload insertion (200 legit test postings)"
    count(s, "sampled postings", 200, P["n"])
    count(s, "flagged before insertion", 0, P["base_pred_fraud"])
    number(s, "median margin before insertion", "-1.04", P["base_median_margin"])
    for key, label, flips, shift, alone in (
            ("fee", "fee", 0, "-0.006", "-0.63"), ("messaging", "messaging app", 0, "+0.029", "-0.51"),
            ("bank", "bank details/ID", 0, "+0.012", "-0.57"), ("easy_money", "easy money", 1, "+0.176", "+0.29"),
            ("all4", "all four", 1, "+0.181", "-0.23")):
        count(s, f"{label}: flips to fraud", flips, P[key]["flips"])
        number(s, f"{label}: mean margin shift", shift, P[key]["mean_margin_shift"])
        number(s, f"{label}: payload scored alone", alone, P[key]["payload_alone_score"])

    U = M["deletion_unigram"]
    s = "5 token deletion (unigram model)"
    count(s, "test fraud rows (seed 42 random split)", 130, M["n_test_fraud_seed42_random"])
    count(s, "detected test fraud rows", 110, U["1"]["detected"])
    for K, flips, rate, removed in (("1", 9, "8.2", "1.4"), ("3", 26, "23.6", "3.2"),
                                    ("5", 33, "30.0", "4.8"), ("10", 57, "51.8", "8.7")):
        count(s, f"K={K}: flips", flips, U[K]["flips"])
        count(s, f"K={K}: detected", 110, U[K]["detected"])
        percent(s, f"K={K}: flip rate", rate, U[K]["flip_rate"])
        percent(s, f"K={K}: mean share of words removed", removed, U[K]["mean_frac_words_removed"])
    for K, fl_leak, det_leak, fl_not, det_not in (("5", 2, 48, 31, 62), ("10", 19, 48, 38, 62)):
        count(s, f"K={K}: flips among leaked", fl_leak, U[K]["flips_leaked"])
        count(s, f"K={K}: detected leaked", det_leak, U[K]["detected_leaked"])
        count(s, f"K={K}: flips among non-leaked", fl_not, U[K]["flips_notleaked"])
        count(s, f"K={K}: detected non-leaked", det_not, U[K]["detected_notleaked"])
    s = "5 unigram model quality"
    number(s, "unigram TF-IDF + SVM F1 (v1 method text)", "0.868", M["unigram_model"]["f1"])
    note_last("v1's own p3.json stores 0.86957, which the reproduction matches exactly. The '0.868' in the "
              "v1 method text disagrees with v1's own output file (most likely a transcription error in "
              "v1's prose); it is not a reproduction failure. " + VARIANT_NOTE)
    number(s, "unigram TF-IDF + SVM PR-AUC (v1 method text)", "0.942", M["unigram_model"]["prauc"])
    note_last("v1's own p3.json stores 0.92837, which the reproduction matches exactly. The '0.942' in the "
              "v1 method text disagrees with v1's own output file (most likely a transcription error: it "
              "is close to the 1-2 gram model's 0.943); it is not a reproduction failure. " + VARIANT_NOTE)
    G = M["deletion_featurespace_12gram"]
    s = "5 feature zeroing (1-2 gram model)"
    for K, flips, rate in (("5", 13, "12.6"), ("10", 17, "16.5")):
        count(s, f"K={K}: flips", flips, G[K]["flips"])
        count(s, f"K={K}: detected", 103, G[K]["detected"])
        percent(s, f"K={K}: flip rate", rate, G[K]["flip_rate"])
    s = "5 findings (top fraud tokens)"
    top = M["top_fraud_unigrams"]
    for token in ("timejob", "rohan", "accion", "aker", "subsea"):
        claim(s, f"'{token}' among the 40 top fraud unigrams", token in top, "listed")
    claim(s, "a hashed e-mail token among the 40 top fraud unigrams", any(t.startswith("email_") for t in top), "listed")


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------
def md_escape(value) -> str:
    return str(value).replace("|", "\\|")


def main() -> None:
    D = C.read_json(C.RESULTS_DIR / "pilot_duplicates.json")
    X = C.read_json(C.RESULTS_DIR / "pilot_cross_label.json")
    M = C.read_json(C.RESULTS_DIR / "pilot_models.json")
    reference = {name: C.read_json(V1_DIR / name) for name in ("p1.json", "p2.json", "p3.json")}

    leaf_rows = (compare_json("p1.json", reference["p1.json"], D)
                 + compare_json("p2.json", reference["p2.json"], X["field_restricted"])
                 + compare_json("p3.json", reference["p3.json"], M))
    build_prose_rows(D, X, M)

    tally = lambda rows: {label: sum(r["match"] == label for r in rows) for label in (EXACT, TOL, CONSISTENT, MISMATCH)}
    groups = {}
    for r in leaf_rows:
        key = (r["file"], r["path"].split(".")[0])
        g = groups.setdefault(key, dict(file=key[0], block=key[1], leaves=0, exact=0, within_tolerance=0,
                                        mismatch=0, max_abs_diff=0.0))
        g["leaves"] += 1
        g["exact"] += r["match"] == EXACT
        g["within_tolerance"] += r["match"] == TOL
        g["mismatch"] += r["match"] == MISMATCH
        g["max_abs_diff"] = max(g["max_abs_diff"], r.get("abs_diff") or 0.0)
    sens = M["solver_seed_sensitivity"]
    solver = dict(
        solver_seeds=sens[0]["solver_seeds"],
        max_abs_score_difference=max(e["max_abs_score_difference"] for e in sens),
        predictions_identical_in_all_six_configurations=all(e["predictions_identical_across_solver_seeds"] for e in sens),
        metric_ranges_all_zero=all(e[f"{k}_min"] == e[f"{k}_max"] for e in sens for k in ("f1", "prec", "rec", "prauc")),
    )
    non_exact = [r for r in leaf_rows if r["match"] != EXACT]
    payload = dict(
        tolerance=dict(
            counts_strings_lists="must be equal",
            floats_in_v1_json=f"'exact' = equal as IEEE doubles; 'within tolerance' = absolute difference <= {FLOAT_TOLERANCE}",
            prose_numbers="'exact' = reproduced value equals the printed value after rounding to the printed precision",
            ranges="'consistent' = every reproduced value lies inside the range / approximation v1 stated",
            justification="The only non-deterministic element of v1 was LinearSVC without random_state. Refitting "
                          "all six split models with five solver seeds changes individual decision scores by at "
                          f"most {solver['max_abs_score_difference']:.2e} and changes no prediction and no metric, "
                          f"so {FLOAT_TOLERANCE} is a conservative bound for score-derived floats.",
        ),
        v1_reference_files={name: C.sha256_file(V1_DIR / name) for name in reference},
        v1_prose_source=dict(path="docs/research/job-scam-novelty/v2/data/v1-review-records.json",
                             sha256=C.sha256_file(V1_RECORDS) if V1_RECORDS.exists() else None,
                             fields=["pilot.numbers", "pilot.findings", "pilot.method"]),
        summary=dict(json_leaves=dict(total=len(leaf_rows), **tally(leaf_rows),
                                      max_abs_diff=max((r.get("abs_diff") or 0.0) for r in leaf_rows)),
                     prose_rows=dict(total=len(ROWS), **tally(ROWS))),
        solver_seed_sensitivity=solver,
        json_leaf_groups=list(groups.values()),
        json_leaves_not_exact=non_exact,
        prose_rows=ROWS,
        prose_mismatches=[r for r in ROWS if r["match"] == MISMATCH],
        json_leaves=leaf_rows,
    )
    C.write_json(C.RESULTS_DIR / "pilot_reproduction.json", payload)

    S = payload["summary"]
    lines = [
        "# Reproduction of the v1 EMSCAD pilot",
        "",
        "Generated by `src/03b_pilot_report.py`; do not edit by hand.",
        "",
        "## Summary",
        "",
        f"- v1 JSON outputs (p1/p2/p3.json): {S['json_leaves']['total']} leaf values compared: "
        f"{S['json_leaves'][EXACT]} exact, {S['json_leaves'][TOL]} within tolerance, "
        f"{S['json_leaves'][MISMATCH]} MISMATCH. Largest absolute difference: "
        f"{S['json_leaves']['max_abs_diff']:.2e}.",
        f"- v1 prose numbers (pilot.numbers, plus figures quoted in pilot.findings / pilot.method): "
        f"{S['prose_rows']['total']} rows: {S['prose_rows'][EXACT]} exact, "
        f"{S['prose_rows'][CONSISTENT]} consistent with a stated range, {S['prose_rows'][MISMATCH]} MISMATCH.",
        f"- LinearSVC solver-seed check (seeds {solver['solver_seeds']}, six split models): largest change in "
        f"any decision score {solver['max_abs_score_difference']:.2e}; predictions identical: "
        f"{solver['predictions_identical_in_all_six_configurations']}; all metrics identical: "
        f"{solver['metric_ranges_all_zero']}.",
        "",
        "## Tolerance",
        "",
        "| label | rule |",
        "| --- | --- |",
        "| exact | integers, strings and lists equal; floats from the v1 JSON files equal as IEEE doubles; "
        "prose numbers equal after rounding the reproduced value to the precision v1 printed |",
        f"| within tolerance | floats from the v1 JSON files that differ by at most {FLOAT_TOLERANCE} in absolute "
        "value. v1 did not seed LinearSVC; the solver-seed check above bounds the effect well below this |",
        "| consistent | v1 gave a range or an approximation and every reproduced value lies inside it |",
        "| MISMATCH | anything else |",
        "",
        "## Mismatches and how they are explained",
        "",
    ]
    mism = payload["prose_mismatches"] + [r for r in leaf_rows if r["match"] == MISMATCH]
    if not mism:
        lines.append("None.")
    for r in payload["prose_mismatches"]:
        lines.append(f"- **{md_escape(r['quantity'])}**: v1 `{r['v1']}`, reproduced `{r['reproduced']}`. "
                     f"{r.get('note', 'No explanation recorded.')}")
    for r in leaf_rows:
        if r["match"] == MISMATCH:
            lines.append(f"- **{r['file']}:{r['path']}**: v1 `{r['v1']}`, reproduced `{r['reproduced']}`.")
    lines += ["", "## A. v1 JSON outputs, by block", "",
              "| v1 file | block | leaf values | exact | within tolerance | MISMATCH | largest abs. difference |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for g in groups.values():
        lines.append(f"| {g['file']} | {g['block']} | {g['leaves']} | {g['exact']} | {g['within_tolerance']} | "
                     f"{g['mismatch']} | {g['max_abs_diff']:.2e} |")
    lines += ["", "Leaf values that are not bit-identical:", "",
              "| v1 file | path | v1 value | reproduced value | abs. difference | match |",
              "| --- | --- | --- | --- | ---: | --- |"]
    for r in non_exact:
        diff = f"{r['abs_diff']:.2e}" if r.get("abs_diff") is not None else ""
        lines.append(f"| {r['file']} | {md_escape(r['path'])} | {md_escape(r['v1'])} | {md_escape(r['reproduced'])} | "
                     f"{diff} | {r['match']} |")
    if not non_exact:
        lines.append("| (none) | | | | | |")
    lines += ["", "## B. v1 prose numbers", "",
              "| section | quantity | v1 value | reproduced value | match |",
              "| --- | --- | ---: | ---: | --- |"]
    for r in ROWS:
        lines.append(f"| {r['section']} | {md_escape(r['quantity'])} | {md_escape(r['v1'])} | "
                     f"{md_escape(r['reproduced'])} | {r['match']} |")
    (C.RESULTS_DIR / "pilot_reproduction.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ok] JSON leaves: {S['json_leaves']}")
    print(f"[ok] prose rows:  {S['prose_rows']}")
    for r in payload["prose_mismatches"]:
        print("MISMATCH (prose):", r["quantity"], "| v1", r["v1"], "| reproduced", r["reproduced"])
    print("[ok] wrote results/pilot_reproduction.json and results/pilot_reproduction.md")


if __name__ == "__main__":
    main()
