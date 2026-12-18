"""Registry of every empirical number the v1 reviewers computed themselves (task R3).

Source: ``docs/research/job-scam-novelty/v2/data/v1-review-records.json``
(``candidates[].attacks[].argument`` / ``surviving_claim``, ``judge``,
``critic``).  Numbers quoted from papers, from public repositories' READMEs and
from the v1 pilot (reproduced separately by steps 01-03) are not reviewer
computations and are listed in ``EXCLUDED`` instead.

Each claim has:

* ``id``, ``source`` (candidate index and short name, attack index and type, or
  judge / critic), ``quote`` (the claim as worded, abridged);
* ``definition_stated``: what the record itself says about how the number was
  computed; ``definition_sufficient``: yes / partly / no (whether the record
  alone is enough to recompute it); ``recovered``: how the definition used here
  was obtained (surviving script, surviving output, search over readings);
* ``items``: the claimed values with the precision at which they were printed
  and a getter into the reproduced results (``r["rp20"]`` ... ``r["rp26"]``);
* or ``not_reproducible``: the reason;
* or ``variants``: values of alternative readings when the number depends on
  an unstated choice (SENSITIVE).

Tolerance rule (applied in ``29_reviewer_probes_report.py``): counts must be
equal; other values must agree when rounded to the printed precision
(tolerance half a unit in the last printed digit).  For numbers produced by a
fitted model (``model=True``) the tolerance is one unit in the last printed
digit, because the reviewers' LinearSVC was unseeded (the harness measured
solver-seed effects below 4e-5 on decision scores, README) and printed values
were sometimes truncated rather than rounded.  Where a reviewer gave an
approximate value ("about", "roughly") the tolerance is written in the item.
"""

from __future__ import annotations

import math

CAND = {
    0: "JobClone-CS (contrast set)",
    1: "Reference-conditioned clone detection",
    2: "Mitigation (v1 title: template-memorisation gap)",
    3: "EMSCAD protocol audit",
    4: "LokerID-OOD (Indonesian test set)",
    5: "Label-preserving stress tests",
    6: "Red-flag evidence supervision",
    7: "Selective prediction",
}
ATTACK = {0: "prior-art", 1: "validity-feasibility"}


def src(c, a):
    return dict(candidate=c, candidate_name=CAND[c], attack=a, attack_type=ATTACK[a], ref=f"candidates[{c}].attacks[{a}]")


JUDGE = dict(candidate=None, candidate_name="judge", attack=None, attack_type="judge", ref="judge")
CRITIC = dict(candidate=None, candidate_name="critic", attack=None, attack_type="critic", ref="critic")


def I(label, claimed, get, dec=None, kind="value", model=False, tol=None, alt=None):
    """One claimed value.  ``claimed`` is a number or a (lo, hi) pair; ``get(r)`` returns the same shape.

    ``alt(r)`` (optional) returns the (lo, hi) range of the value over documented alternative
    readings or over repeated random draws that the reviewer did not record (e.g. the CONTROL
    subsample); a claimed value outside tolerance but inside that range makes the claim SENSITIVE.
    """
    return dict(label=label, claimed=claimed, get=get, dec=dec, kind=kind, model=model, tol=tol, alt=alt)


def cnt(label, claimed, get):
    return I(label, claimed, get, kind="count")


# ---------------------------------------------------------------- getters
def rs(r, name):
    return r["rp20"]["regex_sets"][name]


def pp(r, name, pat):
    return r["rp20"]["regex_sets"][name]["per_pattern"][pat]


def lp(r):
    return r["rp21"]["legit_pairs"]


def pur(r, cond, m, stat="mean"):
    return r["rp22"]["summary"]["conditions"][cond][m][stat]


def cdr(r, key, field):
    return tuple(r["rp22"]["summary"]["control_draws"][key][field])


def prd(r, key, stat="mean"):
    return r["rp22"]["summary"]["paired"][key][stat]


def ma(r, key, stat="mean"):
    return r["rp23"]["part_a"][key][stat]


def mb(r, kind, col, stat="mean"):
    return r["rp23"]["part_b"][kind][col][stat]


def tog(r):
    return r["rp24"]["toggles_and_masking"]


def ins(r):
    return r["rp24"]["insertions"]


def aug(r, seed):
    return r["rp24"]["payload_augmentation"][str(seed)]


def c70(r, key, col, stat="mean"):
    return r["rp25"]["part_70"][key][col][stat]


def c71(r, key, col, stat="mean"):
    return r["rp25"]["part_71"][key][col][stat]


def maf(r):
    return r["rp26"]["mafindo"]


def mr(r, k):
    return r["rp26"]["mafindo"]["rates"][k]


def rng_of(values):
    return (min(values), max(values))


def beta_interval(n, alpha):
    """95% interval of the realised miss rate of split conformal with n calibration positives (Beta(k, n+1-k))."""
    from scipy.stats import beta
    k = int(math.floor(alpha * (n + 1)))
    return (100 * beta.ppf(0.025, k, n + 1 - k), 100 * beta.ppf(0.975, k, n + 1 - k))


SEEDS3 = (42, 43, 44)

CLAIMS = [
    # ------------------------------------------------------------------ attack 0.1
    dict(id="RP01", source=src(0, 1),
         quote="My crude regex for fee, messaging-app, ID/bank and money-transfer cues matched 27 of 866 EMSCAD fraud postings (3.1%) and 1,774 of 17,014 legitimate ones (10.4%).",
         definition_stated="'crude regex' for four cue families over the posting text; patterns not given in the record",
         definition_sufficient="partly", recovered="surviving script scratchpad/adv/rule.py ('UNION strict 4 rules'); patterns written out in rp20_cues.json",
         items=[cnt("fraud matches", 27, lambda r: rs(r, "rule_py")["union_strict"]["fraud"]),
                I("fraud %", 3.1, lambda r: rs(r, "rule_py")["union_strict"]["fraud_pct"], 1),
                cnt("legit matches", 1774, lambda r: rs(r, "rule_py")["union_strict"]["legit"]),
                I("legit %", 10.4, lambda r: rs(r, "rule_py")["union_strict"]["legit_pct"], 1)]),
    dict(id="RP02", source=src(0, 1),
         quote="ID or bank terms appear in 7.7% of legitimate postings.",
         definition_stated="share of legitimate postings matching an ID/bank regex", definition_sufficient="partly",
         recovered="surviving script adv/rule.py, rule 'bank/ID'",
         items=[I("legit % with bank/ID term", 7.7, lambda r: pp(r, "rule_py", "bank/ID")["legit_pct"], 1)]),
    dict(id="RP03", source=src(0, 1),
         quote="82% of empty-profile postings are legitimate (pilot).",
         definition_stated="share of postings with empty company_profile that are legitimate", definition_sufficient="yes",
         recovered="direct count (empty = missing or whitespace-only company_profile)",
         items=[I("% legit among empty-profile postings", 82, lambda r: 100 * r["rp20"]["profile_logo"]["empty_profile_legit_share"], 0)]),
    dict(id="RP04", source=src(0, 1),
         quote="Adding 50 or 200 payload-injected training postings per family left held-out-wording flips at 0-1.7% over three seeds.",
         definition_stated="TF-IDF model, payload sentences per family, held-out wordings; sentences not given",
         definition_sufficient="no",
         not_reproducible=("The reviewer's script adv/aug.py was overwritten by the attack-6.1 reviewer (the file now holds the "
                           "300-posting version, reproduced as RP84). Its payload and held-out sentence lists are lost; only an "
                           "output file (adv/aug.json) survives, without the inputs that produced it.")),
    dict(id="RP05", source=src(0, 1),
         quote="My pre-written regex caught 9 of 24 hand-written payload sentences.",
         definition_stated="24 hand-written payload sentences (6 per family); regex written before them",
         definition_sufficient="no",
         not_reproducible=("adv/sent.py survives and shows the regex, but it reads the 24 sentences (FLIP) and 8 controls (CTRL) "
                           "from the overwritten adv/aug.py; the sentences are lost.")),
    dict(id="RP06", source=src(0, 1),
         quote="A few-shot sentence-level detector at 1% false-flag caught, by family: fee 28-34%, off-platform contact 0-2%, ID/bank 59-64%, easy money 0-33%.",
         definition_stated="'few-shot sentence-level detector', threshold at 1% false flags on validation postings",
         definition_sufficient="no",
         not_reproducible=("Inputs lost (same sentence lists as RP05). adv/sent.py shows the detector was NOT an LLM: a TF-IDF + "
                           "logistic regression trained on 3 sentences per family repeated 200 times against sentences of 3,000 "
                           "legitimate postings. 'Few-shot' therefore means few distinct positive sentences.")),
    dict(id="RP07", source=src(0, 1),
         quote="It false-flipped 21-26% of controls that mention fees or bank details benignly. (Repeated by the judge and the critic: 'few-shot detector false-flagged 21-26% of controls'.)",
         definition_stated="4 held-out benign control sentences inserted into 300 test legitimate postings",
         definition_sufficient="no",
         not_reproducible=("Control sentences lost (adv/aug.py overwritten). The detector was TF-IDF + logistic regression, not an "
                           "LLM; the number must not be read as an LLM false-flag rate.")),
    dict(id="RP08", source=src(0, 1),
         quote="In my 100-row Djinni sample, 0 rows had an email and 3 had a URL. (Search record: offset 5000; 0 messaging-app mentions; median 232 words.)",
         definition_stated="100 rows of lang-uk/recruitment-dataset-job-descriptions-english at offset 5000 via the dataset viewer; patterns not given",
         definition_sufficient="partly", recovered="rows re-fetched at the stated offset; contact regexes written in 26_probe_external.py",
         items=[cnt("rows with e-mail", 0, lambda r: r["rp26"]["djinni"]["rows_with_email"]),
                cnt("rows with URL", 3, lambda r: r["rp26"]["djinni"]["rows_with_url"]),
                cnt("rows with messaging app", 0, lambda r: r["rp26"]["djinni"]["rows_with_messaging_app"]),
                I("median words", 232, lambda r: r["rp26"]["djinni"]["median_words"], 0)]),
    # ------------------------------------------------------------------ attack 1.1
    dict(id="RP09", source=src(1, 1),
         quote="Of the 10 natural fraud-to-legit pairs at cosine >= 0.8, the fraud member has an empty company profile and no logo in 10 of 10.",
         definition_stated="pilot cross-label pairs (fraud posting and its nearest legitimate neighbour, word12 cosine >= 0.8)",
         definition_sufficient="yes", recovered="harness neighbour cache (best legitimate neighbour of each fraud row)",
         items=[cnt("pairs", 10, lambda r: r["rp21"]["cross_label_pairs"]["n_pairs"]),
                cnt("fraud member empty profile and no logo", 10, lambda r: r["rp21"]["cross_label_pairs"]["fraud_member_empty_profile_and_no_logo"])]),
    dict(id="RP10", source=src(1, 1),
         quote="In 4 of the 10 the legit member also has no profile and no logo ... That leaves about 6 genuine clone candidates from 5 legit sources. (Judge: 'only about 6 look like real clones'.)",
         definition_stated="as RP09; 'no profile and no logo' on the legitimate member", definition_sufficient="yes",
         recovered="as RP09",
         items=[cnt("legit member also anonymous", 4, lambda r: r["rp21"]["cross_label_pairs"]["legit_member_also_empty_profile_and_no_logo"]),
                cnt("remaining clone candidates", 6, lambda r: r["rp21"]["cross_label_pairs"]["clone_candidates_remaining"]),
                cnt("distinct legit sources", 5, lambda r: r["rp21"]["cross_label_pairs"]["distinct_legit_sources_among_remaining"])]),
    dict(id="RP11", source=src(1, 1),
         quote="Among 5,665 natural legit-legit pairs, profile presence differs in 0.4% and the logo flag in 0.3%.",
         definition_stated="'natural legit-legit pairs'; the pair definition is not stated", definition_sufficient="no",
         recovered=("searched: unordered pairs {i, nearest legitimate neighbour of i} for legitimate i with word12 cosine >= 0.8 "
                    "gives exactly 5,665 (all legitimate pairs >= 0.8: 134,573; mutual nearest neighbours: 2,705)"),
         items=[cnt("pairs", 5665, lambda r: lp(r)["n_pairs"]),
                I("profile presence differs %", 0.4, lambda r: lp(r)["profile_presence_differs_pct"], 1),
                I("logo differs %", 0.3, lambda r: lp(r)["logo_differs_pct"], 1)]),
    dict(id="RP12", source=src(1, 1),
         quote="Regexes for fee requests, messaging-app contact and bank or ID requests match 9 of 866 EMSCAD fraud postings (1.0%) and 478 of 17,014 legit ones (2.8%).",
         definition_stated="reviewer's own regexes for three cue families; patterns not given ('the skype pattern alone inflates the legit rate')",
         definition_sufficient="no",
         recovered=("script lost (adv/scripts/a1-a3.py now hold the Mafindo scripts). Range over the four surviving reviewer "
                    "regex sets for the same three families"),
         variants=[("rule.py fee/messaging/bank-ID (attack 0.1)", lambda r: (rs(r, "rule_py")["union_3_families_no_money_transfer"]["fraud"], rs(r, "rule_py")["union_3_families_no_money_transfer"]["legit"])),
                   ("r1.py strict (attack 5.1)", lambda r: (rs(r, "r1_py")["union_strict"]["fraud"], rs(r, "r1_py")["union_strict"]["legit"])),
                   ("cue.py first three families (attack 6.0)", lambda r: (rs(r, "cue_py")["union_strict"]["fraud"], rs(r, "cue_py")["union_strict"]["legit"])),
                   ("redflag.py strict (attack 6.1)", lambda r: (rs(r, "redflag_py")["union_strict"]["fraud"], rs(r, "redflag_py")["union_strict"]["legit"]))],
         variant_claimed=(9, 478), variant_unit="(fraud, legit) matches",
         note=("The exact values 9 and 478 cannot be recomputed (script lost). Every surviving reviewer regex set for the "
               "same three families gives more matches (26-59 fraud, 982-1,921 legit), so the claim's direction "
               "(cue rates among fraud are low and not above the legitimate rate) holds under every documented reading.")),
    dict(id="RP13", source=src(1, 1),
         quote="I built pairs from 3,915 non-identical legit near-duplicates.",
         definition_stated="the 5,665 pairs of RP11 minus pairs with identical text", definition_sufficient="partly",
         recovered="RP11 pair definition; identical = identical normalised concatenated text",
         items=[cnt("non-identical pairs", 3915, lambda r: lp(r)["non_identical_pairs"])]),
    dict(id="RP14", source=src(1, 1),
         quote="Suspect-only vs diff-only TF-IDF+LR: same templates PR-AUC 0.999 F1 0.986 / PR-AUC 1.000 F1 0.963; held-out wording ROC 0.627 recall 0.057 / ROC 0.831 recall 0.312.",
         definition_stated="positives = one hand-written payload sentence inserted; held-out wording; one seed", definition_sufficient="no",
         not_reproducible=("Script and payload sentence sets lost (adv/scripts/a1-a3.py were overwritten, as the judge recorded). "
                           "The split, the positive rate, the insertion position and the sentence lists are not stated.")),
    dict(id="RP15", source=src(1, 1),
         quote="A keyword regex on the suspect alone reached F1 0.783 against 0.796 on the diff.",
         definition_stated="regex written after the test templates", definition_sufficient="no",
         not_reproducible="Depends on the lost payload sentences and the lost regex (see RP14)."),
    dict(id="RP16", source=src(1, 1),
         quote="Diff length alone gives ROC about 0.73, because positives always carry extra text.",
         definition_stated="length of the textual difference as a score", definition_sufficient="no",
         not_reproducible="Depends on the lost payload sentences (see RP14)."),
    dict(id="RP17", source=src(1, 1),
         quote="A contact swap ... rule fires on 5.8% of natural benign pairs (328 of 5,665).",
         definition_stated="'contact token set differs' between the two members of a pair", definition_sufficient="partly",
         recovered="set of anonymised tokens #URL_..#, #EMAIL_..#, #PHONE_..# in the concatenated text differs",
         items=[cnt("pairs", 328, lambda r: lp(r)["contact_token_set_differs"]),
                I("%", 5.8, lambda r: lp(r)["contact_token_set_differs_pct"], 1)]),
    dict(id="RP18", source=src(1, 1),
         quote="31% of the 5,665 pairs are identical text and 40% have identical body fields.",
         definition_stated="'body fields' not listed", definition_sufficient="partly",
         recovered="body = description, requirements, benefits (with title added: 30.9%)",
         items=[I("identical text %", 31, lambda r: lp(r)["identical_text_pct"], 0),
                I("identical body %", 40, lambda r: lp(r)["identical_body_desc_req_benefits_pct"], 0)]),
    dict(id="RP19", source=src(1, 1),
         quote="92.5% share the same non-empty profile; variation is mostly location (58%) and title (49%).",
         definition_stated="shares over the 5,665 pairs", definition_sufficient="partly",
         recovered="over all 5,665 pairs, normalised strings (over the 3,915 non-identical pairs: location 49.4%, title 71.3%)",
         items=[I("same non-empty profile %", 92.5, lambda r: lp(r)["same_nonempty_profile_pct"], 1),
                I("location differs %", 58, lambda r: lp(r)["location_differs_pct_all_pairs"], 0),
                I("title differs %", 49, lambda r: lp(r)["title_differs_pct_all_pairs"], 0)]),
    dict(id="RP20", source=src(1, 1),
         quote="Ten employers supply 33% of non-identical pairs and 36 supply half.",
         definition_stated="'employer' not defined", definition_sufficient="no",
         recovered="employer = normalised company_profile string, the empty profile counted as one key (excluding it: 29.3% and 45)",
         items=[I("top-10 share %", 33, lambda r: 100 * lp(r)["top10_employers_share_of_nonidentical_incl_empty"], 0),
                cnt("employers for half", 36, lambda r: lp(r)["employers_for_half_of_nonidentical_incl_empty"])]),
    dict(id="RP21", source=src(1, 1),
         quote="Hard negatives (innocent salary or contact difference) number 666 pairs from 269 employers.",
         definition_stated="non-identical pairs whose salary or contact differs", definition_sufficient="partly",
         recovered="salary_range differs OR contact-token set differs, among non-identical pairs; employer as RP20",
         items=[cnt("pairs", 666, lambda r: lp(r)["hard_negatives_salary_or_contact_differs_nonidentical"]),
                cnt("employers", 269, lambda r: lp(r)["hard_negative_employers_incl_empty"])]),
    # ------------------------------------------------------------------ attack 2.0 / 2.1
    dict(id="RP22", source=src(2, 1),
         quote="20 seeds, TF-IDF fitted on train only. Random split: F1 at threshold 0 = 0.871, F1 at validation-tuned threshold = 0.878, PR-AUC 0.932, recall at precision 0.9 = 0.858.",
         definition_stated="as quoted", definition_sufficient="partly", recovered="surviving script adv_tmg/tmg_b.py (seeds 0-19)",
         items=[I("F1@0", 0.871, lambda r: mb(r, "random", "f1_thr0"), 3, model=True),
                I("F1@val-thr", 0.878, lambda r: mb(r, "random", "f1_valthr"), 3, model=True),
                I("PR-AUC", 0.932, lambda r: mb(r, "random", "prauc"), 3, model=True),
                I("R@P0.9", 0.858, lambda r: mb(r, "random", "rec_at_p90"), 3, model=True)]),
    dict(id="RP23", source=src(2, 1),
         quote="Cluster-disjoint split: 0.765 (sd 0.063, range 0.63-0.85), 0.809, 0.866 (sd 0.052), 0.749.",
         definition_stated="as RP22, cluster-disjoint split", definition_sufficient="partly", recovered="tmg_b.py",
         items=[I("F1@0", 0.765, lambda r: mb(r, "group", "f1_thr0"), 3, model=True),
                I("F1@0 sd", 0.063, lambda r: mb(r, "group", "f1_thr0", "sd"), 3, model=True),
                I("F1@0 range", (0.63, 0.85), lambda r: (mb(r, "group", "f1_thr0", "min"), mb(r, "group", "f1_thr0", "max")), 2, model=True),
                I("F1@val-thr", 0.809, lambda r: mb(r, "group", "f1_valthr"), 3, model=True),
                I("PR-AUC", 0.866, lambda r: mb(r, "group", "prauc"), 3, model=True),
                I("PR-AUC sd", 0.052, lambda r: mb(r, "group", "prauc", "sd"), 3, model=True),
                I("R@P0.9", 0.749, lambda r: mb(r, "group", "rec_at_p90"), 3, model=True)]),
    dict(id="RP24", source=src(2, 1),
         quote="Gaps: 0.106 F1 at fixed threshold, 0.069 F1 at tuned threshold, 0.066 PR-AUC.",
         definition_stated="random minus cluster-disjoint means (RP22, RP23)", definition_sufficient="yes", recovered="tmg_b.py",
         items=[I("F1@0 gap", 0.106, lambda r: r["rp23"]["part_b"]["gap_random_minus_group_f1_thr0"], 3, model=True),
                I("F1@val gap", 0.069, lambda r: r["rp23"]["part_b"]["gap_random_minus_group_f1_valthr"], 3, model=True),
                I("PR-AUC gap", 0.066, lambda r: r["rp23"]["part_b"]["gap_random_minus_group_prauc"], 3, model=True)]),
    dict(id="RP25", source=src(2, 1),
         quote="On identical splits with an identical model, fitting the TF-IDF vocabulary on the full corpus instead of train only moves grouped F1 at threshold 0 from 0.765 to 0.707 while PR-AUC stays at 0.866 versus 0.867.",
         definition_stated="full-corpus TF-IDF baseline on the same grouped splits", definition_sufficient="partly",
         recovered="baseline A0 of tmg_a.py on its first 20 grouped splits (seeds 0-19, the tmg_b.py seeds)",
         items=[I("F1@0 full-corpus vocabulary", 0.707, lambda r: r["rp23"]["part_a"]["A0_first20"]["f1"]["mean"], 3, model=True),
                I("PR-AUC full-corpus vocabulary", 0.867, lambda r: r["rp23"]["part_a"]["A0_first20"]["prauc"]["mean"], 3, model=True)]),
    dict(id="RP26", source=src(2, 1),
         quote="30 grouped splits, paired differences against the class-weighted baseline: one posting per cluster: F1 -0.001 [-0.005, +0.002]; PR-AUC -0.004 [-0.006, -0.001].",
         definition_stated="full-corpus TF-IDF, threshold 0, bootstrap 95% CI of the mean", definition_sufficient="partly",
         recovered="tmg_a.py arm A1",
         items=[I("F1 diff", -0.001, lambda r: ma(r, "A1_f1"), 3, model=True),
                I("F1 CI", (-0.005, 0.002), lambda r: tuple(r["rp23"]["part_a"]["A1_f1"]["ci95"]), 3, model=True),
                I("PR-AUC diff", -0.004, lambda r: ma(r, "A1_prauc"), 3, model=True),
                I("PR-AUC CI", (-0.006, -0.001), lambda r: tuple(r["rp23"]["part_a"]["A1_prauc"]["ci95"]), 3, model=True)]),
    dict(id="RP27", source=src(2, 1),
         quote="With train-only TF-IDF and tuned thresholds (20 splits): F1 -0.008 [-0.017, -0.000], PR-AUC -0.005, recall at P0.9 -0.012.",
         definition_stated="one posting per cluster vs baseline, tmg_b.py design", definition_sufficient="partly", recovered="tmg_b.py",
         items=[I("F1@val diff", -0.008, lambda r: r["rp23"]["part_b"]["group_paired_dd_f1_valthr_minus_f1_valthr"]["mean"], 3, model=True),
                I("F1@val CI", (-0.017, -0.000), lambda r: tuple(r["rp23"]["part_b"]["group_paired_dd_f1_valthr_minus_f1_valthr"]["ci95"]), 3, model=True),
                I("PR-AUC diff", -0.005, lambda r: r["rp23"]["part_b"]["group_paired_dd_prauc_minus_prauc"]["mean"], 3, model=True),
                I("R@P0.9 diff", -0.012, lambda r: r["rp23"]["part_b"]["group_paired_dd_rec_at_p90_minus_rec_at_p90"]["mean"], 3, model=True)]),
    dict(id="RP28", source=src(2, 1),
         quote="Campaign-balanced weights (arm 6): F1 +0.001 [-0.002, +0.003]; PR-AUC -0.002. Square-root tempering: the same.",
         definition_stated="sample weight 1/cluster size; sqrt variant 1/sqrt(size)", definition_sufficient="partly", recovered="tmg_a.py arms A2, A2b",
         items=[I("F1 diff", 0.001, lambda r: ma(r, "A2_f1"), 3, model=True),
                I("F1 CI", (-0.002, 0.003), lambda r: tuple(r["rp23"]["part_a"]["A2_f1"]["ci95"]), 3, model=True),
                I("PR-AUC diff", -0.002, lambda r: ma(r, "A2_prauc"), 3, model=True),
                # "the same" is read as: within 0.002 of arm 6's printed values (qualitative statement)
                I("sqrt: F1 diff ('the same')", 0.001, lambda r: ma(r, "A2b_f1"), 3, model=True, tol=0.002),
                I("sqrt: PR-AUC diff ('the same')", -0.002, lambda r: ma(r, "A2b_prauc"), 3, model=True, tol=0.002)]),
    dict(id="RP29", source=src(2, 1),
         quote="Template-token removal: F1 at threshold 0 rises by +0.045 and +0.083, but PR-AUC falls by -0.005 and -0.013 and precision falls by 6 points in the second variant.",
         definition_stated="keep features seen in >= 3 clusters; or drop positive-weight tokens seen in < 3 fraud clusters", definition_sufficient="partly",
         recovered="tmg_a.py arms A3, A3b",
         items=[I("A3 F1 diff", 0.045, lambda r: ma(r, "A3_f1"), 3, model=True),
                I("A3b F1 diff", 0.083, lambda r: ma(r, "A3b_f1"), 3, model=True),
                I("A3 PR-AUC diff", -0.005, lambda r: ma(r, "A3_prauc"), 3, model=True),
                I("A3b PR-AUC diff", -0.013, lambda r: ma(r, "A3b_prauc"), 3, model=True),
                I("A3b precision diff (points)", -6, lambda r: 100 * ma(r, "A3b_prec"), 0, model=True)]),
    dict(id="RP30", source=src(2, 1),
         quote="Payload counterfactual augmentation (600 postings, 10 splits): PR-AUC falls by -0.039 [-0.059, -0.024]. Flags 99% of test legit postings carrying a seen string, 0.1-0.3% a held-out paraphrase, 4% the held-out family (bank/ID).",
         definition_stated="as quoted", definition_sufficient="partly", recovered="tmg_a.py arm A4 and its probe",
         items=[I("PR-AUC diff", -0.039, lambda r: ma(r, "A4_prauc"), 3, model=True),
                I("PR-AUC CI", (-0.059, -0.024), lambda r: tuple(r["rp23"]["part_a"]["A4_prauc"]["ci95"]), 3, model=True),
                I("seen string flagged % (mean of fee, messaging, easy)", 99, lambda r: 100 * sum(r["rp23"]["part_a"]["A4_probe_mean"][f"cad_{f}_seenstr"] for f in ("fee", "messaging", "easy")) / 3, 0, model=True),
                I("held-out paraphrase flagged % (range over families)", (0.1, 0.3), lambda r: rng_of([100 * r["rp23"]["part_a"]["A4_probe_mean"][f"cad_{f}_heldout_paraphrase"] for f in ("fee", "messaging", "easy")]), 1, model=True),
                I("held-out family (bank) flagged %", 4, lambda r: 100 * r["rp23"]["part_a"]["A4_probe_mean"]["cad_bank_seenstr"], 0, model=True)]),
    dict(id="RP31", source=src(2, 1),
         quote="About 360 fraud clusters are in training. (Surviving claim: 'about 360 in training'.)",
         definition_stated="fraud clusters (0.8) in the training part of a cluster-disjoint split", definition_sufficient="yes",
         recovered="common.split_group, seeds 0-29",
         items=[I("fraud clusters in training", 360, lambda r: r["rp21"]["split_cluster_counts"]["summary"]["group_seeds_0_29"]["train_fraud_clusters"]["mean"], 0, tol=5)]),
    dict(id="RP32", source=src(2, 1),
         quote="So the study reduces to one dataset, 866 positives, about 131 fraud postings per grouped test set.",
         definition_stated="mean test fraud count over cluster-disjoint splits", definition_sufficient="partly",
         recovered="seeds 0-29 of common.split_group",
         items=[I("test fraud per grouped split", 131, lambda r: r["rp21"]["split_cluster_counts"]["summary"]["group_seeds_0_29"]["test_fraud"]["mean"], 0)]),
    dict(id="RP33", source=src(2, 1),
         quote="Grouped-split scores vary widely (F1 sd 0.06, PR-AUC sd 0.05 across splits). Paired differences are tighter for a deterministic linear model (sd 0.003-0.05).",
         definition_stated="sd over the 30 grouped splits; paired sd over the arms", definition_sufficient="partly",
         recovered="A0 of tmg_a.py; the paired-sd range depends on which arms and metrics are included (not stated)",
         items=[I("F1 sd", 0.06, lambda r: r["rp23"]["part_a"]["A0"]["f1"]["sd"], 2, model=True),
                I("PR-AUC sd", 0.05, lambda r: r["rp23"]["part_a"]["A0"]["prauc"]["sd"], 2, model=True)],
         variants=[("arms A1, A2, A3, A4 (main arms), F1 and PR-AUC", lambda r: rng_of([r["rp23"]["part_a"][f"{a}_{m}"]["sd"] for a in ("A1", "A2", "A3", "A4") for m in ("f1", "prauc")])),
                   ("all arms incl. A2b, A3b, F1 and PR-AUC", lambda r: rng_of([r["rp23"]["part_a"][f"{a}_{m}"]["sd"] for a in ("A1", "A2", "A2b", "A3", "A3b", "A4") for m in ("f1", "prauc")])),
                   ("all arms, all four metrics", lambda r: rng_of([r["rp23"]["part_a"][f"{a}_{m}"]["sd"] for a in ("A1", "A2", "A2b", "A3", "A3b", "A4") for m in ("f1", "prec", "rec", "prauc")]))],
         variant_claimed=(0.003, 0.05), variant_unit="(min, max) paired sd", variant_tol=(0.0005, 0.005), variant_dec=4),
    dict(id="RP34", source=src(2, 0),
         quote="EMSCAD-only cluster-disjoint tests hold 110-180 [fraud postings].",
         definition_stated="test fraud count of a cluster-disjoint split; seeds not stated", definition_sufficient="no",
         recovered="range over seed sets of common.split_group",
         variants=[("seeds 0-29", lambda r: (r["rp21"]["split_cluster_counts"]["summary"]["group_seeds_0_29"]["test_fraud"]["min"], r["rp21"]["split_cluster_counts"]["summary"]["group_seeds_0_29"]["test_fraud"]["max"])),
                   ("seeds 42-51", lambda r: (r["rp21"]["split_cluster_counts"]["summary"]["group_seeds_42_51"]["test_fraud"]["min"], r["rp21"]["split_cluster_counts"]["summary"]["group_seeds_42_51"]["test_fraud"]["max"]))],
         variant_claimed=(110, 180), variant_unit="(min, max) test fraud",
         note="The order of magnitude holds; the exact range depends on the seed set (96-186 over seeds 0-29, 100-180 over seeds 42-51)."),
    # ------------------------------------------------------------------ attack 3.1
    dict(id="RP35", source=src(3, 1),
         quote="job_id is a monotone index but fraud is concentrated at the end: 335 of 866 fraud rows fall in the last decile.",
         definition_stated="deciles of job_id", definition_sufficient="yes", recovered="direct count (surviving output a1.json agrees)",
         items=[cnt("fraud rows in last job_id decile", 335, lambda r: r["rp20"]["job_id"]["fraud_by_decile_qcut"][-1])]),
    dict(id="RP36", source=src(3, 1),
         quote="Fraud near-duplicate pairs (cosine >= 0.9) have a median index distance of 2,324 rows, and 48.5% are further apart than one test-set width.",
         definition_stated="fraud-fraud pairs at word12 cosine >= 0.9; distance in rows; test width = 15% of rows", definition_sufficient="partly",
         recovered="undirected pairs from the harness cache; |job_id difference|; width 2,682 rows",
         items=[I("median distance", 2324, lambda r: r["rp21"]["index_distance"]["fraud_undirected"]["quantiles"]["0.5"], 0),
                I("% farther than test width", 48.5, lambda r: 100 * r["rp21"]["index_distance"]["fraud_undirected"]["share_farther_than_test_width"], 1)]),
    dict(id="RP37", source=src(3, 1),
         quote="Fixed test set, 10 seeds: Full train 0.868 +/- 0.021 F1, PR-AUC 0.935; Purged at 0.8 0.739 +/- 0.034, 0.845.",
         definition_stated="remove from train every row in the same similarity component as any test row", definition_sufficient="partly",
         recovered="split and design recovered from the surviving output a2.json (seed-0 FULL scores match exactly); see 22_probe_purge.py",
         items=[I("FULL F1", 0.868, lambda r: pur(r, "full", "f1"), 3, model=True),
                I("FULL F1 sd", 0.021, lambda r: pur(r, "full", "f1", "sd"), 3, model=True),
                I("FULL PR-AUC", 0.935, lambda r: pur(r, "full", "prauc"), 3, model=True),
                I("PURGED(0.8) F1", 0.739, lambda r: pur(r, "purged_0.8", "f1"), 3, model=True),
                I("PURGED(0.8) F1 sd", 0.034, lambda r: pur(r, "purged_0.8", "f1", "sd"), 3, model=True),
                I("PURGED(0.8) PR-AUC", 0.845, lambda r: pur(r, "purged_0.8", "prauc"), 3, model=True)]),
    dict(id="RP38", source=src(3, 1),
         quote="Size-matched control at 0.8: 0.838 +/- 0.029 F1, PR-AUC 0.924.",
         definition_stated="remove the same number of random train rows per class", definition_sufficient="partly",
         recovered="random draw not recorded; here RandomState(1000+seed) plus four further draws (22_probe_purge.py)"
                   "; FULL and PURGED reproduce the reviewer's surviving per-seed output (adv/out/a2.json) exactly on all 10 seeds and all three thresholds (max abs difference 0), so any difference comes from the unrecorded random CONTROL subsample",
         draw_dependent=True,
         items=[I("CONTROL(0.8) F1", 0.838, lambda r: pur(r, "control_0.8", "f1"), 3, model=True, alt=lambda r: cdr(r, "0.8_f1", "control_mean_range")),
                I("CONTROL(0.8) F1 sd", 0.029, lambda r: pur(r, "control_0.8", "f1", "sd"), 3, model=True, alt=lambda r: cdr(r, "0.8_f1", "control_sd_range")),
                I("CONTROL(0.8) PR-AUC", 0.924, lambda r: pur(r, "control_0.8", "prauc"), 3, model=True, alt=lambda r: cdr(r, "0.8_prauc", "control_mean_range"))]),
    dict(id="RP39", source=src(3, 1),
         quote="About a quarter of the raw drop comes from losing training fraud examples (606 -> 433).",
         definition_stated="(FULL - CONTROL) / (FULL - PURGED) at 0.8; training fraud counts", definition_sufficient="partly",
         recovered="22_probe_purge.py",
         items=[cnt("FULL training fraud", 606, lambda r: int(pur(r, "full", "n_train_fraud"))),
                I("PURGED(0.8) training fraud", 433, lambda r: pur(r, "purged_0.8", "n_train_fraud"), 0),
                I("share of raw F1 drop due to size", 0.25, lambda r: r["rp22"]["summary"]["paired"]["share_of_raw_f1_drop_from_size_0.8"], 2, model=True, tol=0.05,
                  alt=lambda r: cdr(r, "0.8_share_of_raw_f1_drop_from_size", "range"))]),
    dict(id="RP40", source=src(3, 1),
         quote="The leakage-attributable paired drop is 0.099 +/- 0.021 F1 and 0.079 +/- 0.020 PR-AUC.",
         definition_stated="CONTROL(0.8) - PURGED(0.8), paired by seed, mean +/- sd", definition_sufficient="partly",
         recovered="22_probe_purge.py; called here sensitivity to near-duplicate removal (not memorisation)"
                   "; FULL and PURGED reproduce the reviewer's surviving per-seed output (adv/out/a2.json) exactly on all 10 seeds and all three thresholds (max abs difference 0), so any difference comes from the unrecorded random CONTROL subsample",
         draw_dependent=True,
         items=[I("F1 drop", 0.099, lambda r: prd(r, "control_minus_purged_0.8_f1"), 3, model=True, alt=lambda r: cdr(r, "0.8_f1", "drop_mean_range")),
                I("F1 drop sd", 0.021, lambda r: prd(r, "control_minus_purged_0.8_f1", "sd"), 3, model=True, alt=lambda r: cdr(r, "0.8_f1", "drop_sd_range")),
                I("PR-AUC drop", 0.079, lambda r: prd(r, "control_minus_purged_0.8_prauc"), 3, model=True, alt=lambda r: cdr(r, "0.8_prauc", "drop_mean_range")),
                I("PR-AUC drop sd", 0.020, lambda r: prd(r, "control_minus_purged_0.8_prauc", "sd"), 3, model=True, alt=lambda r: cdr(r, "0.8_prauc", "drop_sd_range"))]),
    dict(id="RP41", source=src(3, 1),
         quote="It depends on the threshold by nearly a factor of two: 0.076 F1 at 0.9, 0.136 at 0.6.",
         definition_stated="as RP40 at cluster thresholds 0.9 and 0.6", definition_sufficient="partly",
         recovered="22_probe_purge.py" "; FULL and PURGED reproduce the reviewer's surviving per-seed output (adv/out/a2.json) exactly on all 10 seeds and all three thresholds (max abs difference 0), so any difference comes from the unrecorded random CONTROL subsample",
         draw_dependent=True,
         items=[I("F1 drop at 0.9", 0.076, lambda r: prd(r, "control_minus_purged_0.9_f1"), 3, model=True, alt=lambda r: cdr(r, "0.9_f1", "drop_mean_range")),
                I("F1 drop at 0.6", 0.136, lambda r: prd(r, "control_minus_purged_0.6_f1"), 3, model=True, alt=lambda r: cdr(r, "0.6_f1", "drop_mean_range"))]),
    dict(id="RP42", source=src(3, 1),
         quote="The honest figure for this model family is roughly 0.08-0.14 F1, not 0.18. (Judge and refined claim: 'about 0.08-0.14 F1 net of the size-matched control'.)",
         definition_stated="range of RP40/RP41 over thresholds 0.6-0.9", definition_sufficient="partly", recovered="22_probe_purge.py",
         items=[I("range of F1 drop over thresholds", (0.08, 0.14), lambda r: rng_of([prd(r, f"control_minus_purged_{t}_f1") for t in (0.6, 0.8, 0.9)]), 2, model=True)]),
    dict(id="RP43", source=src(3, 1),
         quote="587 of 866 fraud rows have an empty company_profile, and the other 279 share only 49 distinct profiles.",
         definition_stated="distinct profile strings among fraud rows with a profile", definition_sufficient="partly",
         recovered="normalised (lower-cased, whitespace-collapsed) profile; raw strings give the same 49",
         items=[cnt("fraud empty profile", 587, lambda r: r["rp20"]["profile_logo"]["fraud_empty_profile"]),
                cnt("fraud with profile", 279, lambda r: r["rp20"]["profile_logo"]["fraud_with_profile"]),
                cnt("distinct fraud profiles", 49, lambda r: r["rp20"]["profile_logo"]["distinct_profiles_fraud_normalised"])]),
    dict(id="RP44", source=src(3, 1),
         quote="No normalised profile string occurs under both labels.",
         definition_stated="normalised profile string", definition_sufficient="partly", recovered="as RP43",
         items=[cnt("profiles under both labels", 0, lambda r: r["rp20"]["profile_logo"]["profiles_shared_across_labels_normalised"])]),
    dict(id="RP45", source=src(3, 1),
         quote="At 0.8 the 866 fraud rows form 519 fraud components (393 singletons). (Repeated in attacks 5.1, 6.1, 7.1 and the judge.)",
         definition_stated="single-linkage components at word12 cosine 0.8 that contain fraud; 'singleton' not defined", definition_sufficient="partly",
         recovered="'singleton' = component with exactly one fraud row (393); components of size 1 that are fraud: 388",
         items=[cnt("fraud components", 519, lambda r: r["rp21"]["clusters_word12"]["0.8"]["fraud_components"]),
                cnt("singletons", 393, lambda r: r["rp21"]["clusters_word12"]["0.8"]["fraud_components_with_one_fraud_row"])]),
    dict(id="RP46", source=src(3, 1),
         quote="A 15% random test set holds 130 fraud rows in about 107 clusters, so a recall near 0.6 has a 95% half-width of about +/- 0.09.",
         definition_stated="stratified 15% test part; half-width 1.96*sqrt(p(1-p)/clusters)", definition_sufficient="partly",
         recovered="seeds 0-9 of the 22_probe_purge split (= reviewer a2.json); seeds 0-9 of common.split_random give 106.5",
         items=[cnt("test fraud rows", 130, lambda r: int(r["rp22"]["per_seed"][0]["test_fraud"])),
                I("fraud clusters in test", 107, lambda r: r["rp22"]["summary"]["test_fraud_clusters"]["mean"], 0, tol=1),
                I("half-width at recall 0.6", 0.09, lambda r: 1.96 * math.sqrt(0.24 / r["rp22"]["summary"]["test_fraud_clusters"]["mean"]), 2)]),
    dict(id="RP47", source=src(3, 1),
         quote="7 to 13 mixed-label components indicate label noise of the same order as some of the effects.",
         definition_stated="mixed-label components at thresholds 0.6-0.8", definition_sufficient="partly", recovered="21_probe_structure.py",
         items=[I("range over 0.6-0.8", (7, 13), lambda r: rng_of([r["rp21"]["clusters_word12"][t]["mixed_components"] for t in ("0.6", "0.7", "0.8")]), 0, kind="count")]),
    dict(id="RP48", source=src(3, 1),
         quote="It gave an sd of 0.02-0.04 in my run, against 0.11 for the pilot's group split.",
         definition_stated="sd over seeds of F1 in the fixed-test design", definition_sufficient="partly", recovered="22_probe_purge.py, conditions at 0.8",
         items=[I("sd range (FULL, PURGED, CONTROL at 0.8)", (0.02, 0.04), lambda r: rng_of([pur(r, c, "f1", "sd") for c in ("full", "purged_0.8", "control_0.8")]), 2, model=True)]),
    # ------------------------------------------------------------------ attack 4.0 / 4.1 and judge (Indonesian data)
    dict(id="RP49", source=src(4, 0),
         quote="A 2022 Hugging Face scrape of TurnBackHoax (17,806 rows) contains 131 debunks with 'lowongan' in the title and 58 with 'rekrutmen'. (Search record: 224 contain any of lowongan/rekrutmen/loker/penerimaan.)",
         definition_stated="title substring counts on Rifky/indonesian-hoax-news", definition_sufficient="yes",
         recovered="datasets-server /filter (case-insensitive substring)",
         items=[cnt("rows", 17806, lambda r: r["rp26"]["turnbackhoax_rifky"]["rows"]),
                cnt("'lowongan'", 131, lambda r: r["rp26"]["turnbackhoax_rifky"]["counts"]["lowongan"]["num_rows_total"]),
                cnt("'rekrutmen'", 58, lambda r: r["rp26"]["turnbackhoax_rifky"]["counts"]["rekrutmen"]["num_rows_total"]),
                cnt("any of four", 224, lambda r: r["rp26"]["turnbackhoax_rifky"]["counts"]["any_lowongan_rekrutmen_loker_penerimaan"]["num_rows_total"])]),
    dict(id="RP50", source=src(4, 1),
         quote="I downloaded the open Hugging Face set umn-cyber/mafindo-2024 (22,712 Mafindo fact-checks, Feb 2013 to 27 Sep 2024).",
         definition_stated="mafindo_raw.csv", definition_sufficient="yes", recovered="pinned revision e9608acb",
         items=[cnt("rows", 22712, lambda r: maf(r)["rows"]),
                I("first date (YYYYMM)", 201302, lambda r: int(maf(r)["date_min"][:7].replace("-", "")), 0, kind="count"),
                I("last date (YYYYMMDD)", 20240927, lambda r: int(maf(r)["date_max"].replace("-", "")), 0, kind="count")]),
    dict(id="RP51", source=src(4, 1),
         quote="254 job-vacancy fact-checks in total through Sep 2024 (2020: 30, 2021: 39, 2022: 37, 2023: 26, Jan-Sep 2024: 98; about 1.2% of all Mafindo items in 2024). (Judge and task: 'Mafindo title-regex count 254'.)",
         definition_stated="title regex for vacancy terms (not given in the record)", definition_sufficient="partly",
         recovered="surviving script adv/scripts/a1.py (title regex written out in rp26_external.json)",
         items=[cnt("job items", 254, lambda r: maf(r)["job_items"]),
                cnt("2020", 30, lambda r: maf(r)["job_items_by_year"]["2020"]),
                cnt("2021", 39, lambda r: maf(r)["job_items_by_year"]["2021"]),
                cnt("2022", 37, lambda r: maf(r)["job_items_by_year"]["2022"]),
                cnt("2023", 26, lambda r: maf(r)["job_items_by_year"]["2023"]),
                cnt("2024", 98, lambda r: maf(r)["job_items_by_year"]["2024"]),
                I("2024 share %", 1.2, lambda r: 100 * maf(r)["job_share_by_year"]["2024"], 1)]),
    dict(id="RP52", source=src(4, 1),
         quote="In 27% the 'narasi' opens as the fact-checker's own paraphrase, and 43% contain fact-checker meta words. Only 142 look like verbatim original text, and 106 of those have at least 30 words.",
         definition_stated="regex heuristics on the 'content' field", definition_sufficient="partly", recovered="surviving script adv/scripts/a2.py",
         items=[I("paraphrase opening %", 27, lambda r: mr(r, "narasi_opens_as_paraphrase")["pct"], 0),
                I("meta words %", 43, lambda r: mr(r, "narasi_meta_words")["pct"], 0),
                cnt("verbatim-like", 142, lambda r: maf(r)["verbatim_like_items"]),
                cnt("verbatim-like >= 30 words", 106, lambda r: maf(r)["verbatim_like_ge30_words"])]),
    dict(id="RP53", source=src(4, 1),
         quote="15 of 15 sampled turnbackhoax.id image URLs returned 404/502 today.",
         definition_stated="HTTP status of 15 sampled image URLs on one day", definition_sufficient="no",
         not_reproducible=("A web-state observation on 2026-12-16, not a computation on data: the 15 sampled URLs are not recorded and "
                           "the status of a URL can change. Not re-checked.")),
    dict(id="RP54", source=src(4, 1),
         quote="At the Aug-Sep 2024 pace (about 20-27 a month) Mafindo alone could reach roughly 500-800 items by end 2026.",
         definition_stated="monthly job items in Aug and Sep 2024; extrapolation", definition_sufficient="partly",
         recovered="a2.py monthly counts (the 500-800 extrapolation is arithmetic on an assumption, not checked)",
         items=[I("Aug-Sep 2024 monthly counts", (20, 27), lambda r: rng_of([maf(r)["job_items_2024_by_month"]["8"], maf(r)["job_items_2024_by_month"]["9"]]), 0, kind="value", tol=2)]),
    dict(id="RP55", source=src(4, 1),
         quote="81% of debunks rest on an official clarification or official channel; 73% say the organisation denies the posting; 74% use impersonation wording. (Judge: 'about three quarters are employer impersonations'.)",
         definition_stated="regex heuristics on the debunk ('fact') field", definition_sufficient="partly", recovered="surviving scripts a2.py, a3.py",
         items=[I("official clarification/channel %", 81, lambda r: mr(r, "debunk_official_clarification_or_channel")["pct"], 0),
                I("organisation denies %", 73, lambda r: mr(r, "debunk_org_denies_posting")["pct"], 0),
                I("impersonation wording %", 74, lambda r: mr(r, "debunk_impersonation_wording")["pct"], 0)]),
    dict(id="RP56", source=src(4, 1),
         quote="Only 19% of narasi mention a fee, payment or travel agent, 18% a mobile number, 28% a URL or domain, 8% an email.",
         definition_stated="regex heuristics on the content field", definition_sufficient="partly", recovered="a2.py",
         items=[I("fee/payment/travel %", 19, lambda r: mr(r, "narasi_fee_payment_travel")["pct"], 0),
                I("mobile number %", 18, lambda r: mr(r, "narasi_mobile_number")["pct"], 0),
                I("URL/domain %", 28, lambda r: mr(r, "narasi_url_or_domain")["pct"], 0),
                I("email %", 8, lambda r: mr(r, "narasi_email")["pct"], 0)]),
    dict(id="RP57", source=src(4, 1),
         quote="EMSCAD postings have a median of 349 words (fraud 224.5); Mafindo job narasi have 52.",
         definition_stated="whitespace word counts", definition_sufficient="partly", recovered="a3.py (EMSCAD five text fields joined), a1.py",
         items=[I("EMSCAD median words", 349, lambda r: r["rp20"]["length_words"]["median_all"], 0),
                I("EMSCAD fraud median words", 224.5, lambda r: r["rp20"]["length_words"]["median_fraud"], 1),
                I("Mafindo job narasi median words", 52, lambda r: maf(r)["narasi_words_median"], 0)]),
    dict(id="RP58", source=src(4, 1),
         quote="In the fact-checked data, task or part-time style items are 22% and overseas placement is 1.2% (3 of 254).",
         definition_stated="regex heuristics on content + debunk", definition_sufficient="partly", recovered="a2.py",
         items=[I("task/part-time %", 22, lambda r: mr(r, "task_parttime_style_content_or_debunk")["pct"], 0),
                cnt("overseas placement", 3, lambda r: mr(r, "overseas_placement_content_or_debunk")["count"]),
                I("overseas %", 1.2, lambda r: mr(r, "overseas_placement_content_or_debunk")["pct"], 1)]),
    dict(id="RP59", source=src(4, 1),
         quote="68% of debunks link [the official channel] as a social-media URL and 42% as a careers or government URL.",
         definition_stated="regex on the references field", definition_sufficient="partly", recovered="a3.py",
         items=[I("social-media URL %", 68, lambda r: mr(r, "refs_social_media_url")["pct"], 0),
                I("careers/gov URL %", 42, lambda r: mr(r, "refs_careers_or_gov_url")["pct"], 0)]),
    dict(id="RP60", source=src(4, 1),
         quote="187 of 254 Mafindo job items use impersonation wording and 172 cite a social-media reference that may be the official post.",
         definition_stated="as RP55 / RP59 in counts", definition_sufficient="partly", recovered="a2.py, a3.py",
         items=[cnt("impersonation wording", 187, lambda r: mr(r, "debunk_impersonation_wording")["count"]),
                cnt("social-media reference", 172, lambda r: mr(r, "refs_social_media_url")["count"])]),
    dict(id="RP61", source=src(4, 1),
         quote="A recall estimate has a 95% half-width of about 6 points at n=254 and 9.5 points at n=106; a cell of 30 items gives about 18 points.",
         definition_stated="1.96*sqrt(0.25/n) (arithmetic on the reproduced counts)", definition_sufficient="yes", recovered="arithmetic",
         items=[I("n=254", 6, lambda r: 196 * math.sqrt(0.25 / maf(r)["job_items"]), 0),
                I("n=106", 9.5, lambda r: 196 * math.sqrt(0.25 / maf(r)["verbatim_like_ge30_words"]), 1),
                I("n=30", 18, lambda r: 196 * math.sqrt(0.25 / 30), 0)]),
    # ------------------------------------------------------------------ attack 5.1
    dict(id="RP62", source=src(5, 1),
         quote="A crude regex check found a fee, messaging-app or bank/ID request in 26 of 866 fraud postings (3.0%), against 5.8% of legitimate ones.",
         definition_stated="crude regex, three families", definition_sufficient="partly", recovered="surviving script review_scripts/r1.py ('strict')",
         items=[cnt("fraud", 26, lambda r: rs(r, "r1_py")["union_strict"]["fraud"]),
                I("fraud %", 3.0, lambda r: rs(r, "r1_py")["union_strict"]["fraud_pct"], 1),
                I("legit %", 5.8, lambda r: rs(r, "r1_py")["union_strict"]["legit_pct"], 1)]),
    dict(id="RP63", source=src(5, 1),
         quote="Adding 'easy money' and data-entry wording reaches 33% of fraud at 10% precision.",
         definition_stated="rule = strict OR easy-money OR data-entry regex", definition_sufficient="partly", recovered="r1.py",
         items=[I("recall %", 33, lambda r: 100 * rs(r, "r1_py")["rule_strict_easy_dataentry"]["recall"], 0),
                I("precision %", 10, lambda r: 100 * rs(r, "r1_py")["rule_strict_easy_dataentry"]["precision"], 0)]),
    dict(id="RP64", source=src(5, 1),
         quote="In 14 randomly drawn cluster-unique fraud postings (first 330 characters of the description), 2 were overt scams.",
         definition_stated="reviewer's reading of a sample (review_scripts/r4.py, random_state=7)", definition_sufficient="no",
         not_reproducible=("A human judgement. The sample can be redrawn with r4.py, but judging it is annotation, which is outside "
                           "Phase 0; the count cannot be reproduced by computation.")),
    dict(id="RP65", source=src(5, 1),
         quote="Inserting a 20-word generic company blurb flips 23/56, 19/67 and 38/125 detected fraud postings (28-41%).",
         definition_stated="TF-IDF+LinearSVC, group split seeds 42/43/44, threshold 0", definition_sufficient="partly",
         recovered="surviving script review_scripts/r3.py (same random-number order)",
         items=[cnt("detected s42", 56, lambda r: ins(r)[0]["detected"]), cnt("detected s43", 67, lambda r: ins(r)[1]["detected"]),
                cnt("detected s44", 125, lambda r: ins(r)[2]["detected"]),
                cnt("flipped s42", 23, lambda r: ins(r)[0]["generic_20word_blurb"]["flipped"]),
                cnt("flipped s43", 19, lambda r: ins(r)[1]["generic_20word_blurb"]["flipped"]),
                cnt("flipped s44", 38, lambda r: ins(r)[2]["generic_20word_blurb"]["flipped"])]),
    dict(id="RP66", source=src(5, 1),
         quote="A held-out legitimate company profile flips 45/56, 35/67 and 70/125. Length-matched random legitimate description text flips 41/56, 26/67 and 69/125.",
         definition_stated="as RP65", definition_sufficient="partly", recovered="r3.py",
         items=[cnt("held-out profile s42", 45, lambda r: ins(r)[0]["heldout_donor_profile"]["flipped"]),
                cnt("held-out profile s43", 35, lambda r: ins(r)[1]["heldout_donor_profile"]["flipped"]),
                cnt("held-out profile s44", 70, lambda r: ins(r)[2]["heldout_donor_profile"]["flipped"]),
                cnt("random description s42", 41, lambda r: ins(r)[0]["heldout_random_legit_desc_lenmatched"]["flipped"]),
                cnt("random description s43", 26, lambda r: ins(r)[1]["heldout_random_legit_desc_lenmatched"]["flipped"]),
                cnt("random description s44", 69, lambda r: ins(r)[2]["heldout_random_legit_desc_lenmatched"]["flipped"])]),
    dict(id="RP67", source=src(5, 1),
         quote="On a text+metadata linear model, toggling only the logo and empty-profile bits cuts fraud recall from 0.58/0.69/0.73 to 0.29/0.52/0.51.",
         definition_stated="text+metadata LinearSVC, group split seeds 42/43/44", definition_sufficient="partly",
         recovered="surviving script review_scripts/r2.py",
         items=[I(f"recall before s{s}", v, (lambda k: lambda r: tog(r)[k]["toggle"]["fraud_recall_orig"])(k), 2, model=True)
                for k, (s, v) in enumerate(zip(SEEDS3, (0.58, 0.69, 0.73)))] +
               [I(f"recall after s{s}", v, (lambda k: lambda r: tog(r)[k]["toggle"]["fraud_recall_flags_only"])(k), 2, model=True)
                for k, (s, v) in enumerate(zip(SEEDS3, (0.29, 0.52, 0.51)))]),
    dict(id="RP68", source=src(5, 1),
         quote="Removing logo and profile from legitimate ads moves FPR only from 0.14-0.37% to 0.43-0.75%.",
         definition_stated="as RP67", definition_sufficient="partly", recovered="r2.py",
         items=[I("FPR before range %", (0.14, 0.37), lambda r: rng_of([100 * t["toggle"]["legit_fpr_orig"] for t in tog(r)]), 2, model=True),
                I("FPR after range %", (0.43, 0.75), lambda r: rng_of([100 * t["toggle"]["legit_fpr_removed"] for t in tog(r)]), 2, model=True)]),
    dict(id="RP69", source=src(5, 1),
         quote="Masking hashed URL/e-mail/phone tokens changes nothing (recall 0.421 to 0.421, 0.598 to 0.598, 0.694 to 0.689). Group-split recall varies 0.42-0.69 across seeds.",
         definition_stated="text-only model; tokens removed from test text", definition_sufficient="partly", recovered="r2.py",
         items=[I(f"recall s{s}", v, (lambda k: lambda r: tog(r)[k]["full"]["rec"])(k), 3, model=True)
                for k, (s, v) in enumerate(zip(SEEDS3, (0.421, 0.598, 0.694)))] +
               [I(f"recall masked s{s}", v, (lambda k: lambda r: tog(r)[k]["full_test_hashmasked"]["rec"])(k), 3, model=True)
                for k, (s, v) in enumerate(zip(SEEDS3, (0.421, 0.598, 0.689)))]),
    dict(id="RP70", source=src(5, 1),
         quote="Contract fraud totals 44 postings, about 7 per test fold. (Attacks 7.0/7.1: 44 Contract fraud in 29 clusters; Part-time 74, Other 15, Temporary 2; 1,524 Contract postings; about 6.6 in a 15% calibration split.)",
         definition_stated="employment_type == 'Contract'", definition_sufficient="yes", recovered="direct count",
         items=[cnt("Contract fraud", 44, lambda r: r["rp20"]["employment_type"]["Contract"]["fraud"]),
                cnt("Contract fraud clusters", 29, lambda r: r["rp20"]["employment_type"]["Contract"]["fraud_clusters_t80"]),
                cnt("Contract postings", 1524, lambda r: r["rp20"]["employment_type"]["Contract"]["n"]),
                cnt("Part-time fraud", 74, lambda r: r["rp20"]["employment_type"]["Part-time"]["fraud"]),
                cnt("Other fraud", 15, lambda r: r["rp20"]["employment_type"]["Other"]["fraud"]),
                cnt("Temporary fraud", 2, lambda r: r["rp20"]["employment_type"]["Temporary"]["fraud"]),
                I("expected in 15%", 6.6, lambda r: r["rp20"]["expected_in_15pct"]["contract_fraud"], 1)]),
    # ------------------------------------------------------------------ attack 6.0
    dict(id="RP71", source=src(6, 0),
         quote="Cue table (fraud 866 / legit 17,014): fee 21/64; off-platform 7/390; ID or bank 20/944; unrealistic pay 152/390; urgency 89/2,222; any of first three 46/1,381; any of five 226/3,460.",
         definition_stated="'crude regex count'", definition_sufficient="partly", recovered="surviving script adv_rf/scripts/cue.py",
         items=[cnt(f"{k} {lab}", v, (lambda k, lab: lambda r: (pp(r, "cue_py", k)[lab]))(k, lab))
                for k, (f, l) in (("fee/payment_by_applicant", (21, 64)), ("offplatform_contact", (7, 390)), ("id_bank_request", (20, 944)),
                                  ("unrealistic_pay", (152, 390)), ("urgency", (89, 2222)))
                for lab, v in (("fraud", f), ("legit", l))] +
               [cnt("any of first three fraud", 46, lambda r: rs(r, "cue_py")["union_strict"]["fraud"]),
                cnt("any of first three legit", 1381, lambda r: rs(r, "cue_py")["union_strict"]["legit"]),
                cnt("any of five fraud", 226, lambda r: rs(r, "cue_py")["union_broad"]["fraud"]),
                cnt("any of five legit", 3460, lambda r: rs(r, "cue_py")["union_broad"]["legit"])]),
    dict(id="RP72", source=src(6, 0),
         quote="Of the 713 unique fraud texts, 562 (78.8%) match none of the five families.",
         definition_stated="unique texts = drop_duplicates on the reviewer's text column", definition_sufficient="partly", recovered="cue.py",
         items=[cnt("unique fraud texts", 713, lambda r: rs(r, "cue_py")["unique_fraud_broad"]["n_unique"]),
                cnt("none of five", 562, lambda r: rs(r, "cue_py")["unique_fraud_broad"]["none"]),
                I("none %", 78.8, lambda r: rs(r, "cue_py")["unique_fraud_broad"]["none_pct"], 1)]),
    # ------------------------------------------------------------------ attack 6.1
    dict(id="RP73", source=src(6, 1),
         quote="Western Union / MoneyGram / money order / wire transfer 0 / 80; WhatsApp / Telegram 0 / 57; bank account / account number / routing number 1 / 51; social security / SSN 2 / 18.",
         definition_stated="regex lexicon over the five text fields", definition_sufficient="partly", recovered="surviving script adv/sample.py",
         items=[cnt(f"{k} {lab}", v, (lambda k, lab: lambda r: pp(r, "sample_py", k)[lab])(k, lab))
                for k, (f, l) in (("western union|moneygram|money order|wire transfer", (0, 80)), ("whatsapp|telegram", (0, 57)),
                                  ("bank account|account number|routing", (1, 51)), ("ssn|social security", (2, 18)))
                for lab, v in (("fraud", f), ("legit", l))]),
    dict(id="RP74", source=src(6, 1),
         quote="Any fee, off-platform or ID/bank cue: 59 (6.8%) fraud, 1,921 (11.3%) legit.",
         definition_stated="union of three families", definition_sufficient="partly", recovered="surviving script adv/redflag.py (ANY_strict on 'text')",
         items=[cnt("fraud", 59, lambda r: rs(r, "redflag_py")["union_strict"]["fraud"]),
                I("fraud %", 6.8, lambda r: rs(r, "redflag_py")["union_strict"]["fraud_pct"], 1),
                cnt("legit", 1921, lambda r: rs(r, "redflag_py")["union_strict"]["legit"]),
                I("legit %", 11.3, lambda r: rs(r, "redflag_py")["union_strict"]["legit_pct"], 1)]),
    dict(id="RP75", source=src(6, 1),
         quote="'earn $N' 91 (10.5%) / 31 (0.2%); 'data entry' 165 (19.1%) / 271 (1.6%); 'work from home' 91 (10.5%) / 211 (1.2%).",
         definition_stated="single regexes", definition_sufficient="partly", recovered="adv/sample.py",
         items=[cnt("earn $ fraud", 91, lambda r: pp(r, "sample_py", "earn $")["fraud"]), cnt("earn $ legit", 31, lambda r: pp(r, "sample_py", "earn $")["legit"]),
                cnt("data entry fraud", 165, lambda r: pp(r, "sample_py", "data entry")["fraud"]), cnt("data entry legit", 271, lambda r: pp(r, "sample_py", "data entry")["legit"]),
                cnt("work from home fraud", 91, lambda r: pp(r, "sample_py", "work from home")["fraud"]), cnt("work from home legit", 211, lambda r: pp(r, "sample_py", "work from home")["legit"])]),
    dict(id="RP76", source=src(6, 1),
         quote="40 fraud postings mention 'fee/fees', and 35 of those are reassurances ('never any fees', 'zero start-up fee'). About 5 positive fee spans exist in the whole corpus.",
         definition_stated="negation regex", definition_sufficient="partly", recovered="surviving script adv/clusters.py",
         items=[cnt("fee mentions", 40, lambda r: r["rp20"]["clusters_py"]["fraud_rows_with_fee"]),
                cnt("negated", 35, lambda r: r["rp20"]["clusters_py"]["fraud_rows_fee_negated"]),
                cnt("not negated", 5, lambda r: r["rp20"]["clusters_py"]["fraud_rows_fee_not_negated"])]),
    dict(id="RP77", source=src(6, 1),
         quote="Of 713 unique fraud texts, 485 (68%) match no cue at all, including urgency.",
         definition_stated="no match of the five families", definition_sufficient="partly", recovered="adv/redflag.py",
         items=[cnt("none", 485, lambda r: rs(r, "redflag_py")["unique_fraud_broad"]["none"]),
                I("none %", 68, lambda r: rs(r, "redflag_py")["unique_fraud_broad"]["none_pct"], 0)]),
    dict(id="RP78", source=src(6, 1),
         quote="At campaign level, 176 of 519 fraud clusters (34%) carry any lexical cue.",
         definition_stated="any soft or hard lexical cue in any member", definition_sufficient="partly", recovered="adv/clusters.py",
         items=[cnt("clusters with cue", 176, lambda r: r["rp20"]["clusters_py"]["fraud_clusters_with_cue"]),
                cnt("fraud clusters", 519, lambda r: r["rp20"]["clusters_py"]["fraud_clusters"]),
                I("%", 34, lambda r: r["rp20"]["clusters_py"]["fraud_clusters_with_cue_pct"], 0)]),
    dict(id="RP79", source=src(6, 1),
         quote="In a random sample of 14 unique fraud postings, 8 read as ordinary job descriptions, 3 only redirect to an external link, and 3 are easy-money templates.",
         definition_stated="reviewer's reading of a sample (adv/sample.py, random_state=7)", definition_sufficient="no",
         not_reproducible="A human judgement on a sample (see RP64); annotation is outside Phase 0."),
    dict(id="RP80", source=src(6, 1),
         quote="The strongest real signals are absences (empty profile and no logo cover 572 of 866 fraud).",
         definition_stated="'cover' not defined", definition_sufficient="partly",
         recovered="fraud rows with BOTH empty profile and no logo = 572 (either: 598)",
         items=[cnt("empty profile and no logo", 572, lambda r: r["rp20"]["profile_logo"]["fraud_empty_profile_and_no_logo"])]),
    dict(id="RP81", source=src(6, 1),
         quote="I added 300 template-augmented legitimate postings to TF-IDF+LinearSVC training (3 seeds). Sensitivity to seen wordings went from 0% to 90-93% with F1 unchanged (0.873 to 0.874, 0.918 to 0.905, 0.857 to 0.846). Sensitivity to held-out paraphrases stayed at 0-0.3%.",
         definition_stated="random split seeds 42-44; 8 training and 8 held-out payload sentences", definition_sufficient="partly",
         recovered="surviving script adv/aug.py (sentences written out in 24_probe_interventions.py; random-number order kept)",
         items=[I(f"F1 plain s{s}", v, (lambda s: lambda r: aug(r, s)["plain"]["F1"])(s), 3, model=True) for s, v in zip(SEEDS3, (0.873, 0.918, 0.857))] +
               [I(f"F1 aug300 s{s}", v, (lambda s: lambda r: aug(r, s)["aug300"]["F1"])(s), 3, model=True) for s, v in zip(SEEDS3, (0.874, 0.905, 0.846))] +
               [I("seen-wording flips plain %", 0, lambda r: 100 * max(aug(r, s)["plain"]["flip_seen_wording_mean"] for s in SEEDS3), 0, model=True),
                I("seen-wording flips aug300 % (range)", (90, 93), lambda r: rng_of([100 * aug(r, s)["aug300"]["flip_seen_wording_mean"] for s in SEEDS3]), 0, model=True),
                I("held-out flips aug300 % (range)", (0.0, 0.3), lambda r: rng_of([100 * aug(r, s)["aug300"]["flip_heldout_wording_mean"] for s in SEEDS3]), 1, model=True)]),
    dict(id="RP82", source=src(6, 1),
         quote="A generic keyword regex catches 8 of 8 held-out payloads but fires on 17.6% of legitimate postings and only 11.4% of real fraud.",
         definition_stated="regex written out in adv/aug.py", definition_sufficient="partly", recovered="adv/aug.py",
         items=[cnt("held-out payloads caught", 8, lambda r: r["rp20"]["aug_py_generic_regex"]["heldout_payloads_hit"]),
                I("legit %", 17.6, lambda r: r["rp20"]["aug_py_generic_regex"]["legit_hit_pct"], 1),
                I("fraud %", 11.4, lambda r: r["rp20"]["aug_py_generic_regex"]["fraud_hit_pct"], 1)]),
    dict(id="RP83", source=src(6, 1),
         quote="EMSCAD has 519 fraud campaigns, 393 of them singletons, so a 15% campaign-disjoint test holds about 78. The binomial standard error on recall near 0.57 is about 0.056. (Judge: 'roughly 78-110 fraud clusters per test set'.)",
         definition_stated="fraud clusters in the test part of common.split_group; SE = sqrt(p(1-p)/n)", definition_sufficient="partly",
         recovered="seeds 0-29 and 42-51 of common.split_group (cluster-disjoint) and the random splits of RP46",
         items=[I("fraud clusters per grouped test", 78, lambda r: r["rp21"]["split_cluster_counts"]["summary"]["group_seeds_0_29"]["test_fraud_clusters"]["mean"], 0),
                I("SE at recall 0.57", 0.056, lambda r: math.sqrt(0.57 * 0.43 / r["rp21"]["split_cluster_counts"]["summary"]["group_seeds_0_29"]["test_fraud_clusters"]["mean"]), 3),
                I("judge range 78-110 (grouped mean, random 42-44 mean)", (78, 110), lambda r: (r["rp21"]["split_cluster_counts"]["summary"]["group_seeds_0_29"]["test_fraud_clusters"]["mean"], r["rp21"]["split_cluster_counts"]["summary"]["random_seeds_42_44"]["test_fraud_clusters"]["mean"]), 0, tol=1)]),
    # ------------------------------------------------------------------ attack 7.0
    dict(id="RP84", source=src(7, 0),
         quote="Random split: target miss 5% gives 4.4% observed (10% gives 8.5%), with only 4-8% of legitimate postings held back.",
         definition_stated="class-conditional split conformal on the 15% validation split, TF-IDF+LinearSVC, 3 seeds", definition_sufficient="partly",
         recovered=("surviving script adv/cp_check.py; the per-seed rows of its surviving output cp_check.json show that "
                    "'4-8%' is the range over seeds at the 5% target (seed 42 rows reproduced exactly)"),
         items=[I("miss at 5%", 4.4, lambda r: 100 * c70(r, "random|0.05", "miss"), 1, model=True),
                I("miss at 10%", 8.5, lambda r: 100 * c70(r, "random|0.1", "miss"), 1, model=True),
                I("legit held back % at the 5% target (range over seeds)", (4, 8), lambda r: (100 * c70(r, "random|0.05", "legit_not_cleared", "min"), 100 * c70(r, "random|0.05", "legit_not_cleared", "max")), 0, model=True)]),
    dict(id="RP85", source=src(7, 0),
         quote="Random-split calibration scored on test postings with no train neighbour at cosine 0.8 or above (65-70 fraud per seed): 7.9% observed at a 5% target and 15.3% at 10%; per-seed values 2.9% to 10.8%.",
         definition_stated="as RP84, test rows with max cosine to train < 0.8", definition_sufficient="partly", recovered="adv/cp_check.py",
         items=[I("test fraud per seed (range)", (65, 70), lambda r: (c70(r, "random_cal_unseen_test_rows|0.05", "n_test_fraud", "min"), c70(r, "random_cal_unseen_test_rows|0.05", "n_test_fraud", "max")), 0, kind="count"),
                I("miss at 5%", 7.9, lambda r: 100 * c70(r, "random_cal_unseen_test_rows|0.05", "miss"), 1, model=True),
                I("miss at 10%", 15.3, lambda r: 100 * c70(r, "random_cal_unseen_test_rows|0.1", "miss"), 1, model=True),
                I("per-seed range at 5%", (2.9, 10.8), lambda r: (100 * c70(r, "random_cal_unseen_test_rows|0.05", "miss", "min"), 100 * c70(r, "random_cal_unseen_test_rows|0.05", "miss", "max")), 1, model=True)]),
    dict(id="RP86", source=src(7, 0),
         quote="Campaign-disjoint split with campaign-disjoint calibration: 4.7% at 5% and 9.2% at 10% on average, at a workload of 7-33% of legitimate postings depending on seed.",
         definition_stated="as RP84 on common.split_group", definition_sufficient="partly",
         recovered="adv/cp_check.py; '7-33%' is the range over seeds at the 5% target (see RP84)",
         items=[I("miss at 5%", 4.7, lambda r: 100 * c70(r, "group|0.05", "miss"), 1, model=True),
                I("miss at 10%", 9.2, lambda r: 100 * c70(r, "group|0.1", "miss"), 1, model=True),
                I("legit workload % at the 5% target (range over seeds)", (7, 33), lambda r: (100 * c70(r, "group|0.05", "legit_not_cleared", "min"), 100 * c70(r, "group|0.05", "legit_not_cleared", "max")), 0, model=True)]),
    dict(id="RP87", source=src(7, 0),
         quote="No-logo has about 87 calibration positives and is feasible.",
         definition_stated="15% of no-logo fraud", definition_sufficient="yes", recovered="0.15 x 583",
         items=[I("expected no-logo calibration fraud", 87, lambda r: r["rp20"]["expected_in_15pct"]["no_logo_fraud"], 0)]),
    # ------------------------------------------------------------------ attack 7.1
    dict(id="RP88", source=src(7, 1),
         quote="On the random split at a 5% fraud-miss target: conformal FNR 0.040 +/- 0.021 with 88.4% auto-cleared; naive quantile FNR 0.047 +/- 0.027 with 90.5% auto-cleared.",
         definition_stated="10 resplits, TF-IDF+LinearSVC", definition_sufficient="partly", recovered="surviving script pilot/scripts/p4_conformal.py (seeds 42-51)",
         items=[I("conformal FNR", 0.040, lambda r: c71(r, "A_random|0.05|conformal", "fnr"), 3, model=True),
                I("conformal FNR sd", 0.021, lambda r: c71(r, "A_random|0.05|conformal", "fnr", "sd"), 3, model=True),
                I("conformal auto-cleared %", 88.4, lambda r: 100 * c71(r, "A_random|0.05|conformal", "auto_clear_frac"), 1, model=True),
                I("naive FNR", 0.047, lambda r: c71(r, "A_random|0.05|naive_quantile", "fnr"), 3, model=True),
                I("naive FNR sd", 0.027, lambda r: c71(r, "A_random|0.05|naive_quantile", "fnr", "sd"), 3, model=True),
                I("naive auto-cleared %", 90.5, lambda r: 100 * c71(r, "A_random|0.05|naive_quantile", "auto_clear_frac"), 1, model=True)]),
    dict(id="RP89", source=src(7, 1),
         quote="Even in the exchangeable random split the realised FNR exceeded the target in 3 of 10 resplits (range 1.5%-7.7% at the 5% target).",
         definition_stated="as RP88, conformal", definition_sufficient="partly", recovered="p4_conformal.py",
         items=[I("resplits above target", 3, lambda r: round(10 * r["rp25"]["part_71"]["A_random|0.05|conformal"]["share_of_seeds_fnr_above_alpha"]), 0, kind="count"),
                I("range %", (1.5, 7.7), lambda r: (100 * c71(r, "A_random|0.05|conformal", "fnr", "min"), 100 * c71(r, "A_random|0.05|conformal", "fnr", "max")), 1, model=True)]),
    dict(id="RP90", source=src(7, 1),
         quote="At a 1% target the threshold is the single lowest fraud calibration score and the auto-clear share is 47% +/- 29%.",
         definition_stated="as RP88 at alpha 0.01", definition_sufficient="partly", recovered="p4_conformal.py",
         items=[I("auto-clear %", 47, lambda r: 100 * c71(r, "A_random|0.01|conformal", "auto_clear_frac"), 0, model=True),
                I("auto-clear sd %", 29, lambda r: 100 * c71(r, "A_random|0.01|conformal", "auto_clear_frac", "sd"), 0, model=True)]),
    dict(id="RP91", source=src(7, 1),
         quote="Fraud rows are also clustered (866 postings in 519 near-duplicate clusters, 78 fraud clusters per group-split calibration set).",
         definition_stated="fraud clusters in the calibration part of common.split_group", definition_sufficient="yes", recovered="p4_conformal.py",
         items=[I("calibration fraud clusters", 78, lambda r: c71(r, "B_group|0.05|conformal", "n_cal_fraud_clusters"), 0)]),
    dict(id="RP92", source=src(7, 1),
         quote="Calibrating on a random (leaked) validation set and testing on unseen campaigns gives FNR 0.078 / 0.159 / 0.323 at targets 0.05 / 0.10 / 0.20, about 1.6 times the target; at 0.05 the excess (2.8 points, sd 5.4 over 10 resplits) is not clearly separable from noise. (Judge: 'about 1.6x'.)",
         definition_stated="condition C of p4_conformal.py", definition_sufficient="partly", recovered="p4_conformal.py",
         items=[I("FNR at 0.05", 0.078, lambda r: c71(r, "C_shift|0.05|conformal", "fnr"), 3, model=True),
                I("FNR at 0.10", 0.159, lambda r: c71(r, "C_shift|0.1|conformal", "fnr"), 3, model=True),
                I("FNR at 0.20", 0.323, lambda r: c71(r, "C_shift|0.2|conformal", "fnr"), 3, model=True),
                I("ratio to target (mean of three)", 1.6, lambda r: sum(c71(r, f"C_shift|{a}|conformal", "fnr") / a for a in (0.05, 0.1, 0.2)) / 3, 1, model=True),
                I("excess at 0.05 (points)", 2.8, lambda r: 100 * (c71(r, "C_shift|0.05|conformal", "fnr") - 0.05), 1, model=True),
                I("sd at 0.05 (points)", 5.4, lambda r: 100 * c71(r, "C_shift|0.05|conformal", "fnr", "sd"), 1, model=True)]),
    dict(id="RP93", source=src(7, 1),
         quote="With a campaign-disjoint calibration set: FNR 0.053 +/- 0.027 at 0.05 and 0.113 +/- 0.082 at 0.10, share not auto-cleared 16.1% versus 11.6%, and a very wide spread (up to 29% in one resplit). Surviving claim: ~88% auto-cleared on a random split, ~84% under campaign-disjoint calibration.",
         definition_stated="condition B vs A of p4_conformal.py", definition_sufficient="partly", recovered="p4_conformal.py",
         items=[I("FNR at 0.05", 0.053, lambda r: c71(r, "B_group|0.05|conformal", "fnr"), 3, model=True),
                I("sd at 0.05", 0.027, lambda r: c71(r, "B_group|0.05|conformal", "fnr", "sd"), 3, model=True),
                I("FNR at 0.10", 0.113, lambda r: c71(r, "B_group|0.1|conformal", "fnr"), 3, model=True),
                I("sd at 0.10", 0.082, lambda r: c71(r, "B_group|0.1|conformal", "fnr", "sd"), 3, model=True),
                I("not cleared % B", 16.1, lambda r: 100 * c71(r, "B_group|0.05|conformal", "not_cleared_frac"), 1, model=True),
                I("not cleared % A", 11.6, lambda r: 100 * c71(r, "A_random|0.05|conformal", "not_cleared_frac"), 1, model=True),
                I("max FNR in one resplit (B, 0.10) %", 29, lambda r: 100 * c71(r, "B_group|0.1|conformal", "fnr", "max"), 0, model=True)]),
    dict(id="RP94", source=src(7, 1),
         quote="The no-logo subgroup is not violated: FNR 0.056 at a 0.05 target on the random split, because 67% of fraud is no-logo.",
         definition_stated="subgroup FNR, mean over resplits", definition_sufficient="partly", recovered="p4_conformal.py",
         items=[I("no-logo FNR", 0.056, lambda r: r["rp25"]["part_71"]["A_random|0.05|conformal"]["pooled_no_logo"]["mean_fnr"], 3, model=True),
                I("no-logo share of fraud %", 67, lambda r: 100 * r["rp20"]["profile_logo"]["fraud_no_logo_share"], 0)]),
    dict(id="RP95", source=src(7, 1),
         quote="The marginal threshold does miss Contract fraud more often (15 of 61 pooled test occurrences at the 5% target on the random split) ... it flips between conditions (5 of 66 under the group split).",
         definition_stated="pooled over 10 resplits", definition_sufficient="partly", recovered="p4_conformal.py",
         items=[cnt("random: cleared", 15, lambda r: r["rp25"]["part_71"]["A_random|0.05|conformal"]["pooled_Contract"]["cleared"]),
                cnt("random: occurrences", 61, lambda r: r["rp25"]["part_71"]["A_random|0.05|conformal"]["pooled_Contract"]["fraud"]),
                cnt("group: cleared", 5, lambda r: r["rp25"]["part_71"]["B_group|0.05|conformal"]["pooled_Contract"]["cleared"]),
                cnt("group: occurrences", 66, lambda r: r["rp25"]["part_71"]["B_group|0.05|conformal"]["pooled_Contract"]["fraud"])]),
    dict(id="RP96", source=src(7, 1),
         quote="'Miss rate on auto-cleared postings' read as the fraud share among auto-cleared postings was 0.1%-0.5% in every condition I ran and can never exceed the 4.84% base rate.",
         definition_stated="fraud share among auto-cleared, conformal, all conditions", definition_sufficient="partly",
         recovered="'every condition I ran' is not defined; ranges over the conditions and targets of p4_conformal.py and cp_check.py are reported",
         items=[I("base rate %", 4.84, lambda r: 100 * 866 / 17880, 2)],
         variants=[("p4 means over resplits, conditions A/B/C, target 0.05", lambda r: rng_of([100 * c71(r, f"{c}|0.05|conformal", "FOR") for c in ("A_random", "B_group", "C_shift")])),
                   ("p4 means, A/B/C, targets 0.01 and 0.05", lambda r: rng_of([100 * c71(r, f"{c}|{a}|conformal", "FOR") for c in ("A_random", "B_group", "C_shift") for a in (0.01, 0.05)])),
                   ("p4 means, A/B/C, targets 0.01-0.20", lambda r: rng_of([100 * c71(r, f"{c}|{a}|conformal", "FOR") for c in ("A_random", "B_group", "C_shift") for a in (0.01, 0.05, 0.1, 0.2)])),
                   ("p4 single resplits, A/B, target 0.05", lambda r: rng_of([100 * c71(r, f"{c}|0.05|conformal", "FOR", st) for c in ("A_random", "B_group") for st in ("min", "max")])),
                   ("cp_check single seeds, all conditions, targets 0.05 and 0.10", lambda r: rng_of([100 * c70(r, f"{c}|{a}", "fraud_rate_among_cleared", st) for c in ("random", "random_cal_unseen_test_rows", "group") for a in ("0.05", "0.1") for st in ("min", "max")]))],
         variant_claimed=(0.1, 0.5), variant_unit="(min, max) % fraud among auto-cleared", variant_tol=(0.05, 0.05), variant_dec=2),
    dict(id="RP97", source=src(7, 1),
         quote="With about 130 fraud calibration postings the realised miss rate for a 5% target is Beta(6,125): 95% range 1.7%-8.7%; for 10%, 5.4%-15.6%.",
         definition_stated="arithmetic: Beta(k, n+1-k), k = floor(alpha(n+1)), n = 130", definition_sufficient="yes", recovered="scipy.stats.beta",
         items=[I("5% target range", (1.7, 8.7), lambda r: beta_interval(130, 0.05), 1),
                I("10% target range", (5.4, 15.6), lambda r: beta_interval(130, 0.10), 1)]),
    # ------------------------------------------------------------------ judge / critic
    dict(id="RP98", source=JUDGE,
         quote="H1 rests on crude regexes that differ between reviewers. Strict-cue matches range from 9 to 59 of 866 fraud postings, and 'no cue' from 68% to 79% of the 713 unique fraud texts. (Also 'reviewer regexes found 68-79% of the 713 unique fraud texts match no red-flag cue'.)",
         definition_stated="range over the reviewers' regex sets (RP01, RP12, RP62, RP71, RP74, RP72, RP77)", definition_sufficient="partly",
         recovered="68% and 79% from RP77 / RP72; strict range over the documented sets",
         items=[I("'no cue' range %", (68, 79), lambda r: (rs(r, "redflag_py")["unique_fraud_broad"]["none_pct"], rs(r, "cue_py")["unique_fraud_broad"]["none_pct"]), 0)],
         variants=[("documented strict sets (rule.py 4 families, r1.py, cue.py, redflag.py)", lambda r: (min(rs(r, k)["union_strict"]["fraud"] for k in ("rule_py", "r1_py", "cue_py", "redflag_py")), max(rs(r, k)["union_strict"]["fraud"] for k in ("rule_py", "r1_py", "cue_py", "redflag_py"))))],
         variant_claimed=(9, 59), variant_unit="(min, max) strict-cue fraud matches",
         note=("The 68-79% 'no cue' range reproduces exactly. The lower end 9 of the strict range is RP12's value from a lost "
               "script; the four surviving regex sets give 26-59.")),
    dict(id="RP99", source=CRITIC,
         quote="By my arithmetic, an always-positive rule scores about 0.67 F1 on a balanced set.",
         definition_stated="F1 of predicting all positive at prevalence 0.5 = 2/3", definition_sufficient="yes", recovered="arithmetic",
         items=[I("F1", 0.67, lambda r: 2 * 0.5 / (1 + 0.5), 2)]),
]

EXCLUDED = [
    dict(kind="pilot numbers quoted by reviewers (reproduced by steps 01-03, results/pilot_reproduction.md)",
         examples="10-16 cross-label pairs; 39-48% leaked test fraud; F1 0.883 -> 0.704; PR-AUC 0.940 -> 0.851; F1 0.779 on non-leaked rows; "
                  "metadata-only F1 0.26-0.41; 0-1 of 200 payload flips; fraud rate 21.8% when profile and logo are absent"),
    dict(kind="numbers from papers, preprints, dataset cards or repository READMEs",
         examples="Zeng et al. (4,573 components, 75%, recall 0.625 vs 0.475, Qwen 0.179 / 10.7%); Xiao et al. (SVM 93.1 vs 80.8); "
                  "veridyx 46.8%; Carpio 0.87 -> 0.72; Sanjeevs239 85.55% -> 60.69%; Kim & Bak +3.22; DetoxBench F1 0.29-0.66; "
                  "Park et al. 22,852 / 85; SCAMBENCH 566 / 899, 0.64-0.79, 0.92-0.99; Topcuoglu 178/188; Mafindo press figure 1,593"),
    dict(kind="arithmetic on assumptions, not on data",
         examples="minimum detectable effect 1.25 paired sd with 5 splits; 80-120 T4-hours; 1/7 = 14% attainable level; "
                  "500-800 Mafindo items by end 2026 (extrapolation)"),
    dict(kind="metadata of remote hosts (not computations)",
         examples="Hugging Face mirror last modified 2022; dataset created/modified dates on cards"),
]
