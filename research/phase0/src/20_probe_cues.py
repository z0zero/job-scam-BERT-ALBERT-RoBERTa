"""R3 probe 20: regex cue counts, profile/logo counts and other simple EMSCAD tallies.

Re-implements the counting probes of the v1 reviewers.  Every regular
expression is written out below, verbatim from the reviewer script it comes
from where that script survived (the source is named in ``origin``), and each
reviewer's own text construction is reproduced (some collapsed whitespace,
some did not; that changes multi-word matches).

Output: ``results/rp20_cues.json`` (patterns, counts, rule-as-classifier scores).
Runtime: about one minute, one process.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

import rp_common as R

FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
BODY = ["title", "description", "requirements", "benefits"]

# pandas warns when a pattern has capture groups; matching is unaffected.
warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")


# --------------------------------------------------------------------------
# text constructions used by the reviewers
# --------------------------------------------------------------------------
def build_texts(frame: pd.DataFrame) -> dict:
    joined = frame[FIELDS].fillna("").agg(" ".join, axis=1)
    body = frame[BODY].fillna("").agg(" ".join, axis=1)
    return {
        # join + lower, whitespace NOT collapsed (review_scripts/r1.py, adv/clusters.py)
        "join_lower": joined.str.lower(),
        # join + lower + collapse whitespace, not stripped (adv/rule.py, adv_rf/cue.py, adv/redflag.py, adv/sample.py, adv/aug.py)
        "join_lower_ws": joined.str.lower().str.replace(r"\s+", " ", regex=True),
        # body fields only (adv/redflag.py 'body')
        "body_lower_ws": body.str.lower().str.replace(r"\s+", " ", regex=True),
    }


# --------------------------------------------------------------------------
# regex sets, verbatim
# --------------------------------------------------------------------------
REGEX_SETS = {
    "rule_py": {
        "origin": "scratchpad/adv/rule.py (attack 0.1, JobClone-CS validity reviewer); survived",
        "text": "join_lower_ws",
        "strict": ["fee/deposit", "messaging app", "bank/ID", "money transfer"],
        "patterns": {
            "fee/deposit": r"\b(registration fee|processing fee|training fee|application fee|admin(istration)? fee|upfront|up-front|deposit of|pay a fee|refundable|starter kit|security deposit)\b",
            'any "fee"': r"\bfees?\b",
            "messaging app": r"\b(whatsapp|telegram|skype|yahoo messenger|hangouts?|google talk|gtalk|im:|kik|viber|wechat|icq)\b",
            "bank/ID": r"\b(bank account|bank details|account number|routing number|ssn|social security|passport|driver.?s licen[sc]e|photo id|copy of (your )?id)\b",
            "easy money": r"\b(earn \$?\d|per week|per day|weekly pay|no experience (needed|required|necessary)|work from home|make money|extra income|cash)\b",
            "money transfer": r"\b(western union|moneygram|money gram|wire transfer|money order|cashier.?s check|check will be|bitcoin|crypto)\b",
            "email placeholder": r"#email_",
            "url placeholder": r"#url_",
            "phone placeholder": r"#phone_",
        },
    },
    "r1_py": {
        "origin": "scratchpad/review_scripts/r1.py (attack 5.1, stress-test validity reviewer); survived",
        "text": "join_lower",
        "strict": ["fee/payment_upfront", "messaging_app", "personal_fin_info"],
        "patterns": {
            "fee/payment_upfront": r"\b(registration fee|processing fee|upfront fee|pay(ment)? (a|the) fee|deposit required|starter kit|training fee|security deposit|application fee|money order|western union|wire transfer|moneygram)\b",
            "messaging_app": r"\b(whatsapp|telegram|yahoo messenger|yahoo im|skype|google hangouts?|hangouts|gtalk|aim|icq|kik)\b",
            "personal_fin_info": r"\b(bank account|bank details|ssn|social security number|credit card|passport copy|copy of (your )?(id|passport)|routing number|direct deposit)\b",
            "easy_money": r"\b(earn (up to )?\$?\d|no experience (needed|required|necessary)|work from home|work at home|easy money|weekly pay|paid weekly|per week|\$\d+ ?(/| per) ?(day|week|hour|hr)|make money|extra income|cash)\b",
            "data_entry_typing": r"\b(data entry|typing|typist|envelope|mystery shopper|payment processing|reshipp|package forward)\b",
            "contact_offplatform": r"(#email_|#phone_|#url_|contact (us|me) (at|via|on)|send (your )?(resume|cv) to|call (us|now))",
        },
    },
    "cue_py": {
        "origin": "scratchpad/adv_rf/scripts/cue.py (attack 6.0, red-flag prior-art reviewer); survived",
        "text": "join_lower_ws",
        "strict": ["fee/payment_by_applicant", "offplatform_contact", "id_bank_request"],
        "broad": ["fee/payment_by_applicant", "offplatform_contact", "id_bank_request", "unrealistic_pay", "urgency"],
        "patterns": {
            "fee/payment_by_applicant": r"(registration|processing|application|training|starter|start-up|membership|admin(istration)?|activation|enrol+ment|sign[- ]?up) (fee|cost|charge)|\b(pay|send|deposit|invest)\b.{0,40}\b(fee|deposit|kit|upfront|up front)\b|one[- ]time (fee|payment)|refundable",
            "offplatform_contact": r"whats ?app|telegram|skype|yahoo messenger|\bicq\b|google (hangouts?|talk)|\bim\b interview|\bkik\b|text (me|us) (at|on)|instant messag|gmail|yahoo\.com|hotmail|aol\.com|outlook\.com",
            "id_bank_request": r"bank (account|details|information)|account number|routing number|social security|\bssn\b|passport (copy|number)|copy of (your )?(id|passport|driver)|credit card|direct deposit (form|info)|western union|money ?gram|wire transfer|cashier'?s? check|money order",
            "unrealistic_pay": r"earn (up to )?\$?\d[\d,]*.{0,25}(per|a|/) ?(day|week|hour)|\$\d[\d,]* ?(-|to) ?\$?\d[\d,]* (per|a|/) ?(day|week)|make money|easy money|extra (income|cash|money)|no experience (needed|required|necessary)|work (from|at) home|unlimited (earning|income)|get paid (daily|weekly)|\$\d{3,}[\d,]* ?(per|a|/) ?(day|week)",
            "urgency": r"urgent(ly)?|immediate(ly)? (start|hire|hiring|opening)|apply (now|today|immediately)|limited (spots|positions|slots)|act (now|fast)|hiring immediately|start (immediately|asap)",
            "anonymised_contact_token": r"#(url|email|phone)_[0-9a-f]+#",
        },
    },
    "redflag_py": {
        "origin": "scratchpad/adv/redflag.py (attack 6.1, red-flag validity reviewer); survived",
        "text": "join_lower_ws",
        "strict": ["fee_payment", "off_platform", "id_bank"],
        "broad": ["fee_payment", "off_platform", "id_bank", "easy_money", "urgency"],
        "patterns": {
            "fee_payment": r"(registration|application|processing|training|starter|start-up|startup|membership|administrat\w+|enrol\w+|sign[- ]?up|background check|kit)\s+(fee|cost|charge|deposit)|pay (a|an|the) (small |one[- ]time |refundable )?(fee|deposit)|(fee|deposit) (of|is) (\$|usd|£|€|\d)|money order|western union|moneygram|wire transfer|cashier'?s? che(ck|que)|send (us )?(the )?money|purchase (the|your|a) (starter|training) (kit|material)|investment (of|required)",
            "off_platform": r"whatsapp|telegram|skype|yahoo (messenger|im)|google (hangouts?|talk)|gtalk|\bim\b interview|instant messag|text (me|us)\b|\bkik\b|viber|line id|wechat|icq|aim\b",
            "id_bank": r"bank (account|details|information|statement)|account number|routing number|social security|\bssn\b|passport (copy|number|scan)|copy of (your )?(id|passport|driver)|driver'?s? licen[sc]e number|credit card|debit card|paypal|direct deposit|date of birth|national id|identity card",
            "easy_money": r"earn (up to )?\$?\d[\d,]*( ?- ?\$?\d[\d,]*)? ?(\+ ?)?(per|a|/) ?(day|week|hour|hr|month)|(\$|usd) ?\d[\d,]* ?(per|a|/) ?(day|week)|no experience (is )?(needed|required|necessary)|work from (the comfort of )?(your )?home|easy money|extra (income|cash|money)|make money|get paid (weekly|daily)|weekly pay|unlimited (income|earning)|be your own boss|financial freedom|quick cash|cash (daily|weekly)|data entry",
            "urgency": r"urgent(ly)?|immediate(ly)? (start|hire|hiring|opening)|apply (now|today|immediately)|asap|limited (positions|spots|slots|openings)|hurry|don'?t miss|act (now|fast)|start (immediately|today|right away)",
            "contact_token": r"#email_|#phone_|#url_",
        },
    },
    "sample_py": {
        "origin": "scratchpad/adv/sample.py (attack 6.1); survived. Single-cue rows of the attack-6.1 table",
        "text": "join_lower_ws",
        "patterns": {
            "western union|moneygram|money order|wire transfer": r"western union|moneygram|money order|wire transfer",
            "fee words (any fee/deposit)": r"\b(fee|fees|deposit)\b",
            "whatsapp|telegram": r"whatsapp|telegram",
            "skype": r"skype",
            "bank account|account number|routing": r"bank account|account number|routing number",
            "ssn|social security": r"social security|\bssn\b",
            "direct deposit": r"direct deposit",
            "credit card|paypal": r"credit card|paypal",
            "work from home": r"work from (the comfort of )?(your )?home|work at home",
            "data entry": r"data entry",
            "no experience": r"no experience (is )?(needed|required|necessary)",
            "earn $": r"earn (up to )?\$?\d",
        },
    },
}

# adv/clusters.py (attack 6.1): cluster-level lexicon and fee negation, on join_lower
CLUSTERS_SOFT = r"earn (up to )?\$?\d|no experience (is )?(needed|required|necessary)|work from (the comfort of )?(your )?home|work at home|easy money|extra (income|cash|money)|make money|get paid (weekly|daily)|data entry|\b(fee|fees)\b|#email_|western union|money order|wire transfer|whatsapp|telegram|bank account|social security"
FEE_ANY = r"\b(?:fee|fees)\b"
FEE_NEGATED = r"(?:no|never|zero|without|not?)\s+(?:any\s+|a\s+)?(?:\w+[- ]){0,2}(?:fee|fees)\b|free to join"

# adv/aug.py (attack 6.1): generic keyword regex and the eight held-out payload sentences
AUG_RX = r"\b(fee|deposit|upfront|payment|wired?|transfer)\b.*|whatsapp|telegram|signal|messaging app|mobile chat|bank|passport|card details|credentials|tax number|social security|thousands every week|daily payouts|effortless|\$\d+ per day"
AUG_TEST_P = [
    "before onboarding you will be asked to transfer a small deposit to cover equipment and paperwork.",
    "an upfront payment for the background screening must be wired by the applicant.",
    "do not use the apply button; reach the recruiter through a private messaging app such as signal.",
    "all further communication will take place via text on a personal mobile chat, not email.",
    "kindly forward a photo of your passport together with your card details so we can register you.",
    "applicants must share their account credentials and tax number at the first step.",
    "make thousands every week for a few minutes of effortless work, nobody is rejected.",
    "huge daily payouts for liking videos on your phone, no interview.",
]


def tally(mask: pd.Series, y: np.ndarray) -> dict:
    m = mask.values.astype(bool)
    f, l = y == 1, y == 0
    tp, fp = int((m & f).sum()), int((m & l).sum())
    return dict(fraud=tp, fraud_pct=100 * tp / f.sum(), legit=fp, legit_pct=100 * fp / l.sum(),
                precision=tp / (tp + fp) if tp + fp else None, recall=tp / f.sum(),
                f1=(2 * tp / (2 * tp + fp + (f.sum() - tp))) if tp else 0.0)


def main() -> None:
    frame, _, y = R.dataset()
    texts = build_texts(frame)
    out = {"regex_sets": {}, "notes": []}

    for name, spec in REGEX_SETS.items():
        text = texts[spec["text"]]
        hits = {k: text.str.contains(p, regex=True) for k, p in spec["patterns"].items()}
        block = {"origin": spec["origin"], "text_construction": spec["text"], "patterns": spec["patterns"],
                 "per_pattern": {k: tally(h, y) for k, h in hits.items()}}
        for union in ("strict", "broad"):
            if union in spec:
                u = pd.concat([hits[k] for k in spec[union]], axis=1).any(axis=1)
                block[f"union_{union}"] = dict(members=spec[union], **tally(u, y))
                # unique fraud texts (drop_duplicates on the reviewer's own text column)
                uf = text[y == 1].drop_duplicates()
                uh = pd.concat([uf.str.contains(spec["patterns"][k], regex=True) for k in spec[union]], axis=1).any(axis=1)
                block[f"unique_fraud_{union}"] = dict(n_unique=int(len(uf)), any=int(uh.sum()), none=int((~uh).sum()),
                                                      none_pct=100 * float((~uh).mean()))
        out["regex_sets"][name] = block

    # rule.py "UNION strict 4 rules" without the money-transfer family (3 families, as in attack 1.1's wording)
    rp = REGEX_SETS["rule_py"]
    t = texts[rp["text"]]
    u3 = pd.concat([t.str.contains(rp["patterns"][k], regex=True) for k in ("fee/deposit", "messaging app", "bank/ID")], axis=1).any(axis=1)
    out["regex_sets"]["rule_py"]["union_3_families_no_money_transfer"] = tally(u3, y)

    # r1.py rule baselines
    r1 = REGEX_SETS["r1_py"]
    t = texts[r1["text"]]
    strict = pd.concat([t.str.contains(r1["patterns"][k], regex=True) for k in r1["strict"]], axis=1).any(axis=1)
    wide = strict | t.str.contains(r1["patterns"]["easy_money"], regex=True) | t.str.contains(r1["patterns"]["data_entry_typing"], regex=True)
    out["regex_sets"]["r1_py"]["rule_strict_easy_dataentry"] = tally(wide, y)
    aim = t.str.contains(r"\baim\b", regex=True)
    out["regex_sets"]["r1_py"]["aim_word_alone"] = tally(aim, y)

    # clusters.py: cluster-level cue coverage and fee negation (join_lower; clusters at 0.8)
    t = texts["join_lower"]
    cl = R.clusters(0.8)
    soft = t.str.contains(CLUSTERS_SOFT, regex=True).values
    fr = y == 1
    camp = pd.DataFrame({"cc": cl[fr], "h": soft[fr]}).groupby("cc").h.max()
    fee_rows = t[fr][t[fr].str.contains(FEE_ANY, regex=True)]
    neg = fee_rows.str.contains(FEE_NEGATED, regex=True)
    out["clusters_py"] = dict(origin="scratchpad/adv/clusters.py (attack 6.1); survived", soft_lexicon=CLUSTERS_SOFT,
                              fee_any=FEE_ANY, fee_negated=FEE_NEGATED,
                              fraud_clusters=int(len(camp)), fraud_clusters_with_cue=int(camp.sum()),
                              fraud_clusters_with_cue_pct=100 * float(camp.mean()),
                              fraud_rows_with_fee=int(len(fee_rows)), fraud_rows_fee_negated=int(neg.sum()),
                              fraud_rows_fee_not_negated=int(len(fee_rows) - neg.sum()))

    # aug.py generic keyword regex
    t = texts["join_lower_ws"]
    rx = t.str.contains(AUG_RX, regex=True)
    out["aug_py_generic_regex"] = dict(origin="scratchpad/adv/aug.py (attack 6.1); survived", pattern=AUG_RX,
                                       heldout_payloads=AUG_TEST_P,
                                       heldout_payloads_hit=int(sum(bool(re.search(AUG_RX, p)) for p in AUG_TEST_P)),
                                       legit_hit_pct=100 * float(rx[y == 0].mean()), fraud_hit_pct=100 * float(rx[y == 1].mean()))

    # ------------------------------------------------------------------
    # company profile, logo, employment type, job_id order, length
    # ------------------------------------------------------------------
    prof_raw = frame["company_profile"]
    empty = prof_raw.isna() | (prof_raw.fillna("").str.strip() == "")
    norm_prof = prof_raw.fillna("").map(lambda s: " ".join(str(s).lower().split()))
    fr_prof, lg_prof = set(norm_prof[(y == 1) & ~empty]), set(norm_prof[(y == 0) & ~empty])
    fr_prof_raw, lg_prof_raw = set(prof_raw[(y == 1) & ~empty]), set(prof_raw[(y == 0) & ~empty])
    logo = frame["has_company_logo"].values
    out["profile_logo"] = dict(
        fraud_empty_profile=int((empty & (y == 1)).sum()), legit_empty_profile=int((empty & (y == 0)).sum()),
        empty_profile_rows=int(empty.sum()), empty_profile_legit_share=float((empty & (y == 0)).sum() / empty.sum()),
        fraud_with_profile=int((~empty & (y == 1)).sum()),
        distinct_profiles_fraud_normalised=len(fr_prof), distinct_profiles_legit_normalised=len(lg_prof),
        profiles_shared_across_labels_normalised=len(fr_prof & lg_prof),
        distinct_profiles_fraud_raw=len(fr_prof_raw), profiles_shared_across_labels_raw=len(fr_prof_raw & lg_prof_raw),
        fraud_no_logo=int(((logo == 0) & (y == 1)).sum()), fraud_no_logo_share=float(((logo == 0) & (y == 1)).sum() / y.sum()),
        fraud_empty_profile_and_no_logo=int((empty.values & (logo == 0) & (y == 1)).sum()),
        fraud_empty_profile_or_no_logo=int(((empty.values | (logo == 0)) & (y == 1)).sum()),
    )
    et = frame["employment_type"].fillna("(missing)").values
    cells = {}
    for k in sorted(set(et)):
        m = et == k
        cells[k] = dict(n=int(m.sum()), fraud=int(y[m].sum()), fraud_clusters_t80=int(len(set(cl[m & (y == 1)]))))
    out["employment_type"] = cells
    out["expected_in_15pct"] = dict(contract_fraud=0.15 * cells["Contract"]["fraud"],
                                    no_logo_fraud=0.15 * int(((logo == 0) & (y == 1)).sum()))

    jid = frame["job_id"].values
    order = np.argsort(jid, kind="stable")
    deciles_by_rank = [int(y[part].sum()) for part in np.array_split(order, 10)]
    deciles_qcut = pd.Series(y).groupby(pd.qcut(jid, 10, labels=False)).sum().astype(int).tolist()
    out["job_id"] = dict(monotone_in_file_order=bool(np.all(np.diff(jid) > 0)), min=int(jid.min()), max=int(jid.max()),
                         fraud_by_decile_array_split=deciles_by_rank, fraud_by_decile_qcut=deciles_qcut)

    raw_join = frame[FIELDS].fillna("").agg(" ".join, axis=1)
    words = raw_join.str.split().str.len()
    out["length_words"] = dict(definition="whitespace tokens of the five text fields joined with spaces (adv/scripts/a3.py)",
                               median_all=float(words.median()), median_fraud=float(words[y == 1].median()),
                               median_legit=float(words[y == 0].median()))
    R.write_result("rp20_cues.json", out)
    for name, block in out["regex_sets"].items():
        for union in ("union_strict", "union_broad"):
            if union in block:
                b = block[union]
                R.log(f"{name:11s} {union:13s} fraud {b['fraud']:4d} ({b['fraud_pct']:.1f}%) legit {b['legit']:5d} ({b['legit_pct']:.1f}%)")
    R.log("profile/logo", out["profile_logo"])
    R.log("job_id deciles", out["job_id"])


if __name__ == "__main__":
    main()
