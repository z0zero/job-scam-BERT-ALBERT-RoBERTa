"""R3 probe 24: edit / toggle / augmentation probes of the attack-5.1 and attack-6.1 reviewers.

Re-implemented from the surviving reviewer scripts, with the random-number
streams consumed in the same order so that the same donors and insertion
positions are drawn:

Part T (``review_scripts/r2.py``; cluster-disjoint split, seeds 42/43/44):
  text-only model (word12 TF-IDF fitted on training rows + LinearSVC) and the
  same model scored on test text with the anonymised contact tokens
  (``#URL_..#``, ``#EMAIL_..#``, ``#PHONE_..#``) removed; a text+metadata
  model (TF-IDF plus 12 empty-field indicators and the telecommuting, logo and
  questions flags, unscaled); fraud recall before and after setting logo=1 and
  empty-profile=0 on test fraud (flags only); legitimate FPR before and after
  setting logo=0, empty-profile=1 and deleting the profile text.
  The seven partial-input models of r2.py are not re-run: no reviewer number
  depends on them.

Part I (``review_scripts/r3.py``; same splits): detected test fraud postings of
  the text-only model; how many stop being detected when a company-profile-like
  text is put between the title and the description: a profile from a
  training legitimate posting, a profile from a validation (held-out)
  legitimate posting, length-matched random validation legitimate description
  text, or a fixed 20-word generic company blurb.

Part A (``adv/aug.py``, attack 6.1; random split, seeds 42/43/44): 300
  legitimate training postings with one of eight training payload sentences
  inserted at a random sentence boundary and relabelled fraud; F1 on the
  untouched test set, and the share of 200 test legitimate postings that flip
  to fraud when a seen or a held-out payload sentence is inserted.

Output: ``results/rp24_interventions.json``.  Checkpoints per seed and part in
``artifacts/reviewer_probes/24_interventions/``.  Runtime: about 6 minutes.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

import common as C
import rp_common as R

SEEDS = (42, 43, 44)
FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
MASK = re.compile(r"#(url|email|phone)_[0-9a-f]+#")
META_FIELDS = ["company_profile", "description", "requirements", "benefits", "location", "department", "salary_range",
               "employment_type", "required_experience", "required_education", "industry", "function"]
GENERIC = "we are a growing company committed to our customers and employees . our team values integrity , teamwork and excellence ."

TRAIN_P = [
    "a refundable registration fee of $50 is required before your application can be processed.",
    "successful candidates must pay for their own training kit before the first day.",
    "to proceed, contact our hiring manager directly on whatsapp instead of applying here.",
    "interviews are conducted only over telegram chat, please message us there.",
    "please send your bank account number and a copy of your id card with your application.",
    "we will need your social security number and online banking login to set up payroll.",
    "earn $500 per day working one hour from home, no experience or skills needed.",
    "guaranteed weekly income of $3000 for simple tasks, start today.",
]
TEST_P = [
    "before onboarding you will be asked to transfer a small deposit to cover equipment and paperwork.",
    "an upfront payment for the background screening must be wired by the applicant.",
    "do not use the apply button; reach the recruiter through a private messaging app such as signal.",
    "all further communication will take place via text on a personal mobile chat, not email.",
    "kindly forward a photo of your passport together with your card details so we can register you.",
    "applicants must share their account credentials and tax number at the first step.",
    "make thousands every week for a few minutes of effortless work, nobody is rejected.",
    "huge daily payouts for liking videos on your phone, no interview.",
]
PARAMS = dict(probe="24", seeds=SEEDS, model="LinearSVC balanced C1 rs0", generic=GENERIC, train_p=TRAIN_P, test_p=TEST_P,
              rng="numpy default_rng(seed), consumed in the reviewer scripts' order")


def ev(yt, s):
    p = (s > 0).astype(int)
    return dict(f1=float(f1_score(yt, p)), prec=float(precision_score(yt, p, zero_division=0)),
                rec=float(recall_score(yt, p)), prauc=float(average_precision_score(yt, s)))


def columns(frame):
    nrm = lambda s: s.fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    cols = {c: nrm(frame[c]).values for c in FIELDS}
    full = np.array([" ".join(t).strip() for t in zip(*[cols[c] for c in FIELDS])], dtype=object)
    noprof = np.array([" ".join(t).strip() for t in zip(*[cols[c] for c in FIELDS if c != "company_profile"])], dtype=object)
    return cols, full, noprof


def part_t(seed, frame, y, lab, cols, full, noprof):
    M = np.column_stack([frame[c].isna().astype(float).values for c in META_FIELDS] +
                        [frame[c].values.astype(float) for c in ["telecommuting", "has_company_logo", "has_questions"]])
    names = ["empty_" + c for c in META_FIELDS] + ["telecommuting", "has_company_logo", "has_questions"]
    iprof, ilogo = names.index("empty_company_profile"), names.index("has_company_logo")
    tr, va, te = C.split_group(lab, y, seed)
    out = dict(seed=seed, n_test_fraud=int(y[te].sum()))
    v = C.classifier_vectoriser()
    m = R.svc(v.fit_transform(full[tr]), y[tr])
    out["full"] = ev(y[te], m.decision_function(v.transform(full[te])))
    masked = np.array([MASK.sub(" ", t) for t in full[te]], dtype=object)
    out["full_test_hashmasked"] = ev(y[te], m.decision_function(v.transform(masked)))
    v = C.classifier_vectoriser()
    Xtr = sp.hstack([v.fit_transform(full[tr]), sp.csr_matrix(M[tr])]).tocsr()
    mm = R.svc(Xtr, y[tr])
    score = lambda txt, meta: mm.decision_function(sp.hstack([v.transform(txt), sp.csr_matrix(meta)]).tocsr())
    s0 = score(full[te], M[te])
    out["text+meta"] = ev(y[te], s0)
    tf, lf = y[te] == 1, y[te] == 0
    Mt = M[te].copy()
    Mt[tf, ilogo] = 1
    Mt[tf, iprof] = 0
    sA = score(full[te], Mt)
    Mc = M[te].copy()
    Mc[lf, ilogo] = 0
    Mc[lf, iprof] = 1
    txtC = full[te].copy()
    for j, i in enumerate(te):
        if lf[j]:
            txtC[j] = noprof[i]
    sC = score(txtC, Mc)
    out["toggle"] = dict(fraud_recall_orig=float((s0[tf] > 0).mean()), fraud_recall_flags_only=float((sA[tf] > 0).mean()),
                         detected_orig=int((s0[tf] > 0).sum()), flipped_flags=int(((s0[tf] > 0) & (sA[tf] <= 0)).sum()),
                         legit_fpr_orig=float((s0[lf] > 0).mean()), legit_fpr_removed=float((sC[lf] > 0).mean()),
                         n_legit=int(lf.sum()), fp_orig=int((s0[lf] > 0).sum()), fp_removed=int((sC[lf] > 0).sum()))
    return out


def part_i(seed, y, lab, cols, full):
    tr, va, te = C.split_group(lab, y, seed)
    rng = np.random.default_rng(seed)
    v = C.classifier_vectoriser()
    m = R.svc(v.fit_transform(full[tr]), y[tr])
    fr = te[y[te] == 1]
    det = m.decision_function(v.transform(full[fr])) > 0

    def run(make):
        txt = np.array([make(i) for i in fr], dtype=object)
        s = m.decision_function(v.transform(txt))
        return dict(flipped=int((det & (s <= 0)).sum()), recall_after=float((s > 0).mean()))

    hd = va[(y[va] == 0) & (cols["company_profile"][va] != "")]
    td = tr[(y[tr] == 0) & (cols["company_profile"][tr] != "")]
    hdesc = va[(y[va] == 0) & (cols["description"][va] != "")]

    def ins(i, prof):
        return " ".join([cols["title"][i], prof, cols["description"][i], cols["requirements"][i], cols["benefits"][i]]).strip()

    def prof_from(pool):
        return lambda i: ins(i, cols["company_profile"][rng.choice(pool)])

    def desc_matched(i):
        p = cols["company_profile"][rng.choice(hd)]
        k = len(p.split())
        w = cols["description"][rng.choice(hdesc)].split()
        while len(w) < k:
            w += cols["description"][rng.choice(hdesc)].split()
        return ins(i, " ".join(w[:k]))

    out = dict(seed=seed, n_fraud=int(len(fr)), detected=int(det.sum()), rec0=float(det.mean()))
    out["train_donor_profile"] = run(prof_from(td))
    out["heldout_donor_profile"] = run(prof_from(hd))
    out["heldout_random_legit_desc_lenmatched"] = run(desc_matched)
    out["generic_20word_blurb"] = run(lambda i: ins(i, GENERIC))
    out["generic_blurb_words"] = len(GENERIC.split())
    return out


def part_a(seed, frame, y):
    text = frame[FIELDS].fillna("").agg(" ".join, axis=1).str.lower().str.replace(r"\s+", " ", regex=True).values

    def insert(t, payload, rng):
        sents = re.split(r"(?<=[.!?])\s+", t)
        pos = rng.integers(0, len(sents) + 1)
        return " ".join(sents[:pos] + [payload] + sents[pos:])

    rng = np.random.default_rng(seed)
    idx = np.arange(len(frame))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=seed)
    yte = y[te]
    legit_tr, legit_te = tr[y[tr] == 0], te[y[te] == 0]
    probe = rng.choice(legit_te, 200, replace=False)
    out = {}
    for name, n_aug in (("plain", 0), ("aug300", 300)):
        Xa, ya = list(text[tr]), list(y[tr])
        if n_aug:
            for i in rng.choice(legit_tr, n_aug, replace=False):
                Xa.append(insert(text[i], TRAIN_P[rng.integers(0, len(TRAIN_P))], rng))
                ya.append(1)
        vec = C.classifier_vectoriser()
        clf = R.svc(vec.fit_transform(Xa), np.array(ya))
        s = clf.decision_function(vec.transform(text[te]))
        p = (s > 0).astype(int)
        r = dict(F1=float(f1_score(yte, p)), P=float(precision_score(yte, p)), R=float(recall_score(yte, p)),
                 PRAUC=float(average_precision_score(yte, s)), FPR_legit=float(p[yte == 0].mean()))
        base = clf.decision_function(vec.transform(text[probe])) > 0
        for k, P in (("seen_wording", TRAIN_P), ("heldout_wording", TEST_P)):
            fl = []
            for pl in P:
                t = [insert(text[i], pl, rng) for i in probe]
                fl.append(float(((clf.decision_function(vec.transform(t)) > 0) & ~base).mean()))
            r[f"flip_{k}_mean"] = float(np.mean(fl))
            r[f"flip_{k}_per_payload"] = fl
        out[name] = r
    return out


def main() -> None:
    frame, _, y = R.dataset()
    lab = R.clusters(0.8)
    cols, full, noprof = columns(frame)
    ck = R.Checkpoint("24_interventions", PARAMS)
    res = {"T": [], "I": [], "A": []}
    for seed in SEEDS:
        for part in ("T", "I", "A"):
            unit = f"{part}{seed}"
            r = ck.get(unit)
            if r is None:
                if part == "T":
                    r = part_t(seed, frame, y, lab, cols, full, noprof)
                elif part == "I":
                    r = part_i(seed, y, lab, cols, full)
                else:
                    r = part_a(seed, frame, y)
                ck.put(unit, r)
                R.log(unit, r if part != "A" else {k: (round(v["F1"], 3), round(v["flip_seen_wording_mean"], 3),
                                                       round(v["flip_heldout_wording_mean"], 3)) for k, v in r.items()})
            res[part].append(r)
    R.write_result("rp24_interventions.json", dict(params=PARAMS, toggles_and_masking=res["T"], insertions=res["I"],
                                                   payload_augmentation={str(s): r for s, r in zip(SEEDS, res["A"])}))


if __name__ == "__main__":
    main()
