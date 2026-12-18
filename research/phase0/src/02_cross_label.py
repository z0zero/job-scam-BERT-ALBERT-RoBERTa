"""Step 02 - cross-label near-duplicates (fraud posting vs legitimate posting).

Reproduces section 2 of the v1 pilot (p2_cross.py):

* every fraud posting whose best legitimate neighbour on the full text is at
  cosine >= 0.8, with a field-by-field comparison of the pair;
* the fraud -> legit and fraud -> fraud nearest-neighbour search repeated on
  restricted field sets (postings with at least 30 words in those fields).

Requires step 01 (neighbour cache).  Output: results/pilot_cross_label.json
"""

from __future__ import annotations

import difflib

import numpy as np

import common as C

FIELD_SETS = (
    ("description", ["description"]),
    ("desc+req", ["description", "requirements"]),
    ("title+desc+req+benefits", ["title", "description", "requirements", "benefits"]),
)
META_FIELDS = ["location", "salary_range", "has_company_logo", "has_questions",
               "telecommuting", "employment_type", "industry"]
MIN_WORDS = 30


def _plain(value):
    if value is None or (isinstance(value, float) and value != value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value if isinstance(value, (int, str)) else str(value)


def pair_record(frame, i: int, j: int, cosine: float, best_fraud: float) -> dict:
    record = dict(
        fraud_job_id=int(frame.job_id[i]), legit_job_id=int(frame.job_id[j]),
        cosine=round(float(cosine), 6), best_fraud_neighbour_cosine=round(float(best_fraud), 6),
        fraud_title=_plain(frame.title[i]), legit_title=_plain(frame.title[j]),
        text_fields={}, metadata={},
    )
    for name in C.TEXT_FIELDS[1:]:
        a, b = C.normalise_text(frame[name][i]), C.normalise_text(frame[name][j])
        if a == b:
            record["text_fields"][name] = dict(identical=True, fraud_chars=len(a), legit_chars=len(b))
            continue
        matcher = difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False)
        record["text_fields"][name] = dict(identical=False, word_ratio=round(matcher.ratio(), 4),
                                           fraud_chars=len(a), legit_chars=len(b))
    for name in META_FIELDS:
        a, b = _plain(frame[name][i]), _plain(frame[name][j])
        record["metadata"][name] = dict(fraud=a, legit=b, same=a == b)
    return record


def illustrative_claims(frame) -> list:
    """Re-check, from the data, what v1 said about its five illustrative pairs."""
    by_id = frame.set_index("job_id")
    norm = lambda job, field: C.normalise_text(by_id.loc[job, field])
    raw = lambda job, field: _plain(by_id.loc[job, field])
    spans = lambda f, l, field: sum(
        tag != "equal" for tag, *_ in difflib.SequenceMatcher(
            None, norm(f, field).split(), norm(l, field).split(), autojunk=False).get_opcodes())
    ratio = lambda f, l, field: difflib.SequenceMatcher(
        None, norm(f, field).split(), norm(l, field).split(), autojunk=False).ratio()
    body = lambda job: " ".join(norm(job, c) for c in ("description", "requirements", "benefits"))
    profile_removed = lambda f, l: norm(f, "company_profile") == "" and norm(l, "company_profile") != ""
    logo_dropped = lambda f, l: raw(f, "has_company_logo") == 0 and raw(l, "has_company_logo") == 1
    checks = [
        (17745, 4084, "both postings located in Sydney",
         "sydney" in str(raw(17745, "location")).lower() and "sydney" in str(raw(4084, "location")).lower()),
        (17745, 4084, "requirements identical", norm(17745, "requirements") == norm(4084, "requirements")),
        (17745, 4084, "a description paragraph of the legit posting appears in the fraud posting's benefits",
         norm(4084, "benefits") == "" and "technically minded accountant" in norm(4084, "description")
         and "technically minded accountant" in norm(17745, "benefits")
         and "technically minded accountant" not in norm(17745, "description")),
        (17745, 4084, "fraud adds salary 25000-35000, employment type and industry",
         raw(17745, "salary_range") == "25000-35000" and raw(4084, "salary_range") is None
         and raw(17745, "employment_type") is not None and raw(4084, "employment_type") is None
         and raw(17745, "industry") is not None and raw(4084, "industry") is None),
        (9139, 15237, "description, requirements and benefits identical",
         all(norm(9139, c) == norm(15237, c) for c in ("description", "requirements", "benefits"))),
        (9139, 15237, "fraud drops the (Workable) company profile",
         profile_removed(9139, 15237) and "workable" in norm(15237, "company_profile")),
        (9139, 15237, "logo flag 1 -> 0", logo_dropped(9139, 15237)),
        (9139, 15237, "location Athens -> Jakarta",
         "athens" in str(raw(15237, "location")).lower() and "jakarta" in str(raw(9139, "location")).lower()),
        (9139, 15237, "telecommuting 0 -> 1",
         raw(15237, "telecommuting") == 0 and raw(9139, "telecommuting") == 1),
        (17741, 6523, "exactly two changed spans in description", spans(17741, 6523, "description") == 2),
        (17741, 6523, "company profile removed", profile_removed(17741, 6523)),
        (17741, 6523, "logo flag 1 -> 0", logo_dropped(17741, 6523)),
        (17741, 6523, "same city", raw(17741, "location") == raw(6523, "location")),
        (8058, 9029, "job title swapped inside the text (appointment setter -> marketing and sales coordinator)",
         "appointment setter" in norm(9029, "description") and "appointment setter" not in norm(8058, "description")
         and "marketing and sales coordinator" in norm(8058, "description")),
        (8058, 9029, "company profile removed", profile_removed(8058, 9029)),
        (8058, 9029, "logo flag 1 -> 0", logo_dropped(8058, 9029)),
        (8058, 9029, "salary 35000-75000 added",
         raw(8058, "salary_range") == "35000-75000" and raw(9029, "salary_range") is None),
        (8058, 9029, "location suburb (Burbank) -> Chicago",
         "burbank" in str(raw(9029, "location")).lower() and "chicago" in str(raw(8058, "location")).lower()),
        (5451, 2741, "both postings located in Seattle",
         "seattle" in str(raw(5451, "location")).lower() and "seattle" in str(raw(2741, "location")).lower()),
        (5451, 2741, "benefits identical", norm(5451, "benefits") == norm(2741, "benefits")),
        (5451, 2741, "description 98% same (word-level ratio rounds to 0.98)",
         round(ratio(5451, 2741, "description"), 2) == 0.98),
        (5451, 2741, "client name removed (v1 wording): 'dyson' absent from the fraud description",
         "dyson" in norm(2741, "description") and "dyson" not in norm(5451, "description")),
        (5451, 2741, "narrower reading: only the header 'company: dyson corp.' is removed",
         norm(2741, "description").startswith("company: dyson corp.")
         and not norm(5451, "description").startswith("company:")
         and "dyson" in norm(5451, "description")),
        (5451, 2741, "one experience requirement removed",
         "1 year experience" in norm(2741, "requirements") and "1 year experience" not in norm(5451, "requirements")),
        (5451, 2741, "'Pay: $18.50/hr' present only in the fraud posting",
         "pay: $18.50/hr" in body(5451) and "$18.50" not in body(2741)),
        (5451, 2741, "company profile removed", profile_removed(5451, 2741)),
        (5451, 2741, "logo flag 1 -> 0", logo_dropped(5451, 2741)),
    ]
    return [dict(fraud_job_id=f, legit_job_id=l, claim=text, holds=bool(ok)) for f, l, text, ok in checks]


def field_restricted(frame, y: np.ndarray) -> dict:
    out = {}
    for name, fields in FIELD_SETS:
        texts = C.concat_text(frame, fields)
        enough = np.array([len(t.split()) >= MIN_WORDS for t in texts])
        X = C.similarity_matrix(texts, "word12")
        fraud = np.where((y == 1) & enough)[0]
        legit = np.where((y == 0) & enough)[0]
        to_legit = (X[fraud] @ X[legit].T).toarray().max(1)
        fraud_fraud = (X[fraud] @ X[fraud].T).toarray()
        np.fill_diagonal(fraud_fraud, -1)
        to_fraud = fraud_fraud.max(1)
        block = dict(n_fraud_ge30words=int(len(fraud)), n_legit_ge30words=int(len(legit)))
        for th in (0.7, 0.8, 0.9, 0.95):
            block[f"legit_nn>={th}"] = int((to_legit >= np.float32(th)).sum())
        for th in (0.8, 0.9, 0.95):
            block[f"fraud_nn>={th}"] = int((to_fraud >= np.float32(th)).sum())
        block["median_legit_nn"] = float(np.median(to_legit))
        block["median_fraud_nn"] = float(np.median(to_fraud))
        out[name] = block
        print(name, block)
    return out


def main() -> None:
    frame = C.load_dataset()
    y = frame["fraudulent"].values
    texts = C.concat_text(frame)
    nn = C.cached_neighbours("word12", texts, y)

    fraud = np.where((y == 1) & (nn["best_l"] >= np.float32(0.8)))[0]
    fraud = fraud[np.argsort(-nn["best_l"][fraud], kind="stable")]
    pairs = [pair_record(frame, int(i), int(nn["arg_l"][i]), nn["best_l"][i], nn["best_f"][i]) for i in fraud]
    for p in pairs:
        same = [k for k, v in p["text_fields"].items() if v["identical"]]
        print(f"fraud {p['fraud_job_id']} vs legit {p['legit_job_id']} cos={p['cosine']:.3f} identical={same}")

    C.write_json(C.RESULTS_DIR / "pilot_cross_label.json", dict(
        full_text_pairs_legit_nn_ge_0_8=pairs,
        n_full_text_pairs=len(pairs),
        v1_illustrative_pair_claims=illustrative_claims(frame),
        field_restricted=field_restricted(frame, y),
    ))
    print("[ok] wrote results/pilot_cross_label.json")


if __name__ == "__main__":
    main()
