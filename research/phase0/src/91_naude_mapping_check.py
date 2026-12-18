"""R4 - independent check of the R5 Naude-type mapping (does NOT import src/).  EXPLORATORY.

    python src/91_naude_mapping_check.py

R5 (src/31_map_naude.py) maps EMSCAD fraud rows to the Naude et al. (2023) release by Jaccard
similarity of a-z token sets.  This script maps them by a different route and counts
disagreements: character 3-5 gram (char_wb) TF-IDF cosine on title + description only, after
deleting placeholders, digits and punctuation with its own rules; each EMSCAD fraud row takes
the type of its most similar release fraud row (ambiguous if the best scores of two different
types are within 1e-6).  Inputs: data/fake_job_postings.csv (sha256 checked),
data/naude/emscad_types_anon_upsampled_1.csv (sha256 checked; from step 30) and R5's per-row
mapping artifacts/naude/mapping.npz (read as data).  Output: results/replication_naude_check.json
(aggregates only; the release has no licence, so nothing row-level is written to results/).
"""
import hashlib, json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parents[1]
EMSCAD = HERE / "data" / "fake_job_postings.csv"
NAUDE = HERE / "data" / "naude" / "emscad_types_anon_upsampled_1.csv"
SHA = {EMSCAD: "59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60",
       NAUDE: "d63a0a3a821819943ce455249c7fe300a62ff39608468532dce59a0db3b8cf04"}
OUT = HERE / "results" / "replication_naude_check.json"
PLACEHOLDER = re.compile(r"#[A-Z]+_[A-Za-z0-9]*#|[A-Z]+_MASKED")


def clean(frame):
    raw = frame["title"].fillna("").astype(str) + " " + frame["description"].fillna("").astype(str)
    out = []
    for t in raw:
        t = PLACEHOLDER.sub(" ", t).lower()
        t = re.sub(r"&[a-z]+;|\b(amp|nbsp|quot)\b", " ", t)
        out.append(re.sub(r"\s+", " ", re.sub(r"[^a-z]+", " ", t)).strip())
    return out


def main():
    for path, sha in SHA.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            sys.exit(f"checksum mismatch: {path}")
    e = pd.read_csv(EMSCAD)
    n = pd.read_csv(NAUDE)
    m = np.load(HERE / "artifacts" / "naude" / "mapping.npz")
    if not np.array_equal(m["job_id"], e["job_id"].to_numpy()):
        sys.exit("mapping.npz is not aligned with the EMSCAD rows")
    fe = np.flatnonzero(e["fraudulent"].to_numpy() == 1)
    nf = n[n["type"] > 0].reset_index(drop=True)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
    vec.fit(clean(e.iloc[fe]) + clean(nf))
    S = (vec.transform(clean(e.iloc[fe])) @ vec.transform(clean(nf)).T).toarray()
    types = nf["type"].to_numpy()
    best = S.max(axis=1)
    mine = np.full(len(fe), -1)
    ambiguous = np.zeros(len(fe), bool)
    for i in range(len(fe)):
        top = np.flatnonzero(S[i] >= best[i] - 1e-6)
        ts = set(types[top].tolist())
        ambiguous[i] = len(ts) > 1
        mine[i] = types[top[0]] if len(ts) == 1 else -1
    r5 = m["type"][fe]                          # -1 = no type (conflict or unmatched)
    both = (r5 > 0) & (mine > 0)
    agree = both & (r5 == mine)
    bands = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]
    by_band = {f"[{lo},{hi})": dict(rows=int(((best >= lo) & (best < hi)).sum()),
                                    both_typed=int((both & (best >= lo) & (best < hi)).sum()),
                                    disagree=int((both & ~agree & (best >= lo) & (best < hi)).sum()))
               for lo, hi in bands}
    confusion = pd.crosstab(pd.Series(r5, name="r5"), pd.Series(mine, name="independent"))
    payload = dict(
        script="src/91_naude_mapping_check.py", emscad_fraud_rows=int(len(fe)), release_fraud_rows=int(len(nf)),
        representation="char_wb 3-5 gram TF-IDF (sublinear) on title + description, fitted on EMSCAD fraud + release fraud rows",
        r5_typed=int((r5 > 0).sum()), independent_typed=int((mine > 0).sum()),
        independent_ambiguous=int(ambiguous.sum()), both_typed=int(both.sum()), agree=int(agree.sum()),
        disagree=int((both & ~agree).sum()), agreement_rate=float(agree.sum() / both.sum()),
        independent_best_cos_quantiles={q: float(np.quantile(best, q)) for q in (0.0, 0.01, 0.05, 0.5)},
        by_best_cos_band=by_band,
        r5_typed_rows_by_independent_type=json.loads(confusion.to_json()),
        independent_type_counts={int(k): int(v) for k, v in zip(*np.unique(mine, return_counts=True))},
        r5_type_counts={int(k): int(v) for k, v in zip(*np.unique(r5, return_counts=True))})
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps(payload, indent=1))


if __name__ == "__main__":
    main()
