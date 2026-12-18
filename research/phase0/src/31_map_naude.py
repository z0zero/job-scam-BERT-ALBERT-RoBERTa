"""R5 step 31 - map every EMSCAD fraudulent row to a Naude et al. (2023) fraud type.  EXPLORATORY.

The Naude release (``data/naude/``, see step 30) has no ``job_id``, its text was
anonymised (person/organisation names -> ``NAME_MASKED``, URLs ->
``#URL_MASKED#``, some numbers and place names deleted) and type 3 was upsampled
with replacement.  The mapping is therefore a fuzzy text match.

Matching rule (fixed before looking at downstream results; threshold chosen from
the score distributions printed below and in results/naude_types.md):

1. Text: ``title``, ``company_profile``, ``description``, ``requirements``,
   ``benefits`` joined with a space (missing -> empty) on both sides.
2. Undo / align the anonymisation: delete every placeholder on both sides
   (EMSCAD ``#URL_<hex>#``, ``#EMAIL_<hex>#``, ``#PHONE_<hex>#``; Naude
   ``#URL_MASKED#``, ``NAME_MASKED``).  The masked names themselves cannot be
   restored; their EMSCAD originals stay in the EMSCAD token set and lower the
   score slightly.  Digits are dropped on both sides (Naude deleted some
   numbers), as are the HTML-entity words amp/nbsp/quot/lt/gt/apos.
3. Tokens: lower-cased maximal runs of a-z.  Score: Jaccard similarity of the
   two token SETS.  Naude rows with identical token sequences are merged into
   one "Naude text group" (this collapses the upsampled copies and EMSCAD's own
   exact duplicates); a group may carry more than one type.
4. An EMSCAD fraudulent row is MATCHED if its best Jaccard to any Naude
   fraudulent group is >= T.  Primary T = 0.5, chosen from the mapping
   diagnostics alone, before any downstream (step 32) result existed: the
   fraud rows' best scores have a gap between 0.40 and 0.53 (four rows lie
   below 0.40, the four EMSCAD fraud ads absent from the 862 typed in the
   release), every legitimate EMSCAD row reaching 0.5 is a cross-label
   near-duplicate of an EMSCAD fraud row, and at 0.5 the assigned totals of the
   non-upsampled types equal the release's counts.  A previous agent's
   T = 0.7 and the grid 0.5-0.9 are reported as sensitivity.
   It takes the type of the best group.  Status:
   * ``conflict``  - the best score is shared by groups with different types, or
     the best group itself carries two types: no type is assigned;
   * ``near``      - a group of a different type scores >= max(T, best - 0.05):
     the type of the best group is assigned but the row is flagged;
   * ``matched``   - otherwise;
   * ``unmatched`` - best < T.

Validation: EMSCAD legitimate rows should not reach T against Naude fraudulent
groups unless EMSCAD itself contains a fraud row that close to them
(a cross-label near-duplicate); Naude legitimate groups should map to EMSCAD
legitimate rows; metadata fields of matched pairs should agree; for the
non-upsampled types 1 and 2 the multiplicity of a Naude group should equal the
number of EMSCAD rows assigned to it.

Per-row output (job_id -> type) is written ONLY to ``artifacts/naude/`` (the
release has no licence).  ``results/naude_mapping.json`` holds aggregates only.
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer  # noqa: E402

FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
MASK = re.compile(r"#(?:URL|EMAIL|PHONE)_[0-9a-f]+#|#?URL_MASKED#?|NAME_MASKED")
TOKEN = re.compile(r"[a-z]+")
DROP = {"amp", "nbsp", "quot", "lt", "gt", "apos"}
T_PRIMARY = 0.5
T_SENSITIVITY = 0.7
T_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)
NEAR_MARGIN = 0.05
TIE_EPS = 1e-6
META_FIELDS = ["has_company_logo", "has_questions", "employment_type", "required_experience",
               "required_education", "industry", "function", "department"]
META_FIELDS_ANON = ["telecommuting", "salary_range"]
TYPE_NAMES = {0: "legitimate", 1: "identity theft", 2: "corporate identity theft", 3: "multi-level marketing"}
STATUS_CODES = {"not_fraud": 0, "matched": 1, "near": 2, "conflict": 3, "unmatched": 4}
NAUDE_ARTIFACTS = C.ARTIFACTS_DIR / "naude"
MAPPING_VERSION = "naude-map-v1"


def _fetch_module():
    spec = importlib.util.spec_from_file_location("naude_fetch", C.ROOT / "src" / "30_fetch_naude.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(MASK.sub(" ", text).lower()) if t not in DROP]


def field_text(frame: pd.DataFrame) -> list[str]:
    parts = [frame[f].fillna("").astype(str).tolist() for f in FIELDS]
    return [" ".join(row) for row in zip(*parts)]


def binary_matrix(vocab: CountVectorizer, docs):
    return vocab.transform(docs).astype(np.float32).tocsr()


def jaccard(A, B) -> np.ndarray:
    """Dense Jaccard matrix of two binary row sets (rows of A x rows of B)."""
    inter = (A @ B.T).toarray()
    sa = np.asarray(A.sum(1)).ravel()
    sb = np.asarray(B.sum(1)).ravel()
    union = sa[:, None] + sb[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(union > 0, inter / union, 0.0)
    return out.astype(np.float32)


def norm_meta(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip().lower()


def mapping_key(e_sha: str, n_sha: str) -> str:
    text = "|".join([MAPPING_VERSION, e_sha, n_sha, MASK.pattern, TOKEN.pattern, ",".join(sorted(DROP)),
                     str(T_PRIMARY), str(T_SENSITIVITY), str(T_GRID), str(NEAR_MARGIN)])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def assign(J_fraud: np.ndarray, group_types: list, threshold: float):
    """Status, assigned type, best group and best score for each EMSCAD row (rows of J_fraud)."""
    n = J_fraud.shape[0]
    best = J_fraud.max(1)
    arg = J_fraud.argmax(1)
    status = np.empty(n, object)
    typ = np.full(n, -1, np.int64)
    for i in range(n):
        if best[i] < threshold:
            status[i] = "unmatched"
            continue
        tied = np.flatnonzero(J_fraud[i] >= best[i] - TIE_EPS)
        tied_types = set().union(*[group_types[g] for g in tied])
        if len(tied_types) > 1:
            status[i] = "conflict"
            continue
        t = next(iter(tied_types))
        close = np.flatnonzero(J_fraud[i] >= max(threshold, best[i] - NEAR_MARGIN))
        close_types = set().union(*[group_types[g] for g in close])
        status[i] = "near" if len(close_types) > 1 else "matched"
        typ[i] = t
    return status, typ, arg, best


def main() -> None:
    fetch = _fetch_module()
    emscad = C.load_dataset()
    naude = fetch.load_naude()
    e_sha = C.verify_dataset_file()["sha256"]
    n_sha = fetch.verify_csv()["sha256"]
    y = emscad["fraudulent"].to_numpy().astype(int)

    # ---- tokens and Naude text groups ----
    e_tok = [" ".join(tokens(t)) for t in field_text(emscad)]
    n_tok = [" ".join(tokens(t)) for t in field_text(naude)]
    group_of = {}
    n_group = np.empty(len(naude), np.int64)
    for i, key in enumerate(n_tok):
        n_group[i] = group_of.setdefault(key, len(group_of))
    n_groups = len(group_of)
    g_text = [None] * n_groups
    for key, g in group_of.items():
        g_text[g] = key
    n_type = naude["type"].to_numpy().astype(int)
    g_types = [set() for _ in range(n_groups)]
    g_mult = np.zeros(n_groups, np.int64)
    g_first = np.full(n_groups, -1, np.int64)
    for i, g in enumerate(n_group):
        g_types[g].add(int(n_type[i]))
        g_mult[g] += 1
        if g_first[g] < 0:
            g_first[g] = i
    g_fraud = np.array([min(ts) > 0 for ts in g_types])
    g_legit = np.array([ts == {0} for ts in g_types])
    multi_type_groups = [g for g in range(n_groups) if len(g_types[g]) > 1]

    vocab = CountVectorizer(binary=True, token_pattern=r"[a-z]+", lowercase=False).fit(e_tok + g_text)
    A = binary_matrix(vocab, e_tok)
    B = binary_matrix(vocab, g_text)
    J = jaccard(A, B)                                  # 17,880 x groups
    fraud_g = np.flatnonzero(g_fraud)
    legit_g = np.flatnonzero(g_legit)
    fi = np.flatnonzero(y == 1)
    li = np.flatnonzero(y == 0)
    fraud_types = [g_types[g] for g in fraud_g]

    # EMSCAD-internal Jaccard of every legit row to its closest EMSCAD fraud row (same tokenisation)
    J_lf = jaccard(A[li], A[fi]).max(1)
    best_to_naude_fraud = J[np.ix_(li, fraud_g)].max(1)
    best_to_naude_legit = J[np.ix_(li, legit_g)].max(1)

    # ---- threshold sweep ----
    sweep = {}
    per_t = {}
    J_ff = J[np.ix_(fi, fraud_g)]
    for T in T_GRID:
        status, typ, arg, best = assign(J_ff, fraud_types, T)
        per_t[T] = (status, typ, arg, best)
        over = best_to_naude_fraud >= T
        sweep[str(T)] = {
            "fraud_rows": int(len(fi)),
            "status": {s: int((status == s).sum()) for s in ("matched", "near", "conflict", "unmatched")},
            "typed_rows": int((typ > 0).sum()),
            "type_counts": {TYPE_NAMES[t]: int((typ == t).sum()) for t in (1, 2, 3)},
            "legit_rows_reaching_T_vs_naude_fraud": int(over.sum()),
            "of_which_emscad_cross_label_near_duplicate": int((over & (J_lf >= T)).sum()),
            "of_which_closer_to_a_naude_legit_group": int((over & (best_to_naude_legit > best_to_naude_fraud)).sum()),
            "of_which_unexplained": int((over & (J_lf < T) & (best_to_naude_legit <= best_to_naude_fraud)).sum()),
        }

    status, typ, arg, best = per_t[T_PRIMARY]
    best_group = fraud_g[arg]
    best_any = J[fi].argmax(1)

    # ---- validation ----
    meta = {}
    matched_mask = np.isin(status, ["matched", "near"])
    pairs = [(fi[k], g_first[best_group[k]]) for k in np.flatnonzero(matched_mask)]
    for f in META_FIELDS + META_FIELDS_ANON:
        agree = [norm_meta(emscad[f].iloc[i]) == norm_meta(naude[f].iloc[j]) for i, j in pairs]
        meta[f] = {"agree": int(np.sum(agree)), "n": len(agree), "share": float(np.mean(agree))}
    n_agree = np.array([sum(norm_meta(emscad[f].iloc[i]) == norm_meta(naude[f].iloc[j]) for f in META_FIELDS)
                        for i, j in pairs])
    title_j = []
    for i, j in pairs:
        a, b = set(tokens(str(emscad["title"].iloc[i]))), set(tokens(str(naude["title"].iloc[j])))
        title_j.append(len(a & b) / len(a | b) if a | b else 1.0)
    title_j = np.array(title_j)
    best_m = best[matched_mask]
    title_check = {band: {"pairs": int(sel.sum()), "title_jaccard_below_0_5": int((title_j[sel] < 0.5).sum())}
                   for band, sel in (("[T,0.7)", best_m < 0.7), ("[0.7,0.9)", (best_m >= 0.7) & (best_m < 0.9)),
                                     (">=0.9", best_m >= 0.9))}
    cp_present = np.array([int(norm_meta(emscad["company_profile"].iloc[i]) != "") for i, _ in pairs])
    n_tele = np.array([int(naude["telecommuting"].iloc[j]) for _, j in pairs])
    tele_vs_profile = {"emscad_company_profile_present_x_naude_telecommuting":
                       {str(a): {str(b): int(((cp_present == a) & (n_tele == b)).sum()) for b in (0, 1)} for a in (0, 1)},
                       "agreement": float(np.mean(cp_present == n_tele))}
    conflict_types = []
    for k in np.flatnonzero(status == "conflict"):
        tied = np.flatnonzero(J_ff[k] >= best[k] - TIE_EPS)
        conflict_types.append(sorted(set().union(*[fraud_types[g] for g in tied])))
    tele = pd.crosstab(pd.Series([int(emscad["telecommuting"].iloc[i]) for i, _ in pairs], name="emscad"),
                       pd.Series([int(naude["telecommuting"].iloc[j]) for _, j in pairs], name="naude"))

    # Naude legit groups -> their closest EMSCAD row should be legitimate
    J_g_rows = J[:, legit_g]
    closest = J_g_rows.argmax(0)
    legit_group_check = {
        "naude_legit_groups": int(len(legit_g)),
        "closest_emscad_row_is_legit": int((y[closest] == 0).sum()),
        "closest_emscad_row_is_fraud": int((y[closest] == 1).sum()),
        "best_jaccard_quantiles_0_5_50": [float(v) for v in np.quantile(J_g_rows.max(0), [0, 0.05, 0.5])],
        "reaching_T": int((J_g_rows.max(0) >= T_PRIMARY).sum()),
    }
    # Naude fraud groups -> closest EMSCAD row should be fraudulent
    J_fg = J[:, fraud_g]
    closest_f = J_fg.argmax(0)
    fraud_group_check = {
        "naude_fraud_groups": int(len(fraud_g)),
        "closest_emscad_row_is_fraud": int((y[closest_f] == 1).sum()),
        "closest_emscad_row_is_legit": int((y[closest_f] == 0).sum()),
        "groups_with_no_emscad_fraud_row_assigned_at_T": int(len(set(fraud_g) - set(best_group[matched_mask]))),
    }
    # unassigned release fraud groups: how close is their closest EMSCAD fraud row, and which type did it get?
    unassigned = sorted(set(fraud_g) - set(best_group[matched_mask]))
    ua_best, ua_same, ua_untyped = [], 0, 0
    for g in unassigned:
        col = J[fi, g]
        k = int(col.argmax())
        ua_best.append(float(col[k]))
        if typ[k] <= 0:
            ua_untyped += 1
        elif {int(typ[k])} == g_types[g]:
            ua_same += 1
    fraud_group_check["unassigned_groups_best_jaccard_to_an_emscad_fraud_row_min_median"] = (
        [float(np.min(ua_best)), float(np.median(ua_best))] if ua_best else None)
    fraud_group_check["unassigned_groups_whose_closest_emscad_row_got_the_same_type"] = ua_same
    fraud_group_check["unassigned_groups_whose_closest_emscad_row_got_no_type"] = ua_untyped
    # multiplicity check for the non-upsampled types 1 and 2
    assigned = pd.Series(best_group[matched_mask]).value_counts()
    mult = {}
    for t in (1, 2, 3):
        groups_t = [g for g in fraud_g if g_types[g] == {t}]
        eq = sum(int(assigned.get(g, 0)) == int(g_mult[g]) for g in groups_t)
        mult[TYPE_NAMES[t]] = {
            "naude_rows": int(sum(g_mult[g] for g in groups_t)),
            "naude_single_type_groups": int(len(groups_t)),
            "emscad_rows_assigned": int(sum(int(assigned.get(g, 0)) for g in groups_t)),
            "groups_where_assigned_equals_naude_multiplicity": int(eq),
            "groups_with_zero_emscad_rows": int(sum(int(assigned.get(g, 0)) == 0 for g in groups_t)),
        }
    # multi-type groups (the same text carrying two types)
    multi = []
    for g in multi_type_groups:
        multi.append({"types": sorted(g_types[g]), "naude_rows": int(g_mult[g]),
                      "rows_by_type": {str(t): int(((n_group == g) & (n_type == t)).sum()) for t in sorted(g_types[g])},
                      "emscad_fraud_rows_with_this_best_group": int((best_group == g).sum())})
    # near-identical Naude fraud groups with different types (Jaccard >= 0.9)
    Jgg = jaccard(B[fraud_g], B[fraud_g])
    np.fill_diagonal(Jgg, 0)
    diff_type_pairs = 0
    for a in range(len(fraud_g)):
        for b in np.flatnonzero(Jgg[a, a + 1:] >= 0.9) + a + 1:
            if g_types[fraud_g[a]] != g_types[fraud_g[b]]:
                diff_type_pairs += 1
    # EMSCAD exact-duplicate groups assigned different types
    text = C.concat_text(emscad)
    dup_conflicts = 0
    dup_groups = 0
    df_dup = pd.DataFrame({"text": text[fi], "typ": typ}).query("typ > 0")
    for _, grp in df_dup.groupby("text"):
        if len(grp) > 1:
            dup_groups += 1
            dup_conflicts += int(grp["typ"].nunique() > 1)

    result = {
        "label": "EXPLORATORY",
        "inputs": {"emscad_sha256": e_sha, "naude_csv_sha256": n_sha, "naude_commit": fetch.PINNED_COMMIT},
        "rule": {
            "fields": FIELDS,
            "placeholders_deleted": MASK.pattern,
            "token_pattern": TOKEN.pattern,
            "dropped_tokens": sorted(DROP),
            "score": "Jaccard of token sets",
            "primary_threshold": T_PRIMARY,
            "near_margin": NEAR_MARGIN,
            "type_of": "best-scoring Naude fraudulent text group (ties between types -> conflict, no type)",
        },
        "naude_release": {
            "rows": int(len(naude)),
            "text_groups": int(n_groups),
            "fraud_groups": int(len(fraud_g)),
            "legit_groups": int(len(legit_g)),
            "groups_with_two_or_more_types": multi,
            "near_identical_fraud_group_pairs_with_different_types_j90": int(diff_type_pairs),
            "distinct_groups_by_type": {TYPE_NAMES[t]: int(sum(1 for g in range(n_groups) if g_types[g] == {t}))
                                        for t in (0, 1, 2, 3)},
            "in_balanced_dataset_by_type": {str(k): int(v) for k, v in naude.groupby("type")["in_balanced_dataset"].sum().items()},
        },
        "primary": {
            "threshold": T_PRIMARY,
            "fraud_rows": int(len(fi)),
            "status": {s: int((status == s).sum()) for s in ("matched", "near", "conflict", "unmatched")},
            "matched_any_status": int(matched_mask.sum() + (status == "conflict").sum()),
            "typed_rows": int((typ > 0).sum()),
            "unmatched_job_ids": int((status == "unmatched").sum()),
            "conflict_rows_tied_types": [list(map(int, t)) for t in conflict_types],
            "type_counts": {TYPE_NAMES[t]: int((typ == t).sum()) for t in (1, 2, 3)},
            "type_counts_excluding_near": {TYPE_NAMES[t]: int(((typ == t) & (status == "matched")).sum()) for t in (1, 2, 3)},
            "best_jaccard_quantiles_fraud": {str(q): float(np.quantile(best, q)) for q in (0, 0.01, 0.05, 0.1, 0.5)},
            "fraud_rows_best_jaccard_below_0_4": int((best < 0.4).sum()),
            "fraud_rows_whose_best_naude_group_overall_is_legit": int((~g_fraud[best_any]).sum()),
            "matched_fraud_rows_whose_best_naude_group_overall_is_legit": int((~g_fraud[best_any] & (status != "unmatched")).sum()),
            "emscad_exact_duplicate_groups_typed": int(dup_groups),
            "emscad_exact_duplicate_groups_with_two_types": int(dup_conflicts),
        },
        "threshold_sweep": sweep,
        "validation": {
            "metadata_agreement_matched_pairs": meta,
            "metadata_fields_agreeing_of_8_distribution": {str(k): int((n_agree == k).sum()) for k in range(9)},
            "title_jaccard_by_score_band": title_check,
            "naude_telecommuting_vs_emscad_company_profile_present": tele_vs_profile,
            "telecommuting_crosstab_emscad_rows_x_naude_cols": {str(r): {str(c): int(tele.loc[r, c]) for c in tele.columns}
                                                              for r in tele.index},
            "naude_legit_groups": legit_group_check,
            "naude_fraud_groups": fraud_group_check,
            "multiplicity": mult,
            "legit_rows_best_jaccard_to_naude_fraud_quantiles": {
                str(q): float(np.quantile(best_to_naude_fraud, q)) for q in (0.5, 0.99, 0.999, 1.0)},
        },
    }
    C.write_json(C.RESULTS_DIR / "naude_mapping.json", result)

    # ---- per-row artefact (never committed) ----
    NAUDE_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    n = len(emscad)
    row_type = np.full(n, 0, np.int64)            # 0 = legitimate row
    row_status = np.zeros(n, np.int64)
    row_best = np.zeros(n, np.float32)
    row_type_by_t = {}
    row_type[fi] = typ                            # -1 = fraud without a type (unmatched / conflict)
    row_status[fi] = [STATUS_CODES[s] for s in status]
    row_best[fi] = best
    for T in T_GRID:
        arr = np.zeros(n, np.int64)
        arr[fi] = per_t[T][1]
        row_type_by_t[f"type_t{int(T * 100)}"] = arr
    key = mapping_key(e_sha, n_sha)
    np.savez(NAUDE_ARTIFACTS / "mapping.npz", key=np.array(key), job_id=emscad["job_id"].to_numpy(),
             type=row_type, status=row_status, best_jaccard=row_best, **row_type_by_t)

    p = result["primary"]
    print(f"primary T={T_PRIMARY} status:", p["status"], "types:", p["type_counts"])
    for T, s in sweep.items():
        print(f"T={T}: {s['status']} types {s['type_counts']} legit>=T {s['legit_rows_reaching_T_vs_naude_fraud']} "
              f"(cross-label {s['of_which_emscad_cross_label_near_duplicate']}, unexplained {s['of_which_unexplained']})")
    print("meta agreement:", {k: round(v["share"], 3) for k, v in meta.items()})
    print("legit groups:", legit_group_check, "fraud groups:", fraud_group_check)
    print("multiplicity:", mult)
    print("multi-type groups:", multi)
    print("conflict types:", conflict_types, "title check:", title_check, "tele vs profile:", tele_vs_profile)


def load_mapping():
    """Per-row mapping written by this script (artifacts/naude/mapping.npz), checked against its key."""
    fetch = _fetch_module()
    key = mapping_key(C.verify_dataset_file()["sha256"], fetch.verify_csv()["sha256"])
    path = NAUDE_ARTIFACTS / "mapping.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python src/31_map_naude.py`")
    with np.load(path, allow_pickle=False) as stored:
        if str(stored["key"]) != key:
            raise RuntimeError(f"{path} was built with another definition; rerun src/31_map_naude.py")
        return {k: stored[k] for k in stored.files}


if __name__ == "__main__":
    main()
