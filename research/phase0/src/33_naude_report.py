"""R5 step 33 - merge steps 30-32 into results/naude_types.json and results/naude_types.md.  EXPLORATORY.

Reads results/naude_provenance.json (step 30), results/naude_mapping.json
(step 31) and artifacts/naude/types_exposure.json (step 32).  Writes only
aggregate numbers; no per-row label leaves artifacts/.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402

TYPE_ORDER = ["identity theft", "corporate identity theft", "multi-level marketing", "fraud, no type"]


def pct(x, digits=1):
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def ci(c, digits=1):
    if not c:
        return "n/a"
    return f"[{100 * c[0]:.{digits}f}, {100 * c[1]:.{digits}f}]"


def pp(x, digits=1):
    return "n/a" if x is None else f"{100 * x:+.{digits}f}"


def ci_pp(c, digits=1):
    if not c:
        return "n/a"
    return f"[{100 * c[0]:+.{digits}f}, {100 * c[1]:+.{digits}f}]"


def caveats(prov, mp, te) -> list[str]:
    p = mp["primary"]
    rel = mp["naude_release"]
    val = mp["validation"]
    multi = rel["groups_with_two_or_more_types"]
    tie_12 = sum(1 for t in p["conflict_rows_tied_types"] if t == [1, 2])
    tie_13 = sum(1 for t in p["conflict_rows_tied_types"] if t == [1, 3])
    band = val["title_jaccard_by_score_band"]
    first_band = next(iter(band))
    return [
        "No agreement statistic: the types were assigned by people from textual criteria; the article and the "
        "repository report no inter-annotator agreement, and there is no 'none' or 'unclear' category, so every "
        "fraudulent posting was forced into one of three types.",
        f"Upsampling: type 3 (multi-level marketing) appears {prov['csv']['type_counts']['3']} times in the release, "
        f"drawn with replacement from 72 postings; the mapping collapses copies into text groups and counts EMSCAD rows. "
        f"{rel['distinct_groups_by_type']['multi-level marketing']} single-type MLM text groups exist; "
        f"{p['type_counts']['multi-level marketing']} EMSCAD rows are typed MLM at the primary threshold.",
        f"Four unexplained ads: EMSCAD has 866 fraudulent rows, the release types 556 + 234 + 72 = 862; "
        f"{p['fraud_rows_best_jaccard_below_0_4']} EMSCAD fraud rows have best Jaccard < 0.4 to every release row and "
        f"get no type.",
        "Anonymisation: names were replaced by NAME_MASKED, URLs by #URL_MASKED#, and some numbers and place names "
        "were deleted, so the mapping is a fuzzy match on token sets. It cannot be checked against a job_id. "
        f"In the lowest score band {first_band} there are {band[first_band]['pairs']} matched pairs, "
        f"{band[first_band]['title_jaccard_below_0_5']} of them with dissimilar titles (title Jaccard < 0.5).",
        f"The same text carrying two types: {len(multi)} release text group(s) carry two types "
        f"({', '.join('types ' + '/'.join(map(str, m['types'])) for m in multi) or 'none'}); "
        f"{tie_12} EMSCAD rows tie exactly between a type-1 and a type-2 group and {tie_13} between type-1 and type-3 "
        f"groups (identical token sets labelled differently; no type assigned); "
        f"{rel['near_identical_fraud_group_pairs_with_different_types_j90']} pairs of near-identical (Jaccard >= 0.9) "
        "release fraud groups carry different types. This is label disagreement inside lexical similarity clusters.",
        "Licence: the repository has no licence file. The CSV stays in data/naude/ (git-ignored); only code, checksums "
        "and aggregate statistics are committed, and the per-row mapping stays in artifacts/ (git-ignored). The CSV was "
        f"added to the repository on {prov['files_at_pinned_commit'][prov['csv']['name']]['added_in_commit'].split()[-1]}, "
        "after the article; that it is exactly the data used in the article cannot be verified.",
        f"Column anomaly: the release's 'telecommuting' column agrees with EMSCAD's telecommuting in only "
        f"{pct(val['metadata_agreement_matched_pairs']['telecommuting']['share'])} of matched pairs, but with "
        f"'EMSCAD company_profile is non-empty' in {pct(val['naude_telecommuting_vs_emscad_company_profile_present']['agreement'])}. "
        "Analyses that used that column as telecommuting would be affected; nothing here uses it.",
        "Pooled partitions overlap: each fraud posting is a test item in about "
        f"{te['c_recall_type_x_exposure']['mean_partitions_per_item']:.1f} of the 30 partitions. The cluster bootstrap "
        "resamples lexical similarity clusters with all their observations, which handles repeated items and "
        "near-duplicates, but it does not represent training-set variation between partitions; the intervals are "
        "descriptive. Many cells are compared and no multiplicity correction is applied.",
        "Exposure and clusters use word 1-2 gram TF-IDF cosine >= 0.8: lexical overlap only; paraphrased copies are "
        "not detected. Single linkage chains, so a cluster can join postings that are not pairwise similar.",
        "The FPR-1% threshold is set on the test legitimate scores of each model: a reference operating point, not a "
        "deployable threshold. The default threshold (score > 0) is the untuned LinearSVC boundary.",
        "One untuned linear model family. Nothing here says how an encoder would behave, and nothing here is causal: "
        "differences between conditions are sensitivity to near-duplicate removal, not evidence of memorisation.",
    ]


C3_SCOPE = [
    "Naude types are human, text-based, fraud-only labels of the fraud SCHEME (identity theft, corporate identity "
    "theft, multi-level marketing). They are NOT a label of whether a posting contains human-observable textual "
    "evidence of fraud; no posting was judged for evidence presence, and legitimate postings carry no type.",
    "What these results can say: whether detector recall, exposure (a >= 0.8 training neighbour) and the sensitivity "
    "to near-duplicate removal (CONTROL minus PURGED recall) differ between the three schemes on EMSCAD.",
    "What they cannot say: anything about the C3 cell structure (evidence present/absent x near-duplicate present/"
    "absent). Using 'corporate identity theft' as a stand-in for 'evidence absent' (because such ads imitate a real "
    "company) would be an unvalidated proxy: an ad can imitate a company and still ask for fees or personal data in "
    "its text. A C3 test needs its own evidence-presence label with measured agreement, which Phase 0 does not have.",
    "Nor can they estimate false positives by type or evidence (legitimate rows have no type), and the type "
    "proportions are those of EMSCAD 2012-2014 postings only.",
]


def findings(mp, te) -> list[str]:
    p = mp["primary"]
    tc = p["type_counts"]
    sw = mp["threshold_sweep"][str(p["threshold"])]
    b = te["b_near_duplicate_structure"]
    a = te["a_clusters"]["by_type"]
    c = te["c_recall_type_x_exposure"]
    cells = c["cells"]
    con = c["contrasts_of_sensitivity"]
    d = te["d_metadata"]
    it, cit, mlm = TYPE_ORDER[:3]

    def cp(key):
        r = cells[key]["CONTROL_minus_PURGED_fpr1"]
        return f"{pp(r['diff'])} pp {ci_pp(r['ci95_cluster'])}"

    def cn(key):
        r = con[key]
        return f"{pp(r['diff_of_sensitivity'])} pp {ci_pp(r['ci95_cluster'])}"

    def excludes_zero(r):
        lo, hi = r["ci95_cluster"]
        return lo > 0 or hi < 0

    between_f = [r for k, r in con.items() if "minus" in k and "l=1 minus l=0" not in k and k.endswith("fpr1")]
    between_d = [r for k, r in con.items() if "minus" in k and "l=1 minus l=0" not in k and k.endswith("default")]
    n_excl_f = sum(excludes_zero(r) for r in between_f)
    n_excl_d = sum(excludes_zero(r) for r in between_d)
    return [
        f"Mapping: {p['matched_any_status']} of {p['fraud_rows']} EMSCAD fraud rows match a release row at Jaccard >= "
        f"{p['threshold']}; {p['typed_rows']} get a type ({tc[it]} identity theft, {tc[cit]} corporate identity theft, "
        f"{tc[mlm]} MLM), {p['status']['conflict']} tie between types, {p['unmatched_job_ids']} are unmatched. All "
        f"{sw['legit_rows_reaching_T_vs_naude_fraud']} legitimate EMSCAD rows that reach the threshold are cross-label "
        "near-duplicates inside EMSCAD itself; every release group's closest EMSCAD row has the release's label.",
        f"Near-duplicate structure differs by type: exact duplicates among {pct(b[it]['exact_duplicate_any_row']['share'])} "
        f"of identity-theft rows, {pct(b[cit]['exact_duplicate_any_row']['share'])} of corporate-identity-theft rows and "
        f"{pct(b[mlm]['exact_duplicate_any_row']['share'])} of MLM rows; {a[it]['rows_by_cluster_size']['>=20']} "
        f"identity-theft rows, and no row of the other types, sit in lexical similarity clusters of 20 or more.",
        f"A legitimate neighbour at cosine >= 0.8 is rare for every type ({pct(b[it]['legit_neighbour_ge_0_8']['share'])}, "
        f"{pct(b[cit]['legit_neighbour_ge_0_8']['share'])}, {pct(b[mlm]['legit_neighbour_ge_0_8']['share'])}). "
        f"Corporate-identity-theft ads are therefore almost never ({b[cit]['legit_neighbour_ge_0_8']['count']} of "
        f"{b[cit]['n']}) lexical copies of an EMSCAD legitimate posting; if they copy real postings, the originals are "
        "not in the dataset or were reworded.",
        f"Sensitivity to near-duplicate removal (CONTROL - PURGED recall at FPR 1%) is concentrated in the exposed "
        f"items (point estimates; the MLM interval reaches zero): identity theft l=1 {cp(it + ' | l=1')}, l=0 {cp(it + ' | l=0')}; corporate identity theft l=1 "
        f"{cp(cit + ' | l=1')}, l=0 {cp(cit + ' | l=0')}; MLM l=1 {cp(mlm + ' | l=1')}, l=0 {cp(mlm + ' | l=0')}.",
        f"Between types the intervals are wide: {n_excl_f} of {len(between_f)} between-type contrasts at FPR 1% and "
        f"{n_excl_d} of {len(between_d)} at the default threshold exclude zero (identity theft minus corporate identity "
        f"theft among exposed items {cn('l=1: identity theft minus corporate identity theft | fpr1')} at FPR 1%), no "
        "multiplicity correction is applied, and type is confounded with cluster size. No type effect on the "
        "sensitivity is established.",
        f"Metadata profiles differ sharply: empty company_profile {pct(d[it]['empty_company_profile']['share'])} / "
        f"{pct(d[cit]['empty_company_profile']['share'])} / {pct(d[mlm]['empty_company_profile']['share'])} "
        f"(identity theft / corporate identity theft / MLM) against {pct(d['legitimate']['empty_company_profile']['share'])} "
        "for legitimate rows.",
        "For C3 these labels are not an evidence-presence label (section 7): they can describe how fraud schemes relate "
        "to exposure and recall, not test the evidence x near-duplicate interaction.",
    ]


def main() -> None:
    prov = C.read_json(C.RESULTS_DIR / "naude_provenance.json")
    mp = C.read_json(C.RESULTS_DIR / "naude_mapping.json")
    te = C.read_json(C.ARTIFACTS_DIR / "naude" / "types_exposure.json")
    cav = caveats(prov, mp, te)
    p = mp["primary"]
    val = mp["validation"]
    rel = mp["naude_release"]
    payload = {
        "label": "EXPLORATORY",
        "source": {"doi": prov["source"]["doi"], "repository": prov["source"]["repository"],
                   "commit": prov["source"]["pinned_commit"], "csv_sha256": prov["csv"]["sha256"],
                   "csv_bytes": prov["csv"]["bytes"], "licence_file_present": prov["licence_file_present"],
                   "csv_added": prov["files_at_pinned_commit"][prov["csv"]["name"]]["added_in_commit"]},
        "mapping_audit": {"rule": mp["rule"], "primary": p, "threshold_sweep": mp["threshold_sweep"],
                          "validation": val, "naude_release": rel},
        "types_exposure": te,
        "c3_scope": C3_SCOPE,
        "caveats": cav,
    }
    out_json = C.RESULTS_DIR / "naude_types.json"
    C.write_json(out_json, payload)

    L = []
    w = L.append
    w("# Naude et al. (2023) fraud types on EMSCAD: mapping audit and type x exposure analysis")
    w("")
    w("**EXPLORATORY.** Task R5 of Phase 0 (gate G0). Linear models only; no transformer, no annotation, no paid "
      "service. Every number below is produced by `src/30_fetch_naude.py` to `src/33_naude_report.py` "
      "(machine-readable copy: `results/naude_types.json`; full mapping audit: `results/naude_mapping.json`).")
    w("")
    w("Vocabulary: *lexical similarity cluster* = connected component of word 1-2 gram TF-IDF cosine >= 0.8 pairs; "
      "*exposure* l = a test fraud item has a FULL-training neighbour with cosine >= 0.8; *sensitivity to "
      "near-duplicate removal* = recall(CONTROL) - recall(PURGED). None of these is a statement about memorisation "
      "or causation.")
    w("")
    w("## Summary (exploratory)")
    w("")
    for item in findings(mp, te):
        w(f"- {item}")
    w("")
    w("## 1. Source")
    w("")
    w(f"- Article: Naude, Adebayo & Nanda (2023), AI & Society, doi:{prov['source']['doi']} (CC BY).")
    w(f"- Repository: {prov['source']['repository']} at commit `{prov['source']['pinned_commit']}`.")
    w(f"- `{prov['csv']['name']}`: {prov['csv']['bytes']:,} bytes, sha256 `{prov['csv']['sha256']}`, "
      f"{prov['csv']['rows']:,} rows; type counts {prov['csv']['type_counts']} (0 = legitimate, 1 = identity theft, "
      "2 = corporate identity theft, 3 = multi-level marketing); no `job_id`, no `location` column.")
    w(f"- Licence file present: **{prov['licence_file_present']}**. The CSV is kept in `data/naude/` (git-ignored); "
      "nothing row-level is committed.")
    w(f"- File history: CSV added {payload['source']['csv_added'].split()[-1]}, `main.py` added "
      f"{prov['files_at_pinned_commit']['main.py']['added_in_commit'].split()[-1]}.")
    w("")
    w("## 2. Mapping audit (step 31)")
    w("")
    w("Rule: title + company_profile + description + requirements + benefits; placeholders deleted on both sides "
      "(EMSCAD `#URL_..#`, `#EMAIL_..#`, `#PHONE_..#`; release `#URL_MASKED#`, `NAME_MASKED`); digits and the "
      "HTML-entity words amp/nbsp/quot/lt/gt/apos dropped; tokens = lower-case a-z runs; score = Jaccard of token "
      "sets. Release rows with identical token sequences form one text group "
      f"({rel['text_groups']:,} groups: {rel['fraud_groups']} fraudulent, {rel['legit_groups']} legitimate). An "
      f"EMSCAD fraud row is matched if its best score against a fraudulent group is >= {p['threshold']} and takes "
      "that group's type; a tie between types gives *conflict* (no type); another type within 0.05 of the best "
      "gives *near* (type kept, flagged).")
    w("")
    w(f"Primary threshold {p['threshold']} (chosen from these diagnostics alone, before any step-32 result "
      "existed; a previous agent's 0.7 is kept as sensitivity):")
    w("")
    w("| Threshold | matched | near | conflict | unmatched | typed | identity theft | corporate identity theft | MLM | legit rows >= T vs release fraud | of which EMSCAD cross-label near-dup | unexplained |")
    w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for T, s in mp["threshold_sweep"].items():
        st = s["status"]
        tc = s["type_counts"]
        w(f"| {T}{' (primary)' if float(T) == p['threshold'] else ''} | {st['matched']} | {st['near']} | "
          f"{st['conflict']} | {st['unmatched']} | {s['typed_rows']} | {tc['identity theft']} | "
          f"{tc['corporate identity theft']} | {tc['multi-level marketing']} | "
          f"{s['legit_rows_reaching_T_vs_naude_fraud']} | {s['of_which_emscad_cross_label_near_duplicate']} | "
          f"{s['of_which_unexplained']} |")
    w("")
    w("'Unexplained' = a legitimate EMSCAD row reaching T against a release fraud group although no EMSCAD fraud row "
      "is that close to it and no release legitimate group is closer: a potential false match.")
    w("")
    w(f"At the primary threshold: {p['fraud_rows']} EMSCAD fraud rows; {p['matched_any_status']} matched "
      f"({p['status']['matched']} clean, {p['status']['near']} near, {p['status']['conflict']} conflict); "
      f"{p['unmatched_job_ids']} unmatched job_ids; {p['typed_rows']} typed. Conflict rows tie between types "
      f"{p['conflict_rows_tied_types']}. Fraud rows whose best release group overall is a legitimate group: "
      f"{p['fraud_rows_whose_best_naude_group_overall_is_legit']} ({p['matched_fraud_rows_whose_best_naude_group_overall_is_legit']} "
      f"of them among the matched rows). EMSCAD exact-duplicate groups among typed rows: "
      f"{p['emscad_exact_duplicate_groups_typed']}, of which with two types: "
      f"{p['emscad_exact_duplicate_groups_with_two_types']}.")
    w("")
    w("Validation:")
    w("")
    lg, fg = val["naude_legit_groups"], val["naude_fraud_groups"]
    w(f"- Every release legitimate group's closest EMSCAD row is legitimate ({lg['closest_emscad_row_is_legit']}/"
      f"{lg['naude_legit_groups']}); every release fraud group's closest EMSCAD row is fraudulent "
      f"({fg['closest_emscad_row_is_fraud']}/{fg['naude_fraud_groups']}). Release fraud groups with no EMSCAD row "
      f"assigned at the primary threshold: {fg['groups_with_no_emscad_fraud_row_assigned_at_T']}; each has an EMSCAD "
      "fraud row at Jaccard >= "
      f"{fg['unassigned_groups_best_jaccard_to_an_emscad_fraud_row_min_median'][0]:.3f} (median "
      f"{fg['unassigned_groups_best_jaccard_to_an_emscad_fraud_row_min_median'][1]:.3f}) that scored at least as high "
      f"against another group; that row got the same type in "
      f"{fg['unassigned_groups_whose_closest_emscad_row_got_the_same_type']} cases and no type (conflict) in "
      f"{fg['unassigned_groups_whose_closest_emscad_row_got_no_type']}.")
    meta = val["metadata_agreement_matched_pairs"]
    w("- Metadata agreement of matched pairs (not used by the rule): " + "; ".join(
        f"{k} {pct(v['share'])}" for k, v in meta.items()) + ".")
    dist = val["metadata_fields_agreeing_of_8_distribution"]
    w(f"  Pairs agreeing on all 8 non-anonymised fields: {dist['8']}; on 7: {dist['7']}; on <= 6: "
      f"{sum(v for k, v in dist.items() if int(k) <= 6)}.")
    w("- Title Jaccard of matched pairs by score band: " + "; ".join(
        f"{b}: {v['pairs']} pairs, {v['title_jaccard_below_0_5']} with title Jaccard < 0.5"
        for b, v in val["title_jaccard_by_score_band"].items()) + ".")
    w("- Multiplicity (release rows of a text group vs EMSCAD rows assigned to it): " + "; ".join(
        f"{k}: {v['naude_rows']} release rows, {v['emscad_rows_assigned']} EMSCAD rows assigned, "
        f"{v['groups_where_assigned_equals_naude_multiplicity']}/{v['naude_single_type_groups']} groups equal"
        for k, v in val["multiplicity"].items()) + ". For the non-upsampled types 1 and 2 the totals agree.")
    w(f"- The release's `in_balanced_dataset` flag by type: {rel['in_balanced_dataset_by_type']} (meaning not "
      "documented).")
    w("")
    te_c = te["c_recall_type_x_exposure"]
    w("## 3. (a) Types across lexical similarity clusters (0.8)")
    w("")
    w("| Type | rows | clusters | rows/cluster | rows in clusters of size 1 / 2-4 / 5-19 / >=20 | largest cluster (rows of type) | rows whose cluster has a legit row |")
    w("| --- | ---: | ---: | ---: | --- | ---: | ---: |")
    for k in TYPE_ORDER + ["all fraud"]:
        r = te["a_clusters"]["by_type"][k]
        b = r["rows_by_cluster_size"]
        w(f"| {k} | {r['rows']} | {r['clusters']} | {r['rows_per_cluster_mean']:.2f} | "
          f"{b['1-1']} / {b['2-4']} / {b['5-19']} / {b['>=20']} | {r['largest_cluster_rows_of_this_type']} | "
          f"{r['rows_in_clusters_with_a_legit_row']} |")
    pu = te["a_clusters"]["purity"]
    w("")
    w(f"Type purity: {pu['clusters_with_2plus_typed_rows']} clusters hold two or more typed fraud rows; "
      f"{pu['pure_clusters']} are pure, {pu['mixed_type_clusters']} mix types "
      f"({pu['typed_rows_in_mixed_type_clusters']} of {pu['typed_rows_in_2plus_clusters']} typed rows in such "
      f"clusters; share of those rows in pure clusters {pct(pu['share_of_typed_rows_in_2plus_clusters_whose_cluster_is_pure'])}). "
      "Mixed clusters (size, typed rows by type): " + "; ".join(
          f"{m['cluster_size']}: {m['typed_rows_by_type']}" for m in pu["mixed_cluster_compositions"][:10]) + ".")
    w("")
    w("## 4. (b) Near-duplicate structure by type")
    w("")
    w("Share of rows with the property; 95% cluster-bootstrap interval in brackets (resampling the 0.8 clusters of "
      "the group's rows, 2,000 resamples).")
    w("")
    flags_b = [("another_fraud_row_ge_0_8", "another fraud row >= 0.8"), ("legit_neighbour_ge_0_8", "legit neighbour >= 0.8"),
               ("exact_duplicate_any_row", "exact duplicate (any row)"), ("exact_duplicate_of_a_fraud_row", "exact duplicate of a fraud row")]
    w("| Group | n | clusters | " + " | ".join(lbl for _, lbl in flags_b) + " |")
    w("| --- | ---: | ---: | " + " | ".join("---" for _ in flags_b) + " |")
    for k in TYPE_ORDER + ["all fraud", "legitimate"]:
        r = te["b_near_duplicate_structure"][k]
        w(f"| {k} | {r['n']} | {r['clusters']} | " + " | ".join(
            f"{r[f]['count']} ({pct(r[f]['share'])}) {ci(r[f]['ci95_cluster'])}" for f, _ in flags_b) + " |")
    w("")
    w("## 5. (c) Detector recall by type x exposure (30 partitions, pooled)")
    w("")
    d = te["design"]
    w(f"Design: {d['split']}, seeds {d['partitions'][0]}-{d['partitions'][-1]}; model {d['model']}; FULL / PURGED / "
      "CONTROL as defined in the vocabulary above (CONTROL removes the same number of fraud and legitimate training "
      "rows as PURGED, at random). l = exposure. Recall pooled over partitions (hits / observations; an observation "
      "is one test fraud item in one partition). Intervals: 95% cluster bootstrap "
      f"({te_c['bootstrap']['clusters']} clusters, {te_c['bootstrap']['resamples']} resamples). "
      f"Observations {te_c['fraud_test_observations']:,} from {te_c['distinct_fraud_items']} distinct fraud postings "
      f"(each in {te_c['mean_partitions_per_item']:.1f} partitions on average).")
    w("")
    for th, label in (("fpr1", "FPR 1% (threshold from the test legitimate scores)"), ("default", "default threshold (score > 0)")):
        w(f"### Recall at {label}")
        w("")
        w("| Type | l | obs | items | clusters | FULL | PURGED | CONTROL | CONTROL - PURGED (pp) | FULL - PURGED (pp) |")
        w("| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |")
        rows = [(k, e, te_c["cells"][f"{k} | l={e}"]) for k in TYPE_ORDER for e in (0, 1)]
        rows += [(k.split(" | ")[0], k.split(" | ")[1].replace("l=", "") if "l=" in k else "all", v)
                 for k, v in te_c["margins"].items()]
        for k, e, r in rows:
            if not r["obs"]:
                w(f"| {k} | {e} | 0 | 0 | 0 | - | - | - | - | - |")
                continue
            w(f"| {k} | {e} | {r['obs']} | {r['items']} | {r['clusters']} | "
              + " | ".join(f"{pct(r[f'{c}_{th}']['recall'])} {ci(r[f'{c}_{th}']['ci95_cluster'])}" for c in ("FULL", "PURGED", "CONTROL"))
              + f" | {pp(r[f'CONTROL_minus_PURGED_{th}']['diff'])} {ci_pp(r[f'CONTROL_minus_PURGED_{th}']['ci95_cluster'])}"
              + f" | {pp(r[f'FULL_minus_PURGED_{th}']['diff'])} {ci_pp(r[f'FULL_minus_PURGED_{th}']['ci95_cluster'])} |")
        w("")
    w("### Contrasts of the sensitivity to near-duplicate removal (CONTROL - PURGED recall)")
    w("")
    w("Difference of the CONTROL - PURGED recall difference between two sets of cells, in percentage points; joint "
      "cluster bootstrap (the same resampled clusters for both sets). No multiplicity correction; exploratory.")
    w("")
    w("| Contrast | threshold | difference (pp) | 95% cluster-bootstrap interval | share of resamples > 0 |")
    w("| --- | --- | ---: | --- | ---: |")
    for key, r in te_c["contrasts_of_sensitivity"].items():
        name, th = key.split(" | ")
        w(f"| {name} | {'FPR 1%' if th == 'fpr1' else 'default'} | {pp(r['diff_of_sensitivity'])} | "
          f"{ci_pp(r['ci95_cluster'])} | {r['share_of_resamples_above_0']:.3f} |")
    w("")
    med = {k: te_c["cells"][f"{k} | l=1"]["median_cluster_size_of_obs"] for k in TYPE_ORDER[:3]}
    w("Type and cluster size are confounded among exposed items: the median size of the lexical similarity cluster "
      "of an exposed test observation is " + ", ".join(f"{v:g} for {k}" for k, v in med.items()) + ". A difference "
      "between types can therefore reflect the size of the near-duplicate groups rather than the fraud scheme.")
    w("")
    w("### Sensitivity: type mapping at threshold 0.7 (recall at FPR 1%)")
    w("")
    w("| Type | l | obs | FULL | PURGED | CONTROL | CONTROL - PURGED (pp) |")
    w("| --- | ---: | ---: | --- | --- | --- | --- |")
    for key, r in te_c["sensitivity_T0.7"].items():
        k, e = key.split(" | ")
        if not r["obs"]:
            continue
        w(f"| {k} | {e.replace('l=', '')} | {r['obs']} | " + " | ".join(
            f"{pct(r[f'{c}_fpr1']['recall'])} {ci(r[f'{c}_fpr1']['ci95_cluster'])}" for c in ("FULL", "PURGED", "CONTROL"))
          + f" | {pp(r['CONTROL_minus_PURGED_fpr1']['diff'])} {ci_pp(r['CONTROL_minus_PURGED_fpr1']['ci95_cluster'])} |")
    w("")
    w("### Exposure to a FRAUD training neighbour only (lf; recall at FPR 1%)")
    w("")
    w("| Type | lf | obs | FULL | PURGED | CONTROL | CONTROL - PURGED (pp) |")
    w("| --- | ---: | ---: | --- | --- | --- | --- |")
    for key, r in te_c["exposure_to_fraud_neighbour"].items():
        k, e = key.split(" | ")
        if not r["obs"]:
            continue
        w(f"| {k} | {e.replace('lf=', '')} | {r['obs']} | " + " | ".join(
            f"{pct(r[f'{c}_fpr1']['recall'])} {ci(r[f'{c}_fpr1']['ci95_cluster'])}" for c in ("FULL", "PURGED", "CONTROL"))
          + f" | {pp(r['CONTROL_minus_PURGED_fpr1']['diff'])} {ci_pp(r['CONTROL_minus_PURGED_fpr1']['ci95_cluster'])} |")
    w("")
    w("### Per-condition summary over the 30 partitions (mean +/- sd)")
    w("")
    w("| Condition | training rows | training fraud | AP | recall (default) | recall (FPR 1%) | FPR (default) |")
    w("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for c, s in te_c["per_condition_over_partitions"].items():
        w(f"| {c} | {s['n_train']['mean']:.0f} | {s['n_train_fraud']['mean']:.0f} | {s['ap']['mean']:.3f} +/- {s['ap']['sd']:.3f} | "
          f"{s['recall_default']['mean']:.3f} +/- {s['recall_default']['sd']:.3f} | "
          f"{s['recall_fpr1']['mean']:.3f} +/- {s['recall_fpr1']['sd']:.3f} | {s['fpr_default']['mean']:.4f} |")
    w("")
    xc = te_c["cross_check_r2_m1"]
    parts = []
    for k, v in xc.items():
        diff = "n/a" if v["max_abs_ap_diff"] is None else f"{v['max_abs_ap_diff']:.1e}"
        parts.append(f"{k}: {v['partitions_compared']} partitions compared, max |AP difference| {diff}, "
                     f"same training size in {v['same_n_train']}")
    w("Cross-check with task R2 (same partitions and model, computed independently there): " + "; ".join(parts)
      + ". CONTROL draws differ from R2's by design (different seed).")
    w("")
    w("## 6. (d) Metadata profile by type")
    w("")
    flags_d = [("empty_company_profile", "empty company_profile"), ("no_company_logo", "no logo"),
               ("salary_range_present", "salary present"), ("telecommuting", "telecommuting"),
               ("no_screening_questions", "no screening questions")]
    w("| Group | n | " + " | ".join(lbl for _, lbl in flags_d) + " |")
    w("| --- | ---: | " + " | ".join("---" for _ in flags_d) + " |")
    for k in TYPE_ORDER + ["all fraud", "legitimate"]:
        r = te["d_metadata"][k]
        w(f"| {k} | {r['n']} | " + " | ".join(f"{pct(r[f]['share'])} {ci(r[f]['ci95_cluster'])}" for f, _ in flags_d) + " |")
    w("")
    w("## 7. What this can and cannot say about C3")
    w("")
    for item in C3_SCOPE:
        w(f"- {item}")
    w("")
    w("## 8. Caveats")
    w("")
    for i, item in enumerate(cav, 1):
        w(f"{i}. {item}")
    w("")
    w("## 9. How to rerun")
    w("")
    w("```bash")
    w("cd research/phase0")
    w("python src/30_fetch_naude.py        # clone at the pinned commit into data/naude/, verify sha256")
    w("python src/31_map_naude.py          # mapping + audit -> results/naude_mapping.json, artifacts/naude/mapping.npz")
    w("python src/32_types_exposure.py     # 90 linear fits, resumes from artifacts/naude/runs/ (about 30 min, 1 process)")
    w("python src/33_naude_report.py       # -> results/naude_types.json, results/naude_types.md")
    w("```")
    w("")
    out_md = C.RESULTS_DIR / "naude_types.md"
    out_md.write_text("\n".join(L), encoding="utf-8")
    for path in (out_json, out_md):
        if path.stat().st_size > 400_000:
            raise RuntimeError(f"{path} exceeds 400 KB")
    print(f"wrote {out_json} and {out_md}")


if __name__ == "__main__":
    main()
