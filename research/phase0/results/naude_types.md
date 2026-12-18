# Naude et al. (2023) fraud types on EMSCAD: mapping audit and type x exposure analysis

**EXPLORATORY.** Task R5 of Phase 0 (gate G0). Linear models only; no transformer, no annotation, no paid service. Every number below is produced by `src/30_fetch_naude.py` to `src/33_naude_report.py` (machine-readable copy: `results/naude_types.json`; full mapping audit: `results/naude_mapping.json`).

Vocabulary: *lexical similarity cluster* = connected component of word 1-2 gram TF-IDF cosine >= 0.8 pairs; *exposure* l = a test fraud item has a FULL-training neighbour with cosine >= 0.8; *sensitivity to near-duplicate removal* = recall(CONTROL) - recall(PURGED). None of these is a statement about memorisation or causation.

## Summary (exploratory)

- Mapping: 862 of 866 EMSCAD fraud rows match a release row at Jaccard >= 0.5; 856 get a type (556 identity theft, 234 corporate identity theft, 66 MLM), 6 tie between types, 4 are unmatched. All 50 legitimate EMSCAD rows that reach the threshold are cross-label near-duplicates inside EMSCAD itself; every release group's closest EMSCAD row has the release's label.
- Near-duplicate structure differs by type: exact duplicates among 30.8% of identity-theft rows, 7.7% of corporate-identity-theft rows and 3.0% of MLM rows; 125 identity-theft rows, and no row of the other types, sit in lexical similarity clusters of 20 or more.
- A legitimate neighbour at cosine >= 0.8 is rare for every type (1.3%, 1.3%, 0.0%). Corporate-identity-theft ads are therefore almost never (3 of 234) lexical copies of an EMSCAD legitimate posting; if they copy real postings, the originals are not in the dataset or were reworded.
- Sensitivity to near-duplicate removal (CONTROL - PURGED recall at FPR 1%) is concentrated in the exposed items (point estimates; the MLM interval reaches zero): identity theft l=1 +25.5 pp [+9.2, +44.2], l=0 -0.6 pp [-2.6, +1.3]; corporate identity theft l=1 +11.0 pp [+1.9, +23.8], l=0 +2.0 pp [+0.0, +4.3]; MLM l=1 +19.1 pp [+0.0, +47.5], l=0 +2.2 pp [+0.0, +7.3].
- Between types the intervals are wide: 0 of 6 between-type contrasts at FPR 1% and 1 of 6 at the default threshold exclude zero (identity theft minus corporate identity theft among exposed items +14.5 pp [-6.2, +36.5] at FPR 1%), no multiplicity correction is applied, and type is confounded with cluster size. No type effect on the sensitivity is established.
- Metadata profiles differ sharply: empty company_profile 82.7% / 47.0% / 18.2% (identity theft / corporate identity theft / MLM) against 16.0% for legitimate rows.
- For C3 these labels are not an evidence-presence label (section 7): they can describe how fraud schemes relate to exposure and recall, not test the evidence x near-duplicate interaction.

## 1. Source

- Article: Naude, Adebayo & Nanda (2023), AI & Society, doi:10.1007/s00146-022-01469-0 (CC BY).
- Repository: https://github.com/fjtrepo/fraudulentjobtypes.git at commit `566f4c3d7f07beb0b59507c9792f96fe86c3aca4`.
- `emscad_types_anon_upsampled_1.csv`: 7,362,269 bytes, sha256 `d63a0a3a821819943ce455249c7fe300a62ff39608468532dce59a0db3b8cf04`, 1,496 rows; type counts {'0': 556, '1': 556, '2': 234, '3': 150} (0 = legitimate, 1 = identity theft, 2 = corporate identity theft, 3 = multi-level marketing); no `job_id`, no `location` column.
- Licence file present: **False**. The CSV is kept in `data/naude/` (git-ignored); nothing row-level is committed.
- File history: CSV added 2026-07-11, `main.py` added 2021-07-29.

## 2. Mapping audit (step 31)

Rule: title + company_profile + description + requirements + benefits; placeholders deleted on both sides (EMSCAD `#URL_..#`, `#EMAIL_..#`, `#PHONE_..#`; release `#URL_MASKED#`, `NAME_MASKED`); digits and the HTML-entity words amp/nbsp/quot/lt/gt/apos dropped; tokens = lower-case a-z runs; score = Jaccard of token sets. Release rows with identical token sequences form one text group (1,233 groups: 698 fraudulent, 535 legitimate). An EMSCAD fraud row is matched if its best score against a fraudulent group is >= 0.5 and takes that group's type; a tie between types gives *conflict* (no type); another type within 0.05 of the best gives *near* (type kept, flagged).

Primary threshold 0.5 (chosen from these diagnostics alone, before any step-32 result existed; a previous agent's 0.7 is kept as sensitivity):

| Threshold | matched | near | conflict | unmatched | typed | identity theft | corporate identity theft | MLM | legit rows >= T vs release fraud | of which EMSCAD cross-label near-dup | unexplained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 (primary) | 841 | 15 | 6 | 4 | 856 | 556 | 234 | 66 | 50 | 50 | 0 |
| 0.6 | 838 | 15 | 6 | 7 | 853 | 554 | 233 | 66 | 43 | 41 | 2 |
| 0.7 | 834 | 14 | 6 | 12 | 848 | 550 | 232 | 66 | 16 | 15 | 1 |
| 0.8 | 810 | 14 | 6 | 36 | 824 | 533 | 226 | 65 | 6 | 6 | 0 |
| 0.9 | 723 | 11 | 6 | 126 | 734 | 469 | 206 | 59 | 1 | 1 | 0 |

'Unexplained' = a legitimate EMSCAD row reaching T against a release fraud group although no EMSCAD fraud row is that close to it and no release legitimate group is closer: a potential false match.

At the primary threshold: 866 EMSCAD fraud rows; 862 matched (841 clean, 15 near, 6 conflict); 4 unmatched job_ids; 856 typed. Conflict rows tie between types [[1, 2], [1, 2], [1, 2], [1, 2], [1, 3], [1, 3]]. Fraud rows whose best release group overall is a legitimate group: 3 (0 of them among the matched rows). EMSCAD exact-duplicate groups among typed rows: 39, of which with two types: 0.

Validation:

- Every release legitimate group's closest EMSCAD row is legitimate (535/535); every release fraud group's closest EMSCAD row is fraudulent (698/698). Release fraud groups with no EMSCAD row assigned at the primary threshold: 22; each has an EMSCAD fraud row at Jaccard >= 0.908 (median 0.983) that scored at least as high against another group; that row got the same type in 17 cases and no type (conflict) in 5.
- Metadata agreement of matched pairs (not used by the rule): has_company_logo 98.9%; has_questions 97.3%; employment_type 97.0%; required_experience 98.5%; required_education 98.9%; industry 98.1%; function 98.8%; department 98.5%; telecommuting 64.4%; salary_range 74.1%.
  Pairs agreeing on all 8 non-anonymised fields: 789; on 7: 35; on <= 6: 32.
- Title Jaccard of matched pairs by score band: [T,0.7): 8 pairs, 2 with title Jaccard < 0.5; [0.7,0.9): 114 pairs, 0 with title Jaccard < 0.5; >=0.9: 734 pairs, 2 with title Jaccard < 0.5.
- Multiplicity (release rows of a text group vs EMSCAD rows assigned to it): identity theft: 555 release rows, 556 EMSCAD rows assigned, 396/412 groups equal; corporate identity theft: 234 release rows, 234 EMSCAD rows assigned, 198/222 groups equal; multi-level marketing: 149 release rows, 66 EMSCAD rows assigned, 14/63 groups equal. For the non-upsampled types 1 and 2 the totals agree.
- The release's `in_balanced_dataset` flag by type: {'0': 14, '1': 382, '2': 48, '3': 32} (meaning not documented).

## 3. (a) Types across lexical similarity clusters (0.8)

| Type | rows | clusters | rows/cluster | rows in clusters of size 1 / 2-4 / 5-19 / >=20 | largest cluster (rows of type) | rows whose cluster has a legit row |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| identity theft | 556 | 310 | 1.79 | 236 / 111 / 84 / 125 | 22 | 7 |
| corporate identity theft | 234 | 174 | 1.34 | 115 / 105 / 14 / 0 | 6 | 3 |
| multi-level marketing | 66 | 52 | 1.27 | 33 / 27 / 6 / 0 | 6 | 0 |
| fraud, no type | 10 | 7 | 1.43 | 4 / 6 / 0 / 0 | 2 | 0 |
| all fraud | 866 | 519 | 1.67 | 388 / 249 / 104 / 125 | 22 | 10 |

Type purity: 123 clusters hold two or more typed fraud rows; 101 are pure, 22 mix types (56 of 467 typed rows in such clusters; share of those rows in pure clusters 88.0%). Mixed clusters (size, typed rows by type): 4: {'corporate identity theft': 2, 'multi-level marketing': 2}; 4: {'identity theft': 1, 'corporate identity theft': 2, 'multi-level marketing': 1}; 4: {'identity theft': 1, 'corporate identity theft': 2, 'multi-level marketing': 1}; 4: {'corporate identity theft': 3, 'multi-level marketing': 1}; 3: {'identity theft': 1, 'corporate identity theft': 2}; 3: {'identity theft': 1, 'corporate identity theft': 2}; 3: {'corporate identity theft': 2, 'multi-level marketing': 1}; 3: {'corporate identity theft': 2, 'multi-level marketing': 1}; 2: {'corporate identity theft': 1, 'multi-level marketing': 1}; 2: {'corporate identity theft': 1, 'multi-level marketing': 1}.

## 4. (b) Near-duplicate structure by type

Share of rows with the property; 95% cluster-bootstrap interval in brackets (resampling the 0.8 clusters of the group's rows, 2,000 resamples).

| Group | n | clusters | another fraud row >= 0.8 | legit neighbour >= 0.8 | exact duplicate (any row) | exact duplicate of a fraud row |
| --- | ---: | ---: | --- | --- | --- | --- |
| identity theft | 556 | 310 | 315 (56.7%) [45.3, 65.5] | 7 (1.3%) [0.2, 2.8] | 171 (30.8%) [17.7, 42.7] | 171 (30.8%) [17.7, 42.7] |
| corporate identity theft | 234 | 174 | 118 (50.4%) [42.5, 58.3] | 3 (1.3%) [0.0, 3.4] | 18 (7.7%) [2.5, 13.6] | 18 (7.7%) [2.5, 13.6] |
| multi-level marketing | 66 | 52 | 33 (50.0%) [32.8, 64.2] | 0 (0.0%) [0.0, 0.0] | 2 (3.0%) [0.0, 9.4] | 2 (3.0%) [0.0, 9.4] |
| fraud, no type | 10 | 7 | 6 (60.0%) [25.0, 83.3] | 0 (0.0%) [0.0, 0.0] | 2 (20.0%) [0.0, 54.5] | 2 (20.0%) [0.0, 54.5] |
| all fraud | 866 | 519 | 472 (54.5%) [47.1, 61.2] | 10 (1.2%) [0.3, 2.2] | 193 (22.3%) [13.7, 30.8] | 193 (22.3%) [13.7, 30.8] |
| legitimate | 17014 | 10732 | 29 (0.2%) [0.0, 0.4] | 7737 (45.5%) [42.2, 48.2] | 2562 (15.1%) [11.2, 20.2] | 0 (0.0%) [0.0, 0.0] |

## 5. (c) Detector recall by type x exposure (30 partitions, pooled)

Design: common.split_random 70/15/15 (stratified, row level), seeds 42-71; model TF-IDF word 1-2 gram (train rows only, min_df=2, sublinear) + LinearSVC(balanced, C=1, random_state=0); FULL / PURGED / CONTROL as defined in the vocabulary above (CONTROL removes the same number of fraud and legitimate training rows as PURGED, at random). l = exposure. Recall pooled over partitions (hits / observations; an observation is one test fraud item in one partition). Intervals: 95% cluster bootstrap (515 clusters, 2000 resamples). Observations 3,900 from 860 distinct fraud postings (each in 4.5 partitions on average).

### Recall at FPR 1% (threshold from the test legitimate scores)

| Type | l | obs | items | clusters | FULL | PURGED | CONTROL | CONTROL - PURGED (pp) | FULL - PURGED (pp) |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| identity theft | 0 | 1097 | 303 | 276 | 75.2% [69.9, 80.4] | 72.1% [66.6, 77.3] | 71.5% [66.3, 76.8] | -0.6 [-2.6, +1.3] | +3.1 [+1.7, +4.6] |
| identity theft | 1 | 1392 | 316 | 72 | 98.9% [97.6, 99.8] | 72.6% [53.7, 88.6] | 98.1% [96.3, 99.2] | +25.5 [+9.2, +44.2] | +26.4 [+10.3, +45.0] |
| corporate identity theft | 0 | 652 | 179 | 158 | 90.8% [86.1, 94.9] | 87.7% [82.6, 92.4] | 89.7% [85.0, 94.0] | +2.0 [+0.0, +4.3] | +3.1 [+1.2, +5.2] |
| corporate identity theft | 1 | 417 | 113 | 59 | 99.5% [98.3, 100.0] | 86.1% [73.5, 95.8] | 97.1% [95.0, 98.9] | +11.0 [+1.9, +23.8] | +13.4 [+3.6, +26.2] |
| multi-level marketing | 0 | 179 | 47 | 45 | 87.2% [75.8, 96.4] | 84.4% [71.9, 94.7] | 86.6% [75.3, 95.9] | +2.2 [+0.0, +7.3] | +2.8 [+0.0, +9.1] |
| multi-level marketing | 1 | 131 | 33 | 19 | 100.0% [100.0, 100.0] | 80.9% [52.5, 100.0] | 100.0% [100.0, 100.0] | +19.1 [+0.0, +47.5] | +19.1 [+0.0, +47.5] |
| fraud, no type | 0 | 14 | 6 | 6 | 35.7% [0.0, 100.0] | 35.7% [0.0, 100.0] | 35.7% [0.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| fraud, no type | 1 | 18 | 6 | 3 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| identity theft | all | 2489 | 552 | 306 | 88.5% [84.4, 91.6] | 72.4% [61.3, 81.8] | 86.3% [81.8, 89.8] | +14.0 [+4.4, +25.0] | +16.1 [+6.7, +26.9] |
| corporate identity theft | all | 1069 | 232 | 174 | 94.2% [91.2, 96.8] | 87.1% [80.9, 92.5] | 92.6% [89.4, 95.3] | +5.5 [+1.3, +11.3] | +7.1 [+2.8, +12.8] |
| multi-level marketing | all | 310 | 66 | 52 | 92.6% [85.1, 98.0] | 82.9% [67.6, 94.9] | 92.3% [84.6, 97.6] | +9.4 [+0.0, +24.1] | +9.7 [+0.0, +24.6] |
| fraud, no type | all | 32 | 10 | 7 | 71.9% [17.8, 100.0] | 71.9% [17.8, 100.0] | 71.9% [17.8, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| all fraud | 0 | 1942 | 535 | 476 | 81.3% [77.7, 84.8] | 78.2% [74.4, 82.0] | 78.7% [75.0, 82.3] | +0.5 [-0.8, +1.9] | +3.0 [+2.0, +4.2] |
| all fraud | 1 | 1958 | 468 | 130 | 99.1% [98.2, 99.8] | 76.3% [62.2, 87.9] | 98.0% [96.7, 99.0] | +21.8 [+9.9, +36.0] | +22.9 [+11.2, +37.0] |
| all fraud | all | 3900 | 860 | 515 | 90.2% [87.6, 92.4] | 77.2% [69.8, 83.8] | 88.4% [85.7, 90.8] | +11.2 [+4.9, +18.6] | +13.0 [+6.8, +20.4] |

### Recall at default threshold (score > 0)

| Type | l | obs | items | clusters | FULL | PURGED | CONTROL | CONTROL - PURGED (pp) | FULL - PURGED (pp) |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| identity theft | 0 | 1097 | 303 | 276 | 50.1% [44.1, 56.1] | 49.0% [42.7, 54.9] | 45.2% [39.5, 50.9] | -3.7 [-5.5, -2.2] | +1.2 [+0.1, +2.3] |
| identity theft | 1 | 1392 | 316 | 72 | 98.6% [96.6, 99.8] | 56.8% [36.9, 73.4] | 96.4% [93.0, 98.4] | +39.7 [+22.4, +59.1] | +41.8 [+25.0, +61.6] |
| corporate identity theft | 0 | 652 | 179 | 158 | 73.5% [66.1, 80.5] | 71.3% [63.7, 78.9] | 69.6% [62.1, 77.0] | -1.7 [-3.7, +0.3] | +2.1 [+0.6, +4.0] |
| corporate identity theft | 1 | 417 | 113 | 59 | 99.0% [97.6, 100.0] | 74.6% [61.9, 87.2] | 95.7% [93.4, 97.8] | +21.1 [+8.8, +34.2] | +24.5 [+11.8, +37.4] |
| multi-level marketing | 0 | 179 | 47 | 45 | 82.7% [69.4, 94.1] | 82.7% [69.4, 94.1] | 81.6% [68.3, 93.3] | -1.1 [-3.8, +0.0] | +0.0 [+0.0, +0.0] |
| multi-level marketing | 1 | 131 | 33 | 19 | 100.0% [100.0, 100.0] | 70.2% [41.2, 100.0] | 98.5% [95.3, 100.0] | +28.2 [+0.0, +56.3] | +29.8 [+0.0, +58.8] |
| fraud, no type | 0 | 14 | 6 | 6 | 35.7% [0.0, 100.0] | 35.7% [0.0, 100.0] | 35.7% [0.0, 100.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| fraud, no type | 1 | 18 | 6 | 3 | 100.0% [100.0, 100.0] | 77.8% [33.3, 100.0] | 100.0% [100.0, 100.0] | +22.2 [+0.0, +66.7] | +22.2 [+0.0, +66.7] |
| identity theft | all | 2489 | 552 | 306 | 77.2% [70.3, 82.6] | 53.3% [42.5, 63.1] | 73.8% [66.2, 79.9] | +20.5 [+10.1, +31.4] | +23.9 [+13.6, +34.5] |
| corporate identity theft | all | 1069 | 232 | 174 | 83.4% [78.1, 88.2] | 72.6% [65.6, 79.5] | 79.8% [74.2, 85.0] | +7.2 [+1.9, +14.1] | +10.9 [+5.6, +17.4] |
| multi-level marketing | all | 310 | 66 | 52 | 90.0% [81.2, 96.9] | 77.4% [60.3, 92.7] | 88.7% [79.9, 95.8] | +11.3 [-1.5, +28.0] | +12.6 [+0.0, +29.8] |
| fraud, no type | all | 32 | 10 | 7 | 71.9% [17.8, 100.0] | 59.4% [12.0, 95.0] | 71.9% [17.8, 100.0] | +12.5 [+0.0, +35.6] | +12.5 [+0.0, +35.6] |
| all fraud | 0 | 1942 | 535 | 476 | 60.9% [56.3, 65.3] | 59.5% [55.0, 63.8] | 56.7% [52.1, 61.1] | -2.8 [-3.9, -1.7] | +1.4 [+0.6, +2.3] |
| all fraud | 1 | 1958 | 468 | 130 | 98.8% [97.6, 99.7] | 61.6% [48.1, 74.0] | 96.4% [94.2, 98.0] | +34.8 [+22.2, +48.5] | +37.1 [+24.6, +51.0] |
| all fraud | all | 3900 | 860 | 515 | 79.9% [75.6, 83.5] | 60.6% [53.1, 67.4] | 76.6% [71.9, 80.7] | +16.1 [+9.1, +23.7] | +19.3 [+12.5, +26.7] |

### Contrasts of the sensitivity to near-duplicate removal (CONTROL - PURGED recall)

Difference of the CONTROL - PURGED recall difference between two sets of cells, in percentage points; joint cluster bootstrap (the same resampled clusters for both sets). No multiplicity correction; exploratory.

| Contrast | threshold | difference (pp) | 95% cluster-bootstrap interval | share of resamples > 0 |
| --- | --- | ---: | --- | ---: |
| identity theft: l=1 minus l=0 | FPR 1% | +26.1 | [+9.8, +45.1] | 1.000 |
| corporate identity theft: l=1 minus l=0 | FPR 1% | +9.0 | [+0.5, +22.0] | 0.987 |
| multi-level marketing: l=1 minus l=0 | FPR 1% | +16.8 | [-4.5, +44.8] | 0.776 |
| all fraud: l=1 minus l=0 | FPR 1% | +21.2 | [+9.2, +35.2] | 1.000 |
| l=1: identity theft minus corporate identity theft | FPR 1% | +14.5 | [-6.2, +36.5] | 0.913 |
| all: identity theft minus corporate identity theft | FPR 1% | +8.5 | [-2.6, +20.8] | 0.928 |
| l=1: identity theft minus multi-level marketing | FPR 1% | +6.4 | [-26.9, +37.8] | 0.663 |
| all: identity theft minus multi-level marketing | FPR 1% | +4.6 | [-13.5, +20.1] | 0.718 |
| l=1: corporate identity theft minus multi-level marketing | FPR 1% | -8.1 | [-38.7, +19.4] | 0.382 |
| all: corporate identity theft minus multi-level marketing | FPR 1% | -3.8 | [-19.4, +8.2] | 0.347 |
| identity theft: l=1 minus l=0 | default | +43.4 | [+26.4, +63.2] | 1.000 |
| corporate identity theft: l=1 minus l=0 | default | +22.8 | [+10.0, +35.8] | 1.000 |
| multi-level marketing: l=1 minus l=0 | default | +29.4 | [+0.0, +57.7] | 0.949 |
| all fraud: l=1 minus l=0 | default | +37.6 | [+24.9, +51.4] | 1.000 |
| l=1: identity theft minus corporate identity theft | default | +18.6 | [-2.6, +41.4] | 0.953 |
| all: identity theft minus corporate identity theft | default | +13.3 | [+1.1, +25.8] | 0.986 |
| l=1: identity theft minus multi-level marketing | default | +11.4 | [-23.8, +48.5] | 0.754 |
| all: identity theft minus multi-level marketing | default | +9.2 | [-11.1, +27.2] | 0.839 |
| l=1: corporate identity theft minus multi-level marketing | default | -7.1 | [-38.3, +27.4] | 0.372 |
| all: corporate identity theft minus multi-level marketing | default | -4.1 | [-22.1, +11.1] | 0.343 |

Type and cluster size are confounded among exposed items: the median size of the lexical similarity cluster of an exposed test observation is 11 for identity theft, 2 for corporate identity theft, 3 for multi-level marketing. A difference between types can therefore reflect the size of the near-duplicate groups rather than the fraud scheme.

### Sensitivity: type mapping at threshold 0.7 (recall at FPR 1%)

| Type | l | obs | FULL | PURGED | CONTROL | CONTROL - PURGED (pp) |
| --- | ---: | ---: | --- | --- | --- | --- |
| identity theft | 0 | 1084 | 75.1% [69.7, 80.3] | 72.0% [66.4, 77.4] | 71.3% [66.1, 76.6] | -0.6 [-2.6, +1.3] |
| identity theft | 1 | 1389 | 98.9% [97.6, 99.8] | 72.5% [53.6, 88.6] | 98.1% [96.2, 99.2] | +25.6 [+9.2, +44.4] |
| corporate identity theft | 0 | 643 | 90.7% [85.8, 94.9] | 87.6% [82.3, 92.3] | 89.6% [84.7, 93.9] | +2.0 [+0.0, +4.4] |
| corporate identity theft | 1 | 414 | 99.5% [98.3, 100.0] | 86.0% [73.2, 95.8] | 97.1% [94.9, 98.9] | +11.1 [+1.9, +24.0] |
| multi-level marketing | 0 | 179 | 87.2% [75.8, 96.4] | 84.4% [71.9, 94.7] | 86.6% [75.3, 95.9] | +2.2 [+0.0, +7.3] |
| multi-level marketing | 1 | 131 | 100.0% [100.0, 100.0] | 80.9% [52.5, 100.0] | 100.0% [100.0, 100.0] | +19.1 [+0.0, +47.5] |
| fraud, no type | 0 | 36 | 69.4% [33.3, 96.2] | 69.4% [33.3, 96.2] | 69.4% [33.3, 96.2] | +0.0 [+0.0, +0.0] |
| fraud, no type | 1 | 24 | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | +0.0 [+0.0, +0.0] |

### Exposure to a FRAUD training neighbour only (lf; recall at FPR 1%)

| Type | lf | obs | FULL | PURGED | CONTROL | CONTROL - PURGED (pp) |
| --- | ---: | ---: | --- | --- | --- | --- |
| identity theft | 0 | 1126 | 74.5% [69.3, 80.0] | 71.8% [66.4, 77.2] | 71.0% [65.8, 76.3] | -0.9 [-2.8, +1.1] |
| identity theft | 1 | 1363 | 100.0% [100.0, 100.0] | 72.8% [53.8, 89.3] | 99.0% [98.0, 99.7] | +26.3 [+9.7, +45.5] |
| corporate identity theft | 0 | 654 | 90.5% [85.9, 94.6] | 87.5% [82.3, 92.1] | 89.4% [84.8, 93.7] | +2.0 [+0.0, +4.3] |
| corporate identity theft | 1 | 415 | 100.0% [100.0, 100.0] | 86.5% [73.7, 96.4] | 97.6% [95.7, 99.1] | +11.1 [+1.9, +23.9] |
| multi-level marketing | 0 | 179 | 87.2% [75.8, 96.4] | 84.4% [71.9, 94.7] | 86.6% [75.3, 95.9] | +2.2 [+0.0, +7.3] |
| multi-level marketing | 1 | 131 | 100.0% [100.0, 100.0] | 80.9% [52.5, 100.0] | 100.0% [100.0, 100.0] | +19.1 [+0.0, +47.5] |

### Per-condition summary over the 30 partitions (mean +/- sd)

| Condition | training rows | training fraud | AP | recall (default) | recall (FPR 1%) | FPR (default) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FULL | 12516 | 606 | 0.941 +/- 0.014 | 0.799 +/- 0.030 | 0.902 +/- 0.023 | 0.0013 |
| PURGED | 9450 | 442 | 0.853 +/- 0.023 | 0.606 +/- 0.036 | 0.772 +/- 0.037 | 0.0015 |
| CONTROL | 9450 | 442 | 0.931 +/- 0.014 | 0.766 +/- 0.033 | 0.884 +/- 0.023 | 0.0012 |

Cross-check with task R2 (same partitions and model, computed independently there): FULL: 30 partitions compared, max |AP difference| 0.0e+00, same training size in 30; PURGED: 30 partitions compared, max |AP difference| 0.0e+00, same training size in 30. CONTROL draws differ from R2's by design (different seed).

## 6. (d) Metadata profile by type

| Group | n | empty company_profile | no logo | salary present | telecommuting | no screening questions |
| --- | ---: | --- | --- | --- | --- | --- |
| identity theft | 556 | 82.7% [74.4, 89.1] | 80.8% [72.2, 87.4] | 28.1% [20.8, 36.7] | 11.0% [5.0, 19.5] | 79.9% [72.1, 85.6] |
| corporate identity theft | 234 | 47.0% [39.4, 55.0] | 50.0% [42.4, 57.9] | 23.1% [16.4, 30.0] | 0.4% [0.0, 1.4] | 63.2% [55.5, 71.4] |
| multi-level marketing | 66 | 18.2% [4.8, 34.7] | 18.2% [4.7, 34.4] | 18.2% [6.8, 31.7] | 0.0% [0.0, 0.0] | 27.3% [11.7, 43.2] |
| fraud, no type | 10 | 50.0% [25.0, 77.8] | 50.0% [25.0, 77.8] | 10.0% [0.0, 37.5] | 20.0% [0.0, 54.5] | 60.0% [20.0, 91.7] |
| all fraud | 866 | 67.8% [61.0, 73.4] | 67.3% [60.6, 73.1] | 25.8% [20.8, 31.5] | 7.4% [3.5, 12.8] | 71.1% [65.2, 76.4] |
| legitimate | 17014 | 16.0% [14.7, 17.2] | 18.1% [16.6, 19.6] | 15.5% [14.3, 16.8] | 4.1% [3.6, 4.7] | 49.8% [46.6, 52.5] |

## 7. What this can and cannot say about C3

- Naude types are human, text-based, fraud-only labels of the fraud SCHEME (identity theft, corporate identity theft, multi-level marketing). They are NOT a label of whether a posting contains human-observable textual evidence of fraud; no posting was judged for evidence presence, and legitimate postings carry no type.
- What these results can say: whether detector recall, exposure (a >= 0.8 training neighbour) and the sensitivity to near-duplicate removal (CONTROL minus PURGED recall) differ between the three schemes on EMSCAD.
- What they cannot say: anything about the C3 cell structure (evidence present/absent x near-duplicate present/absent). Using 'corporate identity theft' as a stand-in for 'evidence absent' (because such ads imitate a real company) would be an unvalidated proxy: an ad can imitate a company and still ask for fees or personal data in its text. A C3 test needs its own evidence-presence label with measured agreement, which Phase 0 does not have.
- Nor can they estimate false positives by type or evidence (legitimate rows have no type), and the type proportions are those of EMSCAD 2012-2014 postings only.

## 8. Caveats

1. No agreement statistic: the types were assigned by people from textual criteria; the article and the repository report no inter-annotator agreement, and there is no 'none' or 'unclear' category, so every fraudulent posting was forced into one of three types.
2. Upsampling: type 3 (multi-level marketing) appears 150 times in the release, drawn with replacement from 72 postings; the mapping collapses copies into text groups and counts EMSCAD rows. 63 single-type MLM text groups exist; 66 EMSCAD rows are typed MLM at the primary threshold.
3. Four unexplained ads: EMSCAD has 866 fraudulent rows, the release types 556 + 234 + 72 = 862; 4 EMSCAD fraud rows have best Jaccard < 0.4 to every release row and get no type.
4. Anonymisation: names were replaced by NAME_MASKED, URLs by #URL_MASKED#, and some numbers and place names were deleted, so the mapping is a fuzzy match on token sets. It cannot be checked against a job_id. In the lowest score band [T,0.7) there are 8 matched pairs, 2 of them with dissimilar titles (title Jaccard < 0.5).
5. The same text carrying two types: 1 release text group(s) carry two types (types 1/3); 4 EMSCAD rows tie exactly between a type-1 and a type-2 group and 2 between type-1 and type-3 groups (identical token sets labelled differently; no type assigned); 11 pairs of near-identical (Jaccard >= 0.9) release fraud groups carry different types. This is label disagreement inside lexical similarity clusters.
6. Licence: the repository has no licence file. The CSV stays in data/naude/ (git-ignored); only code, checksums and aggregate statistics are committed, and the per-row mapping stays in artifacts/ (git-ignored). The CSV was added to the repository on 2026-07-11, after the article; that it is exactly the data used in the article cannot be verified.
7. Column anomaly: the release's 'telecommuting' column agrees with EMSCAD's telecommuting in only 64.4% of matched pairs, but with 'EMSCAD company_profile is non-empty' in 95.9%. Analyses that used that column as telecommuting would be affected; nothing here uses it.
8. Pooled partitions overlap: each fraud posting is a test item in about 4.5 of the 30 partitions. The cluster bootstrap resamples lexical similarity clusters with all their observations, which handles repeated items and near-duplicates, but it does not represent training-set variation between partitions; the intervals are descriptive. Many cells are compared and no multiplicity correction is applied.
9. Exposure and clusters use word 1-2 gram TF-IDF cosine >= 0.8: lexical overlap only; paraphrased copies are not detected. Single linkage chains, so a cluster can join postings that are not pairwise similar.
10. The FPR-1% threshold is set on the test legitimate scores of each model: a reference operating point, not a deployable threshold. The default threshold (score > 0) is the untuned LinearSVC boundary.
11. One untuned linear model family. Nothing here says how an encoder would behave, and nothing here is causal: differences between conditions are sensitivity to near-duplicate removal, not evidence of memorisation.

## 9. How to rerun

```bash
cd research/phase0
python src/30_fetch_naude.py        # clone at the pinned commit into data/naude/, verify sha256
python src/31_map_naude.py          # mapping + audit -> results/naude_mapping.json, artifacts/naude/mapping.npz
python src/32_types_exposure.py     # 90 linear fits, resumes from artifacts/naude/runs/ (about 30 min, 1 process)
python src/33_naude_report.py       # -> results/naude_types.json, results/naude_types.md
```
