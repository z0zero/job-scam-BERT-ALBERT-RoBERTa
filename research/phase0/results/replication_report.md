# R4 - independent replication and adversarial review of R2, R3 and R5

Task R4 of Phase 0 (gate G0). Written by a reviewer who did not write the R2/R3/R5 code. Scope as for the
rest of Phase 0: linear and nearest-neighbour models only, no transformer, no annotation, no paid
service, no LLM call. Date of the run: 2026-12-18, same machine as the originals (4 CPUs, 15 GB RAM, no
GPU, CPython 3.13.18, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, scikit-learn 1.10.0).

Vocabulary as in the rest of Phase 0: *lexical similarity cluster*, *sensitivity to near-duplicate
removal*, *human-observable textual evidence*. Nothing below is a statement about memorisation or about
a mechanism inside a model.

## 0. Verdict in one paragraph

The code does what the reports say, and every number re-run here came out byte-identical. No bug was
found in R2 or R5. Two bugs were found and fixed in the R3 report step (`src/29`). One changes a status
(RP39 moves from REPRODUCED to SENSITIVE). The other made step 29 crash when a network fetch failed. The
main problem is one of interpretation, not of code. The R2 primary contrast (CONTROL-R minus PURGED,
+0.076 AP) is real and robust as a *sensitivity to near-duplicate removal net of random removal*. But
an extra probe added here, NEXT-NEAREST, shows that about half of it (AP +0.034 of +0.075) also appears
when the same number of the most TEST-similar rows *below* the 0.8 threshold are removed instead. Only
about half (AP +0.041, NB 95% [+0.013, +0.069], exploratory) is specific to the near-duplicates. So
C1 as worded ("drop net of a size-matched control") measures dependence on TEST-similar training data
in general, of which near-duplicates are one part. It should not be reported as a near-duplicate effect
without a similarity-matched control.

## 1. Clean-room re-run (task A)

Copy of `research/phase0` without `data/` and `artifacts/` (and with all generated `results/` files
deleted, keeping only the hand-written `controlled_experiment_plan.md`). It was placed in
`<scratchpad>/g0/replicate2/work/research/phase0`, with `work/docs` symlinked to the repository's
`docs/` because steps 03b and 29 read the v1 records from there. Fresh downloads of all nine dataset
copies, the Naude repository (pinned commit), Mafindo, TurnBackHoax and Djinni.

**The full chain was not run end to end.** It exceeds the ~2 hour budget:

| Part | Original runtime |
| --- | --- |
| step 13 | 8,084 s for 2,177 units, 3 workers (from `artifacts/r2_run1/run_13.log`) |
| R3 steps 22-25 | about 2-2.5 h |
| step 32 | 30-45 min |
| step 90 (new) | about 1 h |
| Total | about 6 h |

Reduced settings were used instead:

| Steps | How they were run here | Wall time here |
| --- | --- | --- |
| 00, 00b, 01, 02, 03, 03b | in full (fresh download, `CLEAN` caches) | 30 s, 1 s, 162 s, 46 s, 381 s (sharing CPUs with step 90), 2 s |
| 10, 11, 12 | in full | 150 s, 82 s, 283 s |
| 13 | 233 of 2,190 units recomputed: all 56 M1 conditions of partitions 46, 55, 63 and 70 (disjoint from the authors' own rerun of 42 and 71), plus M2, M3 and M4 of partition 47. The other 1,957 unit files were then copied from the original run. | 823 s (3 workers) |
| 14, 15 | in full (14 recomputed from empty `artifacts/r2/sanity`; 15 from the units) | 26 s, 95 s |
| 20, 21, 26, 29, 30, 31, 33 | in full | 72 s, 6 s, 28 s, <5 s, 3 s, 17 s, 1 s |
| 22, 23, 24, 25 | 11 of 139 checkpoint units deleted and recomputed: 22 seed 3, 22 seed 5 draw 2, 23A seed 7, 23B seed 11, 24 I43/A43/T44, 25 p70_44/p71_47. The rest were copied. | 123 s, 103 s, 102 s, 107 s |
| 32 | 3 of 30 partitions recomputed (44, 58, 69); the rest copied | 132 s |

Results:

| Compared | Outcome |
| --- | --- |
| `data_provenance.json`, `pilot_*.json/.md`, `r2_similarity.json`, `r2_feature_check.json`, `r2_conditions.json`, `r2_sanity_runs.json`, `controlled_experiment*.{md,json,csv.gz}`, `rp20`-`rp26*.json`, `reviewer_probes.{json,md}`, `naude_*.{json,md}` | byte-identical (27 files) |
| `environment.json` | one field differs: `platform.release` 6.18.44-fc-v2771 vs -v2836 (kernel build of the container) |
| Step-12 artefacts: 2,070 arrays in the 30 partition files, both edge lists, exact groups, both cluster label files, all three count matrices | identical |
| 233 recomputed step-13 units (metric records and all four score vectors) | identical (max abs score difference 0) |
| 11 recomputed R3 checkpoint units | byte-identical |
| 3 recomputed R5 partitions, `artifacts/naude/mapping.npz`, `artifacts/naude/types_exposure.json` | identical |

One transient failure was seen. Step 26 queries the Hugging Face datasets-server `/filter` endpoint
live for RP49 (TurnBackHoax counts). It answered HTTP 503 ("the dataset index is loading") on four
attempts spread over about 20 minutes, then succeeded. The output was then identical. Before the
fix below, step 29 crashed on the failed fetch, which would abort `run_all.sh` (set -e).

No nondeterminism was observed anywhere. The 1e-6 tolerance was never needed: every compared value
was exactly equal.

## 2. Independent minimal implementation (task B): `src/90_independent_check.py`

This is my own code (170 lines). It does not import `src/`. It was written from the plan text, not from
the R2 code. What it does:

- Split protocol from the plan: `train_test_split`, 70/15/15, stratified, seeds 42 + p.
- PURGED: pool rows with full-corpus word 1-2 gram TF-IDF cosine >= float32(0.8) to any TEST row,
  computed by its own dense pool x TEST product.
- CONTROL-R(0.8): the same per-class counts removed at random, 5 draws, seeds of its own
  (`default_rng(10000 + seed)`).
- Classifier: per-condition `TfidfVectorizer(1-2, min_df=2, sublinear_tf)` + LinearSVC.
- AP from `average_precision_score`.
- Recall at FPR 1% by a different route: `roc_curve`, largest TPR with FPR <= 0.01, predicting fraud
  when score >= threshold.
- Run on all 30 R2 partitions. The task asked for 10; the extra 20 were added for the NEXT-NEAREST
  probe in section 3.

| Quantity (M1, tau 0.8) | R2, same 10 partitions | independent, 10 partitions | R2, 30 partitions | independent, 30 partitions |
| --- | ---: | ---: | ---: | ---: |
| delta_total AP | +0.0822 | +0.0822 | +0.0878 | +0.0878 |
| delta_size AP | +0.0109 | +0.0117 | +0.0121 | +0.0129 |
| delta_leak_R AP | +0.0713 | +0.0705 | +0.0757 [+0.0547, +0.0967] | +0.0749 [+0.0539, +0.0959] |
| delta_total rec@FPR1% | +0.1146 | +0.1146 | +0.1300 | +0.1300 |
| delta_size rec@FPR1% | +0.0188 | +0.0177 | +0.0205 | +0.0195 |
| delta_leak_R rec@FPR1% | +0.0958 | +0.0969 | +0.1095 [+0.0757, +0.1434] | +0.1105 [+0.0775, +0.1436] |

- **FULL and PURGED match R2 per partition.** On all 30 partitions they agree to the 6 significant
  digits stored in `controlled_experiment_long.csv.gz` (max difference 5e-7 for both AP and recall).
  So the independent recall definition gives the same values here (no ties at the threshold).
- **CONTROL-R differs only by its random draws.** The per-partition delta_leak_R(AP) of the two
  implementations correlates at 0.97. The mean difference is -0.0008 (SD 0.0036) on the first 10
  partitions.
- **The R2 condition files of partitions 0-2 check out:**
  - same pool, VAL and TEST as my split;
  - PURGED(0.8) identical to my own purge set;
  - the largest remaining cosine to TEST is 0.79955, 0.79955 and 0.79984;
  - recomputing the purge in float64 changes 0 rows;
  - every CONTROL-R/N/M(0.8) draw has exactly PURGED's per-class counts;
  - no TEST or VAL row is in any training set;
  - the 5 CONTROL-R draws are distinct, and each shares about 75% of its rows with PURGED, as
    expected for random removal of 24.6% of the pool.

## 3. New probe: is the effect specific to near-duplicates? (NEXT-NEAREST, exploratory)

CONTROL-R removes rows at random. Most of them are far from every TEST item, so CONTROL-R minus PURGED
mixes two things:

- (a) losing training rows that are *near-duplicates* of TEST items;
- (b) losing training rows that are *TEST-relevant at all*.

NEXT-NEAREST(0.8) removes the same per-class numbers as PURGED. They are taken from the rows that are
*not* test neighbours at 0.8, choosing those with the highest max cosine to TEST. The removed rows
reach down to cosine 0.50 (legit) and 0.24 (fraud) on average. NEXT-NEAREST was designed before any
result was seen. Two things were added after the first two partitions had been seen, so the whole probe
is exploratory:

- the exposure split;
- running all 30 partitions.

The table uses M1-type models from `src/90`, K = 30. Intervals are NB corrected 95% with
n_train = 9,450.

| Contrast | AP | recall at FPR 1% | recall at FPR 1%, exposed fraud items | recall at FPR 1%, unexposed fraud items |
| --- | --- | --- | --- | --- |
| FULL - PURGED (delta_total) | +0.088 [+0.066, +0.110] | +0.130 [+0.096, +0.164] | +0.229 [+0.173, +0.284] | +0.030 [+0.006, +0.055] |
| CONTROL-R - PURGED (delta_leak_R) | +0.075 [+0.054, +0.096] | +0.111 [+0.078, +0.144] | +0.216 [+0.163, +0.270] | +0.004 [-0.019, +0.026] |
| FULL - NEXT-NEAREST | +0.047 [+0.034, +0.060] | +0.078 [+0.054, +0.102] | +0.003 [-0.005, +0.011] | +0.154 [+0.105, +0.203] |
| CONTROL-R - NEXT-NEAREST ("generic": TEST-similar rows) | +0.034 [+0.022, +0.045] | +0.059 [+0.036, +0.082] | -0.009 [-0.022, +0.003] | +0.127 [+0.080, +0.175] |
| NEXT-NEAREST - PURGED ("specific": near-duplicates vs. equally many next-nearest rows) | +0.041 [+0.013, +0.069], 28/30 > 0 | +0.052 [+0.008, +0.095], 24/30 > 0 | +0.226 [+0.168, +0.283] | -0.124 [-0.176, -0.071] |

Mean levels: FULL AP 0.941, CONTROL-R 0.928, NEXT-NEAREST 0.894, PURGED 0.853. Recall at FPR 1% of
unexposed items: 0.812 under FULL against 0.658 under NEXT-NEAREST.

Reading:

- Removing near-duplicates still costs more than removing equally many next-nearest rows: +0.041 AP,
  about 55% of delta_leak_R. On recall at FPR 1% it is +0.052, about 47%. So a near-duplicate-specific
  component exists.
- About half of the primary contrast appears whenever the training rows most similar to TEST are
  removed, with or without near-duplicates.
- The per-item picture is symmetric:
  - PURGED lowers the recall of exposed items by 0.23;
  - NEXT-NEAREST lowers the recall of *unexposed* items by 0.15, because they lose their own nearest
    (sub-0.8) training support.
- The dependence on training similarity is graded, not a step at 0.8. Two consequences:
  - The binary exposure factor of C3 (near-duplicate present/absent at 0.8) is a coarse cut of a
    continuous covariate.
  - The claim that the FULL advantage is "carried by" exposed items is true of FULL vs PURGED, but
    unexposed items are just as sensitive to losing their own nearest training rows.
- This is one probe, one model family (TF-IDF + LinearSVC) and post hoc in part. The "specific" interval
  is only about 1.4 times the minimum detectable effect (section 6). It is a reason to add a
  similarity-matched control to the C1 design, not a settled decomposition.

## 4. Bugs found and fixed (task F)

| # | Where | Bug | Fix | Before | After |
| --- | --- | --- | --- | --- | --- |
| 1 | `src/29_reviewer_probes_report.py`, `evaluate` | Status rule asymmetry. A value depending on an unrecorded random draw was called REPRODUCED whenever draw 0 matched, even when other draws left the tolerance. (When draw 0 did not match but other draws did, it was called SENSITIVE.) | If any item has a documented alternative range that leaves its tolerance, the claim is SENSITIVE even when the primary reading matches. Rule text added to the docstring. | RP39 ("about a quarter of the raw drop comes from losing training fraud", 0.25 +/- 0.05): REPRODUCED on draw 0 = 0.223. Counts 81 / 8 / 10. | RP39 SENSITIVE: draws give 0.143-0.241, and 2 of 5 are outside tolerance. Counts **80 / 9 / 10** (REPRODUCED / SENSITIVE / NOT-REPRODUCIBLE). README updated. |
| 2 | `src/29_reviewer_probes_report.py`, `evaluate_item` and variants | Only the custom `Missing` exception was caught. A probe part that failed and was recorded as `{"status": "failed"}` (here: HTTP 503 in step 26) raised `KeyError` and crashed step 29, aborting `run_all.sh` after hours of computation. | Catch `KeyError` as well and mark the claim PENDING, the status the script already defines for this case. | Traceback at RP49 | RP49 PENDING (counts 79 / 9 / 10 / 1 PENDING while the endpoint fails). With a successful fetch the output is unchanged. |
| 3 | `results/MANIFEST.sha256` | Stale. It listed only the 7 result files of steps 00-03 (2026-12-17), none of the R2/R3/R5 outputs, because `run_all.sh` had not been run to its end since then. | Regenerated with the `run_all.sh` command after this review. | 7 files | every file in `results/` |

Not counted as bugs, but changed:

- The generated prose of `controlled_experiment.md` (section 5 below). The edit was made in the template
  of `src/15_r2_analysis.py`. Step 15 was re-run: `controlled_experiment_summary.json`, `_long.csv.gz`
  and `_effects.csv.gz` are byte-identical to before, and only the Markdown text changed.
- `run_all.sh` now runs steps 90 and 91 before the MANIFEST step.

Code-review checklist (task C). Each item was checked in the code and, where marked, re-computed.

| Hunted for | Finding |
| --- | --- |
| TEST/VAL rows or labels used to fit features, thresholds, controls or clusters | **None in the models.** `r2lib.tfidf_features` keeps columns with training df >= 2 and fits idf on training rows only; the count index is label-free (step 11 shows equality with per-condition `TfidfVectorizer`, max entry difference 6.5e-16). Thresholds: default, VAL-tuned, or TEST-oracle (oracle reported as upper reference only). Exposure, purge and clusters use full-corpus TF-IDF **text** (TEST text included, no labels). That is transductive by design and is the experimental manipulation itself, not leakage. |
| Fixed TEST/VAL violated | No: one TEST and one VAL checksum per partition across all 2,190 units (re-verified in the clean room); my own split equals theirs. |
| Controls mismatched per class | No: 1,190/1,190 count checks; re-verified independently on partitions 0-2. |
| Hashing column filter on all rows | No: df is computed on `counts[train_idx]` only, for both the hashed and exact back-ends and for M3. |
| Seeds reused so CONTROL draws coincide | No: `default_rng([seed, condition code, tau, draw])`; the 5 draws are distinct (checked). R5 uses a different seed for its single draw (by design). R3 uses `RandomState(1000+seed)` and `1000+100000k+seed`. |
| Recall at FPR on the wrong class, or ties | Correct: the threshold is the (k+1)-th highest **negative** score with k = floor(0.01 n_neg); recall = share of positives with score strictly above, so FPR <= 1% even with ties (conservative). An independent `roc_curve` route gives the same values. |
| AP vs trapezoid | `average_precision_score` (step function) everywhere, including the R3 "PR-AUC". |
| Nadeau-Bengio correction | Correct: var factor 1/K + n_test/n_train with n_test = 2,682 and n_train = the smaller mean training size of the two conditions (9,450 for the primary). I recomputed both co-primary intervals from the effects file and they agree to 1e-9; df = K - 1. |
| Bootstrap not resampling clusters | No: steps 15 and 32 resample 0.8 lexical clusters. Step 32 reuses the same multinomial weight matrix for groups with equal cluster counts (correlated, but each interval stays valid marginally). |
| Pooled overlapping partitions treated as independent | R2: no; per-item pairs are labelled "not independent" and no test is run on them. R5: item-partition pairs are pooled, but clusters are resampled with all their observations, so repeated items stay together; the R5 caveat says the interval ignores training-set variation. Correct, but those intervals are descriptive only. |
| Single-linkage chaining | Clusters at 0.8 reach 417 rows (largest). They are used only as bootstrap units (larger units make the intervals conservative), as a descriptor (fraud-cluster counts) and in R5's size-confound remark. The "352 vs 306 clusters" descriptor is the only conclusion that chaining could distort. |
| Silent NaNs | None: no NaN or inf in any results JSON or CSV. The only nulls are `holm_p_secondary_family` outside the 15-test family (intended). |
| Naude mapping false matches | `src/91` re-maps by char 3-5 gram TF-IDF cosine on title + description. Of 817 rows typed by both routes, 814 agree (99.6%). The 3 disagreements are rows R5 types identity theft (1) or corporate identity theft (2) and the other route types MLM, all at cosine >= 0.9. 46 rows tie between types in the second route (identical title + description carrying different types); 7 of those are also untyped by R5. The mapping is robust; at most about 1% of typed rows is in doubt. |
| Reviewer-probe definitions chosen to match the claim | Mostly recovered from surviving scripts or outputs (the attack-3.1 split reproduces the reviewer's per-seed FULL and PURGED output exactly, which a wrong definition would not). Three caveats: **RP11** uses a definition found by search (the reading that gives exactly 5,665 pairs; the two percentages are then conditional on that search); explicit "about" tolerances exist for RP31, RP39 and RP54 (RP54's tol = 2 exactly covers the claimed lower bound 20 vs 22 reproduced); and RP39 was over-credited (bug 1). No sign of a search over many definitions with only the best one reported: SENSITIVE ranges are reported, not hidden. |

## 5. Prose check (task E)

Sentences that claim more than the tables show:

| File | Sentence (abridged) | Problem | Action |
| --- | --- | --- | --- |
| `controlled_experiment.md` section 11 | "PURGED keeps more distinct fraud lexical clusters ... so the drop is not explained by a loss of cluster diversity" | A count of distinct single-linkage clusters cannot rule out that the removed clusters are the ones that matter for TEST (they are, by construction). | Rewritten in `src/15`: "...not accompanied by a smaller number of distinct fraud clusters (a crude diversity count; it does not show which clusters matter for TEST)". |
| same | "in the EQUALISED design ... the contrast is +0.0764 AP" (listed by the R2 summary as a further control, "0.076 when all conditions have identical class counts") | By construction PURGED-eq = PURGED(0.8) and CONTROL-R-eq = CONTROL-R(0.8) draw 0; R2's own sanity check asserts this. It is the primary contrast with one draw, not independent evidence. | Rewritten in `src/15`. **The synthesis must not count EQUALISED as an extra control for delta_leak_R** (it is informative only for eq_delta_exact_T). |
| same | "So about one third of the drop comes from exact duplicates and about two thirds from non-identical near-duplicates" | "Comes from" reads as a causal decomposition; delta_exact_T is not net of training-set size (equalised: 0.019 instead of 0.028), and contrasts need not be additive. | Rewritten: "...already present when only exact duplicates of TEST rows are removed (a share that is not net of training-set size)". |
| same | "the FULL-condition advantage is carried by the TEST fraud items that have a near-duplicate in training, and it disappears when those near-duplicates are removed" | It is true of FULL vs PURGED, but NEXT-NEAREST shows unexposed items lose as much when *their* nearest training rows are removed. "Carried by" suggests a unique role. | Rewritten: "the FULL-versus-PURGED difference is concentrated in ... exposed items; their recall falls to about the level of unexposed items". |
| same, "What the data do NOT show" | (missing item) | Nothing in R2 shows that near-duplicates matter more than other TEST-similar rows. | Bullet added with the R4 NEXT-NEAREST numbers. |
| same section 11 | "about a third of the default-threshold F1 drop is threshold placement (purged models score fraud lower)" | The parenthesis is a mechanism that was not tested separately (the mean thresholds in 6.4 are consistent with it). | Flagged only; harmless if read as "consistent with". |
| `controlled_experiment_plan.md` | "written before any purged or control condition was trained ... the only model outputs seen were (a) ... (b) ..." | True of R2's own runs. But the v1 review records (`v1-review-records.json`, file time 2026-12-17 04:04, before the plan at 2026-12-18 07:00) already contained the reviewer's result for the same contrast at tau 0.8 (CONTROL - PURGED 0.079 PR-AUC, 0.099 F1). The direction and approximate size of the effect were known when the plan fixed tau = 0.8 and the decision rule. | **Not edited** (the plan must not be edited after results). Recorded here: the primary analysis is a pre-specified *replication* of a known effect with better controls, not a blind confirmatory test. |
| Variable names `delta_leak_*` | everywhere | "leak" presupposes leakage; per section 3, about half of the contrast is a general dependence on TEST-similar data. | Not renamed (it would change every output). The synthesis should call it "sensitivity to near-duplicate removal (net of random removal)". |
| Authors' task summaries (not in `results/`) | R2: "So the drop is not a loss of cluster diversity"; "The other controls give the same contrast ... 0.076 ... (EQUALISED)"; R3: "REPRODUCED 81, SENSITIVE 8" | As above; counts are now 80 / 9. | Use the corrected wording and counts in the synthesis. |
| `naude_types.md`, `reviewer_probes.md` | - | No sentence was found that claims causation, memorisation or significance from overlapping partitions. The R5 summary hedges type differences ("No type effect on the sensitivity is established"). | none |

No result file uses "memorisation", "true score" or "significant" for an effect. Every use of
"memorisation" is a negation.

## 6. Statistical review (task D)

**Primary rule.** The structure is sound:

- One pre-specified contrast (delta_leak_R at tau 0.8, M1), two co-primary metrics combined by an
  intersection-union rule (needs no multiplicity adjustment), and an "absent" region with a margin.
- NB interval: verified. Var factor 1/30 + 2,682/9,450 = 0.317, so SE = 0.563 SD and half-width =
  1.15 SD.
- Primary: AP +0.0757, SD 0.0182, NB [+0.0547, +0.0967]; rec@FPR1% +0.1095, SD 0.0294, NB
  [+0.0757, +0.1434]. Both are "supported", far from the boundary (t = 7.4 and 6.6).

Weaknesses:

- **"Absent" is almost unreachable.** It needs SD < 0.0087 AP. The rule can in practice only return
  supported, inconclusive or reversed, so it is a test of "> 0", not an equivalence design. The plan
  states this.
- **The pre-specification was not blind** to the effect's direction and rough size (section 5).
- **What the NB interval covers.** It describes variation over *row-level* random 70/15/15 re-splits
  of this one dataset. It does not represent uncertainty over the population of lexical similarity
  clusters (fraud templates), which is the relevant unit if the claim is meant to generalise to new
  postings. The cluster bootstrap inside a single split (`controlled_experiment.md` section 9) gives SDs
  of 0.018-0.034 AP *per split*. The NB standard error is 0.010. A cluster-level standard error for
  the 30-split mean is not available, but it is likely larger than the NB one. The sign is robust
  either way: every single-split cluster-bootstrap interval excludes 0 (lowest lower bound +0.0125).
- **Smallest detectable effect.** With 80% power at two-sided 5%, the NB design detects about
  2.90 x 0.563 x SD = 1.63 SD. That is 0.030 AP and 0.048 recall at FPR 1% for the observed SDs.
  Because the variance factor never drops below n_test/n_train = 0.284, more partitions barely help:
  as K grows without limit the MDE only falls to 0.027 AP and 0.044 recall. So the design can detect
  near-duplicate effects of about 0.03 AP or more, and nothing finer. The near-duplicate-specific
  component found in section 3 (+0.041 AP) is just above that.
- **Garden of forking paths.** `controlled_experiment_effects.csv.gz` holds 1,166 contrast x model x
  metric rows, and 785 have an NB lower bound > 0. The primary is protected by pre-specification, and
  the 15-test Holm family is labelled informational. But the robustness list in the R2 summary is not a
  set of independent confirmations: "every tau from 0.6 to 0.95", "M2, M3, M4", "char5 definition",
  "CONTROL-N/M", "EQUALISED". They share partitions, TEST sets, nested purge sets and mostly the same
  features. The across-partition correlation between word12 and char5 delta_leak_R is 0.94, and
  EQUALISED is the same contrast. Read them as "the sign does not depend on these choices", not as
  extra evidence.
- **"Share of partitions with delta > 0 = 30/30" is over-read** if taken as a sign test (2^-30). The
  partitions overlap: each row is in TEST in about 4.5 of 30 partitions, and training pools share
  about 70%. It carries roughly the same information as the NB interval.
- **Units of analysis are mixed but labelled.** The partition is the unit for C1 intervals. The
  item-partition pair is the unit for per-item recall (descriptive, not independent). The 0.8 cluster is
  the unit for the bootstrap.
  - At item level the TEST fraud class is small: 130 per partition, about 107 clusters. So per-item
    recall differences of a few points are noise. One TEST fraud item = 0.0077 recall.
  - The exposed/unexposed split is not randomised: exposed and unexposed items may differ in other ways.
    Section 3 shows that unexposed items are themselves sensitive to removing their nearest rows.
- **R5 intervals** pool overlapping partitions and use a single CONTROL draw. Their between-type
  contrasts (0 of 6 exclude 0 at FPR 1%) are correctly reported as "no type effect established".

## 7. Residual doubts

1. One model family: the size of the near-duplicate-specific component is unknown for other learners.
   M2-M4 were run only with random controls, and transformers are out of scope.
2. NEXT-NEAREST is one similarity-matched control. Others could be argued for, for example matching the
   *distribution* of max cosine to TEST rather than taking the top rows. Its decomposition into
   "generic" and "specific" parts is not additive in any formal sense.
3. TF-IDF cosine does not see paraphrases, so "near-duplicate" here means lexical overlap only.
4. Only 233 of 2,190 R2 units, 11 of 139 R3 units and 3 of 30 R5 partitions were recomputed from
   scratch. The rest were checked only through their downstream aggregates (which matched exactly) and,
   for R2 FULL/PURGED, through the independent implementation on all 30 partitions.
   - The authors' own rerun covered partitions 42 and 71.
   - Untested units could only be wrong if the code paths behaved differently for some partitions and
     no aggregate exposed it. That is unlikely, but not excluded.
5. Step 26 depends on a live third-party query service (HF datasets-server `/filter`) with no local
   copy or checksum. RP49 can become non-reproducible if that service or the dataset changes.
6. The dataset is verified only against the Kaggle release, not against the original University of the
   Aegean file (README "Data provenance").
7. `results/r2_rerun_check.json` is produced by `src/16_r2_rerun_check.py`, which `run_all.sh` does not
   run. A clean run therefore keeps the committed file rather than regenerating it.

## 8. Verdict per headline number

| Headline number (source) | Re-run | Verdict |
| --- | --- | --- |
| C1 primary: delta_leak_R(0.8) AP +0.0757 [+0.055, +0.097], 30/30 > 0 (R2) | identical; independent re-implementation +0.0749 [+0.054, +0.096] | **usable with caveat**: as "sensitivity to near-duplicate removal net of random removal" on EMSCAD with TF-IDF + LinearSVC. Not as an effect specific to near-duplicates (about half also appears for the next-nearest rows). Not blind-confirmatory. Intervals cover row-level re-splits only. |
| C1 co-primary: rec@FPR1% +0.110 [+0.076, +0.143] (R2) | identical; independent +0.111 [+0.078, +0.144] | **usable with caveat** (same caveats) |
| FULL -> PURGED 0.088 AP; random removal 0.012 (R2) | identical; independent 0.088 / 0.013 | **usable as evidence** (descriptive) |
| CONTROL-N +0.078, CONTROL-M +0.081 (R2) | identical | **usable with caveat**: these are other *random* controls. None is similarity-matched. |
| EQUALISED +0.076 (R2) | identical | **not usable as additional evidence**: it is the primary contrast with one draw, by construction. eq_delta_exact_T (0.019) is usable. |
| PURGED keeps 352 vs 306 fraud clusters, "not a loss of cluster diversity" (R2) | identical | the counts are **usable**; the inference is **not usable** as worded |
| Sign holds for tau 0.6-0.95 (+0.060 to +0.113), M2 +0.096, M3 +0.076 (K = 10), M4 +0.081, char5 +0.065 (R2) | identical (M2/M3/M4 partition 47 re-run) | **usable with caveat**: robustness of the sign, not independent confirmations |
| 1-NN lookup AP 0.930 vs M1 0.941 under FULL (R2) | identical | **usable as evidence** (descriptive) |
| Exact duplicates of TEST: about 936 rows, 0.028 AP = 32% of the drop; equalised 0.019 (R2) | identical | **usable with caveat**: a share, not net of size, not a causal decomposition |
| Threshold: F1 contrast +0.113 default vs +0.074-0.078 tuned/oracle; leaky VAL optimism PURGED +0.037, clean -0.005, FULL clean -0.086 (R2) | identical | **usable with caveat**: one model; clean validation applies a second model's threshold to the main model |
| Per item: exposed recall 0.992 vs unexposed 0.812 (FULL); PURGED 0.763 vs 0.781; CONTROL-R 0.980; flips 38% vs 3.1% (R2) | identical; independent 0.992 / 0.812 / 0.763 / 0.781 | **usable with caveat**: descriptive, exposure not randomised, item-partitions not independent. Unexposed items drop to 0.658 when their own nearest rows are removed (section 3). |
| 12/12 sanity checks; FULL = v1 bit for bit (R2) | identical; purge purity and control counts re-verified independently | **usable as evidence** |
| Reviewer probes: 81 / 8 / 10 (R3) | identical before the fix | **corrected to 80 / 9 / 10** (RP39). Usable as evidence that the reviewers' arithmetic reproduces, and of nothing else. RP11 is conditional on a searched definition. RP49 depends on a live service. |
| Attack 3.1: FULL and PURGED equal the reviewer's per-seed output exactly; CONTROL - PURGED 0.072-0.082 PR-AUC over draws (R3) | identical | **usable as evidence** (same caveats as C1 primary) |
| Naude mapping: 862/866 matched, 856 typed (556 / 234 / 66), 6 ties, 4 unmatched (R5) | identical; independent route agrees on 814 of 817 rows (99.6%) | **usable as evidence** (exploratory labels with no reported agreement and no licence) |
| Type structure: exact duplicates 30.8% / 7.7% / 3.0%; legit neighbour >= 0.8 1.3% / 1.3% / 0% (R5) | identical | **usable as evidence** (descriptive) |
| Type x exposure sensitivity, e.g. identity theft exposed +25.5 pp [+9.2, +44.2] (R5) | identical (3 partitions re-run) | **usable with caveat**: exploratory, type confounded with cluster size, one CONTROL draw, pooled overlapping partitions. No type effect established. |

## 9. Files

- `src/90_independent_check.py` -> `results/replication_independent.json` (30 partitions, per-partition
  metrics, R2 condition-file checks), checkpoints `artifacts/replication/part_<seed>.json`.
- `src/91_naude_mapping_check.py` -> `results/replication_naude_check.json`.
- Changed: `src/29_reviewer_probes_report.py` (bugs 1 and 2), `src/15_r2_analysis.py` (report text
  only), `run_all.sh` (steps 90 and 91), `README.md` (R3 counts, R4 section). Regenerated:
  `results/reviewer_probes.{json,md}`, `results/controlled_experiment.md`, `results/MANIFEST.sha256`.
- The clean-room copy, logs and comparison tools are in the session scratchpad (not committed):
  `g0/replicate2/{stage1,stage1b,stage2_13,stage3,stage4,indep,indep30,retry26}.log` and
  `g0/replicate2/tools/`.
