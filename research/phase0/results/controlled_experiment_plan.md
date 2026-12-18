# R2 - controlled linear experiment: pre-specification

Written on 2026-12-18, before any purged or control condition was trained. At the time of writing, the
only model outputs seen were (a) the v1 pilot results reproduced in `pilot_models.json` (FULL model,
seeds 42/43/44) and (b) one timing check of the FULL condition of seed 42 (hashed vs.
`TfidfVectorizer` features: AP 0.9436 vs. 0.9433). Training-set *counts* of test neighbours per
class were inspected for seeds 42 and 50 to size the controls (they contain no performance
information). This file is not edited after results are seen; any deviation is added in a dated
"Deviations" section at the end.

Scope: Phase 0 (gate G0), linear and nearest-neighbour models only. No transformer, no human
annotation, no paid service, no LLM call. Claim C3 (recall by human-observable textual evidence x
near-duplicate exposure) is **not** testable here because it needs human evidence labels; this
experiment supplies only the exposure half of C3 (step 7, descriptive).

Vocabulary: "lexical similarity cluster" (connected components of TF-IDF cosine pairs), "sensitivity
to near-duplicate removal" (what is measured), never "memorisation" or "campaign"; no causal
language beyond the contrast that the design actually randomises (which training rows are removed).

## 1. Question (claim C1)

On EMSCAD, with a fixed TEST set, how much does a linear detector's performance drop when the
training rows that are near-duplicates (TF-IDF word 1-2 gram cosine >= tau) of TEST items are
removed, *net of* removing the same number of training rows per class at random, and how much of the
drop is already produced by removing exact duplicates only?

## 2. Data, similarity structure, partitions

- Data: the pinned Kaggle EMSCAD CSV (sha256 `5925...bf60`), text = harness `common.concat_text`
  (5 fields, lower-cased, whitespace-collapsed). 17,880 rows, 866 fraudulent.
- Similarity structure (unsupervised, labels unused): harness word 1-2 gram TF-IDF over the full
  corpus (`common.similarity_matrix`), all directed pairs with cosine >= 0.6 cached in
  `artifacts/r2/edges_word12_06.npz`; same for character 5-grams (`edges_char5_06.npz`, sensitivity
  only). Comparisons with tau use float32 values, `cos >= float32(tau)`.
- Exact duplicates: identical harness-normalised text.
- Lexical similarity clusters: connected components of word12 pairs with cosine >= 0.8.
- Partitions: K = 30, partition p uses `common.split_random(y, seed=42+p)` (row-level stratified
  70/15/15: train pool / VAL / TEST). Seeds 42, 43, 44 are the v1 random splits, so FULL of
  partitions 0-2 must reproduce `pilot_models.json` (checked). TEST (2,682 rows, 130 fraud) and
  VAL (2,682 rows, 130 fraud) are identical across all conditions of a partition; only training
  rows change. Partitions overlap, so they are not independent replications.

## 3. Conditions (training rows only)

Let P = training pool (12,516 rows, 606 fraud). "Test neighbour at tau" = a row of P with cosine >= tau
to at least one TEST row.

| Condition | Training rows |
| --- | --- |
| FULL | P |
| EXACT-DEDUP-T | P minus rows whose normalised text equals that of any TEST row |
| EXACT-DEDUP-G | EXACT-DEDUP-T, then one row kept (smallest index) per identical text within train |
| PURGED(tau), tau in {0.6, 0.7, 0.8, 0.9, 0.95} | P minus test neighbours at tau |
| PURGED-TV(0.8) | P minus rows with cosine >= 0.8 to any TEST or VAL row |
| CONTROL-R(tau) | P minus, per class, as many rows as PURGED(tau) removes, uniformly at random from P; 5 draws, metric averaged over draws (per-draw values kept) |
| CONTROL-N(tau) | same per-class counts, drawn only from rows of P that are not test neighbours at tau; 3 draws at 0.8, 1 elsewhere; shortfall (if any) recorded and filled at random from the remaining rows |
| CONTROL-M(tau) | redundancy-matched: same per-class counts, drawn from non-test-neighbour rows of P that have another row of P within tau; shortfall recorded and filled from the CONTROL-N pool; 1 draw |
| EQUALISED | FULL-eq, CONTROL-R-eq(0.8) (draw 0), PURGED-eq(0.8), EXACT-DEDUP-T-eq, each randomly subsampled to the same n_fraud and n_legit = per-class minimum over the four |

All random draws use `numpy.random.default_rng` seeded from (partition seed, condition, tau, draw).
Recorded per condition: n_train per class, class prior, number of distinct fraud lexical clusters
(0.8) in train, mean over TEST items of the max cosine (full-corpus word12) to any training row.

## 4. Models

Features for M1, M2, M4 ("word12-clf"): v1 classifier features, i.e. `TfidfVectorizer(ngram_range=(1,2),
min_df=2, sublinear_tf=True)` fitted on the condition's training rows only. Implementation: token
counts are computed once for all rows with a fixed token index; per condition, columns with document
frequency < 2 **in that condition's training rows** are dropped and `TfidfTransformer(sublinear_tf=True)`
is fitted on the training rows only, then applied to VAL and TEST. Two count back-ends:

- "hash": `HashingVectorizer(ngram_range=(1,2), n_features=2**21, alternate_sign=False, norm=None)`
  (as the task specifies). Collisions merge n-grams; colliding singletons can pass min_df.
- "exact": `CountVectorizer(ngram_range=(1,2))` index over all rows (labels unused; an n-gram that
  occurs only in TEST/VAL rows has training df 0 and is dropped, so the index carries no test
  information into any model). Its columns are in the same (sorted) order as a per-condition
  `TfidfVectorizer`, so the resulting matrices are expected to be identical to it.

Validation (step 2) on partitions 0-2, FULL condition: AP and F1 of "hash" vs per-condition
`TfidfVectorizer`, and of "exact" vs per-condition `TfidfVectorizer` (max abs difference of matrix
entries and decision scores). **Rule:** the primary model uses "exact" if its matrices equal the
`TfidfVectorizer` matrices (max abs entry difference < 1e-12); otherwise "hash" if its FULL AP is
within 0.005 of `TfidfVectorizer` on all 3 partitions; otherwise per-condition `TfidfVectorizer`.
(Reason for adding "exact": it removes hashing collisions at the same cost; the task's hashing check
is still run and reported.)

- **M1 (primary):** word12-clf + `LinearSVC(class_weight="balanced", C=1.0, random_state=0)`
  (v1 settings). All conditions, K = 30.
- M2: word12-clf + `LogisticRegression(class_weight="balanced", C=1.0, solver="lbfgs", max_iter=1000)`.
  Conditions FULL, EXACT-DEDUP-T, PURGED(0.8), CONTROL-R(0.8), CONTROL-M(0.8); K = 30.
- M3: `HashingVectorizer(analyzer="char_wb", ngram_range=(3,5), n_features=2**21,
  alternate_sign=False, norm=None)` counts, per-condition min_df=2 + `TfidfTransformer(sublinear_tf=True)`,
  `LinearSVC` as M1. Same 5 conditions, K = 10 (partitions 0-9).
- M4: 1-nearest-neighbour lookup on the condition's word12-clf TF-IDF (L2 rows): score = max cosine
  to a training fraud row - max cosine to a training legit row. Same 5 conditions, K = 30.

Cut order if runtime forces it: M3 first, then K for M2/M4. Any cut is stated in the results.

## 5. Metrics and threshold policies (kept separate)

(a) Threshold-free on TEST: AP (fraud class, `average_precision_score` on the score), ROC-AUC, recall
at FPR 1% and 5%. Recall at FPR q: with n_neg TEST negatives sorted by score descending and
k = floor(q * n_neg), threshold t = the (k+1)-th highest negative score; recall = share of TEST
fraud items with score > t.

(b) Default threshold: score > 0 (SVM, M4), probability >= 0.5 (LR).
(c) Leaky validation: threshold maximising fraud-F1 on VAL with the model's own VAL scores
(candidates = distinct VAL scores, predict fraud if score >= t, first maximiser in ascending order).
(d) Clean validation: a second model of the same kind trained on the condition's training rows
minus rows with cosine >= 0.8 to any VAL row; its VAL scores pick the threshold as in (c); that
threshold is applied to the **main** model's TEST scores. This is an approximation (the two models'
score scales are close but not identical); the second model's own TEST F1 at that threshold is also
recorded.
(e) Oracle: best fraud-F1 over thresholds on TEST. Upper reference only, never a result.

For (b)-(e): TEST F1, precision, recall. Validation optimism = VAL F1 - TEST F1 under (c) and (d).

## 6. Effects (paired within partition)

delta_total(tau) = FULL - PURGED(tau); delta_size(tau) = FULL - CONTROL-R(tau);
delta_leak_x(tau) = CONTROL-x(tau) - PURGED(tau), x in {R, N, M};
delta_exact_T = FULL - EXACT-DEDUP-T; delta_exact_G = FULL - EXACT-DEDUP-G;
share_exact(tau) = mean delta_exact_T / mean delta_total(tau) (descriptive);
equalised: FULL-eq - PURGED-eq, CONTROL-R-eq - PURGED-eq, FULL-eq - EXACT-DEDUP-T-eq.
Computed for every metric and threshold policy. Positive delta = the second condition is worse.

## 7. Primary analysis and decision rule

- **Primary model:** M1. **Primary metric:** TEST AP. **Co-primary:** TEST recall at FPR 1%.
- **Primary contrast:** delta_leak_R(0.8) = AP(CONTROL-R(0.8), mean of its 5 draws) - AP(PURGED(0.8)),
  one value per partition, K = 30.
- **Interval:** Nadeau & Bengio (2003) corrected resampled t interval, two-sided 95%, df = K - 1:
  mean +/- t(0.975, 29) * sqrt((1/K + n_test/n_train) * s^2), s^2 = sample variance of the 30 paired
  deltas, n_test = 2,682, n_train = mean training size of PURGED(0.8) (the smaller of the two
  conditions; the conservative choice).
- **Decision rule (AP):** "supported" if the interval excludes 0 with mean > 0 (controls better than
  purged); "excludes 0, reversed" if it lies entirely below 0; "absent" if the whole interval lies
  within [-0.01, +0.01] AP; otherwise "inconclusive".
- **Co-primary (recall at FPR 1%):** same interval; "absent" margin +/- 0.02 recall (one TEST fraud
  item = 0.0077). C1 is called supported on both co-primaries only if both are "supported"; this is
  an intersection-union test and needs no multiplicity adjustment. Disagreement is reported as mixed.
- Expected precision (stated in advance): the NB variance factor is >= n_test/n_train ~ 0.28, so the
  half-width is about 1.1 x SD of the paired deltas whatever K is. "Absent" can only be reached if
  that SD is below about 0.009 AP.
- **Everything else is secondary or descriptive:** other taus, CONTROL-N/M, EXACT-DEDUP, PURGED-TV,
  EQUALISED, M2-M4, other metrics and threshold policies, per-item analysis. For the secondary family
  delta_leak_{R,N,M}(tau) on AP (15 tests) Holm-adjusted p-values (NB t) are given for information;
  they support no confirmatory claim.

## 8. Per-item sensitivity (step 7, descriptive)

TEST fraud items split by exposure l(tau) = 1 if the item has a FULL-training-pool row with cosine
>= tau. Under FULL, CONTROL-R(tau) and PURGED(tau): recall at FPR 1% (threshold from all TEST
negatives) and at the default threshold, for l = 1 and l = 0. Per item: score change and change of
rank percentile among that partition's TEST negatives (share of negatives with a lower score), for
FULL -> PURGED and FULL -> CONTROL-R (mean over draws); median, IQR, share whose default decision
flips. The same for TEST legit items that have a legit FULL-training neighbour >= tau. Main tau 0.8.

## 9. Uncertainty

(i) mean, SD across partitions, share of partitions with delta > 0; (ii) NB corrected interval for
every paired delta; (iii) for partitions 0-4, paired cluster bootstrap over TEST (resample word12
0.8 lexical clusters of TEST items with replacement, 2,000 draws, seeded) for delta_leak_R(0.8) on
AP, percentile 95% interval. (ii) is the interval for statements about the expected effect over
random splits of this dataset; (iii) describes test-sample uncertainty within one split only.

## 10. Sanity checks (pass/fail recorded)

No TEST or VAL row in any training set; PURGED(tau) training rows have no cosine >= tau to TEST
(recomputed by a separate sparse product); CONTROL per-class counts equal PURGED's; TEST/VAL
identical across conditions within a partition; feature statistics fitted on training rows only
(kept columns all have training df >= 2, idf computed with n = n_train); label-permutation run (FULL,
training labels permuted) gives AP near the base rate; row-order invariance (one partition re-run
with shuffled row order, AP difference < 1e-3); char 5-gram purge definition at 0.8 on partitions
0-9 (sensitivity of delta_leak_R).

## 11. Reproducibility

Scripts `src/10_*.py` onwards, fixed seeds, results under `results/`, caches under `artifacts/r2/`.
All R2 steps are run twice; result files must be byte-identical.
