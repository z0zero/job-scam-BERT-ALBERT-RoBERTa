# Phase 0 (gate G0): reproduction harness

This directory holds the empirical half of Phase 0 of the "text-decidability audit of job-posting
fraud detection" project: a harness that re-creates, from a fresh download, every number of the
v1 EMSCAD pilot (`docs/research/job-scam-novelty/pilot/`).

Scope of this phase: novelty verification and empirical reproduction only. No transformer is
trained here, no human annotation is done, no paid service or LLM API is called. All models are
linear or classical and run on a CPU.

The harness is independent of the Streamlit application in the repository root: it has its own
`requirements.txt` and does not import anything from `src/` of the application.

## Layout

| Path | Committed | Content |
| --- | --- | --- |
| `README.md` | yes | this file |
| `requirements.txt` | yes | exact versions used for every number in `results/` |
| `run_all.sh` | yes | runs the whole chain in order |
| `src/common.py` | yes | text normalisation, TF-IDF representations, nearest-neighbour search, clustering, splits |
| `src/00_fetch_data.py` | yes | download, checksum and provenance of the dataset |
| `src/00b_environment.py` | yes | records the environment, checks it against `requirements.txt` |
| `src/01_duplicates.py` | yes | exact duplicates, near-duplicates, similarity clusters |
| `src/02_cross_label.py` | yes | fraud-versus-legitimate near-duplicate pairs |
| `src/03_pilot_models.py` | yes | leakage, random versus group-aware split, shortcuts, edit probes |
| `src/03b_pilot_report.py` | yes | comparison with the v1 values |
| `results/` | yes | small JSON / Markdown outputs (each under 300 KB) |
| `data/` | no (`.gitignore`) | the dataset and the mirror copies |
| `artifacts/` | no (`.gitignore`) | neighbour caches, cluster labels, download log |

## How to rerun

```bash
cd research/phase0
python -m venv .venv && source .venv/bin/activate      # CPython 3.13
pip install -r requirements.txt
./run_all.sh                    # uses cached downloads and neighbour caches when present
CLEAN=1 ./run_all.sh            # deletes the neighbour caches first (full recomputation)
FORCE_DOWNLOAD=1 ./run_all.sh   # downloads every dataset copy again
OFFLINE=1 ./run_all.sh          # no network: verifies the local CSV, keeps data_provenance.json
```

Each step also runs on its own from this directory, in this order:

```bash
python src/00_fetch_data.py       # -> data/, results/data_provenance.json
python src/00b_environment.py     # -> results/environment.json
python src/01_duplicates.py       # -> artifacts/nn_*.npz, artifacts/clusters_*.npy, results/pilot_duplicates.json
python src/02_cross_label.py      # -> results/pilot_cross_label.json
python src/03_pilot_models.py     # -> results/pilot_models.json
python src/03b_pilot_report.py    # -> results/pilot_reproduction.json, results/pilot_reproduction.md
```

`run_all.sh` ends by writing `results/MANIFEST.sha256`, the sha256 of every other file in
`results/`. A full run with `CLEAN=1 FORCE_DOWNLOAD=1` takes about six minutes on the
machine described below. Step 00 needs network access to huggingface.co, www.kaggle.com
(redirecting to storage.googleapis.com) and raw.githubusercontent.com; a copy that cannot be
fetched is recorded as `fetch_failed` and does not stop the run, but the primary copy must
download and verify. Step 03b reads the v1 reference files under
`docs/research/job-scam-novelty/` (read-only).

## Environment

Recorded by `src/00b_environment.py` in `results/environment.json`; the script exits with an
error if the installed versions differ from `requirements.txt`.

| Item | Value |
| --- | --- |
| Python | CPython 3.13.18 |
| numpy / scipy / pandas / scikit-learn | 2.5.3 / 1.18.1 / 3.0.5 / 1.10.0 |
| joblib / threadpoolctl | 1.6.0 / 3.8.0 |
| Platform | Linux x86_64 (kernel 6.18.44), glibc 2.39 |
| CPU / RAM / GPU | 4 cores / 15 GB / none |

The repository guideline "use CPython 3.12" exists because of the application's pinned Torch
wheels. Phase 0 does not use Torch; it was run with the system interpreter of the cloud image on which
the v1 pilot had been run (`python3` is 3.13.18 there; v1 did not record its versions). The
numbers have not been re-run under 3.12 or with other library versions.

## Data provenance

The dataset is the Kaggle release of EMSCAD, `fake_job_postings.csv` ("Real / Fake Job Posting
Prediction", owner `shivamb`, version 1, 2020-02-29): 17,880 rows, 18 columns (`job_id` plus 17
fields), 866 fraudulent.

Pinned values (checked on every run, and again each time a script loads the data):

- size 50,061,601 bytes
- sha256 `59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60`
- shape 17,880 x 18, exact column names, 866 fraudulent

`src/00_fetch_data.py` downloads the primary copy from the Hugging Face mirror
`victor/real-or-fake-fake-jobposting-prediction` and aborts with a non-zero exit status if any
of these checks fails; a download with a wrong checksum is not written to
`data/fake_job_postings.csv`. It then fetches eight more copies and compares them. Result of the
run of 2026-12-17 (all nine downloaded fresh, details in `results/data_provenance.json`):

| Copy | Host | sha256 of the CSV | Compared with the primary copy |
| --- | --- | --- | --- |
| `victor/real-or-fake-fake-jobposting-prediction` (primary) | Hugging Face | `5925...bf60` | (reference) |
| `shivamb/real-or-fake-fake-jobposting-prediction`, zip from the Kaggle download endpoint, no credentials | Kaggle | `5925...bf60` | byte-identical |
| `haoxianc/shivamb_real-or-fake-fake-jobposting-prediction` | Hugging Face | `5925...bf60` | byte-identical |
| `haja17/real-or-fake-fake-jobposting-prediction` | Hugging Face | `5925...bf60` | byte-identical (looks like a re-upload of the primary copy) |
| `nehalvatss/real-or-fake-fake-jobposting-prediction` | Hugging Face | `5925...bf60` | byte-identical (looks like a re-upload of the primary copy) |
| `ADILSHARMA2007/real-or-fake-fake-jobposting-prediction` | Hugging Face | `5925...bf60` | byte-identical (looks like a re-upload of the primary copy) |
| `Anshupriya2694/Fake-Job-Posting-Prediction`, `master`, `data/` | GitHub raw | `5925...bf60` | byte-identical |
| `isabelanyc/Fake-Job-Posting-Prediction`, `main`, `data/` | GitHub raw | `5925...bf60` | byte-identical |
| `aehabv/Indeed-fake-job-posting-prediction`, `main`, `data/` | GitHub raw | `cec1...e3e2` (50,043,721 bytes) | not byte-identical: LF instead of CRLF line endings. All 321,840 cells identical after parsing; bytes identical after CRLF to LF conversion |

Checksums published by a host:

- Kaggle's dataset metadata has no checksum field. It gives the byte size of the CSV
  (50,061,601), which matches.
- Kaggle's storage back end (Google Cloud Storage) reports an MD5 for the zip archive it serves:
  `720b87177496c52f028ec184935f8031`, object stored 2020-02-29 08:23:46 UTC and not rewritten
  since. The downloaded archive has the same MD5. This covers the archive, as a transport and
  storage check by the host; it is not a checksum published by the dataset's authors.
- Hugging Face reports the sha256 of each mirrored file (the Git LFS object id); all five equal
  the pinned sha256.

What could not be obtained:

- A checksum published by the original source: none found.
- The original EMSCAD file: `http://emscad.samos.aegean.gr/` redirects to HTTPS, and the HTTPS
  endpoint presents a certificate for `*.aegean.gr`, which does not cover
  `emscad.samos.aegean.gr`. Verification was not disabled, so the page was not read.
- A Wayback Machine snapshot of that page exists (2018-01-17, per the availability API), but
  every connection to `web.archive.org` from the session that built this harness was reset.
- Zenodo answered HTTP 403 to automated requests.
- The GitHub API was not available for third-party repositories, so the three GitHub copies are
  referenced by branch name, not by commit.

Status of the checksum, stated plainly: **the file is identical to the Kaggle release as served
today and consistent across nine copies on three hosts (six of them separate uploads, made
between 2020 and 2026). It is not verified against the original University of the Aegean
file.** All nine copies descend from the one Kaggle upload, so their agreement shows that this
file has not changed and was not altered in transit. It does not show that the Kaggle uploader
left the original content unchanged; that comparison is still open.

## Method notes

Text. `title`, `company_profile`, `description`, `requirements`, `benefits` are joined with one
space (missing fields become empty strings), lower-cased, whitespace runs collapsed to one space,
and stripped (`common.concat_text`). The result was checked to be string-identical, for all
17,880 rows, to the pandas expression used in v1.

Two uses of TF-IDF, which must not be confused:

1. **Similarity structure only.** `common.similarity_matrix` fits TF-IDF on the **full corpus**.
   It is used only to define the similarity structure of the data: nearest neighbours,
   near-duplicate counts, lexical similarity clusters, and the flags "this test row has a
   near-duplicate in the training rows". It is unsupervised: the labels are never passed to it.
   Labels are used afterwards, only to tabulate counts by class. This matrix never feeds a
   classifier.
2. **Classifier features.** `common.classifier_vectoriser` returns an unfitted vectoriser. The
   model script fits it on the **training rows only** of each split and then transforms the test
   rows.

Because the similarity matrix is fitted on all rows, its document frequencies include test rows.
That affects where a pair falls relative to a threshold (by a small amount) and nothing else; it
gives no information about labels to any model.

Representations (both with `min_df=2`, sublinear tf, L2-normalised rows, float32):
`word12` = word 1-2 grams; `char5` = character 5-grams, 300,000 most frequent.

Nearest neighbours. Exact cosine by sparse matrix product in batches of 400 rows
(`common.nn_search`), self-similarity excluded. For each row the best fraudulent and the best
legitimate neighbour are kept, plus every directed pair with cosine >= 0.5. Results are cached in
`artifacts/nn_<representation>_fulltext_<key>.npz`; the key is a hash of the texts, the labels
and the search parameters, so a cache built from other data cannot be picked up.

Clusters. Connected components of the graph of pairs with cosine >= threshold (single linkage),
numbered by their smallest row index (`common.similarity_clusters`); saved as
`artifacts/clusters_<representation>_t80.npy`. Single linkage can chain: the largest `word12`
cluster at 0.8 has 417 rows.

Splits. `common.split_random`: row-level stratified 70/15/15. `common.split_group`: 70/15/15 over
whole clusters, stratified by "the cluster contains a fraudulent row"; test size and fraud rate
therefore vary between seeds.

Models (step 03): TF-IDF word 1-2 grams + `LinearSVC(class_weight="balanced", C=1.0)`, decision
threshold 0, PR-AUC from the decision function; metadata-only logistic regression and gradient
boosting on 15 binary indicators; seeds 42, 43, 44.

## Determinism

- Seeds are fixed: split seeds 42/43/44, `LinearSVC(random_state=0)`,
  `HistGradientBoostingClassifier(random_state=seed)`, `RandomState(42)` for the probe sample.
- Native thread pools are pinned to one thread before numpy is imported. The neighbour search
  uses four worker processes on fixed 400-row batches, so its result does not depend on the
  number of workers.
- Result files contain no timestamps, host names or absolute paths. Download times go to
  `artifacts/fetch_log.jsonl`, which is not committed.
- `results/data_provenance.json` describes remote copies. It changes if a mirror changes or
  becomes unreachable; the other result files depend only on the pinned CSV and the environment.

Check made on 2026-12-17: `CLEAN=1 FORCE_DOWNLOAD=1 ./run_all.sh` was run twice in a row and the
two `results/` directories were compared with `diff -r`: no differences
(exit status 0): the seven result files and `MANIFEST.sha256` are byte-identical. The runs took
5 min 43 s and 5 min 37 s.

## Reproduction of the v1 pilot

Full tables: `results/pilot_reproduction.md` (and `.json`). Two comparisons are made.

A. Every leaf value of the v1 output files `p1.json`, `p2.json`, `p3.json` against the value at
the same position in the new results. B. Every number in the v1 prose record (`pilot.numbers`,
plus the figures quoted in `pilot.findings` and `pilot.method` of `v1-review-records.json`),
with the reproduced value rounded to the precision v1 printed.

Tolerance: counts, strings and lists must be equal. Floats from the v1 JSON files are "exact" if
equal as IEEE doubles and "within tolerance" if they differ by at most 1e-4. Prose numbers are
"exact" if equal at the printed precision, "consistent" if v1 gave a range or an approximation
and every reproduced value lies inside it.

| Comparison | Values | exact | within tolerance | consistent | MISMATCH |
| --- | ---: | ---: | ---: | ---: | ---: |
| A. v1 JSON leaf values | 415 | 404 | 11 | n/a | 0 |
| B. v1 prose numbers | 273 | 264 | n/a | 6 | 3 |

Every count, rate, split metric, shortcut rate, metadata-only score and probe result that v1
computed is reproduced: all 415 values of the v1 output files agree, 404 of them bit for bit.

The neighbour arrays and cluster labels were also compared, once and by hand, with the arrays v1
had cached: best-neighbour cosines and indices bit-identical, the same set of >= 0.8 pairs
(272,680 directed pairs for `word12`, 357,076 for `char5`), identical cluster labels.

### The values within tolerance

Eleven floats of the payload probe (margins of the seed-42 model) differ from v1 by at most
9.0e-07. v1 did not seed `LinearSVC`, so its coordinate order came from an unseeded generator
and the solution is reached to solver tolerance only. Step 03 measures this: refitting the six
split models with five solver seeds each changes a decision score by at most 3.6e-05 and changes
no prediction and no metric.

### The mismatches

All three are statements in the v1 prose that disagree with the data or with v1's own output
file. None is a difference between the v1 computation and this one.

1. Pair 5451 / 2741, "client name ... removed". Not so: only the header line
   "Company: Dyson Corp." is missing from the fraudulent posting; "Dyson" still occurs eight
   times in its description. The other 25 statements about the five illustrative pairs hold.
2. Unigram model "F1 0.868" in `pilot.method`. v1's own `p3.json` has 0.86957, and so does the
   reproduction (0.870 at three decimals).
3. Unigram model "PR-AUC 0.942" in `pilot.method`. v1's own `p3.json` has 0.92837, and so does
   the reproduction (0.928).

For 2 and 3 the source of the prose figures was not found. Six nearby unigram settings were
tried by hand (min_df 1/3/5, no sublinear tf, scikit-learn defaults, English stop words); they
give F1 0.828 to 0.866 and PR-AUC 0.908 to 0.931. The figures should be corrected to
0.870 / 0.928 wherever the v1 report quotes them.

## Known deviations from the v1 scripts

| v1 | Harness | Effect |
| --- | --- | --- |
| `LinearSVC` without `random_state` | `random_state=0` | margins differ by < 1e-6; no metric changes (see above) |
| pairs cached at cosine >= 0.8 | pairs cached at >= 0.5, filtered to 0.8 when used | none at 0.8 (same pair set); allows other thresholds later |
| normalisation with pandas string methods | Python `str.lower` and `re` | none (strings identical for all rows) |
| neighbour search in one process | four worker processes, same batches | none (arrays bit-identical) |
| cluster labels as returned by scipy | renumbered by smallest row index | none (labels identical) |
| dataset path given on the command line | fixed path, checksum verified on every load | none |

## Limits of what this harness shows

- It reproduces v1's numbers with v1's method. It does not test whether that method is the right
  one: the group-aware split changes test-set composition as well as leakage, there is no
  size-matched control yet, and three seeds give a wide spread (F1 sd 0.11 on the group split).
- One model family (TF-IDF + LinearSVC, untuned, fixed threshold). No encoder was run.
- TF-IDF cosine measures lexical overlap; paraphrased copies are not detected.
- The reproduction was run in the same cloud image as v1 (v1 did not record its library
  versions). Agreement shows that the pipeline is deterministic and correctly described, not
  that the numbers are stable across library versions.

## Controlled linear experiment (task R2)

Question (claim C1): with a fixed TEST set, how much does performance drop when the training rows
that are near-duplicates of TEST items are removed, net of removing as many rows per class at
random, and how much of that is exact duplicates? The design, primary contrast and decision rule
were written to `results/controlled_experiment_plan.md` before any purged or control condition was
trained. Full results: `results/controlled_experiment.md` (machine-readable:
`results/controlled_experiment_summary.json`, `controlled_experiment_effects.csv.gz`,
`controlled_experiment_long.csv.gz`).

| Path | Content |
| --- | --- |
| `src/r2lib.py` | shared R2 code: per-condition TF-IDF (training rows only), models M1-M4, metrics and threshold policies |
| `src/10_r2_similarity.py` | word12 / char5 pairs with cosine >= 0.6, exact-duplicate groups, clusters at 0.8, token-count matrices -> `results/r2_similarity.json` |
| `src/11_r2_feature_check.py` | per-condition features vs. per-condition `TfidfVectorizer` on 3 partitions -> `results/r2_feature_check.json` |
| `src/12_r2_conditions.py` | 30 partitions (split seeds 42-71) and the training rows of every condition -> `results/r2_conditions.json` |
| `src/13_r2_models.py` | 2,190 units (model x partition x condition), each a main and a clean-validation fit; checkpoint per unit in `artifacts/r2/runs/` |
| `src/14_r2_sanity.py` | label-permutation and row-order runs -> `results/r2_sanity_runs.json` |
| `src/15_r2_analysis.py` | paired effects, Nadeau-Bengio intervals, cluster bootstrap, per-item analysis, report |
| `src/16_r2_rerun_check.py` | comparison of a second run with the first (not in `run_all.sh`) -> `results/r2_rerun_check.json` |

Features: the "exact" back-end (a `CountVectorizer` index over all rows; per condition, columns
with training df < 2 dropped and `TfidfTransformer` fitted on the training rows) reproduces
per-condition `TfidfVectorizer` matrices to 6.5e-16 and the v1 random-split AP/F1 bit for bit.
The hashed back-end asked for in the task (2**21) was checked too (AP within 0.0045, F1 within
0.015) and not used.

Primary result (M1 = v1's TF-IDF word 1-2 gram + LinearSVC, K = 30 partitions):
delta_leak_R(0.8) = AP(CONTROL-R(0.8)) - AP(PURGED(0.8)) = +0.0757, Nadeau-Bengio corrected 95%
interval [+0.0547, +0.0967], positive in 30 of 30 partitions; recall at FPR 1% +0.110
[+0.076, +0.143]. Both co-primaries "supported" under the pre-specified rule. FULL -> PURGED(0.8)
costs 0.088 AP, FULL -> size-matched random removal 0.012. Exact duplicates of TEST rows account
for about a third of the drop (0.028 AP). The pattern holds for logistic regression, character
n-grams, a 1-NN lookup, every tau from 0.6 to 0.95, a redundancy-matched control, equal class
counts and a char-5-gram purge definition. All twelve sanity checks pass. What this shows is
sensitivity of TEST performance to removing lexically near-identical training rows; it shows no
mechanism (no memorisation claim), says nothing about transformers, and does not say which
estimate a deployment would face.

Reproducibility: the second run (2026-12-18) recomputed steps 10, 11, 12 and 14 from scratch and
133 of the 2,190 model units (all units of M1 partitions 42 and 71, and of M2, M3, M4 partition
42); every artifact, every recomputed unit (records and score vectors) and every R2 result file
was identical to the first run (`results/r2_rerun_check.json`). Runtime: steps 10-12 about 8
minutes; step 13 about 2 h 15 min from empty checkpoints with 3 worker processes (while another
job shared the 4 CPUs); steps 14-15 about 2.5 minutes.

## Reproduction of the v1 reviewer probes (task R3)

The v1 adversarial reviewers computed their own numbers on EMSCAD and on public Indonesian and
Ukrainian data, and several of their scripts were later lost or overwritten. Steps 20-26 compute
those numbers again with fixed seeds. Step 29 compares every claim with the reproduced value and
writes `results/reviewer_probes.md` and `results/reviewer_probes.json`, one row per claim.

| Path | Content |
| --- | --- |
| `src/rp_common.py` | shared helpers: verified dataset, neighbour cache, per-seed checkpoints, result writer (400 KB cap) |
| `src/rp_claims.py` | registry of the 99 reviewer-computed claims: quote, stated definition, recovered definition, getters, tolerances |
| `src/20_probe_cues.py` | the reviewers' regex cue counts (five surviving regex sets, written out verbatim), profile/logo, employment type, job_id, length |
| `src/21_probe_structure.py` | lexical similarity clusters at 0.6-0.95, cross-label and legitimate near-duplicate pairs, index distance, split cluster counts |
| `src/22_probe_purge.py` | attack 3.1: fixed test set, FULL / PURGED(t) / size-matched CONTROL(t), 10 seeds, plus four extra CONTROL draws |
| `src/23_probe_mitigation.py` | attack 2.1: dedup, cluster weights, template-token removal, payload augmentation (30 grouped splits), random vs grouped (20 splits) |
| `src/24_probe_interventions.py` | attacks 5.1 and 6.1: metadata toggles, hash masking, text insertions, payload augmentation |
| `src/25_probe_conformal.py` | attacks 7.0 and 7.1: split-conformal miss rates, auto-clear shares, subgroups |
| `src/26_probe_external.py` | attacks 0.1, 4.0 and 4.1: Mafindo, TurnBackHoax and Djinni counts (public downloads into `data/`, never committed; `--offline` reuses them) |
| `src/29_reviewer_probes_report.py` | claim-by-claim comparison and status |

Result: 80 of 99 claims are REPRODUCED and 9 are SENSITIVE: the value depends on a choice the
record does not state, such as the regex set, the seed set, the arms included, or an unrecorded
random subsample. (The R4 replication changed RP39 from REPRODUCED to SENSITIVE: it matched only
under CONTROL draw 0, and two of the five draws fall outside its tolerance; see
`results/replication_report.md`.) 10 are NOT-REPRODUCIBLE: their inputs are lost, they are human readings of
14-posting samples, or they are web-state observations. None is REPRODUCED-DIFFERENT. In the
attack-3.1 design, FULL and PURGED match the reviewer's surviving per-seed output exactly on all
10 seeds, so the only differences come from the random CONTROL subsample. The probes describe
*sensitivity to near-duplicate removal* within *lexical similarity clusters*; they do not show
memorisation and support no causal reading. Runtime from empty checkpoints: about 2-2.5 hours on one
process (steps 22 and 23 dominate); from checkpoints: about 2.5 minutes.

## Exploratory: Naude et al. (2023) fraud types (task R5)

Naude, Adebayo & Nanda (AI & Society 2023, doi:10.1007/s00146-022-01469-0) released human-assigned
fraud-type labels for the EMSCAD fraudulent postings (identity theft, corporate identity theft,
multi-level marketing) in https://github.com/fjtrepo/fraudulentjobtypes. The release has no
`job_id`, anonymised text, an upsampled type 3 and **no licence file**: it is cloned into
`data/naude/` (git-ignored) and nothing row-level is committed. Full report:
`results/naude_types.md` (machine-readable: `results/naude_types.json`).

| Path | Content |
| --- | --- |
| `src/30_fetch_naude.py` | clone at commit `566f4c3d7f07beb0b59507c9792f96fe86c3aca4`, verify the CSV sha256 (`d63a0a3a...cf04`) -> `results/naude_provenance.json` |
| `src/31_map_naude.py` | fuzzy mapping of every EMSCAD fraud row to a release text group (Jaccard of token sets, placeholders and digits removed, primary threshold 0.5, sensitivity 0.5-0.9) and its audit -> `results/naude_mapping.json`; per-row mapping only in `artifacts/naude/mapping.npz` |
| `src/32_types_exposure.py` | types x lexical similarity clusters (0.8), near-duplicate structure, metadata, and recall by type x exposure for FULL / PURGED(0.8) / size-matched CONTROL on 30 partitions (seeds 42-71), cluster bootstrap; checkpoints per partition in `artifacts/naude/runs/` |
| `src/33_naude_report.py` | merges the above into `results/naude_types.json` and `results/naude_types.md` |

Mapping: 862 of 866 EMSCAD fraud rows match (856 typed: 556 / 234 / 66; 6 tie between types;
4 unmatched, the four ads the release does not type). Every legitimate EMSCAD row that reaches the
threshold is a cross-label near-duplicate inside EMSCAD. FULL and PURGED reproduce the task-R2
values exactly (same AP on all 30 partitions). Everything in this section is EXPLORATORY: the
labels have no reported agreement and no "none" category, and they label the fraud scheme, not
the presence of human-observable textual evidence, so they cannot test C3. Runtime: about 30-45
minutes for the 90 linear fits with one process; about 30 seconds from checkpoints.

## Independent replication and adversarial review (task R4)

Full report: `results/replication_report.md`.

| Path | Content |
| --- | --- |
| `src/90_independent_check.py` | own re-implementation (no import from `src/`) of FULL / PURGED(0.8) / CONTROL-R(0.8) with word 1-2 gram TF-IDF + LinearSVC on the R2 partitions, plus a NEXT-NEAREST probe (the same per-class number of the most TEST-similar rows below cosine 0.8 removed); checks the R2 condition files of partitions 0-2 -> `results/replication_independent.json`; checkpoints in `artifacts/replication/` |
| `src/91_naude_mapping_check.py` | re-maps the Naude types by a different route (char 3-5 gram TF-IDF cosine on title + description) and counts disagreements with R5 -> `results/replication_naude_check.json` (aggregates only) |

Clean-room re-run (fresh download, empty `data/` and `artifacts/`): steps 00-12, 14, 15, 20, 21, 26,
29, 30, 31, 33 in full; steps 13, 22-25 and 32 on a subset of their checkpoint units (233 of 2,190
R2 model units, 11 of 139 R3 units, 3 of 30 R5 partitions), the rest copied from the original run.
Every result file and every recomputed unit is byte-identical to the original, except the kernel
build string in `environment.json`. Two bugs in `src/29_reviewer_probes_report.py` were fixed
(RP39 is now SENSITIVE, so the R3 counts are 80 / 9 / 10; a failed network fetch in step 26 now
gives PENDING instead of crashing step 29). The NEXT-NEAREST probe shows that about half of the R2
primary contrast (AP) also appears when equally many of the most TEST-similar rows *below* the 0.8
threshold are removed instead of the near-duplicates; see the report before using delta_leak_R as an
effect specific to near-duplicates.

## Simulation-based power and precision for the revised design (task R6)

Full report: `results/power_sim.md` (machine-readable: `results/power_sim.json`). It feeds the design
document `docs/research/job-scam-novelty/v2/revisi-konstruk-dan-statistik.md`.

| Path | Content |
| --- | --- |
| `src/40_power_sim.py` | trains nothing and creates no label. Reads the R2 cluster / condition artifacts, the saved M1 TEST scores (FULL, PURGED@0.8, CONTROL-R@0.8 draws 0-4) and `results/replication_independent.json`. (A) chaining of the 0.8 lexical similarity clusters and recall at FPR 1% by training similarity per condition (exploratory, post hoc); (B) C1: global cluster bootstrap of the 30-partition means, NB and cluster-level MDE and equivalence margins, NEXT-NEAREST decomposition, encoder planning; (C) C2: precision of the share of fraud texts without human-observable textual evidence by sample size, sampling design and annotator agreement; (D) operating characteristics of a pilot kappa gate; (E) C3: power on the real partition / item / cluster structure with simulated evidence labels; (F) binomial tables for C4 / C5 -> `results/power_sim.json`, `results/power_sim.md` |

Evidence labels are simulated: nothing in R6 estimates how much EMSCAD fraud carries
human-observable textual evidence. The script recomputes recall at FPR 1% and AP from the saved
scores and checks them against the R2 records (210 units, max difference 0), and checks the
within-partition cluster bootstrap against R2 section 9. Seeded (`numpy.random.default_rng` with
fixed integer tuples), one thread, no timestamps; two runs give byte-identical output. Runtime: about
4 minutes on one CPU. Every assumption is listed at the end of `results/power_sim.md`.

## Closed-form power addendum after the independent verification (task R6b)

Full report: `results/power_addendum.md` (machine-readable: `results/power_addendum.json`). Written
after the independent post-decision verification of the G0 decision (2026-12-18), so that the power
figures it cites come from a committed script and not from an agent's arithmetic.

| Path | Content |
| --- | --- |
| `src/41_power_addendum.py` | reads `results/power_sim.json` only; trains nothing, reads no dataset row, creates no label. (H2.2) effective fraud n of the 713-text census (text-weighted, cluster-robust SE) and of the one-text-per-cluster design (519 texts, cluster-weighted), both from the half-width with true labels (part C), MDE80 on the true scale after symmetric label-error attenuation (adjudicated accuracy of part C) at alpha 0.05 and at the first Holm step 0.025, attainable equivalence margin, and the floor with unlimited legit texts, for 150-2000 legit texts; (H1.1) upper-tail power at the SESOI of the near-duplicate-specific contrast under the combined SE of part B -> `results/power_addendum.json`, `results/power_addendum.md` |

Normal approximation only; the legit arm is assumed to be a simple random sample of unique texts
(design effect 1). The simulation asked for by RV3(e) of the G0 decision is not done here.
Deterministic; two runs give byte-identical output.

