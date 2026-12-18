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
