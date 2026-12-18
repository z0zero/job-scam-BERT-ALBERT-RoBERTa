#!/usr/bin/env bash
# Phase 0 (gate G0) - run the whole reproduction chain in order.
#
#   ./run_all.sh                     use cached downloads and neighbour caches if present
#   CLEAN=1 ./run_all.sh             delete artifacts/ caches first (full recomputation)
#   FORCE_DOWNLOAD=1 ./run_all.sh    re-download every dataset copy
#   OFFLINE=1 ./run_all.sh           no network: verify the local CSV only, keep data_provenance.json
#   PYTHON=/path/to/python ./run_all.sh
#
# Every step is also runnable on its own as `python src/NN_name.py` from this directory.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0

if [ "${CLEAN:-0}" = "1" ]; then
    rm -f artifacts/nn_*.npz artifacts/clusters_*.npy
fi

FETCH_ARGS=()
if [ "${OFFLINE:-0}" = "1" ]; then
    FETCH_ARGS=(--offline)
elif [ "${FORCE_DOWNLOAD:-0}" = "1" ]; then
    FETCH_ARGS=(--force)
fi

step() { echo; echo "=== $* ==="; "$PY" "$@"; }

step src/00_fetch_data.py "${FETCH_ARGS[@]}"
step src/00b_environment.py
step src/01_duplicates.py
step src/02_cross_label.py
step src/03_pilot_models.py
step src/03b_pilot_report.py

# R2 - controlled linear experiment (FULL / EXACT-DEDUP / CONTROL / PURGED); see
# results/controlled_experiment_plan.md.  Steps 12-14 resume from artifacts/r2/
# (CLEAN_R2=1 deletes those caches first; a full recomputation takes about 3 hours
# with 3 worker processes).
if [ "${CLEAN_R2:-0}" = "1" ]; then
    rm -rf artifacts/r2
fi
step src/10_r2_similarity.py
step src/11_r2_feature_check.py
step src/12_r2_conditions.py 3
step src/13_r2_models.py --workers 3
step src/14_r2_sanity.py
step src/15_r2_analysis.py

# R3 - reproduction of the numbers the v1 reviewers computed (results/reviewer_probes.md).
# Steps 22-25 resume per seed from artifacts/reviewer_probes/ (CLEAN_RP=1 deletes them;
# a full recomputation takes about 2-2.5 hours with one process).  Step 26 downloads the
# public Mafindo, TurnBackHoax and Djinni samples into data/ (git-ignored, never committed);
# with OFFLINE=1 it reuses the local copies.
if [ "${CLEAN_RP:-0}" = "1" ]; then
    rm -rf artifacts/reviewer_probes
fi
EXT_ARGS=()
if [ "${OFFLINE:-0}" = "1" ]; then
    EXT_ARGS=(--offline)
fi
step src/20_probe_cues.py
step src/21_probe_structure.py
step src/22_probe_purge.py
step src/23_probe_mitigation.py
step src/24_probe_interventions.py
step src/25_probe_conformal.py
step src/26_probe_external.py "${EXT_ARGS[@]}"
step src/29_reviewer_probes_report.py

# R5 - EXPLORATORY: public fraud-type labels of Naude, Adebayo & Nanda (2023) mapped onto
# EMSCAD (results/naude_types.md).  Step 30 clones github.com/fjtrepo/fraudulentjobtypes at a
# pinned commit into data/naude/ (git-ignored; the release has no licence, so nothing row-level
# is committed).  Step 32 resumes per partition from artifacts/naude/runs/ (CLEAN_NAUDE=1
# deletes them; a full recomputation takes about 30-45 minutes with one process).
if [ "${CLEAN_NAUDE:-0}" = "1" ]; then
    rm -rf artifacts/naude/runs
fi
NAUDE_ARGS=()
if [ "${OFFLINE:-0}" = "1" ]; then
    NAUDE_ARGS=(--offline)
fi
step src/30_fetch_naude.py "${NAUDE_ARGS[@]}"
step src/31_map_naude.py
step src/32_types_exposure.py
step src/33_naude_report.py

# R4 - independent replication checks (results/replication_report.md).  Step 90 re-implements the
# R2 primary contrast without importing src/ and adds the NEXT-NEAREST probe; it resumes per
# partition from artifacts/replication/ (CLEAN_R4=1 deletes them; about 1.5 minutes per partition,
# 30 partitions, one process).  Step 91 re-maps the Naude types by a different similarity route.
if [ "${CLEAN_R4:-0}" = "1" ]; then
    rm -rf artifacts/replication
fi
step src/90_independent_check.py --k 30
step src/91_naude_mapping_check.py

# Checksums of every committed result file (the manifest itself excluded).
( cd results && find . -maxdepth 1 -type f ! -name MANIFEST.sha256 -printf '%f\n' | LC_ALL=C sort | xargs sha256sum ) > results/MANIFEST.sha256
echo
echo "=== results/MANIFEST.sha256 ==="
cat results/MANIFEST.sha256
