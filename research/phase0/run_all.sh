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

# Checksums of every committed result file (the manifest itself excluded).
( cd results && find . -maxdepth 1 -type f ! -name MANIFEST.sha256 -printf '%f\n' | LC_ALL=C sort | xargs sha256sum ) > results/MANIFEST.sha256
echo
echo "=== results/MANIFEST.sha256 ==="
cat results/MANIFEST.sha256
