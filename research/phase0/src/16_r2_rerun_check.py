"""R2 reproducibility check: compare a second run of steps 10-15 with the first.

Not part of run_all.sh.  Procedure used (2026-12-18):

  1. first run: steps 10-15 -> artifacts/r2/, results/
  2. copy the R2 result files to a snapshot directory; mv artifacts/r2 artifacts/r2_run1
  3. second run from scratch: steps 10, 11, 12 (all recomputed); step 13 with the
     model units of run 1 copied in, EXCEPT the units listed in RECOMPUTED, which
     are deleted and recomputed; step 14 recomputed; step 15 recomputed
  4. python src/16_r2_rerun_check.py <snapshot dir>

It compares (a) every artifact file of steps 10-12 (arrays element by element),
(b) every recomputed model unit (metrics record and all score vectors,
bit for bit), (c) every R2 result file (bytes).  Output: results/r2_rerun_check.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import common as C
import r2lib as R

RUN1 = C.ARTIFACTS_DIR / "r2_run1"
RECOMPUTED = [("M1", 42), ("M1", 71), ("M2", 42), ("M3", 42), ("M4", 42)]
RESULT_FILES = ["r2_similarity.json", "r2_feature_check.json", "r2_conditions.json", "r2_sanity_runs.json",
                "controlled_experiment_long.csv.gz", "controlled_experiment_effects.csv.gz",
                "controlled_experiment_summary.json", "controlled_experiment.md"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same_npz(a: Path, b: Path) -> bool:
    with np.load(a) as x, np.load(b) as y:
        if sorted(x.files) != sorted(y.files):
            return False
        return all(np.array_equal(x[k], y[k]) for k in x.files)


def main():
    snapshot = Path(sys.argv[1])
    out = {"recomputed_units": [], "artifacts_10_12": {}, "result_files": {}}
    for name in ["edges_word12_06.npz", "edges_char5_06.npz"]:
        out["artifacts_10_12"][name] = same_npz(R.R2_DIR / name, RUN1 / name)
    for name in ["exact_groups.npy", "clusters_word12_t80.npy", "clusters_char5_t80.npy"]:
        out["artifacts_10_12"][name] = bool(np.array_equal(np.load(R.R2_DIR / name), np.load(RUN1 / name)))
    for name in ["counts_word12_exact.npz", "counts_word12_hash.npz", "counts_char35_hash.npz"]:
        a, b = sp.load_npz(R.R2_DIR / name), sp.load_npz(RUN1 / name)
        out["artifacts_10_12"][name] = bool(a.shape == b.shape and (a != b).nnz == 0)
    parts = sorted((R.R2_DIR / "conditions").glob("part_*.npz"))
    out["artifacts_10_12"]["condition_partitions"] = dict(
        n=len(parts), identical=sum(same_npz(p, RUN1 / "conditions" / p.name) for p in parts))
    n_units = 0
    n_same = 0
    for model, seed in RECOMPUTED:
        for path in sorted((R.R2_DIR / "runs" / model / str(seed)).glob("*.npz")):
            ref = RUN1 / "runs" / model / str(seed) / path.name
            with np.load(path) as x, np.load(ref) as y:
                same = (json.loads(str(x["record"])) == json.loads(str(y["record"]))
                        and all(np.array_equal(x[k], y[k]) for k in ("s_test", "s_val", "s_test_clean", "s_val_clean")))
            n_units += 1
            n_same += int(same)
            if not same:
                out["recomputed_units"].append(f"DIFFERS: {model}/{seed}/{path.name}")
    out["recomputed_units_summary"] = dict(units=n_units, identical=n_same, blocks=[f"{m}/{s}" for m, s in RECOMPUTED])
    for name in RESULT_FILES:
        a, b = C.RESULTS_DIR / name, snapshot / name
        out["result_files"][name] = dict(identical=bool(a.exists() and b.exists() and sha(a) == sha(b)), sha256=sha(a))
    out["all_identical"] = bool(all(v if isinstance(v, bool) else v["n"] == v["identical"]
                                    for v in out["artifacts_10_12"].values())
                                and n_units == n_same and n_units > 0
                                and all(v["identical"] for v in out["result_files"].values()))
    C.write_json(C.RESULTS_DIR / "r2_rerun_check.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
