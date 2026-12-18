"""R2 step 9 - sanity runs that need extra model fits (M1 only).

1. Label permutation: FULL training rows with permuted training labels
   (partitions 0-4); TEST AP should be near the TEST base rate.
2. Row-order invariance: partition 0, conditions FULL and PURGED@0.8, refitted
   with the training rows, VAL rows and TEST rows in a shuffled order; scores
   are mapped back to the original order and compared with step 13.

(The other checks - no TEST/VAL row in training, PURGED purity, CONTROL
counts, identical TEST/VAL, features fitted on training rows, char 5-gram
purge definition - are computed from the step-12/13 outputs in step 15.)

Checkpoint: artifacts/r2/sanity/<name>.json per run.  Output:
results/r2_sanity_runs.json
"""

from __future__ import annotations

import importlib.util
import multiprocessing

import numpy as np
from sklearn.metrics import average_precision_score

import common as C
import r2lib as R

SANITY_DIR = R.R2_DIR / "sanity"
N_PERMUTATION_PARTITIONS = 5
_STATE: dict = {}


def _load(path_name, module_name):
    spec = importlib.util.spec_from_file_location(module_name, C.ROOT / "src" / path_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def permutation_run(seed):
    path = SANITY_DIR / f"permutation_{seed}.json"
    if path.exists():
        return R.read_json(path)
    y = _STATE["y"]
    part = _STATE["cond"].load_partition(seed)
    train, test = part["conds"]["FULL"], part["test"]
    rng = R.rng_for(seed, "PERMUTED", None, 0)
    y_perm = rng.permutation(y[train])
    counts = R.load_counts("exact")
    X_tr, (X_te,), _ = R.tfidf_features(counts, train, [test])
    s_test = R.fit_score("M1", X_tr, y_perm, [X_te])[0]
    out = dict(seed=seed, ap_permuted=float(average_precision_score(y[test], s_test)),
               base_rate=float(y[test].mean()), labels_changed=int((y_perm != y[train]).sum()))
    R.write_json_atomic(path, out)
    return out


def roworder_run(task):
    seed, key = task
    path = SANITY_DIR / f"roworder_{seed}_{key.replace('@', '_at_')}.json"
    if path.exists():
        return R.read_json(path)
    y = _STATE["y"]
    part = _STATE["cond"].load_partition(seed)
    train, val, test = part["conds"][key], part["val"], part["test"]
    rng = R.rng_for(seed, "ROWORDER", None, 0)
    tr_s, val_s, te_s = rng.permutation(train), rng.permutation(val), rng.permutation(test)
    counts = R.load_counts("exact")
    X_tr, (X_val, X_te), _ = R.tfidf_features(counts, tr_s, [val_s, te_s])
    s_val, s_test = R.fit_score("M1", X_tr, y[tr_s], [X_val, X_te])
    # map back to the original (sorted) order
    back_te = np.argsort(te_s)
    s_test = s_test[back_te]
    ref = _STATE["models"].load_unit("M1", seed, key)
    ap_new = float(average_precision_score(y[test], s_test))
    out = dict(seed=seed, condition=key, ap_reference=ref["record"]["ap"], ap_shuffled=ap_new,
               ap_abs_diff=abs(ap_new - ref["record"]["ap"]),
               max_abs_score_diff=float(np.abs(s_test - ref["s_test"]).max()),
               default_decisions_identical=bool(((s_test > 0) == (ref["s_test"] > 0)).all()))
    R.write_json_atomic(path, out)
    return out


def _dispatch(task):
    kind, arg = task
    return kind, (permutation_run(arg) if kind == "perm" else roworder_run(arg))


def main():
    SANITY_DIR.mkdir(parents=True, exist_ok=True)
    _, y = R.load_base()
    _STATE.update(y=y, cond=_load("12_r2_conditions.py", "r2_conditions"),
                  models=_load("13_r2_models.py", "r2_models"))
    R.load_counts("exact")
    tasks = [("perm", s) for s in R.partition_seeds(N_PERMUTATION_PARTITIONS)]
    tasks += [("row", (R.SEED0, "FULL")), ("row", (R.SEED0, "PURGED@0.8"))]
    with multiprocessing.get_context("fork").Pool(3) as pool:
        results = pool.map(_dispatch, tasks, chunksize=1)
    perm = [r for k, r in results if k == "perm"]
    row = [r for k, r in results if k == "row"]
    mean_ap = float(np.mean([r["ap_permuted"] for r in perm]))
    base = float(np.mean([r["base_rate"] for r in perm]))
    payload = dict(
        label_permutation=dict(
            runs=perm, mean_ap_permuted=mean_ap, mean_base_rate=base,
            criterion="mean permuted AP within +/-0.02 of the base rate and every run below 2 x base rate",
            passed=bool(abs(mean_ap - base) <= 0.02 and all(r["ap_permuted"] < 2 * r["base_rate"] for r in perm))),
        row_order=dict(
            runs=row, criterion="|AP(shuffled) - AP(original)| < 1e-3",
            passed=bool(all(r["ap_abs_diff"] < 1e-3 for r in row))),
    )
    C.write_json(C.RESULTS_DIR / "r2_sanity_runs.json", payload)
    print(payload)


if __name__ == "__main__":
    main()
