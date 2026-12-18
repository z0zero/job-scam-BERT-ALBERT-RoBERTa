"""R2 step 4/5 - fit M1-M4 on every condition of every partition and score them.

    python src/13_r2_models.py                 # M1 M2 M4 M3, 3 workers
    python src/13_r2_models.py --models M1     # one model
    python src/13_r2_models.py --workers 2

One unit = (model, partition, condition).  Each unit fits two models of the
same kind: the main model on the condition's training rows, and the
"clean-validation" model on the same rows minus training rows with cosine
>= 0.8 to any VAL row (threshold policy (d)).  Features are refitted on the
training rows of each model (per-condition min_df=2 + TF-IDF).

Checkpoint: every unit is written to
artifacts/r2/runs/<model>/<seed>/<condition>.npz (metrics as JSON + scores)
as soon as it is done; a rerun skips units whose file exists and was produced
with the same definition hash.  Delete artifacts/r2/runs/ to recompute.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import multiprocessing
import time

import numpy as np

import common as C
import r2lib as R

RUN_DIR = R.R2_DIR / "runs"
RUN_VERSION = "r2-runs-v1"
MODEL_PARTITIONS = {"M1": R.K_PARTITIONS, "M2": R.K_PARTITIONS, "M3": 10, "M4": R.K_PARTITIONS}
MODEL_COUNTS = {"M1": "exact", "M2": "exact", "M3": "char35", "M4": "exact"}
_STATE: dict = {}


def _conditions_module():
    spec = importlib.util.spec_from_file_location("r2_conditions", C.ROOT / "src" / "12_r2_conditions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def primary_backend() -> str:
    return C.read_json(C.RESULTS_DIR / "r2_feature_check.json")["primary_backend"]


def run_hash(model: str) -> str:
    text = "|".join([RUN_VERSION, model, MODEL_COUNTS[model], _STATE.get("cond_definition", ""),
                     str(R.VAL_PURGE_TAU), str(R.SVC_C), str(R.MIN_DF)])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def keys_for(model: str, part_keys):
    if model == "M1":
        return list(part_keys)
    five = []
    for key in part_keys:
        base = key.split("#")[0]
        if base in R.FIVE_CONDITIONS:
            five.append(key)
    return five


def unit_path(model, seed, key):
    safe = key.replace("@", "_at_").replace("#", "_d")
    return RUN_DIR / model / str(seed) / f"{safe}.npz"


def unit_done(model, seed, key) -> bool:
    path = unit_path(model, seed, key)
    if not path.exists():
        return False
    try:
        with np.load(path) as stored:
            return json.loads(str(stored["record"]))["run_hash"] == run_hash(model)
    except Exception:
        return False


def run_unit(task):
    model, seed, key = task
    t0 = time.time()
    y = _STATE["y"]
    part = _STATE["load_partition"](seed)
    train = part["conds"][key]
    val, test = part["val"], part["test"]
    clean = train[~np.isin(train, part["val_neighbours"])]
    counts = R.load_counts(MODEL_COUNTS[model])
    if model == "M1" and _STATE["backend"] != "exact":
        raise RuntimeError("primary back-end is not 'exact'; this script implements only that path")
    X_tr, (X_val, X_te), info = R.tfidf_features(counts, train, [val, test])
    s_val, s_test = R.fit_score(model, X_tr, y[train], [X_val, X_te])
    Xc_tr, (Xc_val, Xc_te), info_c = R.tfidf_features(counts, clean, [val, test])
    s_val_c, s_test_c = R.fit_score(model, Xc_tr, y[clean], [Xc_val, Xc_te])
    metrics = R.evaluate(model, y[val], s_val, y[test], s_test, s_val_c, s_test_c)
    base, _, draw = key.partition("#")
    record = dict(
        run_hash=run_hash(model), model=model, seed=seed, condition=key, base=base,
        draw=int(draw) if draw else 0,
        n_train=int(len(train)), n_fraud=int(y[train].sum()), n_legit=int((y[train] == 0).sum()),
        n_clean_train=int(len(clean)), n_features=info["n_features"], n_features_clean=info_c["n_features"],
        min_train_df_kept=info["min_train_df_kept"],
        idf_check=bool(abs(info["idf_max"] - info["idf_max_expected"]) < 1e-9),
        train_val_test_overlap=int(np.isin(train, np.concatenate([val, test])).sum()
                                   + np.isin(clean, np.concatenate([val, test])).sum()),
        test_crc=R.array_crc(test), val_crc=R.array_crc(val), train_crc=R.array_crc(train),
        **metrics)
    path = unit_path(model, seed, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, record=np.array(json.dumps(record, sort_keys=True)), s_test=s_test, s_val=s_val,
             s_test_clean=s_test_c, s_val_clean=s_val_c)
    tmp.replace(path)
    return model, seed, key, time.time() - t0, metrics["ap"]


def load_unit(model, seed, key):
    with np.load(unit_path(model, seed, key)) as stored:
        out = {k: stored[k] for k in ("s_test", "s_val", "s_test_clean", "s_val_clean")}
        out["record"] = json.loads(str(stored["record"]))
    return out


def setup_state():
    cond = _conditions_module()
    texts, y = R.load_base()
    del texts
    _STATE.update(y=y, load_partition=cond.load_partition, cond_definition=cond.definition_hash(),
                  backend=primary_backend())
    return cond


def all_tasks(models):
    cond = _conditions_module()
    tasks = []
    for model in models:
        for seed in R.partition_seeds(MODEL_PARTITIONS[model]):
            part_keys = [str(k) for k in cond.load_partition(seed)["keys"]]
            tasks += [(model, seed, key) for key in keys_for(model, part_keys)]
    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["M1", "M2", "M4", "M3"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    workers = max(1, min(args.workers, 3))
    setup_state()
    tasks = all_tasks(args.models)
    todo = [t for t in tasks if not unit_done(*t)]
    print(f"units: {len(tasks)}, to run: {len(todo)}", flush=True)
    for name in {MODEL_COUNTS[m] for m in args.models}:
        R.load_counts(name)                 # load before forking: shared copy-on-write
    t_start = time.time()
    if todo:
        with multiprocessing.get_context("fork").Pool(workers, maxtasksperchild=50) as pool:
            for i, (model, seed, key, secs, ap) in enumerate(pool.imap_unordered(run_unit, todo, chunksize=1)):
                if i % 10 == 0 or i == len(todo) - 1:
                    print(f"[{i + 1}/{len(todo)}] {model} {seed} {key} {secs:.1f}s AP={ap:.4f} "
                          f"elapsed {time.time() - t_start:.0f}s", flush=True)
    missing = [t for t in tasks if not unit_done(*t)]
    print("missing units:", len(missing))
    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
