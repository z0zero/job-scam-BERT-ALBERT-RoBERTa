"""R2 step 3 - partitions and training-set conditions (no model is fitted here).

For each of K = 30 partitions (split seed 42 + p): TEST and VAL are fixed by
``common.split_random``; the remaining 70% is the FULL training pool.  The
training rows of every condition are written to
artifacts/r2/conditions/part_<seed>.npz together with the exposure flags used
in step 7.  A partition file that already exists and carries the same
definition hash is reused (resume).

Descriptors per condition (n per class, prior, distinct fraud lexical clusters,
mean max-similarity of TEST to train) and the set-level sanity checks go to
results/r2_conditions.json.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import sys

import numpy as np

import common as C
import r2lib as R

COND_DIR = R.R2_DIR / "conditions"
DEFINITION_VERSION = "r2-conditions-v1"
N_CHAR5_PARTITIONS = 10
_STATE: dict = {}


def definition_hash() -> str:
    text = "|".join([DEFINITION_VERSION, str(R.TAUS), str(R.N_DRAWS_R), str(R.N_DRAWS_N_MAIN),
                     str(R.VAL_PURGE_TAU), str(R.CONDITION_CODES)])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def per_class_draw(rng, candidates_by_class, counts, fill_by_class=None):
    """Draw counts[c] rows per class uniformly from candidates; fill a shortfall from fill pool."""
    chosen, shortfall = [], {}
    for cls in (1, 0):
        cand = np.sort(candidates_by_class[cls])
        need = int(counts[cls])
        if need <= len(cand):
            chosen.append(rng.choice(cand, need, replace=False))
            shortfall[cls] = 0
        else:
            chosen.append(cand)
            short = need - len(cand)
            shortfall[cls] = short
            fill = np.sort(np.setdiff1d(fill_by_class[cls], cand))
            if short > len(fill):
                raise RuntimeError("fill pool too small")
            chosen.append(rng.choice(fill, short, replace=False))
    return np.sort(np.concatenate(chosen)), shortfall


def build_partition(seed: int):
    y, edge, edge_c5, groups = _STATE["y"], _STATE["edge"], _STATE["edge_c5"], _STATE["groups"]
    n = len(y)
    pool, val, test = C.split_random(y, seed)
    pool = np.sort(pool)
    val = np.sort(val)
    test = np.sort(test)
    m_pool, m_val, m_test = R.mask_of(pool, n), R.mask_of(val, n), R.mask_of(test, n)
    fraud, legit = y == 1, y == 0
    conds: dict = {}
    info: dict = {}

    conds["FULL"] = pool
    test_groups = np.unique(groups[test])
    exdT = pool[~np.isin(groups[pool], test_groups)]
    conds["EXACT-DEDUP-T"] = exdT
    _, first = np.unique(groups[exdT], return_index=True)
    conds["EXACT-DEDUP-G"] = np.sort(exdT[first])

    test_nb = {}
    for tau in R.TAUS:
        nb = R.neighbour_mask(edge, n, m_test, m_pool, tau)
        test_nb[tau] = nb
        conds[f"PURGED@{R.tau_key(tau)}"] = pool[~nb[pool]]
    tv_nb = R.neighbour_mask(edge, n, m_test | m_val, m_pool, 0.8)
    conds["PURGED-TV@0.8"] = pool[~tv_nb[pool]]

    for tau in R.TAUS:
        t = R.tau_key(tau)
        nb = test_nb[tau]
        counts = {1: int((nb & m_pool & fraud).sum()), 0: int((nb & m_pool & legit).sum())}
        all_by_class = {1: np.flatnonzero(m_pool & fraud), 0: np.flatnonzero(m_pool & legit)}
        for d in range(R.N_DRAWS_R):
            removed, _ = per_class_draw(R.rng_for(seed, "CONTROL-R", tau, d), all_by_class, counts)
            conds[f"CONTROL-R@{t}#{d}"] = np.setdiff1d(pool, removed)
        non_nb = {1: np.flatnonzero(m_pool & ~nb & fraud), 0: np.flatnonzero(m_pool & ~nb & legit)}
        nb_by_class = {1: np.flatnonzero(m_pool & nb & fraud), 0: np.flatnonzero(m_pool & nb & legit)}
        n_draws_n = R.N_DRAWS_N_MAIN if tau == R.MAIN_TAU else 1
        for d in range(n_draws_n):
            removed, short = per_class_draw(R.rng_for(seed, "CONTROL-N", tau, d), non_nb, counts, nb_by_class)
            conds[f"CONTROL-N@{t}#{d}"] = np.setdiff1d(pool, removed)
            info[f"CONTROL-N@{t}#{d}"] = {"shortfall_fraud": short[1], "shortfall_legit": short[0]}
        redundant = R.neighbour_mask(edge, n, m_pool, m_pool, tau)
        red_by_class = {1: np.flatnonzero(m_pool & ~nb & redundant & fraud),
                        0: np.flatnonzero(m_pool & ~nb & redundant & legit)}
        # shortfall: first from the CONTROL-N pool (non-neighbours), then (if needed) from neighbours
        fill = {c: np.concatenate([non_nb[c], nb_by_class[c]]) for c in (1, 0)}
        rng = R.rng_for(seed, "CONTROL-M", tau, 0)
        chosen, short_m, short_n = [], {}, {}
        for cls in (1, 0):
            need = counts[cls]
            cand = red_by_class[cls]
            if need <= len(cand):
                chosen.append(rng.choice(cand, need, replace=False))
                short_m[cls] = short_n[cls] = 0
            else:
                chosen.append(cand)
                short_m[cls] = need - len(cand)
                rest = np.setdiff1d(non_nb[cls], cand)
                take = min(short_m[cls], len(rest))
                chosen.append(rng.choice(rest, take, replace=False))
                short_n[cls] = short_m[cls] - take
                if short_n[cls]:
                    chosen.append(rng.choice(nb_by_class[cls], short_n[cls], replace=False))
        conds[f"CONTROL-M@{t}#0"] = np.setdiff1d(pool, np.concatenate(chosen))
        info[f"CONTROL-M@{t}#0"] = {"shortfall_fraud": short_m[1], "shortfall_legit": short_m[0],
                                    "filled_from_test_neighbours_fraud": short_n[1],
                                    "filled_from_test_neighbours_legit": short_n[0],
                                    "redundant_candidates_fraud": int(len(red_by_class[1])),
                                    "redundant_candidates_legit": int(len(red_by_class[0]))}

    # EQUALISED design
    base = {"FULL-eq": conds["FULL"], "CONTROL-R-eq@0.8": conds["CONTROL-R@0.8#0"],
            "PURGED-eq@0.8": conds["PURGED@0.8"], "EXACT-DEDUP-T-eq": conds["EXACT-DEDUP-T"]}
    n_f = min(int(y[v].sum()) for v in base.values())
    n_l = min(int((y[v] == 0).sum()) for v in base.values())
    for name, rows in base.items():
        rng = R.rng_for(seed, name.split("@")[0], 0.8 if "@" in name else None, 0)
        keep = np.concatenate([rng.choice(rows[y[rows] == 1], n_f, replace=False),
                               rng.choice(rows[y[rows] == 0], n_l, replace=False)])
        conds[name] = np.sort(keep)

    # char 5-gram purge definition (sensitivity), partitions 0-9 only
    if seed < R.SEED0 + N_CHAR5_PARTITIONS:
        nb5 = R.neighbour_mask(edge_c5, n, m_test, m_pool, 0.8)
        conds["PURGED-char5@0.8"] = pool[~nb5[pool]]
        counts = {1: int((nb5 & m_pool & fraud).sum()), 0: int((nb5 & m_pool & legit).sum())}
        all_by_class = {1: np.flatnonzero(m_pool & fraud), 0: np.flatnonzero(m_pool & legit)}
        for d in range(R.N_DRAWS_R):
            removed, _ = per_class_draw(R.rng_for(seed, "CONTROL-R-char5", 0.8, d), all_by_class, counts)
            conds[f"CONTROL-R-char5@0.8#{d}"] = np.setdiff1d(pool, removed)

    # exposure flags for step 7 (TEST items) and VAL neighbours for clean validation
    exposure = {}
    for tau in R.TAUS:
        exposure[f"test_exposed@{R.tau_key(tau)}"] = R.neighbour_mask(edge, n, m_pool, m_test, tau)[test]
        exposure[f"test_legit_exposed_legit@{R.tau_key(tau)}"] = (
            R.neighbour_mask(edge, n, m_pool & legit, m_test & legit, tau)[test])
    val_nb = R.neighbour_mask(edge, n, m_val, m_pool, R.VAL_PURGE_TAU)

    keys = sorted(conds)
    payload = {"pool": pool, "val": val, "test": test, "val_neighbours": np.flatnonzero(val_nb),
               "definition": np.array(definition_hash()), "keys": np.array(keys),
               "info_json": np.array(json.dumps(info, sort_keys=True))}
    payload.update({f"cond::{k}": conds[k].astype(np.int64) for k in keys})
    payload.update({f"exp::{k}": v for k, v in exposure.items()})
    COND_DIR.mkdir(parents=True, exist_ok=True)
    path = COND_DIR / f"part_{seed}.npz"
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **payload)
    tmp.replace(path)
    return seed, info


def load_partition(seed: int) -> dict:
    with np.load(COND_DIR / f"part_{seed}.npz") as stored:
        out = {k: stored[k] for k in stored.files}
    out["conds"] = {k: out.pop(f"cond::{k}") for k in [str(x) for x in out["keys"]]}
    out["exposure"] = {k[5:]: out.pop(k) for k in list(out) if k.startswith("exp::")}
    return out


def partition_is_current(seed: int) -> bool:
    path = COND_DIR / f"part_{seed}.npz"
    if not path.exists():
        return False
    try:
        with np.load(path) as stored:
            return str(stored["definition"]) == definition_hash()
    except Exception:
        return False


def describe(seed, part, y, clusters, X_sim, edge):
    n = len(y)
    pool, val, test = part["pool"], part["val"], part["test"]
    S = (X_sim[test] @ X_sim[pool].T).toarray()        # independent dense product (float32)
    pos = {row: i for i, row in enumerate(pool)}
    rows, checks = [], []
    for key, train in part["conds"].items():
        cols = np.fromiter((pos[r] for r in train), np.int64, len(train))
        max_sim = S[:, cols].max(axis=1) if len(cols) else np.zeros(len(test))
        name, _, draw = key.partition("#")
        entry = dict(seed=seed, condition=key, base=name, draw=int(draw) if draw else 0,
                     n_train=int(len(train)), n_fraud=int(y[train].sum()), n_legit=int((y[train] == 0).sum()),
                     prior=float(y[train].mean()),
                     fraud_clusters=int(len(np.unique(clusters[train[y[train] == 1]]))),
                     mean_max_sim_test=float(max_sim.mean()),
                     share_test_ge_0p8=float((max_sim >= np.float32(0.8)).mean()))
        rows.append(entry)
        overlap = int(np.isin(train, np.concatenate([val, test])).sum())
        checks.append(dict(check="no_test_or_val_row_in_train", seed=seed, condition=key, value=overlap,
                           passed=overlap == 0))
        if name.startswith("PURGED") and "char5" not in name and "-eq" not in name:
            tau = 0.8 if name == "PURGED-TV@0.8" else float(name.split("@")[1])
            n_ge = int((max_sim >= np.float32(tau)).sum())
            checks.append(dict(check="purged_no_train_row_ge_tau_to_test", seed=seed, condition=key,
                               value=float(max_sim.max()), n_test_rows_ge_tau=n_ge, passed=n_ge == 0))
    by = {r["condition"]: r for r in rows}
    for key, r in by.items():
        name = r["base"]
        if name.startswith("CONTROL-") and "@" in name:
            kind, tau = name.split("@")
            ref = by["PURGED-char5@0.8" if kind == "CONTROL-R-char5" else f"PURGED@{tau}"]
            ok = r["n_fraud"] == ref["n_fraud"] and r["n_legit"] == ref["n_legit"]
            checks.append(dict(check="control_per_class_counts_equal_purged", seed=seed, condition=key,
                               value=[r["n_fraud"], r["n_legit"], ref["n_fraud"], ref["n_legit"]], passed=ok))
    eq = [by[k] for k in ("FULL-eq", "CONTROL-R-eq@0.8", "PURGED-eq@0.8", "EXACT-DEDUP-T-eq")]
    ok = len({(r["n_fraud"], r["n_legit"]) for r in eq}) == 1
    checks.append(dict(check="equalised_counts_identical", seed=seed, condition="EQUALISED",
                       value=[(r["n_fraud"], r["n_legit"]) for r in eq], passed=ok))
    # exact duplicates of TEST rows are a subset of the PURGED(0.95) removals
    removed_exact = np.setdiff1d(pool, part["conds"]["EXACT-DEDUP-T"])
    removed_p95 = np.setdiff1d(pool, part["conds"]["PURGED@0.95"])
    sub = bool(np.isin(removed_exact, removed_p95).all())
    checks.append(dict(check="exact_dedup_removals_subset_of_purged_0.95", seed=seed, condition="EXACT-DEDUP-T",
                       value=[int(len(removed_exact)), int(len(removed_p95))], passed=sub))
    return rows, checks


def _build(seed):
    return build_partition(seed)


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    texts, y = R.load_base()
    _STATE.update(y=y, edge=R.load_edges("word12"), edge_c5=R.load_edges("char5"),
                  groups=np.load(R.R2_DIR / "exact_groups.npy"))
    seeds = R.partition_seeds()
    todo = [s for s in seeds if not partition_is_current(s)]
    print(f"partitions to build: {len(todo)} of {len(seeds)}", flush=True)
    if todo:
        with multiprocessing.get_context("fork").Pool(min(workers, 3)) as pool:
            for seed, _ in pool.imap_unordered(_build, todo):
                print("built", seed, flush=True)
    # descriptors and checks (recomputed every run; cheap relative to models)
    clusters = np.load(R.R2_DIR / "clusters_word12_t80.npy")
    X_sim = C.similarity_matrix(texts, "word12")
    edge = _STATE["edge"]
    all_rows, all_checks, shortfalls = [], [], []
    for seed in seeds:
        part = load_partition(seed)
        rows, checks = describe(seed, part, y, clusters, X_sim, edge)
        all_rows += rows
        all_checks += checks
        info = json.loads(str(part["info_json"]))
        for key, value in info.items():
            shortfalls.append(dict(seed=seed, condition=key, **value))
        print("described", seed, flush=True)
    summary = summarise(all_rows)
    C.write_json(C.RESULTS_DIR / "r2_conditions.json", dict(
        definition=definition_hash(), partitions=seeds,
        condition_summary=summary,
        shortfalls=summarise_shortfalls(shortfalls),
        sanity_checks=summarise_checks(all_checks)))
    np.save(R.R2_DIR / "conditions" / "descriptors.npy", np.array(all_rows, dtype=object), allow_pickle=True)


def summarise(rows):
    import pandas as pd
    frame = pd.DataFrame(rows)
    out = {}
    for base, part in frame.groupby("base", sort=True):
        per_seed = part.groupby("seed")[["n_train", "n_fraud", "n_legit", "prior", "fraud_clusters",
                                         "mean_max_sim_test", "share_test_ge_0p8"]].mean()
        out[base] = {col: dict(mean=float(per_seed[col].mean()), sd=float(per_seed[col].std(ddof=1)),
                               min=float(per_seed[col].min()), max=float(per_seed[col].max()))
                     for col in per_seed.columns}
    return out


def summarise_shortfalls(items):
    import pandas as pd
    if not items:
        return {}
    frame = pd.DataFrame(items)
    frame["base"] = frame["condition"].str.split("#").str[0]
    cols = [c for c in frame.columns if c not in ("seed", "condition", "base")]
    return {base: {c: dict(mean=float(part[c].mean()), max=int(part[c].max()),
                           partitions_with_any=int((part[c] > 0).sum()))
                   for c in cols if part[c].notna().all()}
            for base, part in frame.groupby("base")}


def summarise_checks(checks):
    out = {}
    for c in checks:
        entry = out.setdefault(c["check"], dict(n=0, passed=0, failures=[]))
        entry["n"] += 1
        entry["passed"] += int(c["passed"])
        if not c["passed"]:
            entry["failures"].append({k: v for k, v in c.items() if k != "check"})
    for c in checks:
        if c["check"] == "purged_no_train_row_ge_tau_to_test":
            entry = out[c["check"]]
            entry["max_similarity_seen"] = max(entry.get("max_similarity_seen", 0.0), c["value"])
    return out


if __name__ == "__main__":
    main()
