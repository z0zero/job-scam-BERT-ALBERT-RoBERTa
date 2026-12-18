"""Step 03 - leakage, split comparison, shortcuts and minimal-edit probes.

Reproduces sections 3-5 of the v1 pilot (p3_models.py) with the same model
family: TF-IDF word 1-2 gram fitted on TRAINING rows only + LinearSVC
(class_weight=balanced, C=1), decision threshold 0.

The full-corpus TF-IDF matrix is used here ONLY to flag test rows that have a
near-duplicate in the training rows ("leak" flags) and to build the lexical
similarity clusters for the group-aware split.  It never feeds a classifier.

One deliberate deviation from v1: LinearSVC gets a fixed ``random_state``.
v1 left it unseeded, so its liblinear coordinate order was drawn from an
unseeded global RNG.  ``solver_seed_sensitivity`` measures how much that
matters.

Requires step 01 (neighbour cache).  Output: results/pilot_models.json
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.svm import LinearSVC

import common as C

EMPTY_FIELDS = ["company_profile", "description", "requirements", "benefits", "location",
                "department", "salary_range", "employment_type", "required_experience",
                "required_education", "industry", "function"]
FLAG_FIELDS = ["telecommuting", "has_company_logo", "has_questions"]
SOLVER_SEEDS = (0, 1, 2, 3, 4)
TOKEN = re.compile(r"(?u)\b\w\w+\b")

PAYLOADS = {
    "fee": "to secure your position you must pay a registration and training fee of $50 before your start date.",
    "messaging": "to apply, do not use this site; contact our hiring manager directly on whatsapp or telegram to continue the interview.",
    "bank": "please send your bank account details and a copy of your id so we can set up direct deposit before the interview.",
    "easy_money": "earn $500 per day working from home, no experience required, start immediately, wire transfer payments weekly.",
}
PAYLOADS["all4"] = " ".join(PAYLOADS.values())


def fit_svm(texts, y, train, test, ngram=(1, 2), random_state=C.SVC_RANDOM_STATE):
    vectoriser = C.classifier_vectoriser(ngram)
    X_train = vectoriser.fit_transform(texts[train])       # fitted on training rows only
    X_test = vectoriser.transform(texts[test])
    model = LinearSVC(class_weight="balanced", C=1.0, random_state=random_state).fit(X_train, y[train])
    scores = model.decision_function(X_test)
    return vectoriser, model, scores, (scores > 0).astype(int)


def split_block(texts, y, labels, X_sim):
    rows, kept = [], {}
    for seed in C.SEEDS:
        for kind in ("random", "group"):
            train, val, test = C.split_random(y, seed) if kind == "random" else C.split_group(labels, y, seed)
            sim_any = C.max_similarity(X_sim, test, train)
            sim_fraud = C.max_similarity(X_sim, test, train[y[train] == 1])
            vectoriser, model, scores, pred = fit_svm(texts, y, train, test)
            is_fraud = y[test] == 1
            leaked = sim_any >= 0.9
            row = dict(
                seed=seed, split=kind, n_train=len(train), n_val=len(val), n_test=len(test),
                train_fraud=int(y[train].sum()), test_fraud=int(is_fraud.sum()),
                test_fraud_rate=float(is_fraud.mean()),
                leak90_test_fraud=float((sim_any[is_fraud] >= 0.9).mean()),
                leak80_test_fraud=float((sim_any[is_fraud] >= 0.8).mean()),
                leak90_test_fraud_to_train_fraud=float((sim_fraud[is_fraud] >= 0.9).mean()),
                leak90_test_all=float((sim_any >= 0.9).mean()),
                leak80_test_all=float((sim_any >= 0.8).mean()),
                f1=f1_score(y[test], pred), prec=precision_score(y[test], pred),
                rec=recall_score(y[test], pred), prauc=average_precision_score(y[test], scores),
                rec_fraud_leaked=float(pred[is_fraud & leaked].mean()) if (is_fraud & leaked).any() else None,
                rec_fraud_notleaked=float(pred[is_fraud & ~leaked].mean()) if (is_fraud & ~leaked).any() else None,
                n_fraud_leaked=int((is_fraud & leaked).sum()),
                n_features=int(len(vectoriser.vocabulary_)),
            )
            clean = sim_any < 0.8      # random split scored on rows with no >= 0.8 train neighbour
            if kind == "random" and y[test][clean].sum() > 0:
                row["f1_test_nonleak80"] = f1_score(y[test][clean], pred[clean])
                row["prauc_test_nonleak80"] = average_precision_score(y[test][clean], scores[clean])
                row["n_test_nonleak80"] = int(clean.sum())
                row["fraud_test_nonleak80"] = int(y[test][clean].sum())
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
            if seed == 42 and kind == "random":
                kept = dict(train=train, test=test, vectoriser=vectoriser, model=model, scores=scores)
    return rows, kept


def split_summary(rows):
    frame = pd.DataFrame(rows)
    keys = ["leak90_test_fraud", "leak80_test_fraud", "leak90_test_all", "leak80_test_all", "f1", "prec",
            "rec", "prauc", "rec_fraud_leaked", "rec_fraud_notleaked", "f1_test_nonleak80",
            "prauc_test_nonleak80", "n_test_nonleak80", "fraud_test_nonleak80"]
    out = {}
    for kind, part in frame.groupby("split"):
        out[kind] = {}
        for key in keys:
            values = pd.to_numeric(part[key], errors="coerce").dropna()
            if len(values):
                out[kind][key] = dict(mean=float(values.mean()),
                                      sd=float(values.std(ddof=1)) if len(values) > 1 else None,
                                      n_seeds=int(len(values)))
    return out


def solver_seed_sensitivity(texts, y, labels):
    """Refit the same six split models with five liblinear seeds each."""
    out = []
    for seed in C.SEEDS:
        for kind in ("random", "group"):
            train, _, test = C.split_random(y, seed) if kind == "random" else C.split_group(labels, y, seed)
            vectoriser = C.classifier_vectoriser((1, 2))
            X_train = vectoriser.fit_transform(texts[train])
            X_test = vectoriser.transform(texts[test])
            runs, all_scores = [], []
            for solver_seed in SOLVER_SEEDS:
                model = LinearSVC(class_weight="balanced", C=1.0, random_state=solver_seed).fit(X_train, y[train])
                scores = model.decision_function(X_test)
                pred = (scores > 0).astype(int)
                all_scores.append(scores)
                runs.append(dict(f1=f1_score(y[test], pred), prec=precision_score(y[test], pred),
                                 rec=recall_score(y[test], pred),
                                 prauc=average_precision_score(y[test], scores),
                                 n_iter=int(model.n_iter_)))
            stack = np.vstack(all_scores)
            entry = dict(seed=seed, split=kind, solver_seeds=list(SOLVER_SEEDS),
                         max_abs_score_difference=float((stack.max(0) - stack.min(0)).max()),
                         predictions_identical_across_solver_seeds=bool(((stack > 0).all(0) | (stack <= 0).all(0)).all()))
            for key in ("f1", "prec", "rec", "prauc"):
                values = [r[key] for r in runs]
                entry[f"{key}_min"] = min(values)
                entry[f"{key}_max"] = max(values)
            entry["n_iter"] = [r["n_iter"] for r in runs]
            out.append(entry)
            print("solver-seed", {k: v for k, v in entry.items() if k != "solver_seeds"}, flush=True)
    return out


def shortcut_block(frame):
    meta = pd.DataFrame({f"empty_{c}": frame[c].isna().astype(int) for c in EMPTY_FIELDS})
    for c in FLAG_FIELDS:
        meta[c] = frame[c]
    rates = {}
    for c in ["empty_company_profile", "has_company_logo", "has_questions", "telecommuting",
              "empty_salary_range", "empty_requirements", "empty_benefits"]:
        table = frame.groupby(meta[c]).fraudulent.agg(["mean", "sum", "size"])
        rates[c] = {int(k): dict(fraud_rate=float(v["mean"]), fraud=int(v["sum"]), n=int(v["size"]))
                    for k, v in table.iterrows()}
    table = frame.groupby([meta.empty_company_profile, meta.has_company_logo]).fraudulent.agg(["mean", "sum", "size"])
    rates["empty_profile_x_logo"] = {
        f"({int(k[0])}, {int(k[1])})": dict(fraud_rate=float(v["mean"]), fraud=int(v["sum"]), n=int(v["size"]))
        for k, v in table.iterrows()}
    return meta, rates


def metadata_models(meta, y, labels):
    rows = []
    M = meta.values
    rule_all = ((meta.empty_company_profile == 1) & (meta.has_company_logo == 0)).values
    for seed in C.SEEDS:
        for kind in ("random", "group"):
            train, val, test = C.split_random(y, seed) if kind == "random" else C.split_group(labels, y, seed)
            lr = LogisticRegression(class_weight="balanced", max_iter=1000).fit(M[train], y[train])
            p_lr = lr.predict_proba(M[test])[:, 1]
            gb = HistGradientBoostingClassifier(random_state=seed).fit(M[train], y[train])
            p_val = gb.predict_proba(M[val])[:, 1]
            p_gb = gb.predict_proba(M[test])[:, 1]
            # threshold chosen on validation (first maximiser in ascending order, as in v1)
            best = max(np.unique(p_val), key=lambda t: f1_score(y[val], p_val >= t))
            rule = rule_all[test]
            row = dict(seed=seed, split=kind,
                       lr_f1=f1_score(y[test], p_lr >= 0.5), lr_prauc=average_precision_score(y[test], p_lr),
                       gb_f1_valthr=f1_score(y[test], p_gb >= best), gb_prauc=average_precision_score(y[test], p_gb),
                       gb_val_threshold=float(best),
                       rule_f1=f1_score(y[test], rule), rule_prec=precision_score(y[test], rule),
                       rule_rec=recall_score(y[test], rule), base_rate=float(y[test].mean()))
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    frame = pd.DataFrame(rows)
    means = {kind: {k: float(v) for k, v in part.drop(columns=["seed", "split"]).mean().items()}
             for kind, part in frame.groupby("split")}
    return rows, means


def payload_probe(texts, y, kept):
    """Append one scam sentence to 200 random legitimate test postings."""
    test, vectoriser, model = kept["test"], kept["vectoriser"], kept["model"]
    rng = np.random.RandomState(42)
    sample = rng.choice(test[y[test] == 0], 200, replace=False)
    base = model.decision_function(vectoriser.transform(texts[sample]))
    out = dict(n=200, base_pred_fraud=int((base > 0).sum()), base_median_margin=float(np.median(base)))
    vocabulary = vectoriser.vocabulary_
    for name, sentence in PAYLOADS.items():
        scores = model.decision_function(vectoriser.transform([t + " " + sentence for t in texts[sample]]))
        tokens = TOKEN.findall(sentence)
        out[name] = dict(
            flips=int(((base <= 0) & (scores > 0)).sum()),
            mean_margin_shift=float((scores - base).mean()),
            payload_alone_score=float(model.decision_function(vectoriser.transform([sentence]))[0]),
            payload_unigrams_in_vocab=f"{sum(t in vocabulary for t in tokens)}/{len(tokens)}",
        )
    return out


def deletion_probe_unigram(texts, y, kept, X_sim):
    """Delete every occurrence of the top-K contributing tokens (unigram model)."""
    train, test = kept["train"], kept["test"]
    vectoriser, model, scores, pred = fit_svm(texts, y, train, test, ngram=(1, 1))
    summary = dict(f1=f1_score(y[test], pred), prauc=average_precision_score(y[test], scores),
                   n_features=int(len(vectoriser.vocabulary_)))
    fraud_test = test[y[test] == 1]
    names = np.array(vectoriser.get_feature_names_out())
    sim = C.max_similarity(X_sim, fraud_test, train)
    out = {}
    for K in (1, 3, 5, 10):
        detected = flips = detected_leaked = flips_leaked = 0
        removed, examples = [], []
        for q, i in enumerate(fraud_test):
            x = vectoriser.transform([texts[i]])
            if model.decision_function(x)[0] <= 0:
                continue
            detected += 1
            leaked = bool(sim[q] >= 0.9)
            detected_leaked += leaked
            contribution = x.multiply(model.coef_).tocoo()
            order = contribution.col[np.argsort(-contribution.data)][:K]
            kill = set(names[order])
            words = texts[i].split(" ")
            edited = " ".join(w for w in words if not (set(TOKEN.findall(w)) & kill))
            removed.append(1 - len(edited.split(" ")) / max(1, len(words)))
            flipped = bool(model.decision_function(vectoriser.transform([edited]))[0] <= 0)
            flips += flipped
            flips_leaked += flipped and leaked
            if K == 5 and len(examples) < 6:
                examples.append(sorted(kill))
        out[str(K)] = dict(detected=int(detected), flips=int(flips), flip_rate=float(flips / detected),
                           detected_leaked=int(detected_leaked), flips_leaked=int(flips_leaked),
                           flips_notleaked=int(flips - flips_leaked),
                           detected_notleaked=int(detected - detected_leaked),
                           mean_frac_words_removed=float(np.mean(removed)))
        if K == 5:
            out["examples_top5_tokens"] = examples
    coef = model.coef_.ravel()
    top_fraud = [str(t) for t in names[np.argsort(-coef)[:40]]]
    top_legit = [str(t) for t in names[np.argsort(coef)[:25]]]
    return summary, out, top_fraud, top_legit, int(len(fraud_test))


def deletion_probe_featurespace(texts, y, kept):
    """1-2 gram model: zero the top-K contributing features of each detected fraud row."""
    test, vectoriser, model = kept["test"], kept["vectoriser"], kept["model"]
    X = vectoriser.transform(texts[test[y[test] == 1]]).tocsr()
    out = {}
    for K in (5, 10):
        detected = flips = 0
        for q in range(X.shape[0]):
            x = X[q]
            score = (x @ model.coef_.ravel() + model.intercept_[0])[0]
            if score <= 0:
                continue
            detected += 1
            contribution = x.multiply(model.coef_).tocoo()
            flips += bool(score - np.sort(contribution.data)[::-1][:K].sum() <= 0)
        out[str(K)] = dict(detected=int(detected), flips=int(flips), flip_rate=float(flips / detected))
    return out


def main() -> None:
    frame = C.load_dataset()
    y = frame["fraudulent"].values
    texts = C.concat_text(frame)
    nn = C.cached_neighbours("word12", texts, y)
    labels = C.similarity_clusters(len(y), nn["rows"], nn["cols"], nn["vals"], 0.8)
    X_sim = C.similarity_matrix(texts, "word12")    # similarity structure only

    result = dict(config=dict(
        model="TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True) fitted on train rows + "
              "LinearSVC(class_weight='balanced', C=1.0)",
        svc_random_state=C.SVC_RANDOM_STATE, seeds=list(C.SEEDS), threshold=0.0,
        split="70/15/15; random = row-level stratified; group = whole word12 cosine>=0.8 clusters"))
    result["split"], kept = split_block(texts, y, labels, X_sim)
    result["split_summary"] = split_summary(result["split"])
    meta, result["shortcut_rates"] = shortcut_block(frame)
    result["meta_only"], result["meta_only_mean"] = metadata_models(meta, y, labels)
    result["payload"] = payload_probe(texts, y, kept)
    print("payload", result["payload"], flush=True)
    (result["unigram_model"], result["deletion_unigram"], result["top_fraud_unigrams"],
     result["top_legit_unigrams"], result["n_test_fraud_seed42_random"]) = deletion_probe_unigram(texts, y, kept, X_sim)
    print("unigram", result["unigram_model"], result["deletion_unigram"], flush=True)
    result["deletion_featurespace_12gram"] = deletion_probe_featurespace(texts, y, kept)
    print("featurespace", result["deletion_featurespace_12gram"], flush=True)
    result["solver_seed_sensitivity"] = solver_seed_sensitivity(texts, y, labels)

    C.write_json(C.RESULTS_DIR / "pilot_models.json", result)
    print("[ok] wrote results/pilot_models.json")


if __name__ == "__main__":
    main()
