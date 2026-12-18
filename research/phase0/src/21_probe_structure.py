"""R3 probe 21: similarity structure of EMSCAD as the v1 reviewers tabulated it.

Uses the harness word12 neighbour cache (TF-IDF word 1-2 grams fitted on the
full corpus; similarity structure only, labels used afterwards for counting).

* lexical similarity clusters at cosine 0.6 / 0.7 / 0.8 / 0.9 / 0.95
  (single linkage): number of clusters containing fraud, "singletons",
  mixed-label clusters (attack 3.1, judge);
* the ten fraud-to-legitimate near-duplicate pairs and their profile/logo
  pattern (attack 1.1);
* the 5,665 legitimate near-duplicate pairs (attack 1.1): definition
  recovered as "for every legitimate posting whose nearest legitimate
  neighbour has cosine >= 0.8, the unordered pair {posting, neighbour}";
* index distance of fraud near-duplicate pairs (attack 3.1);
* fraud clusters per test / calibration / training part of the random and
  cluster-disjoint splits (attacks 3.1, 6.1, 7.1, judge).

Output: ``results/rp21_structure.json``.  Runtime: under a minute.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

import common as C
import rp_common as R

THRESHOLDS = (0.6, 0.7, 0.8, 0.9, 0.95)
CONTACT = re.compile(r"#(?:url|email|phone)_[0-9a-f]+#")


def cluster_table(y):
    out = {}
    for t in THRESHOLDS:
        lab = R.clusters(t)
        size = np.bincount(lab)
        fr = np.bincount(lab, weights=y).astype(int)
        has_f = fr > 0
        mixed = has_f & (fr < size)
        out[str(t)] = dict(
            n_components=int(len(size)),
            fraud_components=int(has_f.sum()),
            fraud_components_with_one_fraud_row=int((fr == 1).sum()),
            fraud_rows_in_size1_components=int(((size == 1) & has_f).sum()),
            largest_fraud_group=int(fr.max()),
            top5_fraud_groups=sorted(fr.tolist(), reverse=True)[:5],
            largest_component=int(size.max()),
            mixed_components=int(mixed.sum()),
        )
    return out


def cross_label_pairs(frame, y, nn):
    empty = frame["company_profile"].fillna("").str.strip().eq("").values
    logo = frame["has_company_logo"].values
    jid = frame["job_id"].values
    idx = np.where((y == 1) & (nn["best_l"] >= np.float32(0.8)))[0]
    rows = []
    for i in idx:
        j = int(nn["arg_l"][i])
        rows.append(dict(fraud_job_id=int(jid[i]), legit_job_id=int(jid[j]), cosine=float(nn["best_l"][i]),
                         fraud_empty_profile=bool(empty[i]), fraud_logo=int(logo[i]),
                         legit_empty_profile=bool(empty[j]), legit_logo=int(logo[j])))
    df = pd.DataFrame(rows)
    fraud_anon = df.fraud_empty_profile & (df.fraud_logo == 0)
    legit_anon = df.legit_empty_profile & (df.legit_logo == 0)
    rest = df[~legit_anon]
    return dict(
        definition="fraud postings whose nearest legitimate neighbour has cosine >= 0.8, paired with that neighbour",
        n_pairs=int(len(df)),
        fraud_member_empty_profile_and_no_logo=int(fraud_anon.sum()),
        legit_member_also_empty_profile_and_no_logo=int(legit_anon.sum()),
        clone_candidates_remaining=int(len(rest)),
        distinct_legit_sources_among_remaining=int(rest.legit_job_id.nunique()),
        pairs=rows,
    )


def legit_pairs(frame, text, y, nn):
    sel = np.where((y == 0) & (nn["best_l"] >= np.float32(0.8)))[0]
    P = np.array(sorted({tuple(sorted((int(i), int(nn["arg_l"][i])))) for i in sel}))
    a, b = P[:, 0], P[:, 1]
    norm = {c: np.array([C.normalise_text(v) for v in frame[c]], dtype=object)
            for c in ["title", "company_profile", "description", "requirements", "benefits", "location", "salary_range"]}
    same = {c: norm[c][a] == norm[c][b] for c in norm}
    identical = text[a] == text[b]
    nonid = ~identical
    prof = norm["company_profile"]
    has_prof = prof != ""
    logo = frame["has_company_logo"].values
    toks = [frozenset(CONTACT.findall(t)) for t in text]
    contact_diff = np.array([toks[i] != toks[j] for i, j in zip(a, b)])
    salary_diff = ~same["salary_range"]
    hard = (salary_diff | contact_diff) & nonid
    emp = pd.Series(prof[a][nonid])
    vc_incl = emp.value_counts()
    cum_incl = vc_incl.cumsum() / vc_incl.sum()
    vc_excl = emp[emp != ""].value_counts()
    cum_excl = vc_excl.cumsum() / vc_excl.sum()
    n = len(P)
    pct = lambda m: 100.0 * float(np.mean(m))
    return dict(
        definition=("unordered pairs {i, nearest legitimate neighbour of i} over legitimate postings i whose nearest "
                    "legitimate neighbour has word12 cosine >= 0.8; 'employer' = normalised company_profile string "
                    "(the empty profile counts as one employer key unless stated)"),
        n_pairs=int(n),
        identical_text_pct=pct(identical),
        identical_body_desc_req_benefits_pct=pct(same["description"] & same["requirements"] & same["benefits"]),
        identical_body_plus_title_pct=pct(same["title"] & same["description"] & same["requirements"] & same["benefits"]),
        non_identical_pairs=int(nonid.sum()),
        profile_presence_differs_pct=pct(has_prof[a] != has_prof[b]),
        logo_differs_pct=pct(logo[a] != logo[b]),
        same_nonempty_profile_pct=pct(same["company_profile"] & has_prof[a]),
        location_differs_pct_all_pairs=pct(~same["location"]),
        title_differs_pct_all_pairs=pct(~same["title"]),
        location_differs_pct_nonidentical=pct((~same["location"])[nonid]),
        title_differs_pct_nonidentical=pct((~same["title"])[nonid]),
        top10_employers_share_of_nonidentical_incl_empty=float(cum_incl.iloc[9]),
        employers_for_half_of_nonidentical_incl_empty=int((cum_incl < 0.5).sum() + 1),
        top10_employers_share_excl_empty=float(cum_excl.iloc[9]),
        employers_for_half_excl_empty=int((cum_excl < 0.5).sum() + 1),
        contact_token_set_differs=int(contact_diff.sum()),
        contact_token_set_differs_pct=pct(contact_diff),
        salary_differs=int(salary_diff.sum()),
        hard_negatives_salary_or_contact_differs_nonidentical=int(hard.sum()),
        hard_negative_employers_incl_empty=int(len(set(prof[a][hard]))),
        hard_negative_employers_excl_empty=int(len(set(prof[a][hard]) - {""})),
    )


def index_distance(frame, y, nn, threshold=0.9):
    r, c, v = nn["rows"], nn["cols"], nn["vals"]
    keep = v >= np.float32(threshold)
    r, c = r[keep], c[keep]
    jid = frame["job_id"].values
    out = {}
    for name, mask in (("fraud", (y[r] == 1) & (y[c] == 1)), ("legit", (y[r] == 0) & (y[c] == 0))):
        for kind, sub in (("directed", mask), ("undirected", mask & (r < c))):
            dist = np.abs(jid[r[sub]] - jid[c[sub]])
            out[f"{name}_{kind}"] = dict(
                n_pairs=int(sub.sum()),
                quantiles={str(q): float(np.quantile(dist, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                share_within_100_rows=float((dist <= 100).mean()),
                share_farther_than_test_width=float((dist > int(0.15 * len(frame))).mean()),
            )
    out["test_width_rows"] = int(0.15 * len(frame))
    out["threshold"] = threshold
    return out


def split_cluster_counts(y):
    lab = R.clusters(0.8)
    res = {"random_seeds_0_9": [], "random_seeds_42_44": [], "group_seeds_0_29": [], "group_seeds_42_51": []}
    for key, seeds, fn in (("random_seeds_0_9", range(10), "r"), ("random_seeds_42_44", (42, 43, 44), "r"),
                           ("group_seeds_0_29", range(30), "g"), ("group_seeds_42_51", range(42, 52), "g")):
        for s in seeds:
            tr, va, te = C.split_random(y, s) if fn == "r" else C.split_group(lab, y, s)
            res[key].append(dict(seed=int(s), test_fraud=int(y[te].sum()),
                                 test_fraud_clusters=int(len(set(lab[te][y[te] == 1]))),
                                 val_fraud=int(y[va].sum()), val_fraud_clusters=int(len(set(lab[va][y[va] == 1]))),
                                 train_fraud=int(y[tr].sum()), train_fraud_clusters=int(len(set(lab[tr][y[tr] == 1])))))
    summary = {}
    for key, rows in res.items():
        df = pd.DataFrame(rows)
        summary[key] = {c: R.describe(df[c]) for c in df.columns if c != "seed"}
    return dict(per_seed=res, summary=summary)


def main() -> None:
    frame, text, y = R.dataset()
    nn = R.neighbours()
    out = dict(
        clusters_word12=cluster_table(y),
        cross_label_pairs=cross_label_pairs(frame, y, nn),
        legit_pairs=legit_pairs(frame, text, y, nn),
        index_distance=index_distance(frame, y, nn),
        split_cluster_counts=split_cluster_counts(y),
    )
    R.write_result("rp21_structure.json", out)
    R.log({k: v["fraud_components"] for k, v in out["clusters_word12"].items()})
    R.log({k: v for k, v in out["cross_label_pairs"].items() if k != "pairs"})
    R.log(out["legit_pairs"])
    R.log({k: (v["n_pairs"], v["quantiles"]["0.5"], round(v["share_farther_than_test_width"], 3))
           for k, v in out["index_distance"].items() if isinstance(v, dict)})
    R.log({k: {c: round(s["mean"], 1) for c, s in v.items()} for k, v in out["split_cluster_counts"]["summary"].items()})


if __name__ == "__main__":
    main()
