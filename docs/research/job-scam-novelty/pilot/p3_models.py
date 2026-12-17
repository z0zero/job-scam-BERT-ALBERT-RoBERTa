import sys, re, json
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, average_precision_score, precision_score, recall_score

DATA, OUT = sys.argv[1], sys.argv[2]
d = pd.read_csv(DATA)
F = ['title', 'company_profile', 'description', 'requirements', 'benefits']
norm = d[F].fillna('').agg(' '.join, axis=1).str.lower().str.replace(r'\s+', ' ', regex=True).str.strip().values
y = d.fraudulent.values
n = len(d)
cc = np.load(f'{OUT}/cc80_word12.npy')
z = np.load(f'{OUT}/nn_word12.npz')
A = sp.coo_matrix((np.ones(len(z['rows']), bool), (z['rows'], z['cols'])), shape=(n, n)).tocsr()  # edges >=0.8
Xall = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32).fit_transform(norm).tocsr()
R = {}


def split_random(seed):
    idx = np.arange(n)
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=seed)
    return tr, va, te


def split_group(seed):
    g = pd.DataFrame({'g': cc, 'y': y}).groupby('g').y.max()
    gid, gy = g.index.values, g.values
    tr, tmp = train_test_split(np.arange(len(gid)), test_size=0.30, stratify=gy, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.5, stratify=gy[tmp], random_state=seed)
    m = lambda s: np.where(np.isin(cc, gid[s]))[0]
    return m(tr), m(va), m(te)


def max_sim_to(te, tr):
    S = (Xall[te] @ Xall[tr].T)
    return np.asarray(S.max(axis=1).todense()).ravel()


def fit_eval(tr, te, ngram=(1, 2)):
    v = TfidfVectorizer(ngram_range=ngram, min_df=2, sublinear_tf=True)
    Xtr = v.fit_transform(norm[tr]); Xte = v.transform(norm[te])
    m = LinearSVC(class_weight='balanced', C=1.0).fit(Xtr, y[tr])
    s = m.decision_function(Xte); p = (s > 0).astype(int)
    return v, m, s, p


rows = []
keep = {}
for seed in (42, 43, 44):
    for kind, fn in (('random', split_random), ('group', split_group)):
        tr, va, te = fn(seed)
        ms = max_sim_to(te, tr)
        msf = max_sim_to(te, tr[y[tr] == 1])
        v, m, s, p = fit_eval(tr, te)
        tf = y[te] == 1
        lk = ms >= 0.9
        r = dict(seed=seed, split=kind, n_train=len(tr), n_test=len(te), test_fraud=int(tf.sum()),
                 test_fraud_rate=float(tf.mean()),
                 leak90_test_fraud=float((ms[tf] >= 0.9).mean()), leak80_test_fraud=float((ms[tf] >= 0.8).mean()),
                 leak90_test_fraud_to_train_fraud=float((msf[tf] >= 0.9).mean()),
                 leak90_test_all=float((ms >= 0.9).mean()), leak80_test_all=float((ms >= 0.8).mean()),
                 f1=f1_score(y[te], p), prec=precision_score(y[te], p), rec=recall_score(y[te], p),
                 prauc=average_precision_score(y[te], s),
                 rec_fraud_leaked=float(p[tf & lk].mean()) if (tf & lk).sum() else None,
                 rec_fraud_notleaked=float(p[tf & ~lk].mean()) if (tf & ~lk).sum() else None,
                 n_fraud_leaked=int((tf & lk).sum()))
        # random split evaluated only on test rows with no >=0.8 neighbour in train
        cl = ms < 0.8
        if kind == 'random' and y[te][cl].sum() > 0:
            r['f1_test_nonleak80'] = f1_score(y[te][cl], p[cl]); r['prauc_test_nonleak80'] = average_precision_score(y[te][cl], s[cl])
            r['n_test_nonleak80'] = int(cl.sum()); r['fraud_test_nonleak80'] = int(y[te][cl].sum())
        rows.append(r); print(json.dumps(r))
        if seed == 42 and kind == 'random':
            keep = dict(tr=tr, va=va, te=te, v=v, m=m, s=s, p=p)
R['split'] = rows
df = pd.DataFrame(rows)
print(df.groupby('split')[['leak90_test_fraud', 'leak80_test_fraud', 'leak90_test_all', 'f1', 'prec', 'rec', 'prauc', 'rec_fraud_leaked', 'rec_fraud_notleaked']].agg(['mean', 'std']).T)

# ---- 4 shortcut probes
tf_fields = ['company_profile', 'description', 'requirements', 'benefits', 'location', 'department', 'salary_range',
             'employment_type', 'required_experience', 'required_education', 'industry', 'function']
M = pd.DataFrame({f'empty_{c}': d[c].isna().astype(int) for c in tf_fields})
for c in ['telecommuting', 'has_company_logo', 'has_questions']:
    M[c] = d[c]
sc = {}
for c in ['empty_company_profile', 'has_company_logo', 'has_questions', 'telecommuting', 'empty_salary_range', 'empty_requirements', 'empty_benefits']:
    t = d.groupby(M[c]).fraudulent.agg(['mean', 'sum', 'size'])
    sc[c] = {int(k): dict(fraud_rate=float(v['mean']), fraud=int(v['sum']), n=int(v['size'])) for k, v in t.iterrows()}
t = d.groupby([M.empty_company_profile, M.has_company_logo]).fraudulent.agg(['mean', 'sum', 'size'])
sc['empty_profile_x_logo'] = {f'{k}': dict(fraud_rate=float(v['mean']), fraud=int(v['sum']), n=int(v['size'])) for k, v in t.iterrows()}
print(json.dumps(sc, indent=1))
R['shortcut_rates'] = sc
mrows = []
for seed in (42, 43, 44):
    for kind, fn in (('random', split_random), ('group', split_group)):
        tr, va, te = fn(seed)
        lr = LogisticRegression(class_weight='balanced', max_iter=1000).fit(M.values[tr], y[tr])
        pl = lr.predict_proba(M.values[te])[:, 1]
        gb = HistGradientBoostingClassifier(random_state=seed).fit(M.values[tr], y[tr])
        pv = gb.predict_proba(M.values[va])[:, 1]; pg = gb.predict_proba(M.values[te])[:, 1]
        ths = np.unique(pv); best = max(ths, key=lambda t: f1_score(y[va], pv >= t))
        # trivial rule: empty profile & no logo
        rule = ((M.empty_company_profile == 1) & (M.has_company_logo == 0)).values[te]
        r = dict(seed=seed, split=kind, lr_f1=f1_score(y[te], pl >= 0.5), lr_prauc=average_precision_score(y[te], pl),
                 gb_f1_valthr=f1_score(y[te], pg >= best), gb_prauc=average_precision_score(y[te], pg),
                 rule_f1=f1_score(y[te], rule), rule_prec=precision_score(y[te], rule), rule_rec=recall_score(y[te], rule),
                 base_rate=float(y[te].mean()))
        mrows.append(r); print(json.dumps(r))
R['meta_only'] = mrows
print(pd.DataFrame(mrows).groupby('split').mean(numeric_only=True).T)

# ---- 5 minimal-edit probes (seed 42 random split model)
tr, te, v, m = keep['tr'], keep['te'], keep['v'], keep['m']
rng = np.random.RandomState(42)
s0 = keep['s']
legit_te = te[(y[te] == 0)]
samp = rng.choice(legit_te, 200, replace=False)
payloads = {
    'fee': 'to secure your position you must pay a registration and training fee of $50 before your start date.',
    'messaging': 'to apply, do not use this site; contact our hiring manager directly on whatsapp or telegram to continue the interview.',
    'bank': 'please send your bank account details and a copy of your id so we can set up direct deposit before the interview.',
    'easy_money': 'earn $500 per day working from home, no experience required, start immediately, wire transfer payments weekly.',
    'all4': None,
}
payloads['all4'] = ' '.join(v_ for k, v_ in payloads.items() if v_)
base = m.decision_function(v.transform(norm[samp]))
pr = dict(n=200, base_pred_fraud=int((base > 0).sum()), base_median_margin=float(np.median(base)))
voc = v.vocabulary_
for k, pl in payloads.items():
    s = m.decision_function(v.transform([t + ' ' + pl for t in norm[samp]]))
    toks = re.findall(r'(?u)\b\w\w+\b', pl)
    pr[k] = dict(flips=int(((base <= 0) & (s > 0)).sum()), mean_margin_shift=float((s - base).mean()),
                 payload_alone_score=float(m.decision_function(v.transform([pl]))[0]),
                 payload_unigrams_in_vocab=f"{sum(t in voc for t in toks)}/{len(toks)}")
print(json.dumps(pr, indent=1))
R['payload'] = pr

# deletion probe: unigram model for clean token-level deletion, and feature zeroing on 1-2gram model
v1, m1, s1, p1 = fit_eval(tr, te, ngram=(1, 1))
R['unigram_model'] = dict(f1=f1_score(y[te], p1), prauc=average_precision_score(y[te], s1))
fr_te = te[y[te] == 1]
inv = np.array(v1.get_feature_names_out())
tokpat = re.compile(r'(?u)\b\w\w+\b')
ms = max_sim_to(fr_te, tr)
out = {}
for K in (1, 3, 5, 10):
    flips = 0; det = 0; flips_leak = 0; det_leak = 0; removed_frac = []
    ex = []
    for q, i in enumerate(fr_te):
        x = v1.transform([norm[i]])
        if m1.decision_function(x)[0] <= 0: continue
        det += 1; lk = ms[q] >= 0.9; det_leak += lk
        contrib = x.multiply(m1.coef_).tocoo()
        order = contrib.col[np.argsort(-contrib.data)][:K]
        kill = set(inv[order])
        words = norm[i].split(' ')
        new = ' '.join(w for w in words if not (set(tokpat.findall(w)) & kill))
        removed_frac.append(1 - len(new.split(' ')) / max(1, len(words)))
        f = m1.decision_function(v1.transform([new]))[0] <= 0
        flips += f; flips_leak += f and lk
        if K == 5 and len(ex) < 6: ex.append(sorted(kill))
    out[K] = dict(detected=int(det), flips=int(flips), flip_rate=float(flips / det), detected_leaked=int(det_leak), flips_leaked=int(flips_leak),
                  flips_notleaked=int(flips - flips_leak), detected_notleaked=int(det - det_leak), mean_frac_words_removed=float(np.mean(removed_frac)))
    if K == 5: out['examples_top5_tokens'] = ex
print(json.dumps(out, indent=1))
R['deletion_unigram'] = out
# 1-2gram model: zero the top-K contributing features in feature space
out2 = {}
Xf = v.transform(norm[fr_te]).tocsr()
for K in (5, 10):
    det = flips = 0
    for q in range(Xf.shape[0]):
        x = Xf[q]
        sc0 = x @ m.coef_.ravel() + m.intercept_[0]
        if sc0[0] <= 0: continue
        det += 1
        c = x.multiply(m.coef_).tocoo()
        top = np.sort(c.data)[::-1][:K].sum()
        flips += (sc0[0] - top) <= 0
    out2[K] = dict(detected=int(det), flips=int(flips), flip_rate=float(flips / det))
print(json.dumps(out2, indent=1))
R['deletion_featurespace_12gram'] = out2
top = np.argsort(-m1.coef_.ravel())[:40]
R['top_fraud_unigrams'] = list(inv[top]); print(R['top_fraud_unigrams'])
bot = np.argsort(m1.coef_.ravel())[:25]
R['top_legit_unigrams'] = list(inv[bot]); print(R['top_legit_unigrams'])
json.dump(R, open(f'{OUT}/p3.json', 'w'), indent=1, default=str)
