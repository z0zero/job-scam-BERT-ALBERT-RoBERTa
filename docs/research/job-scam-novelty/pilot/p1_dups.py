import sys, re, time, json
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse.csgraph import connected_components

DATA, OUT = sys.argv[1], sys.argv[2]
d = pd.read_csv(DATA)
F = ['title', 'company_profile', 'description', 'requirements', 'benefits']
txt = d[F].fillna('').agg(' '.join, axis=1)
norm = txt.str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()
y = d.fraudulent.values
n = len(d)
res = {}

# exact duplicates
g = norm.groupby(norm).ngroup().values
gs = pd.DataFrame({'g': g, 'y': y}).groupby('g').y.agg(['size', 'sum'])
dupg = gs[gs['size'] > 1]
res['exact'] = dict(
    rows_in_dup_groups=int(dupg['size'].sum()),
    redundant_rows=int((dupg['size'] - 1).sum()),
    dup_groups=int(len(dupg)),
    groups_all_legit=int((dupg['sum'] == 0).sum()),
    groups_all_fraud=int((dupg['sum'] == dupg['size']).sum()),
    groups_cross_label=int(((dupg['sum'] > 0) & (dupg['sum'] < dupg['size'])).sum()),
    fraud_rows_in_dup_groups=int(dupg['sum'].sum()),
    legit_rows_in_dup_groups=int((dupg['size'] - dupg['sum']).sum()),
    fraud_rows_in_cross_groups=int(dupg[(dupg['sum'] > 0) & (dupg['sum'] < dupg['size'])]['sum'].sum()),
    redundant_fraud=int((dupg['sum'] - (dupg['sum'] > 0)).clip(lower=0).sum()),
)
print(json.dumps(res['exact'], indent=1))


def nn(X, name):
    t = time.time()
    X = X.tocsr().astype(np.float32)
    fr = np.where(y == 1)[0]
    lg = np.where(y == 0)[0]
    best_f = np.zeros(n, np.float32); arg_f = np.zeros(n, np.int64)
    best_l = np.zeros(n, np.float32); arg_l = np.zeros(n, np.int64)
    rows, cols = [], []
    XT = X.T.tocsr()
    for s in range(0, n, 400):
        S = (X[s:s + 400] @ XT).toarray()
        idx = np.arange(s, min(s + 400, n))
        S[np.arange(len(idx)), idx] = -1
        Sf = S[:, fr]; Sl = S[:, lg]
        a = Sf.argmax(1); best_f[idx] = Sf[np.arange(len(idx)), a]; arg_f[idx] = fr[a]
        a = Sl.argmax(1); best_l[idx] = Sl[np.arange(len(idx)), a]; arg_l[idx] = lg[a]
        r, c = np.where(S >= 0.8)
        rows.append(idx[r]); cols.append(c)
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    print(name, 'time', round(time.time() - t), 'edges>=.8', len(rows) // 2)
    np.savez(f'{OUT}/nn_{name}.npz', best_f=best_f, arg_f=arg_f, best_l=best_l, arg_l=arg_l, rows=rows, cols=cols)
    out = {}
    same = np.where(y == 1, best_f, best_l)
    cross = np.where(y == 1, best_l, best_f)
    anyb = np.maximum(best_f, best_l)
    for th in (0.8, 0.9, 0.95, 0.999):
        out[str(th)] = dict(
            any_all=int((anyb >= th).sum()),
            fraud_with_fraud_nn=int((same[y == 1] >= th).sum()),
            legit_with_legit_nn=int((same[y == 0] >= th).sum()),
            fraud_with_legit_nn=int((cross[y == 1] >= th).sum()),
            legit_with_fraud_nn=int((cross[y == 0] >= th).sum()),
            fraud_any_nn=int((anyb[y == 1] >= th).sum()),
            fraud_legit_nn_is_top=int(((best_l >= th) & (best_l >= best_f))[y == 1].sum()),
        )
    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    nc, lab = connected_components(A, directed=False)
    np.save(f'{OUT}/cc80_{name}.npy', lab)
    sz = np.bincount(lab)
    fs = np.bincount(lab, weights=y)
    multi = sz > 1
    out['cc80'] = dict(n_components=int(nc), multi_components=int(multi.sum()), rows_in_multi=int(sz[multi].sum()),
                       largest=int(sz.max()), top5=[int(v) for v in np.sort(sz)[-5:][::-1]],
                       mixed_label_components=int(((fs > 0) & (fs < sz)).sum()),
                       fraud_rows_in_mixed=int(fs[(fs > 0) & (fs < sz)].sum()),
                       fraud_rows_in_multi=int(fs[multi].sum()))
    print(json.dumps(out, indent=1))
    return out


Xw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32).fit_transform(norm)
print('word', Xw.shape)
res['word12'] = nn(Xw, 'word12')
Xc = TfidfVectorizer(analyzer='char', ngram_range=(5, 5), min_df=2, sublinear_tf=True, max_features=300000, dtype=np.float32).fit_transform(norm)
print('char', Xc.shape)
res['char5'] = nn(Xc, 'char5')
res['n'] = n; res['n_fraud'] = int(y.sum())
res['empty_concat'] = int((norm.str.len() < 20).sum())
json.dump(res, open(f'{OUT}/p1.json', 'w'), indent=1)
