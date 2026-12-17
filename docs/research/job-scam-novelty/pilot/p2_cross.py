import sys, re, difflib, json
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

DATA, OUT = sys.argv[1], sys.argv[2]
d = pd.read_csv(DATA)
F = ['title', 'company_profile', 'description', 'requirements', 'benefits']
y = d.fraudulent.values
z = np.load(f'{OUT}/nn_word12.npz')
nz = lambda s: re.sub(r'\s+', ' ', str(s).lower()).strip() if isinstance(s, str) else ''
fr = np.where((y == 1) & (z['best_l'] >= 0.8))[0]
fr = fr[np.argsort(-z['best_l'][fr])]
for i in fr:
    j = z['arg_l'][i]
    print(f"\n=== fraud job_id={d.job_id[i]} vs legit job_id={d.job_id[j]} cos={z['best_l'][i]:.3f} (best fraud nn {z['best_f'][i]:.3f})")
    print('  titles:', repr(d.title[i]), '|', repr(d.title[j]))
    for c in F + ['location', 'salary_range', 'has_company_logo', 'has_questions', 'telecommuting', 'employment_type', 'industry']:
        a, b = d[c][i], d[c][j]
        if c in F[1:]:
            a, b = nz(a), nz(b)
            if a == b:
                print(f'  {c}: IDENTICAL (len {len(a)})'); continue
            r = difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False)
            print(f'  {c}: ratio={r.ratio():.2f} lens {len(a)}/{len(b)}')
            k = 0
            for tag, i1, i2, j1, j2 in r.get_opcodes():
                if tag != 'equal' and k < 4:
                    k += 1
                    print(f"     {tag}: F[{' '.join(a.split()[i1:i2])[:160]}] L[{' '.join(b.split()[j1:j2])[:160]}]")
        else:
            print(f'  {c}: F={a!r} L={b!r}' + ('' if str(a) != str(b) else '  (same)'))

# field-restricted cross-label NN (description only; description+requirements)
res = {}
for name, cols in (('description', ['description']), ('desc+req', ['description', 'requirements']), ('title+desc+req+benefits', ['title', 'description', 'requirements', 'benefits'])):
    t = d[cols].fillna('').agg(' '.join, axis=1).map(nz)
    ok = (t.str.split().str.len() >= 30).values
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32).fit_transform(t)
    fi = np.where((y == 1) & ok)[0]; li = np.where((y == 0) & ok)[0]
    S = (X[fi] @ X[li].T).toarray()
    b = S.max(1)
    Sff = (X[fi] @ X[fi].T).toarray(); np.fill_diagonal(Sff, -1); bf = Sff.max(1)
    res[name] = dict(n_fraud_ge30words=int(len(fi)), **{f'legit_nn>={th}': int((b >= th).sum()) for th in (0.7, 0.8, 0.9, 0.95)},
                     **{f'fraud_nn>={th}': int((bf >= th).sum()) for th in (0.8, 0.9, 0.95)},
                     median_legit_nn=float(np.median(b)), median_fraud_nn=float(np.median(bf)))
print(json.dumps(res, indent=1))
json.dump(res, open(f'{OUT}/p2.json', 'w'), indent=1)
