"""24_importance.py - permutation importance (feature groups and top features) on the held-out test window,
plus direction of association for the most important features.
Optional stages for fitting and scoring:
  python3 24_importance.py WORK fit                 # fit the two-model ensemble once (analysis/imp_models.pkl)
  python3 24_importance.py WORK groups              # group permutation importance -> analysis/importance_groups.tsv
  python3 24_importance.py WORK features [lo hi]    # single features (top 40 by split counts), resumable chunks
  python3 24_importance.py WORK all                 # everything in one call (if time allows)
Outputs: analysis/importance_groups.tsv, analysis/importance_features.tsv
"""
import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from exp_lib import Cache, groups, rank01
from model_lib import HistGBM, auroc, avg_precision

WORK = sys.argv[1]
PART = sys.argv[2] if len(sys.argv) > 2 else 'all'
A = os.path.join(WORK, 'analysis')
MP = os.path.join(A, 'imp_models.pkl')
FP = os.path.join(A, 'importance_features_parts.pkl')
C = Cache(WORK)
D4 = dict(n_estimators=300, learning_rate=0.05, max_depth=4, colsample=0.5, neg_rate=0.25, min_samples_leaf=20)
D5 = dict(n_estimators=400, learning_rate=0.03, max_depth=5, colsample=0.5, neg_rate=0.25, min_samples_leaf=30)
Xte, yte, gte = C.load('new', 'P90')

if PART in ('fit', 'all') or not os.path.exists(MP):
    Xtr, ytr, _, _ = C.stack('new', ['P60', 'P70', 'P80'])
    models = [HistGBM(random_state=0, **D4).fit(Xtr, ytr), HistGBM(random_state=2, **D5).fit(Xtr, ytr)]
    pickle.dump(models, open(MP, 'wb'))
    if os.path.exists(FP):
        os.remove(FP)
    print('models fitted and saved')
    if PART == 'fit':
        sys.exit(0)
models = pickle.load(open(MP, 'rb'))


def score(X):
    return sum(rank01(m.decision_function(X)) for m in models)


base = score(Xte)
b_auc, b_ap = auroc(yte, base), avg_precision(yte, base)

if PART in ('groups', 'all'):
    rng = np.random.RandomState(0)
    G = groups(C.cols)
    rows = []
    for gname, cols in G.items():
        idx = [C.ci[c] for c in cols]
        if not idx:
            continue
        da, dp = [], []
        for rep in range(3):
            Xp = Xte.copy()
            perm = rng.permutation(len(Xp))
            Xp[:, idx] = Xp[perm][:, idx]
            s = score(Xp)
            da.append(b_auc - auroc(yte, s)); dp.append(b_ap - avg_precision(yte, s))
        rows.append(dict(group=gname, n_features=len(idx), auroc_drop=np.mean(da), auprc_drop=np.mean(dp)))
    gi = pd.DataFrame(rows).sort_values('auroc_drop', ascending=False)
    gi.to_csv(os.path.join(A, 'importance_groups.tsv'), sep='\t', index=False)
    print('base', round(b_auc, 4), round(b_ap, 4)); print(gi.round(4).to_string())

if PART in ('features', 'all'):
    # single features: top 40 by split counts
    sc = models[0].split_counts() + models[1].split_counts()
    top = list(np.argsort(-sc)[:40])
    lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    hi = int(sys.argv[4]) if len(sys.argv) > 4 else len(top)
    done = pickle.load(open(FP, 'rb')) if os.path.exists(FP) else {}
    for k in range(lo, min(hi, len(top))):
        j = int(top[k])
        if j in done:
            continue
        rng = np.random.RandomState(1000 + j)
        da = []
        for rep in range(2):
            Xp = Xte.copy(); Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            da.append(b_auc - auroc(yte, score(Xp)))
        x = Xte[:, j]
        ok = ~np.isnan(x)
        # discovery rate among test candidates in top vs bottom quintile of the feature
        q = pd.qcut(pd.Series(x[ok]).rank(method='first'), 5, labels=False)
        yy = yte[ok]
        rate_hi = yy[q.values == 4].mean(); rate_lo = yy[q.values == 0].mean()
        rho = pd.Series(x[ok]).rank().corr(pd.Series(base[ok]).rank())
        done[j] = dict(feature=C.cols[j], splits=int(sc[j]), auroc_drop=np.mean(da), spearman_with_score=rho,
                       discovery_rate_top_quintile=rate_hi, discovery_rate_bottom_quintile=rate_lo)
        pickle.dump(done, open(FP, 'wb'))
    print('features done:', len(done), 'of', len(top))
    if all(int(j) in done for j in top):
        fi = pd.DataFrame([done[int(j)] for j in top]).sort_values('auroc_drop', ascending=False)
        fi.to_csv(os.path.join(A, 'importance_features.tsv'), sep='\t', index=False)
        print(fi.round(4).head(12).to_string())
