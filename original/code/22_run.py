"""22_run.py - fit a model on training windows and score an evaluation window; save predictions + metrics.
Usage: python 22_run.py WORK target eval_label train_labels(comma) model_name [drop_groups(comma)|-] [tag]
model_name: ens (GBM d4+d5 ensemble), gbm_d4, lr, static_ens (historical in-sample comparator)
The static_ens option is separate from the matched fourfold cross-fitted analysis.
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from exp_lib import Cache, fit_predict, summarize, log_result, rank01, colsel, ATTENTION, groups

WORK, target, ev, trs, model = sys.argv[1:6]
drop = [] if len(sys.argv) < 7 or sys.argv[6] == '-' else sys.argv[6].split(',')
tag = sys.argv[7] if len(sys.argv) > 7 else ''
C = Cache(WORK)
D4 = dict(n_estimators=300, learning_rate=0.05, max_depth=4, colsample=0.5, neg_rate=0.25, min_samples_leaf=20)
D5 = dict(n_estimators=400, learning_rate=0.03, max_depth=5, colsample=0.5, neg_rate=0.25, min_samples_leaf=30)
drop_cols = []
drop_groups = []
for d in drop:
    if d == 'attention':
        drop_cols += ATTENTION
    elif d.startswith('only:'):
        pass
    else:
        drop_groups.append(d)
keep_groups = None
if any(d.startswith('only:') for d in drop):
    keep_groups = [d.split(':', 1)[1] for d in drop if d.startswith('only:')]
cols = colsel(C, drop_groups=drop_groups, drop_cols=drop_cols, keep_groups=keep_groups)
t0 = time.time()
Xte, yte, gte = C.load(target, ev)
if model == 'static_ens':
    print('Historical in-sample comparison. See the repository README for the matched fourfold analysis.')
    # conventional approach: learn "what known disease genes look like" at the evaluation cutoff
    Xall, _, gall = C.load('pair', ev)            # all genes, features at cutoff
    known = Xall[:, C.ci['dis_known']] > 0
    cs = [i for i in cols if not C.cols[i].startswith('dis_')]
    s = np.zeros(len(yte))
    for p, sd in [(D4, 0), (D5, 1)]:
        sc, _ = fit_predict(Xall[:, cs], known.astype(int), Xte[:, cs], 'gbm', p, seeds=(sd,))
        s += rank01(sc)
else:
    Xtr, ytr, _, _ = C.stack(target, trs.split(','))
    if model == 'ens':
        # ENS_PART fits only part of the ensemble per call (slow machines: each call must finish in ~3 min):
        # ENS_PART=d4 or d5 (one model, both seeds) or d4s0, d4s1, d5s2, d5s3 (one model fit). Raw scores of each fit
        # are saved and the ensemble is assembled once all four fits exist. Without ENS_PART everything runs at once.
        from model_lib import HistGBM
        part = os.environ.get('ENS_PART', '')
        _name = f'{target}_{ev}_{model}' + (f'_{tag}' if tag else '')
        spec = [('d4', D4, (0, 1)), ('d5', D5, (2, 3))]
        pfile = lambda key: os.path.join(WORK, 'preds', f'{_name}.part_{key}.npy')
        if part:
            for lab, p, seeds in spec:
                for sd in seeds:
                    key = f'{lab}s{sd}'
                    if part in (lab, key) and not os.path.exists(pfile(key)):
                        m = HistGBM(random_state=sd, **p).fit(Xtr[:, cols], ytr)
                        np.save(pfile(key), m.decision_function(Xte[:, cols]))
            missing = [f'{lab}s{sd}' for lab, _, seeds in spec for sd in seeds if not os.path.exists(pfile(f'{lab}s{sd}'))]
            if missing:
                print(f'{_name}: saved part {part}; still to fit: {missing}')
                sys.exit(0)
            s = np.zeros(len(yte))
            for lab, p, seeds in spec:
                s += rank01(np.mean([np.load(pfile(f'{lab}s{sd}')) for sd in seeds], axis=0))
            for lab, p, seeds in spec:
                for sd in seeds:
                    os.remove(pfile(f'{lab}s{sd}'))
        else:
            s = np.zeros(len(yte))
            for lab, p, seeds in spec:
                sc, _ = fit_predict(Xtr[:, cols], ytr, Xte[:, cols], 'gbm', p, seeds=seeds)
                s += rank01(sc)
    elif model == 'gbm_d4':
        s, _ = fit_predict(Xtr[:, cols], ytr, Xte[:, cols], 'gbm', D4, seeds=(0,))
    elif model == 'abl':
        s, _ = fit_predict(Xtr[:, cols], ytr, Xte[:, cols], 'gbm', D4, seeds=(0, 1))
    elif model == 'lr':
        s, _ = fit_predict(Xtr[:, cols], ytr, Xte[:, cols], 'lr', dict(C=0.03))
    else:
        raise ValueError(model)
res = summarize(yte, s)
name = f'{target}_{ev}_{model}' + (f'_{tag}' if tag else '')
np.savez_compressed(os.path.join(WORK, 'preds', name + '.npz'), s=s, y=yte, g=gte)
rec = dict(stage='run', name=name, target=target, eval=ev, train=trs, model=model, drop=drop, n_features=len(cols),
           seconds=round(time.time() - t0, 1), **res)
log_result(os.path.join(WORK, 'results.jsonl'), rec)
print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()
             if k in ('n_features', 'seconds', 'n_pos', 'auroc', 'auprc', 'prec@100', 'prec@500', 'recall@1000', 'recall@2000')})
