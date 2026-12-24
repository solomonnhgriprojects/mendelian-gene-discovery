"""27_prospective.py - final model trained on the three most recent windows (P70->P80, P80->P90, P90->now) and
applied to every protein-coding gene not yet linked to an OMIM # phenotype (features as of Dec 2026).
Also: genes already linked to disease that are most likely to gain an additional OMIM # phenotype.
Calibration: isotonic map from rank percentile to the discovery rate observed in the held-out August 2020 to December 2026 window.
Outputs: analysis/prospective_new.tsv, analysis/prospective_known.tsv
"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from exp_lib import Cache, fit_predict, rank01

WORK, DATA = sys.argv[1], sys.argv[2]
A = os.path.join(WORK, 'analysis')
C = Cache(WORK)
D4 = dict(n_estimators=300, learning_rate=0.05, max_depth=4, colsample=0.5, neg_rate=0.25, min_samples_leaf=20)
D5 = dict(n_estimators=400, learning_rate=0.03, max_depth=5, colsample=0.5, neg_rate=0.25, min_samples_leaf=30)


def pav_decreasing(x, y):
    """isotonic (non-increasing) fit of y on sorted x; returns step function values at x."""
    order = np.argsort(x); yy = y[order].astype(float)
    # fit non-increasing: negate for non-decreasing PAV
    v = -yy; w = np.ones_like(v)
    blocks = [[v[0], w[0], 1]]
    for i in range(1, len(v)):
        blocks.append([v[i], w[i], 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            b2 = blocks.pop(); b1 = blocks.pop()
            tw = b1[1] + b2[1]
            blocks.append([(b1[0] * b1[1] + b2[0] * b2[1]) / tw, tw, b1[2] + b2[2]])
    fit = np.concatenate([[-b[0]] * b[2] for b in blocks])
    out = np.empty_like(fit); out[order] = fit
    return out


def run(target, nowfile):
    Xtr, ytr, _, _ = C.stack(target, ['P70', 'P80', 'P90'])
    z = np.load(os.path.join(C.dir, nowfile), allow_pickle=False)
    Xn, gn = z['X'].astype(float), z['g']
    # PROSP_PART=d4s0|d4s1|d5s2|d5s3 fits one model per call (slow machines); raw scores are cached and the ensemble
    # is assembled when all four exist. Without PROSP_PART everything is fitted in this call.
    from model_lib import HistGBM
    part = os.environ.get('PROSP_PART', '')
    spec = [('d4', D4, (0, 1)), ('d5', D5, (2, 3))]
    pf = lambda key: os.path.join(A, f'prosp_{target}_{key}.npy')
    for lab, p, seeds in spec:
        for sd in seeds:
            key = f'{lab}s{sd}'
            if (not part or part in (lab, key)) and not os.path.exists(pf(key)):
                np.save(pf(key), HistGBM(random_state=sd, **p).fit(Xtr, ytr).decision_function(Xn))
    missing = [f'{lab}s{sd}' for lab, _, seeds in spec for sd in seeds if not os.path.exists(pf(f'{lab}s{sd}'))]
    if missing:
        print(f'{target}: still to fit {missing}')
        sys.exit(0)
    s = np.zeros(len(gn))
    for lab, p, seeds in spec:
        s += rank01(np.mean([np.load(pf(f'{lab}s{sd}')) for sd in seeds], axis=0))
    for lab, p, seeds in spec:
        for sd in seeds:
            os.remove(pf(f'{lab}s{sd}'))
    return gn, s, Xn


# ---------- calibration from the held-out test window ----------
zt = np.load(os.path.join(WORK, 'preds', 'new_P90_ens.npz'), allow_pickle=False)
pt = pd.Series(zt['s']).rank(ascending=False, pct=True).values
iso = pav_decreasing(pt, zt['y'])
# smooth step function with a rolling mean in percentile space
ordp = np.argsort(pt)
cal_x = pt[ordp]; cal_y = pd.Series(iso[ordp]).rolling(301, center=True, min_periods=1).mean().values

genes = pd.read_csv(os.path.join(WORK, 'feat', 'genes.tsv'), sep='\t', dtype=str)
genes['geneid'] = genes.geneid.astype(int)
info = genes.set_index('geneid')

PARTS = sys.argv[3].split(',') if len(sys.argv) > 3 else ['new', 'pair']   # run one part per call if time is short
if 'new' not in PARTS:
    gn = None
else:
    gn, s, Xn = run('new', 'new_NOWpred.npz')
if gn is not None:
    d = pd.DataFrame({'geneid': gn, 'score': s})
    d['rank'] = d.score.rank(ascending=False, method='first').astype(int)
    d['percentile'] = d['rank'] / len(d)
    d['est_prob_omim_within_6y'] = np.interp(d.percentile.values, cal_x, cal_y)
    for c in ['gnomad_oe_lof_upper', 'gnomad_pLI', 'gnomad_mis_z', 'lit_log_n', 'go_gba_max', 'para_dis_max_ident',
              'mouse_has', 'mouse_mortality_aging', 'gtex_brain', 'gtex_testis', 'gtex_max', 'hpa_cell_ciliated',
              'mitocarta', 'chrX']:
        d[c] = Xn[:, C.ci[c]]
    d['n_publications'] = np.round(np.expm1(pd.read_csv(os.path.join(WORK, 'feat', 'time_NOW.tsv'), sep='\t')
                                            .set_index('geneid').lit_log_n.reindex(gn).values)).astype(int)
    d = d.drop(columns=['lit_log_n'])
    d['symbol'] = d.geneid.map(info.symbol); d['name'] = d.geneid.map(info.name); d['location'] = d.geneid.map(info.location)
    d.sort_values('rank').to_csv(os.path.join(A, 'prospective_new.tsv'), sep='\t', index=False)
    print('prospective candidates:', len(d))
    print(d.sort_values('rank').head(40)[['rank', 'symbol', 'est_prob_omim_within_6y', 'gnomad_oe_lof_upper', 'n_publications']].to_string())

if 'pair' in PARTS:
    gp, sp, Xp = run('pair', 'pair_NOWpred.npz')
    k = pd.DataFrame({'geneid': gp, 'score': sp, 'dis_known': Xp[:, C.ci['dis_known']],
                      'n_known_phenotypes': np.round(np.expm1(Xp[:, C.ci['dis_n_pheno']])).astype(int)})
    k = k[k.dis_known > 0].copy()
    k['rank'] = k.score.rank(ascending=False, method='first').astype(int)
    k['symbol'] = k.geneid.map(info.symbol); k['name'] = k.geneid.map(info.name)
    k.sort_values('rank').to_csv(os.path.join(A, 'prospective_known.tsv'), sep='\t', index=False)
    print(k.sort_values('rank').head(20)[['rank', 'symbol', 'n_known_phenotypes']].to_string())
