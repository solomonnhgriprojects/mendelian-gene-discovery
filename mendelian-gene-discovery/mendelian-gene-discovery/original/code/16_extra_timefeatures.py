"""16_extra_timefeatures.py - guilt-by-association features from static similarity + time-specific labels.
For each cutoff label: fraction of co-expression neighbours / protein-family members that were known disease
genes (or recently discovered disease genes) at the cutoff (leave-one-out for family).
Output: feat/time2_<label>.tsv
"""
import os, sys
import numpy as np
import pandas as pd

WORK = sys.argv[1]
F = os.path.join(WORK, 'feat')
genes = pd.read_csv(os.path.join(F, 'genes.tsv'), sep='\t', dtype=str)
genes['geneid'] = genes.geneid.astype(int)
gids = genes.geneid.values
gidx = {g: i for i, g in enumerate(gids)}
N = len(gids)
nb = np.load(os.path.join(F, 'coexp_nbrs.npy'))
fam = pd.read_csv(os.path.join(F, 'families.tsv'), sep='\t')
fam['i'] = fam.geneid.map(gidx)
pairs = pd.read_csv(os.path.join(WORK, 'pairs_final.tsv'), sep='\t')
first = pairs.groupby('geneid').disc_date.min()
cut = pd.read_csv(os.path.join(WORK, 'cutoffs.tsv'), sep='\t')
for label, C in zip(cut.label, cut.cutoff):
    dis = np.zeros(N); rec = np.zeros(N)
    for g, d in first.items():
        if g in gidx and d < C:
            dis[gidx[g]] = 1
            if d >= C - 5:
                rec[gidx[g]] = 1
    out = pd.DataFrame({'geneid': gids})
    has = nb[:, 0] >= 0
    nbc = np.where(nb >= 0, nb, 0)
    out['coexp_dis_frac'] = np.where(has, dis[nbc].mean(1), np.nan)
    out['coexp_recent_frac'] = np.where(has, rec[nbc].mean(1), np.nan)
    # protein family (leave-one-out)
    fi = fam.i.values.astype(int)
    fcode, fidx = np.unique(fam.family.values, return_inverse=True)
    n_f = np.bincount(fidx).astype(float)
    d_f = np.bincount(fidx, weights=dis[fi])
    r_f = np.bincount(fidx, weights=rec[fi])
    p0, r0 = dis.mean(), rec.mean()
    fd = np.full(N, np.nan); fr = np.full(N, np.nan); fn = np.zeros(N)
    fd[fi] = (d_f[fidx] - dis[fi] + 2 * p0) / (n_f[fidx] - 1 + 2)
    fr[fi] = (r_f[fidx] - rec[fi] + 2 * r0) / (n_f[fidx] - 1 + 2)
    fn[fi] = np.log1p(n_f[fidx] - 1)
    out['fam_dis_frac'] = fd
    out['fam_recent_frac'] = fr
    out['fam_log_size'] = fn
    out.to_csv(os.path.join(F, f'time2_{label}.tsv'), sep='\t', index=False)
    print(label, 'mean coexp_dis_frac', round(np.nanmean(out.coexp_dis_frac), 3), ' fam coverage', round(np.isfinite(fd).mean(), 3))
