"""18b_coessential.py - DepMap co-essentiality neighbours (static similarity structure for guilt-by-association).

For every gene in feat/genes.tsv: the 50 genes whose CRISPR gene-effect profiles across ~1,180 cancer cell lines
(DepMap 24Q4, Chronos) are most correlated (Pearson). Genes without DepMap data get -1.
usage: python3 18b_coessential.py WORK DEPMAP_CSV
writes WORK/feat/coess_nbrs.npy (N x 50 int32, indices into genes.tsv order) and coess_r.npy (correlations)
"""
import os, sys
import numpy as np
import pandas as pd

WORK, DEPMAP = sys.argv[1], sys.argv[2]
F = os.path.join(WORK, 'feat')
G = pd.read_csv(os.path.join(F, 'genes.tsv'), sep='\t', usecols=['geneid'])
gidx = {int(g): i for i, g in enumerate(G.geneid)}
hdr = pd.read_csv(DEPMAP, nrows=0).columns.tolist()[1:]
ids = []
for c in hdr:
    try:
        ids.append(int(c.rsplit('(', 1)[1].rstrip(')')))
    except Exception:
        ids.append(-1)
D = pd.read_csv(DEPMAP, usecols=range(1, len(hdr) + 1), dtype=np.float32).values
keep = [j for j, g in enumerate(ids) if g in gidx]
D = D[:, keep]; ids = [ids[j] for j in keep]
mu = np.nanmean(D, 0); D = np.where(np.isnan(D), mu, D)
D = D - D.mean(0)
sd = D.std(0); sd[sd == 0] = 1
Z = (D / sd).astype(np.float32)                    # lines x genes
n_lines, n_g = Z.shape
K = 50
nb = np.full((len(G), K), -1, np.int32); rr = np.zeros((len(G), K), np.float32)
tgt = np.array([gidx[g] for g in ids])
for s in range(0, n_g, 2000):
    C = (Z[:, s:s + 2000].T @ Z) / n_lines         # block x genes
    for i in range(C.shape[0]):
        C[i, s + i] = -np.inf
    top = np.argpartition(-C, K, axis=1)[:, :K]
    vals = np.take_along_axis(C, top, 1)
    o = np.argsort(-vals, 1)
    top = np.take_along_axis(top, o, 1); vals = np.take_along_axis(vals, o, 1)
    nb[tgt[s:s + 2000]] = tgt[top]; rr[tgt[s:s + 2000]] = vals
    print('block', s, flush=True)
np.save(os.path.join(F, 'coess_nbrs.npy'), nb); np.save(os.path.join(F, 'coess_r.npy'), rr)
print('genes with neighbours:', int((nb[:, 0] >= 0).sum()), ' median top-1 r:', float(np.median(rr[nb[:, 0] >= 0, 0])))
