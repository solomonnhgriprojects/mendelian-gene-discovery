"""15_similarity.py - static gene-gene similarity structures used for guilt-by-association features.
  * GTEx co-expression neighbours: 50 nearest genes by Pearson correlation of log2(TPM+1) across 54 tissues
  * UniProt protein family membership (family string, e.g. 'Cytochrome P450 family')
Outputs: feat/coexp_nbrs.npy (N x 50 int32 indices into genes.tsv order, -1 = none), feat/families.tsv
"""
import os, sys
import numpy as np
import pandas as pd

DATA, WORK = sys.argv[1], sys.argv[2]
F = os.path.join(WORK, 'feat')
genes = pd.read_csv(os.path.join(F, 'genes.tsv'), sep='\t', dtype=str)
genes['geneid'] = genes.geneid.astype(int)
ens2i = {e: i for i, e in enumerate(genes.ensembl)}
N = len(genes)
gt = pd.read_csv(os.path.join(DATA, 'GTEx_v8_gene_median_tpm.gct.gz'), sep='\t', skiprows=2)
gt['i'] = gt.Name.str.replace(r'\.\d+$', '', regex=True).map(ens2i)
gt = gt.dropna(subset=['i'])
gt['i'] = gt.i.astype(int)
tis = [c for c in gt.columns if c not in ('Name', 'Description', 'i')]
L = np.log2(gt[tis].astype(float).values + 1)
idx = gt.i.values
keep = L.max(1) >= 1.0                       # expressed (TPM>=1 somewhere) for meaningful correlation
L, idx = L[keep], idx[keep]
Z = L - L.mean(1, keepdims=True)
Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
Z = Z.astype(np.float32)
K = 50
nb = -np.ones((N, K), dtype=np.int32)
for s in range(0, len(Z), 1500):
    S = Z[s:s + 1500] @ Z.T
    for r in range(S.shape[0]):
        S[r, s + r] = -2
    top = np.argpartition(-S, K, axis=1)[:, :K]
    nb[idx[s:s + 1500]] = idx[top]
np.save(os.path.join(F, 'coexp_nbrs.npy'), nb)
print('co-expression neighbours computed for', int((nb[:, 0] >= 0).sum()), 'genes')

up = pd.read_csv(os.path.join(DATA, 'uniprot_human_swissprot.tsv.gz'), sep='\t', dtype=str)
up['geneid'] = up.GeneID.fillna('').str.split(';').str[0]
up = up[up.geneid.str.isdigit() & up['Protein families'].notna()].copy()
up['geneid'] = up.geneid.astype(int)
fam = up[['geneid', 'Protein families']].rename(columns={'Protein families': 'family'})
fam['family'] = fam.family.str.split(';').str[0].str.strip()
fam = fam.drop_duplicates('geneid')
fam = fam[fam.geneid.isin(set(genes.geneid))]
fam.to_csv(os.path.join(F, 'families.tsv'), sep='\t', index=False)
print('genes with family:', len(fam), ' families:', fam.family.nunique())
