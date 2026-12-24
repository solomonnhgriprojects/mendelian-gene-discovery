"""18_new_static.py - additional static gene features (added December 2026, version 2 of the analysis).

  * GeneBayes s_het (Zeng et al. 2024): posterior mean and 95% interval of the selection coefficient against
    heterozygous loss of function (log10).  [group: shet]
  * DepMap 24Q4 CRISPR gene effects (Chronos): mean effect, 10th percentile, fraction of cell lines with effect
    < -0.5 (essential) and < -1, standard deviation across lines.  [group: depmap]
  * IMPC (latest release): homozygous viability call of the mouse orthologue (lethal / subviable / viable) and
    number of significant phenotype hits; whether the gene was phenotyped at all.  [group: impc]
  * BrainSpan developmental transcriptome: mean log2(RPKM+1) in prenatal neocortex / all prenatal brain samples /
    postnatal samples, prenatal-postnatal difference, peak prenatal expression.  [group: brain_dev]

These sources are systematic, genome-wide and not derived from disease-gene annotations; like the gnomAD
constraint metrics they are treated as static (their current values are used at every knowledge cutoff).

usage: python3 18_new_static.py DATA WORK EXTRA_DIR DEPMAP_CSV
writes WORK/feat/static2.tsv
"""
import os, sys, zipfile, io
import numpy as np
import pandas as pd

DATA, WORK, XD, DEPMAP = sys.argv[1:5]
F = os.path.join(WORK, 'feat')
G = pd.read_csv(os.path.join(F, 'genes.tsv'), sep='\t', dtype=str)
G['geneid'] = G.geneid.astype(int)
ens2g = dict(zip(G.ensembl, G.geneid))
sym2g = dict(zip(G.symbol.str.upper(), G.geneid))
out = pd.DataFrame(index=G.geneid.values)
out.index.name = 'geneid'

# ---- s_het
s = pd.read_csv(os.path.join(XD, 's_het_estimates.genebayes.tsv'), sep='\t')
s['geneid'] = s.ensg.map(ens2g)
s = s.dropna(subset=['geneid']).drop_duplicates('geneid').set_index('geneid')
out['shet_log_mean'] = np.log10(s.post_mean.reindex(out.index))
out['shet_log_lower'] = np.log10(s.post_lower_95.reindex(out.index))
out['shet_log_upper'] = np.log10(s.post_upper_95.reindex(out.index))
print('s_het genes:', int(out.shet_log_mean.notna().sum()))

# ---- DepMap
hdr = pd.read_csv(DEPMAP, nrows=0).columns.tolist()
genecols = hdr[1:]
ids = []
for c in genecols:
    try:
        ids.append(int(c.rsplit('(', 1)[1].rstrip(')')))
    except Exception:
        ids.append(-1)
D = pd.read_csv(DEPMAP, usecols=range(1, len(hdr)), dtype=np.float32).values  # lines x genes
print('DepMap matrix', D.shape)
with np.errstate(invalid='ignore'):
    stats = pd.DataFrame({'depmap_mean': np.nanmean(D, 0), 'depmap_p10': np.nanpercentile(D, 10, axis=0),
                          'depmap_frac_lt05': np.nanmean(D < -0.5, 0), 'depmap_frac_lt1': np.nanmean(D < -1.0, 0),
                          'depmap_sd': np.nanstd(D, 0)}, index=ids)
stats = stats[stats.index.isin(out.index)]
stats = stats[~stats.index.duplicated()]
out = out.join(stats, how='left')
print('DepMap genes:', int(out.depmap_mean.notna().sum()))

# ---- IMPC (mouse orthologues via MGI HMD file)
hmd = pd.read_csv(os.path.join(DATA, 'HMD_HumanPhenotype.rpt'), sep='\t', header=None, dtype=str,
                  names=['hsym', 'hentrez', 'msym', 'mgi', 'mp', 'x'])
hmd = hmd.dropna(subset=['hentrez', 'mgi'])
hmd['geneid'] = pd.to_numeric(hmd.hentrez, errors='coerce')
mgi2g = hmd.dropna(subset=['geneid']).groupby('mgi').geneid.apply(lambda x: sorted(set(int(v) for v in x))).to_dict()
via = pd.read_csv(os.path.join(XD, 'IMPC_viability.csv.gz'), dtype=str)
rank = {'lethal': 2, 'subviable': 1, 'viable': 0}
via['v'] = via['Viability Phenotype HOMs/HEMIs'].str.lower().map(rank)
vg = via.dropna(subset=['v']).groupby('Gene Accession Id').v.max()
hits = pd.read_csv(os.path.join(XD, 'IMPC_phenotypeHitsPerGene.csv.gz'), dtype=str)
hits['n'] = pd.to_numeric(hits['# Phenotype Hits'], errors='coerce')
hg = hits.groupby('MGI Gene Id').n.max()
imp = {}
for mgi, v in vg.items():
    for g in mgi2g.get(mgi, []):
        imp.setdefault(g, {})['impc_viability'] = max(v, imp.get(g, {}).get('impc_viability', -1))
for mgi, n in hg.items():
    for g in mgi2g.get(mgi, []):
        imp.setdefault(g, {})['impc_n_hits'] = max(n, imp.get(g, {}).get('impc_n_hits', 0))
I = pd.DataFrame.from_dict(imp, orient='index')
out = out.join(I, how='left')
out['impc_phenotyped'] = (out.impc_viability.notna() | out.impc_n_hits.notna()).astype(int)
out['impc_lethal'] = (out.impc_viability == 2).astype(float).where(out.impc_viability.notna())
out['impc_log_hits'] = np.log1p(out.impc_n_hits)
out = out.drop(columns=['impc_n_hits'])
print('IMPC genes phenotyped:', int(out.impc_phenotyped.sum()), ' lethal:', int((out.impc_lethal == 1).sum()))

# ---- BrainSpan
z = zipfile.ZipFile(os.path.join(XD, 'brainspan_genes_matrix_csv.zip'))
cm = pd.read_csv(z.open('columns_metadata.csv'))
rm = pd.read_csv(z.open('rows_metadata.csv'))
E = pd.read_csv(z.open('expression_matrix.csv'), header=None, index_col=0, dtype=np.float32).values
E = np.log2(E + 1)
age = cm.age.astype(str)
prenatal = age.str.contains('pcw').values
ctx = cm.structure_name.str.contains('cortex', case=False).values
rm['geneid'] = rm.entrez_id.where(rm.entrez_id.isin(out.index), rm.ensembl_gene_id.map(ens2g))
bs = pd.DataFrame({'bs_prenatal_mean': E[:, prenatal].mean(1), 'bs_prenatal_ctx_mean': E[:, prenatal & ctx].mean(1),
                   'bs_postnatal_mean': E[:, ~prenatal].mean(1), 'bs_prenatal_max': E[:, prenatal].max(1)})
bs['bs_pre_minus_post'] = bs.bs_prenatal_mean - bs.bs_postnatal_mean
bs['geneid'] = rm.geneid.values
bs = bs.dropna(subset=['geneid'])
bs['geneid'] = bs.geneid.astype(int)
bs = bs.groupby('geneid').mean()
out = out.join(bs, how='left')
print('BrainSpan genes:', int(out.bs_prenatal_mean.notna().sum()), ' prenatal samples:', int(prenatal.sum()))
out.reset_index().to_csv(os.path.join(F, 'static2.tsv'), sep='\t', index=False)
print('static2 written:', out.shape)
print(out.describe().T[['count', 'mean', 'min', 'max']].round(3).to_string())
