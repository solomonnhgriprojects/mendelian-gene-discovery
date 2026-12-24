"""55_pairs_from_table.py - use the curated first-publication table as the discovery dates for the prediction models.

Replaces the automatic citation-overlap dates (04/05) by the reviewed first-publication dates of
OMIM_first_publication_PMIDs_v2 (WORK/final_pmid_table.tsv; built by 48). Keeps the column layout of pairs_final.tsv
so that all downstream scripts (13, 14, 16, 19, 20, 22, 24, 27) run unchanged, recomputes the gene-level first-discovery
table and the knowledge cutoffs (percentiles 30..90 of pair discovery dates, plus NOW).

usage: python3 55_pairs_from_table.py WORK [keepcut]   (keepcut: do not recompute the knowledge cutoffs)
writes WORK/pairs_final.tsv, WORK/genes_first.tsv, WORK/cutoffs.tsv (first save preliminary pairs_final.tsv in WORK/v1_backup)
"""
import os, sys
import numpy as np
import pandas as pd

WORK = sys.argv[1]
T = pd.read_csv(os.path.join(WORK, 'final_pmid_table.tsv'), sep='\t', dtype={'omim': str})
A = pd.read_csv(os.path.join(WORK, 'pairs_all_flagged.tsv'), sep='\t', dtype={'pheno_mim': str, 'gene_mims': str})
T = T[T.geneid.notna() & T.date.notna()].copy()
T['geneid'] = T.geneid.astype(int)
A = A.drop_duplicates(['pheno_mim', 'geneid'])
P = T[['omim', 'geneid', 'pmid', 'date', 'how', 'title']].rename(columns={'omim': 'pheno_mim'}).merge(
    A, on=['pheno_mim', 'geneid'], how='left', suffixes=('', '_old'))
miss = P.source.isna()    # no pairs_all_flagged row at all
if miss.any():
    # pairs added from the manual compilation (current OMIM # links missing from NCBI's mim2gene_medgen, so not in
    # pairs_all_flagged): fill the descriptive columns from the table, OMIM titles and NCBI gene_info
    import gzip
    gi = pd.read_csv(os.path.join(WORK, 'Homo_sapiens.gene_info.gz')
                     if not os.path.exists(os.path.join(WORK, 'gene_info_types.tsv')) else os.path.join(WORK, 'gene_info_types.tsv'),
                     sep='\t', dtype=str, usecols=lambda c: c in ('GeneID', 'type_of_gene', 'chromosome'))
    gi['GeneID'] = gi.GeneID.astype(int)
    gtype = dict(zip(gi.GeneID, gi.type_of_gene)); gchr = dict(zip(gi.GeneID, gi.chromosome))
    ent = pd.read_csv(os.path.join(WORK, 'omim_entries.tsv'), sep='\t', dtype=str).fillna('')
    etitle = dict(zip(ent.mim, ent.title))
    TT = T.set_index(['omim', 'geneid'])
    for i in P.index[miss]:
        k = (P.at[i, 'pheno_mim'], int(P.at[i, 'geneid']))
        t = TT.loc[k]
        P.at[i, 'symbol'] = t.gene; P.at[i, 'gene_mims'] = t.gene_mim; P.at[i, 'pheno_title'] = etitle.get(k[0], t['name'])
        P.at[i, 'gene_type'] = gtype.get(k[1], ''); P.at[i, 'chrom'] = gchr.get(k[1], '')
        P.at[i, 'provisional'] = (t.provisional == 'Y'); P.at[i, 'source'] = 'manual compilation (missing from NCBI file)'
        for c in ['susceptibility', 'nondisease', 'modifier', 'qtl', 'somatic_flag', 'somatic_tumour_entry']:
            P.at[i, c] = False
        P.at[i, 'comment'] = '-'
    print('pairs added from the manual compilation (filled from the table):', int(miss.sum()))
P['disc_pmid'] = P['pmid'].astype(float)
P['disc_date'] = P['date'].astype(float)
P['disc_date_print'] = P['disc_date']
P['disc_rule'] = P['how']
P['disc_title'] = P['title']
P['disc_year'] = np.floor(P.disc_date)
P['excluded_reason'] = ''
P['date_imputed'] = False
cols = [c for c in pd.read_csv(os.path.join(WORK, 'v1_backup', 'pairs_final.tsv'), sep='\t', nrows=1).columns]
for c in cols:
    if c not in P.columns:
        P[c] = np.nan
P = P[cols].sort_values(['pheno_mim', 'geneid'])
P.to_csv(os.path.join(WORK, 'pairs_final.tsv'), sep='\t', index=False)
print('pairs:', len(P), ' genes:', P.geneid.nunique(), ' phenotypes:', P.pheno_mim.nunique())
print('gene types:', P.drop_duplicates('geneid').gene_type.value_counts().to_dict())

g = P.sort_values('disc_date').groupby('geneid').agg(
    symbol=('symbol', 'first'), first_date=('disc_date', 'first'), first_pmid=('disc_pmid', 'first'),
    first_pheno=('pheno_mim', 'first'), first_title=('pheno_title', 'first'), n_pheno=('pheno_mim', 'nunique'),
    first_provisional=('provisional', 'first'), gene_type=('gene_type', 'first')).reset_index()
g['first_year'] = np.floor(g.first_date).astype(int)
g.to_csv(os.path.join(WORK, 'genes_first.tsv'), sep='\t', index=False)
print('genes with first-discovery date:', len(g))

q = P.disc_date.quantile([.3, .4, .5, .6, .7, .8, .9]).values
cut = pd.DataFrame({'label': ['P30', 'P40', 'P50', 'P60', 'P70', 'P80', 'P90', 'NOW'],
                    'cutoff': list(np.round(q, 4)) + [2026.95]})
if len(sys.argv) > 2 and sys.argv[2] == 'keepcut':
    # later corrections of a few dates must not move the knowledge cutoffs (all time-frozen features depend on them)
    kept = pd.read_csv(os.path.join(WORK, 'cutoffs.tsv'), sep='\t')
    print('keeping the existing cutoffs; recomputed percentiles would have been:',
          dict(zip(cut.label, cut.cutoff)), 'kept:', dict(zip(kept.label, kept.cutoff)))
    cut = kept
else:
    cut.to_csv(os.path.join(WORK, 'cutoffs.tsv'), sep='\t', index=False)
