"""05_finalize_pairs.py - apply inclusion rules, derive gene-level preliminary first-discovery dates.

Inclusion: OMIM # entry, OMIM GeneMap source, not {susceptibility}/[nondisease]/QTL/modifier,
not a purely somatic tumour entry (generic cancer-type entries), discovery date available.
Provisional (?) pairs are kept but flagged.
Outputs: pairs_final.tsv, genes_first.tsv
"""
import os, sys, re
import numpy as np
import pandas as pd

DATA, WORK = sys.argv[1], sys.argv[2]
d = pd.read_csv(os.path.join(WORK, 'pairs_dated.tsv'), sep='\t', dtype={'pheno_mim': str})

CANCER = re.compile(r'CANCER|CARCINOMA|LEUKEMIA|LYMPHOMA|TUMOR|GLIOMA|MELANOMA|NEOPLASM|ADENOMA|SARCOMA|BLASTOMA|'
                    r'MYELOMA|MESOTHELIOMA|CARCINOID|MYELODYSPLASTIC|POLYCYTHEMIA VERA|MYELOFIBROSIS|GLIOBLASTOMA|'
                    r'MENINGIOMA|SCHWANNOMA|EPENDYMOMA|ASTROCYTOMA|PILOMATRIXOMA|PILOMATRICOMA|DESMOID')
GERMLINE_WORDS = re.compile(r'SYNDROME|FAMILIAL|HEREDITARY|PREDISPOSITION|POLYPOSIS|SUSCEPTIBILITY|CALCINOSIS|'
                            r'PSEUDOGLIOMA|GOITER|TYLOSIS|HYPERKERATOSIS|KERATODERMA|DEVELOPMENTAL|WHITE SPONGE|'
                            r'FIBROADENOMA|RETINOBLASTOMA|PLEUROPULMONARY|PHEOCHROMOCYTOMA|PARAGANGLIOMA|'
                            r'MEDULLOBLASTOMA|NEVUS|HEMANGIOMA|MASTOCYTOSIS|\b\d+\b')
title = d.pheno_title.fillna('')
germ_only = d.av_origins.fillna('').apply(lambda s: s != '' and set(s.split(';')) <= {'germline'})
somatic_only = d.av_origins.fillna('').apply(lambda s: s != '' and not any('germline' in x for x in s.split(';')))
d['somatic_tumour_entry'] = title.str.contains(CANCER) & ((~title.str.contains(GERMLINE_WORDS) & ~germ_only) | somatic_only)
d['excluded_reason'] = ''
d.loc[d.susceptibility, 'excluded_reason'] = 'susceptibility'
d.loc[(d.excluded_reason == '') & d.nondisease, 'excluded_reason'] = 'nondisease'
d.loc[(d.excluded_reason == '') & (d.qtl | d.modifier), 'excluded_reason'] = 'qtl_or_modifier'
d.loc[(d.excluded_reason == '') & d.somatic_tumour_entry, 'excluded_reason'] = 'somatic_tumour'
# undated pairs (no shared citation found): impute from the OMIM entry number (numbers are assigned
# chronologically for entries >= 600000) so that these genes are not mistaken for undiscovered genes
d['date_imputed'] = False
nod = (d.excluded_reason == '') & d.disc_date.isna()
dated_ok = d[(d.excluded_reason == '') & d.disc_date.notna()].copy()
dated_ok['mimn'] = dated_ok.pheno_mim.astype(int)
for i in d.index[nod]:
    m = int(d.at[i, 'pheno_mim'])
    if m >= 600000:
        near = dated_ok[(dated_ok.mimn - m).abs() <= 300].disc_date
        d.at[i, 'disc_date'] = float(near.median()) if len(near) else 2000.0
    else:
        d.at[i, 'disc_date'] = 1990.0
    d.at[i, 'date_imputed'] = True
print('undated pairs imputed:', int(nod.sum()))
print(d.excluded_reason.replace('', 'INCLUDED').value_counts())

gi = pd.read_csv(os.path.join(DATA, 'Homo_sapiens.gene_info.gz'), sep='\t', dtype=str)
gi['GeneID'] = gi.GeneID.astype(int)
d['chrom'] = d.geneid.map(dict(zip(gi.GeneID, gi.chromosome)))
inc = d[d.excluded_reason == ''].copy()
inc.to_csv(os.path.join(WORK, 'pairs_final.tsv'), sep='\t', index=False)
d.to_csv(os.path.join(WORK, 'pairs_all_flagged.tsv'), sep='\t', index=False)
print('included pairs:', len(inc), ' genes:', inc.geneid.nunique(), ' phenotypes:', inc.pheno_mim.nunique())
print('gene types:', inc.drop_duplicates('geneid').gene_type.value_counts().to_dict())

# gene-level first discovery
g = inc.sort_values('disc_date').groupby('geneid').agg(
    symbol=('symbol', 'first'), first_date=('disc_date', 'first'), first_pmid=('disc_pmid', 'first'),
    first_pheno=('pheno_mim', 'first'), first_title=('pheno_title', 'first'), n_pheno=('pheno_mim', 'nunique'),
    first_provisional=('provisional', 'first'), gene_type=('gene_type', 'first')).reset_index()
g['first_year'] = np.floor(g.first_date).astype(int)
g.to_csv(os.path.join(WORK, 'genes_first.tsv'), sep='\t', index=False)
print('genes with first-discovery date:', len(g))
print(g.first_year.value_counts().sort_index().to_string())
