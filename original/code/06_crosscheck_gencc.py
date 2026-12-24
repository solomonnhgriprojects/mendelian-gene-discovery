"""06_crosscheck_gencc.py - independent cross-check of discovery dates against GenCC submissions.

For each OMIM # gene-phenotype pair, GenCC submitters (ClinGen, Orphanet, G2P, PanelApp, Ambry, Invitae ...)
often list supporting PMIDs. The earliest such PMID is an independent estimate of first publication.
Dates for PMIDs >= 10,000,000 are approximated by interpolation from PubMed entry dates.
Outputs: pmid_date_curve.tsv (PMID->date calibration), crosscheck_gencc.tsv
"""
import os, sys, re
import numpy as np
import pandas as pd

DATA, WORK = sys.argv[1], sys.argv[2]
pm = pd.read_csv(os.path.join(WORK, 'pubmed_meta.tsv'), sep='\t')


def ez(s):
    try:
        y, m, d = str(s)[:10].split('/')
        return int(y) + (int(m) - 1) / 12 + (int(d) - 1) / 365
    except Exception:
        return np.nan


pm['ez'] = pm.entrezdate.map(ez)
cal = pm[(pm.pmid >= 10_000_000) & pm.ez.notna()].sort_values('pmid')
# monotone calibration: running median in PMID bins, then cumulative max
cal['bin'] = (cal.pmid // 250_000)
curve = cal.groupby('bin').agg(pmid=('pmid', 'median'), date=('ez', 'median')).reset_index(drop=True)
curve['date'] = np.maximum.accumulate(curve.date.values)
curve.to_csv(os.path.join(WORK, 'pmid_date_curve.tsv'), sep='\t', index=False)
print('calibration points:', len(curve), ' range:', curve.pmid.min(), curve.pmid.max(), curve.date.min(), curve.date.max())


def pmid2date(p):
    return float(np.interp(p, curve.pmid.values, curve.date.values)) if p >= 10_000_000 else np.nan


pairs = pd.read_csv(os.path.join(WORK, 'pairs_final.tsv'), sep='\t', dtype={'pheno_mim': str})
gc = pd.read_csv(os.path.join(DATA, 'gencc-submissions.tsv'), sep='\t', dtype=str)
gc = gc[gc.disease_original_curie.fillna('').str.startswith('OMIM:')].copy()
gc['pheno_mim'] = gc.disease_original_curie.str.replace('OMIM:', '', regex=False)
rx = re.compile(r'\b(\d{6,8})\b')
rows = []
for r in gc.itertuples(index=False):
    pms = [int(x) for x in rx.findall(str(r.submitted_as_pmids)) if 100000 <= int(x) <= 45_000_000]
    for p in pms:
        rows.append((r.gene_symbol, r.pheno_mim, p, r.submitter_title))
gp = pd.DataFrame(rows, columns=['symbol', 'pheno_mim', 'pmid', 'submitter'])
print('GenCC OMIM-linked PMID citations:', len(gp), ' pairs:', gp[['symbol', 'pheno_mim']].drop_duplicates().shape[0])
first = gp.groupby(['symbol', 'pheno_mim']).pmid.min().rename('gencc_min_pmid').reset_index()
x = pairs.merge(first, on=['symbol', 'pheno_mim'], how='inner')
x['gencc_date'] = x.gencc_min_pmid.map(pmid2date)
x['our_date_from_pmid'] = x.disc_pmid.map(lambda p: pmid2date(p) if pd.notna(p) else np.nan)
m = x[(x.disc_date >= 2005) & x.gencc_date.notna()].copy()
m['diff_years'] = m.disc_date - m.gencc_date      # positive = our date later than GenCC's earliest PMID
print('pairs compared (our date >= 2005):', len(m))
print('our date within 1 yr of GenCC earliest:', (m.diff_years.abs() <= 1).mean().round(3))
print('our date later by >1 yr:', (m.diff_years > 1).mean().round(3), '  earlier by >1 yr:', (m.diff_years < -1).mean().round(3))
print(m.diff_years.describe())
x.to_csv(os.path.join(WORK, 'crosscheck_gencc.tsv'), sep='\t', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 90)
print(m.sort_values('diff_years', ascending=False)[['symbol', 'pheno_mim', 'disc_year', 'disc_pmid', 'gencc_min_pmid', 'diff_years', 'disc_title']].head(25).to_string())
