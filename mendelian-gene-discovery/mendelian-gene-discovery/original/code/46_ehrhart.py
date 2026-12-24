"""46_ehrhart.py - map the Ehrhart et al. 2021 (Sci Data 8:124) first-publication dataset to our OMIM pairs.
Input : DATA/Gene-RD-Provenance_V2.1.txt, DATA/hgnc_complete_set.txt, DATA/Homo_sapiens.gene_info.gz
Output: WORK/ehrhart_pairs.tsv (pheno_mim, geneid, pmid, symbol, ehr_name) - one row per (pair, PMID)
"""
import sys, os, re
import pandas as pd
DATA, WORK = sys.argv[1], sys.argv[2]
e = pd.read_csv(os.path.join(DATA, 'Gene-RD-Provenance_V2.1.txt'), sep='\t', dtype=str, quoting=3)
e.columns = ['ensid', 'hgnc', 'pmid', 'omim', 'name', 'pmid_disease'][:len(e.columns)]
e['name'] = e['name'].str.strip().str.strip('"').str.strip()
h = pd.read_csv(os.path.join(DATA, 'hgnc_complete_set.txt'), sep='\t', dtype=str, low_memory=False)
ens2gid = dict(zip(h.ensembl_gene_id.dropna(), h.loc[h.ensembl_gene_id.notna(), 'entrez_id']))
sym2gid = dict(zip(h.symbol, h.entrez_id))
for col in ['prev_symbol', 'alias_symbol']:
    for s, g in zip(h[col].fillna(''), h.entrez_id):
        for x in s.split('|'):
            if x and x not in sym2gid:
                sym2gid[x] = g
def gid(r):
    g = ens2gid.get(str(r.ensid).strip())
    if not isinstance(g, str):
        g = sym2gid.get(str(r.hgnc).strip())
    try:
        return int(float(g))
    except (TypeError, ValueError):
        return None
e['geneid'] = e.apply(gid, axis=1)
e['pheno_mim'] = e.omim.str.extract(r'(\d{6})', expand=False)
e['pmid'] = pd.to_numeric(e.pmid.str.extract(r'(\d+)', expand=False), errors='coerce')
out = e.dropna(subset=['geneid', 'pheno_mim', 'pmid'])[['pheno_mim', 'geneid', 'pmid', 'hgnc', 'name']]
out = out.rename(columns={'hgnc': 'symbol', 'name': 'ehr_name'}).drop_duplicates(['pheno_mim', 'geneid', 'pmid'])
out['geneid'] = out.geneid.astype(int); out['pmid'] = out.pmid.astype(int)
out.to_csv(os.path.join(WORK, 'ehrhart_pairs.tsv'), sep='\t', index=False)
print('rows in file:', len(e), ' with gene+OMIM+PMID:', len(out), ' unique pairs:', out[['pheno_mim', 'geneid']].drop_duplicates().shape[0])
