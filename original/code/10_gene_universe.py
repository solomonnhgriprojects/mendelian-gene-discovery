"""10_gene_universe.py - gene universe (HGNC-approved protein-coding, nuclear) and ID map.
Output: feat/genes.tsv  (geneid, symbol, hgnc_id, ensembl, uniprot, mgi, chrom, location)
"""
import os, sys
import pandas as pd

DATA, WORK = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(WORK, 'feat'), exist_ok=True)
h = pd.read_csv(os.path.join(DATA, 'hgnc_complete_set.txt'), sep='\t', dtype=str, low_memory=False)
h = h[(h.locus_type == 'gene with protein product') & (h.status == 'Approved') & h.entrez_id.notna()].copy()
h['geneid'] = h.entrez_id.astype(int)
h['chrom'] = h.location.fillna('').str.extract(r'^(\d+|X|Y|mitochondria)')[0]
h = h[h.chrom.notna() & (h.chrom != 'mitochondria')]
gi = pd.read_csv(os.path.join(DATA, 'Homo_sapiens.gene_info.gz'), sep='\t', dtype=str)
gi['GeneID'] = gi.GeneID.astype(int)
h = h[h.geneid.isin(set(gi.GeneID))]
out = h[['geneid', 'symbol', 'hgnc_id', 'ensembl_gene_id', 'uniprot_ids', 'mgd_id', 'chrom', 'location',
         'alias_symbol', 'prev_symbol', 'date_approved_reserved', 'date_symbol_changed', 'name']].rename(
    columns={'ensembl_gene_id': 'ensembl', 'uniprot_ids': 'uniprot', 'mgd_id': 'mgi'})
out = out.drop_duplicates('geneid')
out.to_csv(os.path.join(WORK, 'feat', 'genes.tsv'), sep='\t', index=False)
print('genes in universe:', len(out), ' by chrom X/Y:', (out.chrom == 'X').sum(), (out.chrom == 'Y').sum())
# disease genes coverage
g = pd.read_csv(os.path.join(WORK, 'genes_first.tsv'), sep='\t')
pc = g[g.gene_type == 'protein-coding']
print('protein-coding disease genes:', len(pc), ' in universe:', pc.geneid.isin(out.geneid).sum())
print('not in universe (examples):', pc[~pc.geneid.isin(out.geneid)].symbol.head(20).tolist())
