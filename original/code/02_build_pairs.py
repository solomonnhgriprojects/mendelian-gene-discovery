"""02_build_pairs.py - build OMIM # gene-phenotype pairs and assign discovery PMIDs.

Method A (primary): for each pair (phenotype entry P, gene entry G), the candidate
discovery papers are PubMed articles cited in BOTH the # phenotype entry and the
* gene entry. The discovery PMID is the earliest such article (PMIDs are sequential).
We also record whether the article title mentions the gene symbol (or an alias).

Outputs: pairs_raw.tsv (all GeneMap pairs with qualifiers and dates)
"""
import os, sys, re, gzip
import pandas as pd
import numpy as np

DATA, WORK = sys.argv[1], sys.argv[2]

# ---------------- gene info ----------------
gi = pd.read_csv(os.path.join(DATA, 'Homo_sapiens.gene_info.gz'), sep='\t', dtype=str)
gi = gi.rename(columns={'#tax_id': 'tax_id'})
gi['GeneID'] = gi['GeneID'].astype(int)
sym = dict(zip(gi.GeneID, gi.Symbol))
gtype = dict(zip(gi.GeneID, gi.type_of_gene))
syn = {}
for g, s, sy in zip(gi.GeneID, gi.Symbol, gi.Synonyms):
    al = set([s])
    if isinstance(sy, str) and sy != '-':
        al |= set(sy.split('|'))
    syn[g] = al

# ---------------- mim2gene (gene entries -> GeneID) ----------------
m2g = pd.read_csv(os.path.join(DATA, 'mim2gene.txt'), sep='\t', comment='#', header=None, dtype=str,
                  names=['mim', 'type', 'geneid', 'symbol', 'ensembl'])
genemims = m2g[(m2g.type == 'gene') & m2g.geneid.notna()].copy()
genemims['geneid'] = genemims.geneid.astype(int)
gene2mim = genemims.groupby('geneid')['mim'].apply(list).to_dict()

# ---------------- mim2gene_medgen phenotype-gene rows ----------------
mm = pd.read_csv(os.path.join(DATA, 'mim2gene_medgen'), sep='\t', dtype=str)
mm.columns = ['pheno_mim', 'geneid', 'type', 'source', 'medgen', 'comment']
mm = mm[(mm.type == 'phenotype') & (mm.geneid != '-')].copy()
mm['source'] = mm.source.str.strip()
mm['geneid'] = mm.geneid.astype(int)
mm['from_omim'] = mm.source.str.contains('GeneMap|OMIM')
print('phenotype-gene rows:', len(mm), ' from OMIM GeneMap:', mm.from_omim.sum())
mm = mm[mm.from_omim].copy()
c = mm.comment.fillna('-')
mm['susceptibility'] = c.str.contains('susceptibility')
mm['nondisease'] = c.str.contains('nondisease')
mm['provisional'] = c.str.contains('question')
mm['modifier'] = c.str.contains('modifier')
mm['qtl'] = c.str.contains('QTL')
mm['somatic_flag'] = c.str.contains('somatic')

# ---------------- OMIM entry info ----------------
ent = pd.read_csv(os.path.join(WORK, 'omim_entries.tsv'), sep='\t', dtype=str).fillna('')
prefix = dict(zip(ent.mim, ent.prefix))
title = dict(zip(ent.mim, ent.title))
mm['prefix'] = mm.pheno_mim.map(prefix).fillna('?')
mm['pheno_title'] = mm.pheno_mim.map(title).fillna('')
print('prefix of phenotype entries in pairs:\n', mm.prefix.value_counts())

# ---------------- citations ----------------
cited = pd.read_csv(os.path.join(WORK, 'omim_cited.tsv'), sep='\t', dtype={'mim': str, 'pmid': int})
cit = cited.groupby('mim')['pmid'].apply(lambda s: np.array(sorted(set(s)), dtype=np.int64)).to_dict()
pm = pd.read_csv(os.path.join(WORK, 'pubmed_meta.tsv'), sep='\t', dtype={'pmid': int})
pm_title = dict(zip(pm.pmid, pm.title.fillna('')))
pm_year = dict(zip(pm.pmid, pm.year))


def mentions(t, aliases):
    if not isinstance(t, str) or not t:
        return False
    toks = set(re.findall(r'[A-Za-z0-9\-]+', t.upper()))
    for a in aliases:
        a = a.upper()
        if len(a) >= 3 and a in toks:
            return True
    return False


recs = []
for r in mm.itertuples(index=False):
    g = r.geneid
    gmims = gene2mim.get(g, [])
    pc = cit.get(r.pheno_mim, np.array([], dtype=np.int64))
    gc = np.array(sorted(set(np.concatenate([cit.get(x, np.array([], dtype=np.int64)) for x in gmims]))) if gmims else [],
                  dtype=np.int64)
    inter = np.intersect1d(pc, gc)
    disc = int(inter[0]) if len(inter) else None
    # earliest intersect paper whose title mentions the gene symbol/alias
    al = syn.get(g, {sym.get(g, '')})
    disc_t = None
    for p in inter:
        if mentions(pm_title.get(int(p), ''), al):
            disc_t = int(p)
            break
    recs.append((r.pheno_mim, g, ';'.join(gmims), len(pc), len(gc), len(inter), disc,
                 pm_year.get(disc) if disc else None, pm_title.get(disc, '') if disc else '',
                 disc_t, pm_year.get(disc_t) if disc_t else None,
                 int(inter[1]) if len(inter) > 1 else None))
res = pd.DataFrame(recs, columns=['pheno_mim', 'geneid', 'gene_mims', 'n_cited_pheno', 'n_cited_gene', 'n_inter',
                                  'disc_pmid', 'disc_year', 'disc_title', 'disc_pmid_titlematch',
                                  'disc_year_titlematch', 'second_pmid'])
out = mm.merge(res, on=['pheno_mim', 'geneid'], how='left')
out['symbol'] = out.geneid.map(sym)
out['gene_type'] = out.geneid.map(gtype)
out.to_csv(os.path.join(WORK, 'pairs_raw.tsv'), sep='\t', index=False)
print('pairs:', len(out), ' with gene MIM:', (out.gene_mims != '').sum(), ' with discovery PMID:', out.disc_pmid.notna().sum())
print('title-match available:', out.disc_pmid_titlematch.notna().sum(),
      ' same as earliest:', (out.disc_pmid_titlematch == out.disc_pmid).sum())
