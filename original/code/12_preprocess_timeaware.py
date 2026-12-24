"""12_preprocess_timeaware.py - compact tables for time-dependent features.

feat/lit.tsv      geneid, pmid                   (NCBI gene2pubmed, human)
feat/ppi.tsv      a, b, pmid, lowthroughput      (BioGRID physical, human-human)
feat/go_ann.tsv   geneid, go, aspect, evidence, pmid, date (GO annotations; NOT-qualified removed)
feat/go_anc.tsv   go, ancestors (is_a / part_of closure, go-basic)
feat/mouse.tsv    geneid, mp, pmid               (MGI genotype-phenotype annotations with PubMed refs)
feat/mp_top.tsv   mp, top-level MP system ids
"""
import os, sys, gzip, re
import pandas as pd
import numpy as np

DATA, WORK = sys.argv[1], sys.argv[2]
F = os.path.join(WORK, 'feat')
genes = pd.read_csv(os.path.join(F, 'genes.tsv'), sep='\t', dtype=str)
genes['geneid'] = genes.geneid.astype(int)
U = set(genes.geneid)

# literature
lit = pd.read_csv(os.path.join(WORK, 'gene2pubmed_human.tsv'), sep='\t', header=None, names=['geneid', 'pmid'])
lit = lit[lit.geneid.isin(U)].drop_duplicates()
lit.to_csv(os.path.join(F, 'lit.tsv'), sep='\t', index=False)
print('lit rows:', len(lit))

# PPI
pp = pd.read_csv(os.path.join(WORK, 'biogrid_human_physical.tsv'), sep='\t', header=None,
                 names=['a', 'b', 'pmid', 'src', 'system', 'throughput', 'author'], dtype=str)
pp = pp[pp.src == 'PUBMED'].copy()
pp = pp[pp.a.str.isdigit() & pp.b.str.isdigit() & pp.pmid.str.isdigit()]
pp[['a', 'b', 'pmid']] = pp[['a', 'b', 'pmid']].astype(int)
pp = pp[(pp.a != pp.b) & pp.a.isin(U) & pp.b.isin(U)]
pp['lowthroughput'] = pp.throughput.str.contains('Low').astype(int)
x = pp[['a', 'b']].values
pp['u'] = np.minimum(x[:, 0], x[:, 1]); pp['v'] = np.maximum(x[:, 0], x[:, 1])
pp = pp.groupby(['u', 'v', 'pmid'], as_index=False).lowthroughput.max().rename(columns={'u': 'a', 'v': 'b'})
pp.to_csv(os.path.join(F, 'ppi.tsv'), sep='\t', index=False)
print('ppi rows (pair x pmid):', len(pp), ' unique pairs:', pp[['a', 'b']].drop_duplicates().shape[0])

# GO annotations
up2g = {}
for g, u in zip(genes.geneid, genes.uniprot.fillna('')):
    for a in u.split('|'):
        if a:
            up2g[a] = g
sym2g = dict(zip(genes.symbol, genes.geneid))
rows = []
with gzip.open(os.path.join(DATA, 'goa_human.gaf.gz'), 'rt') as fh:
    for line in fh:
        if line.startswith('!'):
            continue
        f = line.rstrip('\n').split('\t')
        if len(f) < 15 or 'NOT' in f[3]:
            continue
        g = up2g.get(f[1]) or sym2g.get(f[2])
        if g is None:
            continue
        m = re.search(r'PMID:(\d+)', f[5])
        rows.append((g, f[4], f[8], f[6], int(m.group(1)) if m else 0, int(f[13])))
go = pd.DataFrame(rows, columns=['geneid', 'go', 'aspect', 'evidence', 'pmid', 'date']).drop_duplicates()
go.to_csv(os.path.join(F, 'go_ann.tsv'), sep='\t', index=False)
print('GO annotations:', len(go), ' genes:', go.geneid.nunique(), ' evidence:', go.evidence.value_counts().head(12).to_dict())

# GO ontology closure
parents = {}
cur = None
obsolete = False
with open(os.path.join(DATA, 'go-basic.obo')) as fh:
    for line in fh:
        line = line.strip()
        if line == '[Term]':
            cur = None; obsolete = False
        elif line.startswith('id: GO:'):
            cur = line[4:]; parents.setdefault(cur, set())
        elif line.startswith('is_a: ') and cur:
            parents[cur].add(line[6:16])
        elif line.startswith('relationship: part_of ') and cur:
            parents[cur].add(line[22:32])
        elif line.startswith('[Typedef]'):
            cur = None
anc = {}


def get_anc(t):
    if t in anc:
        return anc[t]
    s = set()
    stack = list(parents.get(t, ()))
    while stack:
        p = stack.pop()
        if p not in s:
            s.add(p)
            stack.extend(parents.get(p, ()))
    anc[t] = s
    return s


with open(os.path.join(F, 'go_anc.tsv'), 'w') as out:
    for t in parents:
        out.write(t + '\t' + ','.join(sorted(get_anc(t))) + '\n')
print('GO terms:', len(parents))

# Mouse phenotypes (MGI) -> human genes via HMD orthology
hmd = pd.read_csv(os.path.join(DATA, 'HMD_HumanPhenotype.rpt'), sep='\t', header=None, dtype=str,
                  names=['hsym', 'hentrez', 'msym', 'mgi', 'mp_high', 'x'])
hmd = hmd[hmd.hentrez.fillna('').str.isdigit()]
mgi2g = {}
for m, h in zip(hmd.mgi, hmd.hentrez.astype(int)):
    if h in U:
        mgi2g.setdefault(m, set()).add(h)
mp = pd.read_csv(os.path.join(DATA, 'MGI_GenePheno.rpt'), sep='\t', header=None, dtype=str,
                 names=['allelic', 'allele', 'allele_id', 'background', 'mp', 'pmid', 'markers', 'genotype'])
rows = []
nopmid = 0
for r in mp.itertuples(index=False):
    pm = r.pmid if isinstance(r.pmid, str) and r.pmid.isdigit() else None
    if pm is None:
        nopmid += 1
        continue
    for m in str(r.markers).split(','):
        for g in mgi2g.get(m.strip(), ()):
            rows.append((g, r.mp, int(pm)))
mo = pd.DataFrame(rows, columns=['geneid', 'mp', 'pmid']).drop_duplicates()
mo.to_csv(os.path.join(F, 'mouse.tsv'), sep='\t', index=False)
print('mouse annotations:', len(mo), ' genes:', mo.geneid.nunique(), ' rows without PMID skipped:', nopmid)

# MP top-level mapping
mparents, names = {}, {}
cur = None
with open(os.path.join(DATA, 'mp.obo')) as fh:
    for line in fh:
        line = line.strip()
        if line == '[Term]':
            cur = None
        elif line.startswith('id: MP:'):
            cur = line[4:]; mparents.setdefault(cur, set())
        elif line.startswith('name: ') and cur:
            names[cur] = line[6:]
        elif line.startswith('is_a: MP:') and cur:
            mparents[cur].add(line[6:16])
top = {t for t, ps in mparents.items() if 'MP:0000001' in ps}
manc = {}


def m_anc(t):
    if t in manc:
        return manc[t]
    s = set(); stack = list(mparents.get(t, ()))
    while stack:
        p = stack.pop()
        if p not in s:
            s.add(p); stack.extend(mparents.get(p, ()))
    manc[t] = s
    return s


with open(os.path.join(F, 'mp_top.tsv'), 'w') as out:
    for t in mparents:
        tops = ({t} | m_anc(t)) & top
        out.write(t + '\t' + ','.join(sorted(tops)) + '\n')
with open(os.path.join(F, 'mp_top_names.tsv'), 'w') as out:
    for t in sorted(top):
        out.write(t + '\t' + names.get(t, '') + '\n')
print('MP top-level terms:', len(top))
