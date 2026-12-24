"""51_cohort_first.py - "cohort-first" check of the first-publication table.

Large sequencing-cohort papers (DDD, autism/epilepsy/ID exome studies, consanguineous-family studies, rare-disease
genome projects) often reported a gene before the paper that OMIM credits. Gene lists extracted from 35 cohort papers
(OUTDIR/cohort_genes/<label>.tsv) are joined with the current table: a pair is
flagged when a cohort paper that reported the gene has an earlier first-public date than the current pick.

usage: python3 51_cohort_first.py WORK OUTDIR
  reads WORK/final_pmid_table.tsv, OUTDIR/cohort_genes/*.tsv, OUTDIR/data/{hgnc_complete_set.txt,hp.obo,phenotype.hpoa}
  writes WORK/cohort/cohort_genes_all.tsv, WORK/cohort/cohort_matches.tsv
"""
import sys, os, re, glob
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omim_lib import load_pmdates

WORK, OUT = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(WORK, 'cohort'), exist_ok=True)
pmdate = load_pmdates(WORK)

# ---- cohort phenotype class of each paper
NDD = {'Vissers2010_NatGenet', 'Najmabadi2011_Nature', 'deLigt2012_NEJM', 'Rauch2012_Lancet', 'ORoak2012_Nature',
       'Sanders2012_Nature', 'Neale2012_Nature', 'Epi4K2013_Nature', 'Gilissen2014_Nature', 'Iossifov2014_Nature',
       'DeRubeis2014_Nature', 'DDD2015_Nature', 'Alazami2015_CellRep', 'Hu2016_MolPsychiatry',
       'Lelieveld2016_NatNeurosci', 'DDD2017_Nature', 'Anazi2017_MolPsychiatry', 'Reuter2017_JAMAPsychiatry',
       'Riazuddin2017_MolPsychiatry', 'Harripaul2018_MolPsychiatry', 'Heyne2018_NatGenet', 'Hu2019_MolPsychiatry',
       'Coe2019_NatGenet', 'Satterstrom2020_Cell', 'Kaplanis2020_Nature', 'Wang2020_NatCommun', 'Fu2022_NatGenet',
       'Zhou2022_NatGenet', 'Martin2018_Science', 'Singh2022_Nature_SCHEMA'}
CLASS = {**{k: 'neurodevelopmental' for k in NDD}, 'Monies2017_HumGenet': 'any', 'Turro2020_Nature': 'any',
         'GE100K2021_NEJM': 'any', 'Thaventhiran2020_Nature': 'immune', 'Carss2017_AJHG': 'retina'}
COHORT_DESC = {
    'Monies2017_HumGenet': 'Saudi clinical exome sequencing, many phenotypes', 'Turro2020_Nature': 'NIHR BioResource rare-disease genomes',
    'GE100K2021_NEJM': '100,000 Genomes Project pilot (rare diseases)', 'Thaventhiran2020_Nature': 'primary immunodeficiency genomes',
    'Carss2017_AJHG': 'inherited retinal disease genomes', 'Singh2022_Nature_SCHEMA': 'schizophrenia exomes (SCHEMA)',
    'Epi4K2013_Nature': 'epileptic encephalopathy trios', 'Heyne2018_NatGenet': 'epilepsy / neurodevelopmental de novo meta-analysis',
}

# ---- HGNC symbol -> NCBI GeneID
H = pd.read_csv(os.path.join(OUT, 'data', 'hgnc_complete_set.txt'), sep='\t', dtype=str, usecols=['symbol', 'prev_symbol', 'alias_symbol', 'entrez_id'])
H = H[H.entrez_id.notna()]
sym2id, prev2id, alias2id = {}, {}, {}
for r in H.itertuples(index=False):
    sym2id[r.symbol.upper()] = int(r.entrez_id)
    for col, d in ((r.prev_symbol, prev2id), (r.alias_symbol, alias2id)):
        if isinstance(col, str):
            for s in col.split('|'):
                d.setdefault(s.strip().upper(), set()).add(int(r.entrez_id))


def to_id(*syms):
    for s in syms:
        if not isinstance(s, str) or not s.strip():
            continue
        s = s.strip().upper()
        if s in sym2id:
            return sym2id[s]
    for d in (prev2id, alias2id):
        for s in syms:
            if isinstance(s, str) and s.strip().upper() in d and len(d[s.strip().upper()]) == 1:
                return next(iter(d[s.strip().upper()]))
    return None


# ---- cohort gene lists
rows = []
lab2pmid = {}
for f in sorted(glob.glob(os.path.join(OUT, 'cohort_genes', '*.tsv'))):
    t = pd.read_csv(f, sep='\t', dtype=str).fillna('')
    for r in t.to_dict('records'):
        gid = to_id(r['gene'], r['gene_as_written'])
        rows.append({**r, 'geneid': gid})
        lab2pmid[r['label']] = int(r['pmid'])
C = pd.DataFrame(rows)
C['pmid'] = C.pmid.astype(int)
# first-public (online) dates verified on PubMed for cohort papers missing from the local PubMed extract
import datetime as _dt
def _fd(y, m, d):
    return y + (_dt.date(y, m, d).timetuple().tm_yday - 1) / 365.0
EXTRA_DATES = {24896178: _fd(2014, 6, 4), 30559488: _fd(2018, 12, 17), 31981491: _fd(2020, 1, 23), 32581362: _fd(2020, 6, 24),
               33057194: _fd(2020, 10, 14), 33004838: _fd(2020, 10, 1), 34758253: _fd(2021, 11, 11), 35396579: _fd(2022, 4, 8),
               35982160: _fd(2022, 8, 18), 35982159: _fd(2022, 8, 18)}
C['cohort_date'] = C.pmid.map(lambda p: pmdate.get(int(p), EXTRA_DATES.get(int(p), np.nan)))
C['cohort_class'] = C.label.map(CLASS)
print('cohort rows', len(C), ' papers', C.label.nunique(), ' unmapped symbols', int(C.geneid.isna().sum()))
print('  unmapped:', ', '.join(sorted(set(C[C.geneid.isna()].gene)))[:600])
miss = C[C.cohort_date.isna()].label.unique()
print('  papers without PubMed date:', list(miss))
C.to_csv(os.path.join(WORK, 'cohort', 'cohort_genes_all.tsv'), sep='\t', index=False)

# ---- phenotype classes of OMIM diseases from HPO annotations
par = {}
cur = None
for line in open(os.path.join(OUT, 'data', 'hp.obo')):
    line = line.strip()
    if line.startswith('id: HP:'):
        cur = line[4:]
        par.setdefault(cur, set())
    elif line.startswith('is_a: HP:') and cur:
        par[cur].add(line[6:16])
anc_cache = {}


def ancestors(h):
    if h in anc_cache:
        return anc_cache[h]
    out, stack = set(), [h]
    while stack:
        x = stack.pop()
        for p in par.get(x, ()):
            if p not in out:
                out.add(p); stack.append(p)
    anc_cache[h] = out
    return out


ROOTS = {'neurodevelopmental': {'HP:0012759', 'HP:0001250', 'HP:0000729', 'HP:0001249', 'HP:0001263'},
         'immune': {'HP:0002715'}, 'retina': {'HP:0000479', 'HP:0000504'}}
dis_cls = {}
hp = pd.read_csv(os.path.join(OUT, 'data', 'phenotype.hpoa'), sep='\t', comment='#', dtype=str)
hp = hp[hp.database_id.str.startswith('OMIM:') & (hp.aspect == 'P') & (hp.qualifier.fillna('') != 'NOT')]
for d, g in hp.groupby('database_id'):
    terms = set(g.hpo_id)
    allt = set(terms)
    for x in terms:
        allt |= ancestors(x)
    dis_cls[d[5:]] = {k for k, roots in ROOTS.items() if allt & roots}

# ---- join with the table
T = pd.read_csv(os.path.join(WORK, 'final_pmid_table.tsv'), sep='\t', dtype={'omim': str})
T = T[T.geneid.notna()].copy()
T['geneid'] = T.geneid.astype(int)
M = T.merge(C[C.geneid.notna()].astype({'geneid': int}), on='geneid', how='inner', suffixes=('', '_c'))
M = M[(M.cohort_date < M.date - 0.02) | M.date.isna()]
M = M[M.pmid_c != M.pmid]


def compat(r):
    cls = r.cohort_class
    if cls == 'any':
        return 'any'
    have = dis_cls.get(r.omim)
    if have is None:
        return 'no HPO annotation'
    return 'yes' if cls in have else 'no'


M['pheno_compatible'] = M.apply(compat, axis=1)
M = M.sort_values(['omim', 'geneid', 'cohort_date'])
keep = ['omim', 'name', 'gene', 'geneid', 'pmid', 'author_year', 'date', 'how', 'confidence', 'label', 'pmid_c',
        'cohort_date', 'cohort_class', 'evidence', 'novelty', 'n_cases', 'variants', 'inheritance', 'patient_phenotype',
        'source', 'note_c', 'pheno_compatible']
M = M.rename(columns={'note_c': 'note_c'})
if 'note_c' not in M.columns:
    M['note_c'] = M['note']
M[keep].to_csv(os.path.join(WORK, 'cohort', 'cohort_matches.tsv'), sep='\t', index=False)
pairs = M.groupby(['omim', 'geneid']).agg(n=('label', 'size'), compat=('pheno_compatible', lambda s: ','.join(sorted(set(s)))))
print('matches (cohort paper earlier than current pick):', len(M), ' pairs:', len(pairs))
print(M.pheno_compatible.value_counts().to_dict())
print(M.label.value_counts().to_string())
