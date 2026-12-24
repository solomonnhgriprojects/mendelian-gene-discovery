"""13_build_timefeatures.py - features frozen at a knowledge cutoff date.

Usage: python 13_build_timefeatures.py DATA WORK cutoff_decimal_year label
Only information available before the cutoff is used:
  * literature (gene2pubmed), PPIs (BioGRID), GO annotations, mouse phenotypes (MGI) are filtered to
    PubMed IDs below the PMID assigned at the cutoff date (PMIDs are chronological after 1998);
  * GO annotations: computational evidence codes (IEA/IBA/ISS/ISO/...) are excluded at EVERY cutoff; other
    annotations are used if their PubMed ID (or, without a PubMed reference, their annotation date) precedes the cutoff;
  * 'known disease genes' are those whose first OMIM # discovery paper was PUBLISHED before the cutoff
    (publication date, not the date OMIM catalogued it).
Output: feat/time_<label>.tsv
"""
import os, sys, re
import numpy as np
import pandas as pd

DATA, WORK, C, LABEL = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
F = os.path.join(WORK, 'feat')
genes = pd.read_csv(os.path.join(F, 'genes.tsv'), sep='\t', dtype=str)
genes['geneid'] = genes.geneid.astype(int)
gids = genes.geneid.values
gidx = {g: i for i, g in enumerate(gids)}
N = len(gids)
curve = pd.read_csv(os.path.join(WORK, 'pmid_date_curve.tsv'), sep='\t')


def pmid_at(c):
    return float(np.interp(c, curve.date.values, curve.pmid.values))


T = pmid_at(C)
T5 = pmid_at(C - 5)
cdate = int(np.floor(C)) * 10000 + int((C - np.floor(C)) * 12 + 1) * 100 + 1      # YYYYMM01
print(f'cutoff {C:.3f}  PMID threshold {T:.0f}  (5y earlier {T5:.0f})  date int {cdate}')
out = pd.DataFrame({'geneid': gids})

# ---------------- disease status at cutoff ----------------
pairs = pd.read_csv(os.path.join(WORK, 'pairs_final.tsv'), sep='\t', dtype={'pheno_mim': str})
known = pairs[pairs.disc_date < C]
first = known.groupby('geneid').disc_date.min()
dis = np.zeros(N); rec = np.zeros(N)
for g, d in first.items():
    if g in gidx:
        dis[gidx[g]] = 1
        if d >= C - 5:
            rec[gidx[g]] = 1
p0 = dis.mean(); r0 = rec.mean()
print('known disease genes at cutoff:', int(dis.sum()), ' discovered in prior 5y:', int(rec.sum()))
ann = pd.read_csv(os.path.join(WORK, 'omim_pheno_annot.tsv'), sep='\t', dtype={'pheno_mim': str})
kk = known.merge(ann, on='pheno_mim', how='left')
grp = kk.groupby('geneid')
st = pd.DataFrame({'dis_n_pheno': grp.pheno_mim.nunique(), 'dis_first': grp.disc_date.min(),
                   'dis_n_recent_pheno': kk[kk.disc_date >= C - 5].groupby('geneid').pheno_mim.nunique()})
for k in ['inh_AD', 'inh_AR', 'inh_XL']:
    st['dis_' + k] = grp[k].max()
syscols = [c for c in ann.columns if c.startswith('sys_')]
st['dis_n_systems'] = grp[syscols].max().sum(axis=1)
st = st.reindex(gids)
out['dis_known'] = dis
out['dis_n_pheno'] = np.log1p(st.dis_n_pheno.fillna(0).values)
out['dis_years_since_first'] = np.where(dis > 0, C - st.dis_first.values, -1)
out['dis_n_recent_pheno'] = st.dis_n_recent_pheno.fillna(0).values
for k in ['inh_AD', 'inh_AR', 'inh_XL']:
    out['dis_' + k] = st['dis_' + k].fillna(0).values
out['dis_n_systems'] = st.dis_n_systems.fillna(0).values

# ---------------- literature ----------------
lit = pd.read_csv(os.path.join(F, 'lit.tsv'), sep='\t')
lit = lit[lit.pmid < T]
n_all = lit.groupby('geneid').size().reindex(gids).fillna(0).values
n_5y = lit[lit.pmid >= T5].groupby('geneid').size().reindex(gids).fillna(0).values
n_old = lit[lit.pmid < 10_000_000].groupby('geneid').size().reindex(gids).fillna(0).values
out['lit_log_n'] = np.log1p(n_all)
out['lit_log_n_5y'] = np.log1p(n_5y)
out['lit_frac_5y'] = n_5y / (n_all + 1)
out['lit_has_pre1998'] = (n_old > 0).astype(int)
del lit

# ---------------- GO ----------------
go = pd.read_csv(os.path.join(F, 'go_ann.tsv'), sep='\t')
# Computational annotations (IEA, IBA/PAINT, ISS, ortholog projections ...) carry no publication and are
# re-generated with every release (stamped 2026), so they can encode knowledge from after the cutoff.
# They are excluded at EVERY cutoff (including NOW, for consistency between training and prediction).
comp = {'IEA', 'IBA', 'ISS', 'ISO', 'ISA', 'ISM', 'IGC', 'RCA', 'IKR', 'IRD'}
avail = (~go.evidence.isin(comp)) & (((go.pmid > 0) & (go.pmid < T)) | ((go.pmid == 0) & (go.date <= cdate)))
go = go[avail & go.geneid.isin(gidx)]
out['go_log_n_exp'] = np.log1p(go[go.pmid > 0].groupby('geneid').size().reindex(gids).fillna(0).values)
out['go_log_n_terms'] = np.log1p(go.groupby('geneid').go.nunique().reindex(gids).fillna(0).values)
ancs = {}
with open(os.path.join(F, 'go_anc.tsv')) as fh:
    for line in fh:
        t, a = line.rstrip('\n').split('\t')
        ancs[t] = a.split(',') if a else []
terms = sorted(set(ancs) | set(go.go))
tidx = {t: i for i, t in enumerate(terms)}
direct = go[['geneid', 'go', 'aspect']].drop_duplicates(['geneid', 'go'])
gi_list, ti_list = [], []
asp_of_term = {}
for g, t, a in direct.itertuples(index=False):
    i = gidx[g]
    for x in [t] + ancs.get(t, []):
        gi_list.append(i); ti_list.append(tidx[x])
    asp_of_term[t] = a
gt = np.unique(np.array(gi_list, dtype=np.int64) * len(terms) + np.array(ti_list, dtype=np.int64))
G_ = gt // len(terms); T_ = gt % len(terms)
n_t = np.bincount(T_, minlength=len(terms)).astype(float)
d_t = np.bincount(T_, weights=dis[G_], minlength=len(terms))
r_t = np.bincount(T_, weights=rec[G_], minlength=len(terms))
a = 5.0
ok = (n_t[T_] >= 5) & (n_t[T_] <= 2000)
frac = (d_t[T_] - dis[G_] + a * p0) / (n_t[T_] - 1 + a)
fracr = (r_t[T_] - rec[G_] + a * r0) / (n_t[T_] - 1 + a)
for name, v in [('go_gba_max', frac), ('go_gba_recent_max', fracr)]:
    vv = np.where(ok, v, -1)
    mm = np.full(N, -1.0)
    np.maximum.at(mm, G_, vv)
    mm[mm < 0] = np.nan
    out[name] = mm
# mean of top-5 term fractions
df = pd.DataFrame({'g': G_[ok], 'f': frac[ok]})
top5 = df.sort_values(['g', 'f'], ascending=[True, False]).groupby('g').head(5).groupby('g').f.mean()
out['go_gba_top5'] = pd.Series(top5).reindex(range(N)).values
# term-specific flags
flags = {'mito': 'GO:0005739', 'cilium': 'GO:0005929', 'synapse': 'GO:0045202', 'chromatin': 'GO:0000785',
         'lysosome': 'GO:0005764', 'peroxisome': 'GO:0005777', 'er': 'GO:0005783', 'golgi': 'GO:0005794',
         'ecm': 'GO:0031012', 'dna_repair': 'GO:0006281', 'splicing': 'GO:0000398', 'translation': 'GO:0006412',
         'trna_aminoacyl': 'GO:0043039', 'ion_channel': 'GO:0005216', 'tx_regulator': 'GO:0140110',
         'chromatin_org': 'GO:0006325', 'immune': 'GO:0006955', 'neurogenesis': 'GO:0022008',
         'cilium_assembly': 'GO:0060271', 'mito_translation': 'GO:0032543', 'glycosylation': 'GO:0006486',
         'lipid_metab': 'GO:0006629', 'aa_metab': 'GO:0006520', 'transmembrane_transport': 'GO:0055085',
         'cytoskeleton': 'GO:0005856', 'nucleus': 'GO:0005634', 'extracellular': 'GO:0005576',
         'kinase': 'GO:0016301', 'ub_transferase': 'GO:0004842', 'sperm_flagellum': 'GO:0036126',
         'sensory_perception': 'GO:0007600', 'muscle_structure': 'GO:0061061', 'skeletal_dev': 'GO:0001501'}
for k, t in flags.items():
    v = np.zeros(N)
    if t in tidx:
        sel = T_ == tidx[t]
        v[G_[sel]] = 1
    out['go_' + k] = v
del go, gt, G_, T_, df

# ---------------- PPI ----------------
pp = pd.read_csv(os.path.join(F, 'ppi.tsv'), sep='\t')
pp = pp[pp.pmid < T]
lt = pp[pp.lowthroughput == 1][['a', 'b']].drop_duplicates()
e = pp[['a', 'b']].drop_duplicates()
A = np.array([gidx[x] for x in e.a]); B = np.array([gidx[x] for x in e.b])
src = np.concatenate([A, B]); dst = np.concatenate([B, A])
deg = np.bincount(src, minlength=N).astype(float)
ndis = np.bincount(src, weights=dis[dst], minlength=N)
nrec = np.bincount(src, weights=rec[dst], minlength=N)
out['ppi_log_deg'] = np.log1p(deg)
la = np.array([gidx[x] for x in lt.a]); lb = np.array([gidx[x] for x in lt.b])
out['ppi_log_deg_lt'] = np.log1p(np.bincount(np.concatenate([la, lb]), minlength=N))
out['ppi_n_dis'] = np.log1p(ndis)
out['ppi_frac_dis'] = (ndis + 2 * p0) / (deg + 2)
out['ppi_n_dis_recent'] = np.log1p(nrec)
out['ppi_frac_dis_recent'] = (nrec + 2 * r0) / (deg + 2)
# lt-only disease fraction
ltsrc = np.concatenate([la, lb]); ltdst = np.concatenate([lb, la])
ltdeg = np.bincount(ltsrc, minlength=N).astype(float)
out['ppi_frac_dis_lt'] = (np.bincount(ltsrc, weights=dis[ltdst], minlength=N) + 2 * p0) / (ltdeg + 2)


def rwr(seed, r=0.5, iters=30):
    p0v = seed / max(seed.sum(), 1)
    w = 1.0 / np.maximum(deg, 1)
    p = p0v.copy()
    for _ in range(iters):
        p = (1 - r) * np.bincount(dst, weights=(p * w)[src], minlength=N) + r * p0v
    return p


out['ppi_rwr'] = np.log10(rwr(dis) * N + 1e-3)
out['ppi_rwr_recent'] = np.log10(rwr(rec) * N + 1e-3)
# RWR excluding self-restart contribution is not needed for candidates (they are not seeds)
del pp, e

# ---------------- mouse ----------------
mo = pd.read_csv(os.path.join(F, 'mouse.tsv'), sep='\t')
mo = mo[(mo.pmid < T) & mo.geneid.isin(gidx)]
top = {}
with open(os.path.join(F, 'mp_top.tsv')) as fh:
    for line in fh:
        t, a = line.rstrip('\n').split('\t')
        top[t] = a.split(',') if a else []
topnames = dict(l.rstrip('\n').split('\t') for l in open(os.path.join(F, 'mp_top_names.tsv')))
out['mouse_has'] = mo.groupby('geneid').size().reindex(gids).fillna(0).gt(0).astype(int).values
out['mouse_log_n'] = np.log1p(mo.groupby('geneid').mp.nunique().reindex(gids).fillna(0).values)
rows = [(g, tt) for g, m in zip(mo.geneid, mo.mp) for tt in top.get(m, [])]
mt = pd.DataFrame(rows, columns=['geneid', 'top']).drop_duplicates()
for tt, nm in topnames.items():
    key = 'mouse_' + re.sub(r'\W+', '_', nm.replace(' phenotype', '')).strip('_')[:28]
    s = set(mt[mt.top == tt].geneid)
    out[key] = [int(g in s) for g in gids]
del mo

# ---------------- paralogs with disease status ----------------
pa = pd.read_csv(os.path.join(F, 'paralog_pairs.tsv'), sep='\t')
pa = pa[pa.geneid.isin(gidx) & pa.para_geneid.isin(gidx)]
pi = np.array([gidx[x] for x in pa.geneid]); pj = np.array([gidx[x] for x in pa.para_geneid])
idt = pa.ident.values
v = np.zeros(N); np.maximum.at(v, pi, np.where(dis[pj] > 0, idt, 0)); out['para_dis_max_ident'] = v
v = np.zeros(N); np.maximum.at(v, pi, np.where(rec[pj] > 0, idt, 0)); out['para_dis_recent_max_ident'] = v
out['para_n_dis'] = np.log1p(np.bincount(pi, weights=dis[pj], minlength=N))

# ---------------- gene name status at cutoff ----------------
orf = re.compile(r'^(C\d+orf\d+|C[XY]orf\d+|KIAA\d+|FAM\d+|TMEM\d+|CCDC\d+|LOC\d+|DKFZ|FLJ\d+|PRR\d+|ORF)')
dom = re.compile(r'^(ZNF\d+|WDR\d+|TTC\d+|LRRC\d+|ANKRD\d+|ARMC\d+|ZBTB\d+|ZC3H|SPATA\d+|DNAJC\d+|SLC\d+|TBC1D\d+)')


def sym_at(r):
    ch = r.date_symbol_changed
    if isinstance(ch, str) and ch and isinstance(r.prev_symbol, str) and r.prev_symbol:
        y, m, d = [int(x) for x in ch.split('-')]
        if y + (m - 1) / 12 > C:
            return r.prev_symbol.split('|')
    return [r.symbol]


syms = [sym_at(r) for r in genes.itertuples(index=False)]
out['name_orf_placeholder'] = [int(any(orf.match(s) for s in ss)) for ss in syms]
out['name_domain_family'] = [int(any(dom.match(s) for s in ss)) for ss in syms]
out.to_csv(os.path.join(F, f'time_{LABEL}.tsv'), sep='\t', index=False)
print('features written:', out.shape)
