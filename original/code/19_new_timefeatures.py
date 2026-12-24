"""19_new_timefeatures.py - additional knowledge-cutoff-specific features (version 2 of the analysis).

For each cutoff in cutoffs.tsv (labels from pairs_final.tsv, i.e. the curated first-publication dates):
  * systematic interactomes (static networks, time-specific labels): HuRI (binary Y2H) and BioPlex (293T + HCT116
    affinity purification) - degree, number / fraction of interactors that were known disease genes at the cutoff,
    fraction discovered in the previous 5 years.  [groups: systematic_interactomes]
  * DepMap co-essentiality neighbours (top 50 by correlation, from 18b): fraction of the top 10 / top 50 that were
    known disease genes at the cutoff, correlation-weighted sum, fraction discovered in the previous 5 years.
    [group: coessential_neighbors]
  * large sequencing-cohort reports PUBLISHED BEFORE THE CUTOFF (35 cohort papers; gene lists in
    outputs/cohort_genes): number of papers listing the gene, as significant / as a case report, any listing as a
    novel gene, any listing in a neurodevelopmental cohort, years since the first listing. [group: cohort_reports]
    Time-faithful: a paper contributes only if its first-public date is before the cutoff.
usage: python3 19_new_timefeatures.py WORK EXTRA_DIR
writes WORK/feat/time4_<label>.tsv
"""
import os, sys
import numpy as np
import pandas as pd

WORK, XD = sys.argv[1], sys.argv[2]
F = os.path.join(WORK, 'feat')
G = pd.read_csv(os.path.join(F, 'genes.tsv'), sep='\t', dtype=str)
G['geneid'] = G.geneid.astype(int)
N = len(G)
gid = G.geneid.values
gidx = {g: i for i, g in enumerate(gid)}
ens2i = {e: gidx[g] for e, g in zip(G.ensembl, G.geneid) if isinstance(e, str)}
cut = pd.read_csv(os.path.join(WORK, 'cutoffs.tsv'), sep='\t')
pairs = pd.read_csv(os.path.join(WORK, 'pairs_final.tsv'), sep='\t', dtype={'pheno_mim': str})
first = pairs.groupby('geneid').disc_date.min()
fd = np.array([first.get(g, np.nan) for g in gid])


def adj_from_pairs(a, b):
    nb = [set() for _ in range(N)]
    for i, j in zip(a, b):
        if i != j:
            nb[i].add(j); nb[j].add(i)
    return [np.array(sorted(s), dtype=int) for s in nb]


# HuRI (Ensembl ids)
h = pd.read_csv(os.path.join(XD, 'HuRI.tsv'), sep='\t', header=None, names=['a', 'b'])
h = h[h.a.isin(ens2i) & h.b.isin(ens2i)]
huri = adj_from_pairs(h.a.map(ens2i).values, h.b.map(ens2i).values)
# BioPlex 293T + HCT116 (Entrez ids)
bp = []
for f in ['BioPlex_293T_Network_10K_Dec_2019.tsv', 'BioPlex_HCT116_Network_5.5K_Dec_2019.tsv']:
    t = pd.read_csv(os.path.join(XD, f), sep='\t', dtype=str)
    bp.append(t[['GeneA', 'GeneB']])
bp = pd.concat(bp)
bp['a'] = pd.to_numeric(bp.GeneA, errors='coerce'); bp['b'] = pd.to_numeric(bp.GeneB, errors='coerce')
bp = bp[bp.a.isin(gidx) & bp.b.isin(gidx)]
bioplex = adj_from_pairs(bp.a.astype(int).map(gidx).values, bp.b.astype(int).map(gidx).values)
print('HuRI edges', len(h), ' genes with HuRI partners', sum(len(x) > 0 for x in huri),
      '| BioPlex edges', len(bp), ' genes', sum(len(x) > 0 for x in bioplex))
cnb = np.load(os.path.join(F, 'coess_nbrs.npy')); cr = np.load(os.path.join(F, 'coess_r.npy'))
# cohort reports
C = pd.read_csv(os.path.join(WORK, 'cohort', 'cohort_genes_all.tsv'), sep='\t', dtype={'geneid': float})
C = C[C.geneid.notna()].copy(); C['geneid'] = C.geneid.astype(int)
C = C[C.geneid.isin(gidx)]
C['sig'] = C.evidence.fillna('').str.contains('significant').astype(int)
C['case'] = C.evidence.fillna('').str.contains('case_report').astype(int)
C['novel'] = (C.novelty.fillna('') == 'novel').astype(int)
C['ndd'] = (C.cohort_class == 'neurodevelopmental').astype(int)


def net_feats(nb, name, known, recent):
    deg = np.array([len(x) for x in nb])
    nd = np.array([known[x].sum() if len(x) else 0 for x in nb])
    nr = np.array([recent[x].sum() if len(x) else 0 for x in nb])
    with np.errstate(invalid='ignore', divide='ignore'):
        return {f'{name}_log_deg': np.log1p(deg), f'{name}_n_dis': np.where(deg > 0, nd, np.nan),
                f'{name}_frac_dis': np.where(deg > 0, nd / deg, np.nan), f'{name}_frac_recent': np.where(deg > 0, nr / deg, np.nan)}


for lab, c in zip(cut.label, cut.cutoff):
    known = (fd < c)
    recent = (fd < c) & (fd >= c - 5)
    out = {}
    out.update(net_feats(huri, 'huri', known, recent))
    out.update(net_feats(bioplex, 'bioplex', known, recent))
    has = cnb[:, 0] >= 0
    kn = np.where(cnb >= 0, known[np.clip(cnb, 0, None)], False)
    rc = np.where(cnb >= 0, recent[np.clip(cnb, 0, None)], False)
    out['coess_frac_dis10'] = np.where(has, kn[:, :10].mean(1), np.nan)
    out['coess_frac_dis50'] = np.where(has, kn.mean(1), np.nan)
    out['coess_frac_recent50'] = np.where(has, rc.mean(1), np.nan)
    out['coess_wsum_dis'] = np.where(has, (kn * np.clip(cr, 0, None)).sum(1), np.nan)
    out['coess_top_r'] = np.where(has, cr[:, 0], np.nan)
    cc = C[C.cohort_date < c]
    agg = cc.groupby('geneid').agg(coh_n_papers=('label', 'nunique'), coh_n_sig=('sig', 'sum'), coh_n_case=('case', 'sum'),
                                   coh_any_novel=('novel', 'max'), coh_ndd=('ndd', 'max'), first=('cohort_date', 'min'))
    agg['coh_years_since_first'] = c - agg['first']
    agg = agg.drop(columns='first').reindex(gid)
    for col in ['coh_n_papers', 'coh_n_sig', 'coh_n_case', 'coh_any_novel', 'coh_ndd']:
        out[col] = agg[col].fillna(0).values
    out['coh_years_since_first'] = agg['coh_years_since_first'].values
    T = pd.DataFrame(out); T.insert(0, 'geneid', gid)
    T.to_csv(os.path.join(F, f'time4_{lab}.tsv'), sep='\t', index=False)
    print(lab, round(c, 3), 'cohort papers before cutoff:', cc.label.nunique(), ' genes with cohort reports:',
          int((T.coh_n_papers > 0).sum()), ' known:', int(known.sum()))
