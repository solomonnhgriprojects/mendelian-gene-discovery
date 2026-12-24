"""44_flag_pairs.py - decide which automatically dated gene-phenotype pairs need careful (manual-style) adjudication.

Input : WORK/discovery_auto.tsv, WORK/discovery_candidates.pkl, WORK/omim_api.pkl, WORK/pairs_all_flagged.tsv
Output: WORK/discovery_flags.tsv  (one row per included pair; boolean flag columns + 'needs_review')

Flags (any -> needs_review):
  no_cand        no dated candidate sentence was found
  weak           best evidence is only a parenthetical citation or a carried-over 'They identified ...' sentence
  structural     best evidence sentence concerns a translocation / breakpoint / microdeletion etc. (rule: counts only
                 if the authors singled out this gene)
  hedged         best evidence sentence is hedged ('suggested', 'candidate', 'possibly', 'association' ...)
  nonkey         best evidence comes from a section such as Mapping / Clinical Features / History
  para_only      best evidence sentence does not itself name the gene (matched via its paragraph)
  nonkey_earlier a strong candidate from a non-key section is > 1 year earlier than the chosen date
  src_disagree   phenotype-entry text and gene allelic-variant evidence differ by > 1 year
  prev_disagree  differs by > 1.5 years from the earlier citation-overlap (elink) date
  old            chosen date before 1990 (pre-PCR era: protein-level variants, deletions found by Southern blot ...)
  earlier_title  a reference cited in the phenotype entry, dated > 1 year before the chosen date, has the gene's
                 symbol in its title (possible earlier report the parser missed)
  single_entry   only one of the two OMIM entries (phenotype or gene) is available
"""
import sys, os, re, pickle
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omim_lib import load_pmdates

WORK = sys.argv[1]
E = pickle.load(open(os.path.join(WORK, 'omim_api.pkl'), 'rb'))
allc = pickle.load(open(os.path.join(WORK, 'discovery_candidates.pkl'), 'rb'))
r = pd.read_csv(os.path.join(WORK, 'discovery_auto.tsv'), sep='\t', dtype={'pheno_mim': str})
pairs = pd.read_csv(os.path.join(WORK, 'pairs_all_flagged.tsv'), sep='\t', dtype={'pheno_mim': str, 'gene_mims': str})
pairs = pairs[pairs.excluded_reason.fillna('') == '']
r = r[r.excluded_reason.fillna('') == ''].copy()
pmdate = load_pmdates(WORK)
gm_of = {(p.pheno_mim, int(p.geneid)): (str(p.gene_mims).split(';') if isinstance(p.gene_mims, str) else []) for p in pairs.itertuples()}


def best_cand(key, date, cite):
    cs = [c for c in allc.get(key, []) if not np.isnan(c['date'])]
    for c in sorted(cs, key=lambda c: (c['date'], c.get('weak', False), c.get('nonkey', False))):
        if abs(c['date'] - date) < 1e-9 and c['cite'] == cite:
            return c, cs
    return None, cs


def title_hit(t, syms):
    return any(re.search(r'(?<![A-Za-z0-9])' + re.escape(s) + r'(?![A-Za-z0-9])', t or '') for s in syms)


rows = []
for x in r.itertuples(index=False):
    key = (x.pheno_mim, int(x.geneid))
    f = dict(pheno_mim=x.pheno_mim, geneid=int(x.geneid), symbol=x.symbol)
    have_dt = not np.isnan(x.date)
    f['no_cand'] = not have_dt
    c, cs = best_cand(key, x.date, x.cite) if have_dt else (None, [])
    f['weak'] = bool(c and (c.get('weak') or c.get('carry')))
    f['structural'] = bool(c and c['structural'])
    f['hedged'] = bool(c and c['hedged'])
    f['nonkey'] = bool(c and c.get('nonkey'))
    f['para_only'] = bool(c and c.get('para_only'))
    strong_nonkey = [d['date'] for d in cs if d.get('nonkey') and not d.get('weak') and not d.get('carry')]
    f['nonkey_earlier'] = bool(have_dt and strong_nonkey and min(strong_nonkey) < x.date - 1)
    f['src_disagree'] = bool(not np.isnan(x.P_date) and not np.isnan(x.AV_date) and abs(x.P_date - x.AV_date) > 1)
    f['prev_disagree'] = bool(have_dt and not np.isnan(x.prev_date) and abs(x.date - x.prev_date) > 1.5)
    f['old'] = bool(have_dt and x.date < 1990)
    # earlier references in the phenotype entry whose title names the gene
    eP = E.get(x.pheno_mim)
    syms = {x.symbol} if isinstance(x.symbol, str) else set()
    for gm in gm_of.get(key, []):
        eG = E.get(gm)
        if eG:
            for part in (eG['title'] + ';' + (eG['alt'] or '')).replace(';;', ';').split(';'):
                part = part.strip()
                if re.fullmatch(r'[A-Z0-9][A-Za-z0-9\-]{1,14}', part) and len(part) >= 3:
                    syms.add(part)
    early = []
    if eP is not None and have_dt:
        for rn, ref in eP['refs'].items():
            if title_hit(ref.get('title', ''), syms):
                pm = ref.get('pmid')
                d = pmdate.get(int(pm), np.nan) if pm else np.nan
                if np.isnan(d) and ref.get('year'):
                    d = ref['year'] + 0.5
                if not np.isnan(d) and d < x.date - 1:
                    early.append(rn)
    f['earlier_title'] = bool(early)
    f['single_entry'] = not (x.have_P and x.have_G)
    f['have_P'], f['have_G'] = bool(x.have_P), bool(x.have_G)
    f['auto_date'] = x.date
    rows.append(f)
F = pd.DataFrame(rows)
flags = ['no_cand', 'weak', 'structural', 'hedged', 'nonkey', 'para_only', 'nonkey_earlier', 'src_disagree', 'prev_disagree',
         'old', 'earlier_title']
F['needs_review'] = F[flags].any(axis=1)
F['n_flags'] = F[flags].sum(axis=1)
F.to_csv(os.path.join(WORK, 'discovery_flags.tsv'), sep='\t', index=False)
both = F[F.have_P & F.have_G]
print('included pairs with any OMIM entry:', len(F), ' with both entries:', len(both))
print('flag rates among pairs with both entries:')
print(both[flags + ['needs_review']].mean().round(3).to_string())
print('needs review (both entries):', int(both.needs_review.sum()), ' all:', int(F.needs_review.sum()))
