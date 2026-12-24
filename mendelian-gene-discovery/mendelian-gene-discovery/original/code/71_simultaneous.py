"""71_simultaneous.py - find gene-phenotype pairs whose first report has companion papers published at the same time.

User convention (validation review, 16 Dec 2026): when two or more papers reporting the same gene-disease discovery were
published at the same time - often back-to-back in the same journal issue - the paper printed first in the issue is
listed (in the 200-pair sample the user replaced 4 picks by the companion with the lower first page / PMID).

For every pair of the first-publication table:
  * candidate companion papers = OMIM evidence sentences for this pair (phenotype text, gene allelic variants, gene text)
    in which a cited paper is the subject of a finding ("identified a mutation ..."), not hedged and not from mapping or
    history sections, plus the chosen paper itself;
  * same issue = same journal and volume (from OMIM's reference citation) and first-public dates within 0.1 year;
  * near-simultaneous (different journals) = first-public dates within 0.1 year.
Writes WORK/simultaneous_pairs.tsv (one row per pair with companions) for review.
usage: python3 71_simultaneous.py WORK
"""
import os, re, sys, pickle
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omim_lib import load_pmdates

WORK = sys.argv[1]
E = pickle.load(open(os.path.join(WORK, 'omim_api.pkl'), 'rb'))
allc = pickle.load(open(os.path.join(WORK, 'discovery_candidates.pkl'), 'rb'))
pmd = load_pmdates(WORK)
T = pd.read_csv(os.path.join(WORK, 'final_pmid_table.tsv'), sep='\t', dtype={'omim': str, 'gene_mim': str})
WIN = 0.1

CIT = re.compile(r'^(?P<jr>.+?)\s+(?P<vol>[0-9]+[A-Za-z]?)(?:\s*\([^)]*\))?:\s*(?P<p1>[eE]?[0-9]+)(?:-(?P<p2>[0-9]+))?')


def norm(j):
    return re.sub(r'[^a-z]', '', (j or '').lower())


def refs_of(mims):
    out = {}
    for m in mims:
        e = E.get(str(m))
        if not e:
            continue
        for r in (e.get('refs') or {}).values():
            try:
                p = int(r.get('pmid'))
            except (TypeError, ValueError):
                continue
            src = re.split(r'\s+Note:', (r.get('source') or ''))[0]
            mm = CIT.match(src)
            jr, vol, p1 = (mm.group('jr').strip(), mm.group('vol'), mm.group('p1')) if mm else ('', '', '')
            try:
                p1n = int(re.sub(r'\D', '', p1)) if p1 else None
            except ValueError:
                p1n = None
            au = (r.get('authors') or '').split(',')[0].strip()
            out.setdefault(p, dict(journal=jr, volume=vol, page=p1n, author=au, title=(r.get('title') or '')[:160], source=src[:120]))
    return out


rows = []
for t in T.itertuples():
    if t.pmid != t.pmid:
        continue
    p0 = int(t.pmid)
    d0 = t.date
    key = (t.omim, int(t.geneid))
    cands = {}
    for c in allc.get(key, []):
        if c.get('role') != 'subject' or c.get('hedged') or c.get('nonkey'):
            continue
        try:
            p = int(c['pmid'])
        except (TypeError, ValueError):
            continue
        if p == p0:
            continue
        cands.setdefault(p, []).append(c)
    if not cands:
        continue
    mims = [t.omim] + ([t.gene_mim] if isinstance(t.gene_mim, str) and t.gene_mim else [])
    R = refs_of(mims)
    r0 = R.get(p0, {})
    comp = []
    for p, cs in cands.items():
        d = pmd.get(p, np.nan)
        if d != d or abs(d - d0) > WIN:
            continue
        r = R.get(p, {})
        same_issue = bool(r0.get('journal') and norm(r.get('journal')) == norm(r0.get('journal')) and r.get('volume') == r0.get('volume'))
        comp.append(dict(pmid=p, date=d, same_issue=same_issue, journal=r.get('journal', ''), volume=r.get('volume', ''), page=r.get('page'),
                         author=r.get('author', ''), title=r.get('title', ''), structural=any(c.get('structural') for c in cs),
                         sentence=cs[0].get('sentence', '')[:400], source_kind=','.join(sorted(set(c.get('source', '') for c in cs)))))
    if not comp:
        continue
    si = [c for c in comp if c['same_issue']]
    first_in_issue = None
    if si and r0.get('page') is not None:
        allp = [(r0['page'], p0)] + [(c['page'], c['pmid']) for c in si if c['page'] is not None]
        first_in_issue = min(allp)[1]
    rows.append(dict(omim=t.omim, gene=t.gene, geneid=int(t.geneid), how=t.how, pmid=p0, author_year=t.author_year, date=round(d0, 4),
                     journal=r0.get('journal', ''), volume=r0.get('volume', ''), page=r0.get('page'),
                     n_same_issue=len(si), n_other=len(comp) - len(si),
                     first_in_issue=first_in_issue if first_in_issue is not None else '',
                     change_needed=bool(first_in_issue is not None and first_in_issue != p0),
                     companions='; '.join(f"{c['pmid']} {c['author']} ({c['journal']} {c['volume']}:{c['page']}, {c['date']:.3f}{', same issue' if c['same_issue'] else ''}{', structural' if c['structural'] else ''})" for c in sorted(comp, key=lambda x: x['date'])),
                     companion_sentences=' || '.join(f"[{c['pmid']}] {c['sentence']}" for c in comp)))
S = pd.DataFrame(rows)
S.to_csv(os.path.join(WORK, 'simultaneous_pairs.tsv'), sep='\t', index=False)
print('pairs with companions within', WIN, 'y:', len(S), '| with a same-issue companion:', int((S.n_same_issue > 0).sum()),
      '| chosen paper is not first in its issue:', int(S.change_needed.sum()))
print(S[S.change_needed][['omim', 'gene', 'pmid', 'author_year', 'first_in_issue', 'companions']].head(15).to_string())
