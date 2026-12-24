"""01_parse_omim.py - parse NCBI E-utilities output for OMIM.

Outputs (in WORK dir):
  omim_entries.tsv : mim, prefix, title, alttitles
  omim_cited.tsv   : mim, pmid   (PubMed papers cited in the OMIM entry; link omim_pubmed_cited)
  pubmed_meta.tsv  : pmid, year, sortpubdate, entrezdate, journal, pubtypes, title, first_author, last_author
"""
import json, glob, os, sys, re
import pandas as pd

DATA = sys.argv[1]   # .../outputs/data
WORK = sys.argv[2]   # work dir
EU = os.path.join(DATA, 'eutils')
os.makedirs(WORK, exist_ok=True)

# ---- OMIM esummary ----
rows = {}
for f in sorted(glob.glob(os.path.join(EU, 'omimsum_*.json')) + glob.glob(os.path.join(EU, 'omim_esummary_*.json'))):
    d = json.load(open(f))
    r = d.get('result', {})
    for u in r.get('uids', []):
        rec = r.get(u)
        if not rec or 'error' in rec:
            continue
        oid = rec.get('oid', '')
        prefix = oid[0] if oid and not oid[0].isdigit() else ''
        rows[u] = (u, prefix, rec.get('title', ''), rec.get('alttitles', ''))
ent = pd.DataFrame(list(rows.values()), columns=['mim', 'prefix', 'title', 'alttitles'])
ent.to_csv(os.path.join(WORK, 'omim_entries.tsv'), sep='\t', index=False)
print('OMIM entries with summaries:', len(ent))
print(ent['prefix'].value_counts())

# ---- OMIM elink (cited PubMed) ----
out = []
nsets = 0
linknames = {}
for f in sorted(glob.glob(os.path.join(EU, 'omimlink_*.json'))):
    d = json.load(open(f))
    for ls in d.get('linksets', []):
        ids = ls.get('ids', [])
        if not ids:
            continue
        nsets += 1
        mim = str(ids[0])
        for db in ls.get('linksetdbs', []) or []:
            ln = db.get('linkname')
            linknames[ln] = linknames.get(ln, 0) + 1
            for pm in db.get('links', []) or []:
                out.append((mim, int(pm)))
cited = pd.DataFrame(out, columns=['mim', 'pmid']).drop_duplicates()
cited.to_csv(os.path.join(WORK, 'omim_cited.tsv'), sep='\t', index=False)
print('linksets parsed:', nsets, 'linknames:', linknames)
print('OMIM entries with >=1 cited PMID:', cited['mim'].nunique(), ' total links:', len(cited))

# ---- PubMed summaries ----
recs = []
for f in sorted(glob.glob(os.path.join(EU, 'pubmedsum_*.json'))):
    d = json.load(open(f))
    r = d.get('result', {})
    for u in r.get('uids', []):
        rec = r.get(u)
        if not rec or 'error' in rec:
            continue
        spd = rec.get('sortpubdate', '') or ''
        year = int(spd[:4]) if spd[:4].isdigit() else None
        ez = ''
        for h in rec.get('history', []) or []:
            if h.get('pubstatus') == 'entrez':
                ez = h.get('date', '')
        auth = [a.get('name', '') for a in rec.get('authors', []) or [] if a.get('authtype') == 'Author']
        recs.append((int(u), year, spd, ez, rec.get('epubdate', '') or '', rec.get('source', ''),
                     ';'.join(rec.get('pubtype', []) or []),
                     re.sub(r'[\t\r\n]+', ' ', rec.get('title', '') or ''),
                     auth[0] if auth else '', rec.get('lastauthor', '') or ''))
pm = pd.DataFrame(recs, columns=['pmid', 'year', 'sortpubdate', 'entrezdate', 'epubdate', 'journal', 'pubtypes', 'title',
                                 'first_author', 'last_author']).drop_duplicates('pmid')
pm.to_csv(os.path.join(WORK, 'pubmed_meta.tsv'), sep='\t', index=False)
print('PubMed records:', len(pm), ' year range:', pm['year'].min(), pm['year'].max())
