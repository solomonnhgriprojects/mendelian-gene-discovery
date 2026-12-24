"""43_parse_pubmed3.py - parse PubMed summaries fetched for papers cited in the OMIM API entries -> WORK/pubmed_meta3.tsv"""
import json, glob, os, sys, re
import pandas as pd

DATA, WORK = sys.argv[1], sys.argv[2]
recs = []
for f in sorted(glob.glob(os.path.join(DATA, 'eutils', 'pubmedsum3_*.json'))):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    r = d.get('result', {})
    for u in r.get('uids', []):
        rec = r.get(u)
        if not rec or 'error' in rec:
            continue
        spd = rec.get('sortpubdate', '') or ''
        ez = ''
        for h in rec.get('history', []) or []:
            if h.get('pubstatus') == 'entrez':
                ez = h.get('date', '')
        recs.append((int(u), int(spd[:4]) if spd[:4].isdigit() else None, spd, ez, rec.get('epubdate', '') or '',
                     rec.get('source', ''), ';'.join(rec.get('pubtype', []) or []),
                     re.sub(r'[\t\r\n]+', ' ', rec.get('title', '') or '')))
pm = pd.DataFrame(recs, columns=['pmid', 'year', 'sortpubdate', 'entrezdate', 'epubdate', 'journal', 'pubtypes', 'title']).drop_duplicates('pmid')
pm.to_csv(os.path.join(WORK, 'pubmed_meta3.tsv'), sep='\t', index=False)
print('PubMed records parsed:', len(pm))
