"""43b_pubdates.py - PubMed 'pubdate' strings (to tell year-only print dates from January issues) for all
esummary downloads (DATA/eutils/pubmedsum*.json) -> WORK/pubmed_pubdate.tsv (pmid, pubdate)."""
import json, glob, os, sys, re
import pandas as pd
DATA, WORK = sys.argv[1], sys.argv[2]
rows = {}
for f in sorted(glob.glob(os.path.join(DATA, 'eutils', 'pubmedsum*.json'))):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    r = d.get('result', {})
    for u in r.get('uids', []):
        rec = r.get(u)
        if rec and 'error' not in rec:
            rows[int(u)] = re.sub(r'\s+', ' ', rec.get('pubdate', '') or '')
pd.DataFrame(sorted(rows.items()), columns=['pmid', 'pubdate']).to_csv(os.path.join(WORK, 'pubmed_pubdate.tsv'), sep='\t', index=False)
print('pubdates:', len(rows))
