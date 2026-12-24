"""47_merge_adjudication.py - merge reviewer decisions (adjudication/**/*.jsonl) with automatic picks.
Output: WORK/adj/decisions.tsv (one row per reviewed pair; latest/most complete decision) and a consistency report
for pairs reviewed more than once."""
import sys, os, re, json, glob
import pandas as pd
WORK, ADJ = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(WORK, 'adj'), exist_ok=True)
recs = []
for f in sorted(glob.glob(os.path.join(ADJ, '**', '*.jsonl'), recursive=True)):
    if os.sep + 'cohort' + os.sep in f:   # cohort-first decisions have their own format (applied by 48)
        continue
    for i, l in enumerate(open(f)):
        l = l.strip()
        if not l:
            continue
        try:
            d = json.loads(l)
        except Exception:
            raise ValueError(f'Invalid review JSON in {f}, line {i + 1}')
        d['_file'] = os.path.relpath(f, ADJ); d['_line'] = i
        recs.append(d)
R = pd.DataFrame(recs)
R['pmid'] = pd.to_numeric(R['pmid'], errors='coerce')
R['date'] = pd.to_numeric(R['date'], errors='coerce')
print('decision records:', len(R), ' unique pairs:', R.id.nunique())
dup = R[R.duplicated('id', keep=False)].sort_values(['id', '_file'])
# consistency across independent reviews of the same pair (pilot vs round 1)
g = dup.groupby('id')
same = g.pmid.nunique().eq(1)
print('pairs reviewed twice or more:', g.ngroups, ' same PMID chosen:', int(same.sum()))
for k in same[~same].index:
    x = dup[dup.id == k]
    print('  DISAGREE', k, ' | '.join(f"{r['_file']}: {r['pmid']:.0f} {r['author_year']} ({r['confidence']})" if r['pmid'] == r['pmid'] else f"{r['_file']}: none" for r in x.to_dict('records')))
# priority: round 4 (second look at old accepted pairs) > round 3 (after the final OMIM download) > round 1 > pilot/QA/other
R['_prio'] = R._file.str.startswith('round1').astype(int) + 2 * R._file.str.startswith('round3').astype(int) + 3 * R._file.str.startswith('round4').astype(int)
D = R.sort_values(['id', '_prio', '_line']).groupby('id').tail(1).copy()
D[['pheno_mim', 'geneid']] = D.id.str.split('|', expand=True)
D['geneid'] = D.geneid.astype(int)
cols = ['pheno_mim', 'geneid', 'decision', 'pmid', 'date', 'author_year', 'basis', 'confidence', 'concern', 'note', '_file']
D[cols].to_csv(os.path.join(WORK, 'adj', 'decisions.tsv'), sep='\t', index=False)
print(D.decision.value_counts().to_dict()); print(D.confidence.value_counts().to_dict()); print(D.concern.value_counts().to_dict())
