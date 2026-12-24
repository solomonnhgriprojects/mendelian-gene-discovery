"""Recompute catalog, interval and screening totals from the AJHG supplementary ZIP."""
import argparse
import io
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path


def check(ok, what):
    if not ok:
        raise ValueError(what)


def close(x, y):
    return math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-11)


def read_sheets(path):
    """Use only named tables. Never extract the archive or write row-level data."""
    import openpyxl
    wanted = ('S1 S1b S1c S1f S2 S3 S3b S4 S4a S5 S5a S6b S7a S7b S8c S8e S9f '
              'S10d S10e S10f S11a S11b S12 S13b S14a S14e S15 S16b S17b S17c '
              'S17e S17f S17g S17h S18b').split()
    data = {}
    with zipfile.ZipFile(path) as z:
        for i in range(1, 19):
            files = [n for n in z.namelist() if Path(n).name.startswith(f'Data_S{i}_') and n.endswith('.xlsx')]
            check(len(files) == 1, f'Expected one Data S{i} workbook')
            book = openpyxl.load_workbook(io.BytesIO(z.read(files[0])), data_only=True, read_only=True)
            try:
                for name in set(wanted).intersection(book.sheetnames):
                    rows = book[name].iter_rows(values_only=True)
                    keys = next(rows)
                    data[name] = [dict(zip(keys, r)) for r in rows if any(v is not None for v in r)]
            finally:
                book.close()
    check(set(data) == set(wanted), 'Missing a required supplement sheet')
    return data


def annual(first, pairs, d):
    genes = Counter(map(int, first.values()))
    counts = Counter(int(r['Decimal year']) for r in pairs)
    g = p = 0
    for row in d['S14a']:
        year = row['Year']
        g += genes[year]
        p += counts[year]
        check((genes[year], counts[year], g, p) ==
              tuple(row[k] for k in ('New genes', 'New pairs', 'Genes to date', 'Pairs to date')), 'S14a history')
    check((g, p) == (len(first), len(pairs)), 'S14a totals')
    for row in d['S14e']:
        limits = list(map(int, row['Period'].split('–')))
        years = range(limits[0], limits[-1] + 1)
        for key, totals in [('genes', genes), ('pairs', counts)]:
            n = sum(totals[y] for y in years)
            check(n == row[f'New {key}'] and close(n / len(years), row[f'Mean {key} per year']), 'S14e means')
    for r in d['S13b']:
        check(r['Prior mapping'] + r['No prior mapping recorded'] == r['First reports'], 'S13b totals')


def catalog(d):
    pairs = d['S1']
    first = {}
    for row in pairs:
        g, t = row['NCBI Gene ID'], row['Decimal year']
        first[g] = min(first.get(g, t), t)
    check(len({r['Study pair'] for r in pairs}) == len(pairs), 'S1 duplicate pair keys')
    check(all((r['First for gene'] == 'Yes') == (first[r['NCBI Gene ID']] == r['Decimal year'])
              for r in pairs), 'S1 tied first reports')
    check(Counter(r['Route'] for r in pairs) == {r['Route']: r['Pairs'] for r in d['S1b']}, 'S1b routes')
    report_counts = Counter(r['Index PMID'] for r in pairs)
    excluded = sum(r['Excluded pairs'] for r in d['S2'])
    totals = {r['Measure']: r['Nuclear scope'] for r in d['S1c']}
    check((len(pairs), len(first), len(report_counts), excluded) ==
          tuple(totals[k] for k in ('Gene–phenotype pairs', 'Gene IDs including noncoding loci',
                                    'Unique first-report PMIDs', 'Cumulative exclusions')) ==
          (6564, 4723, 6006, 887), 'S1c and S2 catalog totals')
    sample = Counter(r['Agreement'] for r in d['S1f'])
    check((sum(sample.values()), sample['Exact match'], sample['Same issue']) == (200, 193, 4), 'S1f review')
    entries = Counter(r['Study PMID'] for r in d['S3b'])
    mt = Counter(r['Study PMID'] for r in d['S3b'] if r['Scope'] == 'mtDNA excluded')
    for r in d['S3']:
        p = r['PMID']
        check((entries[p], mt[p], entries[p] - mt[p], report_counts[p]) ==
              (r['Screened'], r['mtDNA removed'], r['Retained'], r['All index pairs']), 'S3 cohort counts')
    check((len(entries), sum(entries.values()), sum(mt.values())) == (35, 3589, 4), 'S3b totals')
    annual(first, pairs, d)
    print('Catalog: 6,564 pairs, 4,723 genes or loci, 6,006 distinct index PMIDs, 887 exclusions.')
    print('Audit: 193/200 exact and 4 additional same-issue reports. Cohorts: 3,589 entries, 4 mtDNA exclusions.')
    return first


def ids(rows):
    return {r['NCBI Gene ID'] for r in rows}


def intervals(d, first):
    universe = ids(d['S10e'])
    check(len(universe) == len(d['S10e']) == 19283 and len(universe & first.keys()) == 4686, 'S10e universe')
    bounds = {r['Interval']: (r['Start year'], r['End year']) for r in d['S4a']}
    check(len(bounds) == len(d['S4']) == 7, 'S4 interval count')
    print('Window  Eligible  First reports  Any new pair  Prior genes with new pair  Added pairs')
    computed = {}
    for row in d['S4']:
        tag = row['Interval']
        a, b = bounds[tag]
        known = {g for g in universe if first.get(g, math.inf) < a}
        entries = [r['NCBI Gene ID'] for r in d['S1'] if a <= r['Decimal year'] < b]
        events = set(entries) & universe
        new = events - known
        prior = events & known
        n = len(universe) - len(known)
        extra = sum(g in known for g in entries)
        values = (len(entries), len(known), n, len(new), len(events), len(prior), extra)
        keys = ('All pairs', 'Known genes', 'Eligible genes', 'First reports', 'Any new pair',
                'Known with new pair', 'Added pairs')
        check(values == tuple(row[k] for k in keys) and close(len(new)/n, row['Event rate']), 'S4 counts and rates')
        computed[row['Start']] = (n, len(new))
        print(f'{tag:6} {n:8} {len(new):14} {len(events):13} {len(prior):26} {extra:12}')
        if tag == 'P90':
            for sheet, group, hits in [('S10d', universe - known, new), ('S10e', universe, events),
                                       ('S10f', known, prior)]:
                records = d[sheet]
                check(len(records) == len(group) and ids(records) == group and
                      all(r['Observed outcome'] == int(r['NCBI Gene ID'] in hits) for r in records),
                      f'{sheet} gene-level outcomes')
            initial, reduced = d['S9f']
            check(initial['Eligible genes'] == n and initial['Newly implicated genes'] == len(new)
                  and reduced['Eligible genes'] == n - 71 and reduced['Newly implicated genes'] == len(new) - 71
                  and initial['Unimplicated genes'] == reduced['Unimplicated genes'] == n - len(new),
                  'S9f provisional exclusion arithmetic')
            for target in d['S6b'][-3:]:
                check((target['Eligible'], target['Events']) in
                      {(n, len(new)), (len(universe), len(events)), (len(known), len(prior))}, 'S6b population')
    for row in d['S18b']:
        a, b = bounds['P90']
        if row['Period'].startswith('Nov 2015'):
            a = bounds['P70'][0]
            b = a + 10
        n = sum(first.get(g, math.inf) >= a for g in universe)
        hits = sum(a <= first.get(g, math.inf) < b for g in universe)
        check((n, hits) == (row['Eligible'], row['Events']) and close(hits/n, row['Event rate']), 'S18b horizon')
    return universe, computed


def screen(d, first, universe):
    for sheet, expected in [('S11a', universe - first.keys()), ('S12', universe & first.keys())]:
        rows = d[sheet]
        check(len(rows) == len(expected) and ids(rows) == expected, f'{sheet} prospective membership')
        check(all(r['Rank'] == i and (i == 1 or r['Model score'] <= rows[i-2]['Model score'])
                  for i, r in enumerate(rows, 1)), f'{sheet} ranking')
    rows = d['S11a']
    check(all((r['Literature screen'] == 'Not screened') == (r['Rank'] > 500) for r in rows), 'S11a screen')
    for n in (100, 500):
        groups = Counter(r['Literature screen'] for r in rows[:n])
        check(groups == {r['Final category']: r['Genes in category'] for r in d['S11b'] if r['Genes screened'] == n},
              'S11b screen counts')
        print(f"Top {n}: {groups['Human report']} human reports, {groups['Preliminary lead']} preliminary leads, "
              f"{groups['No report located']} without a located report.")
    print('Prospective membership: 14,597 candidates and 4,686 previously implicated genes.')


def predictors(d):
    p = d['S5']
    names = {r['Predictor ID'] for r in p}
    check(len(names) == len(p) == 276 and len(d['S5a']) == 19 and len(d['S15']) == 32, 'S5 and S15 inventory')
    grouped = {}
    for r in d['S5a']:
        group = r['Group']
        members = [v for v in p if v['Group'] == group]
        dyn = sum(v['Timing'] == 'Dynamic' for v in members)
        used = sum(v['In 241'] == 'Yes' for v in members)
        grouped[group] = (len(members), dyn, len(members) - dyn, used)
        check(grouped[group] == (r['Full model'], r['Dynamic'], r['Static'], r['Matched models']), 'S5a groups')
    check(tuple(map(sum, zip(*grouped.values()))) == (276, 112, 164, 241), 'S5 predictor totals')
    for r in d['S7a']:
        check(grouped[r['Predictor group']] == (r['Inputs'], r['Dynamic'], r['Static'], r['In 241']), 'S7a groups')
    check(len(d['S7b']) == 40 and all(r['Predictor ID'] in names for r in d['S7b']), 'S7b selection')
    check({r['Predictor ID'] for r in d['S17f']} == names, 'S17f dictionary')
    for r in d['S17e']:
        check(sum(x['In set ' + r['Set']] == 'Yes' for x in d['S17f']) == r['Predictors'], 'S17e set size')
    included = [r for r in d['S8c'] if r['Events'] >= 5]
    check(len(d['S8c']) == 23 and len(included) == 22 and
          all((r['Events'] >= 5) == (r['Status'] == 'Included') for r in d['S8c']), 'S8c phenotype eligibility')
    check(Counter(r['Classification'] for r in d['S8e']) == {'Phenotype': 22, 'Inheritance': 3}, 'S8e groups')
    for r in d['S16b']:
        check(r['Exact matches'] + r['Disagreements'] == r['Comparable pairs'] and
              close(r['Exact matches']/r['Comparable pairs'], r['Agreement']), 'S16b agreement')
    print('Predictors: 112 dynamic and 164 static across 19 groups, 241 matched. HPO: 22 of 23 groups eligible.')


def timing(d, computed):
    audit = d['S17g']
    check(len(audit) == 35 and len({r['Source'] for r in audit}) == 5 and
          len({(r['Cutoff'], r['Source']) for r in audit}) == 35, 'S17g coverage')
    for r in audit:
        check((r['Eligible genes'], r['First reports']) == computed[r['Cutoff']] and r['Direct matches'] == 0,
              'S17g counts and matches')
    dated = d['S17b']
    check(len(dated) == 35 and sum(r['Dated ≥ cutoff'] for r in dated) == 1, 'S17b date exceptions')
    for r in dated:
        if r['Retained PMIDs']:
            check(close(r['With dates']/r['Retained PMIDs'], r['Date coverage']), 'S17b coverage')
    check(len(d['S17c']) == len(d['S17h']) == 7, 'GO windows')
    for a, b in zip(d['S17c'], d['S17h']):
        n, hits = computed[b['Cutoff']]
        check((a['Eligible genes'], a['Event genes'], a['With later rows']) ==
              (n, hits, b['Eligible genes with later records']), 'GO eligible counts')
        check(a['PMID-linked rows'] == b['All records'] and a['Later rows'] == b['All later records']
              and close(a['Later share'], b['All later records']/b['All records']), 'GO all-gene counts')
    print('Timing: zero reported direct matches in 35 source-window combinations. One dated PMID at or after cutoff.')
    print(f"Final GO window: {b['All later records']:,}/{b['All records']:,} later-dated records across all genes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('supplement', type=Path)
    args = parser.parse_args()
    try:
        d = read_sheets(args.supplement)
        first = catalog(d)
        universe, computed = intervals(d, first)
        screen(d, first, universe)
        predictors(d)
        timing(d, computed)
    except ImportError:
        sys.exit('Install openpyxl with python -m pip install openpyxl')
    except ValueError as error:
        sys.exit(f'FAIL  {error}')
    except (OSError, KeyError, TypeError, StopIteration, ZeroDivisionError, zipfile.BadZipFile):
        sys.exit('FAIL  Check the input ZIP, workbook names and sheet schemas.')
    print('PASS  Selected checks across all 18 supplementary workbooks.')


if __name__ == '__main__':
    main()
