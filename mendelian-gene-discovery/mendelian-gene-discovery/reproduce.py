"""Recalculate study metrics from fixed predictions. Python 3.10+.

Run python reproduce.py for an offline check. Optionally supply a local journal
supplement ZIP with --supplement and install openpyxl to verify the derivation.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import statistics
import sys
import zipfile
from itertools import groupby
from pathlib import Path

DATA = Path(__file__).resolve().parent / 'public' / 'score_data'
MATCHED = dict(zip(('S6i', 'S6j', 'S6k', 'S6l'), (
    'Nov 2013–Nov 2015', 'Nov 2015–Jan 2018', 'Jan 2018–Aug 2020', 'Aug 2020–Dec 2026')))
OUTCOMES = {'S10d': 'First report', 'S10e': 'Any new pair', 'S10f': 'Additional phenotype'}
METRICS = ('AUROC', 'AP', 'Precision at 500')
SCORE_COLUMNS = ('First report', 'Temporal rank', 'Temporal score', 'Static rank',
                 'Static score', 'Pooled static rank', 'Pooled static score')
FULL_COLUMNS = ('Observed outcome', 'Rank', 'Model score')
SECTIONS = ('S6b', 'S6d', 'S6e', 'S6f', 'S6g')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def score_table(sheet, rows):
    """Project onto outcome and rank/score pairs, in descending primary score order."""
    columns = SCORE_COLUMNS if sheet in MATCHED else FULL_COLUMNS
    header = next(rows)
    indices = [header.index(key) for key in columns]
    records = []
    for row in rows:
        if not any(cell is not None for cell in row):
            continue
        values = []
        for position, i in enumerate(indices):
            x = row[i]
            require(type(x) in (float, int) and math.isfinite(x), f'{sheet}: invalid number')
            if position == 0 or position % 2:
                require(x == int(x), f'{sheet}: non-integral rank or event flag')
                values.append(str(int(x)))
            else:
                values.append(repr(float(x)))
        records.append((int(values[1]), '\t'.join(values)))
    return ('\t'.join(columns) + '\n' + ''.join(s + '\n' for _, s in sorted(records))).encode()


def expectations(book):
    """Read aggregate reference rows directly from the supplementary result sheets."""
    result = {}
    for section in SECTIONS:
        rows = book[section].iter_rows(values_only=True)
        keys = next(rows)
        result[section] = []
        for values in rows:
            if values[0] is None:
                continue
            row = dict(zip(keys, values))
            if section == 'S6b' and row['Interval'] != MATCHED['S6l']:
                continue
            if section == 'S6f' and row['Predictors'] != 241:
                continue
            # Exclude uncertainty limits and unrelated fields from this audit.
            result[section].append({k: v for k, v in row.items()
                                    if ' CI ' not in k and k not in ('Family units', 'Paired test')})
    return result


def derive(path):
    """Read two workbooks directly in memory, without extracting the ZIP."""
    try:
        import openpyxl
    except ImportError as exc:
        raise ValueError('For --supplement, install openpyxl with python -m pip install openpyxl.') from exc
    files = {}
    with zipfile.ZipFile(path) as source:
        for filename, sheets in (('Data_S6_Models.xlsx', MATCHED), ('Data_S10_Test_rankings.xlsx', OUTCOMES)):
            matches = [name for name in source.namelist() if Path(name).name == filename]
            require(len(matches) == 1, f'Expected one copy of {filename} in the supplementary ZIP')
            book = openpyxl.load_workbook(io.BytesIO(source.read(matches[0])), read_only=True, data_only=True)
            try:
                if sheets is MATCHED:
                    files['expected.json'] = (json.dumps(expectations(book), ensure_ascii=False, indent=2,
                                                         allow_nan=False) + '\n').encode()
                for sheet in sheets:
                    rows = book[sheet].iter_rows(values_only=True)
                    files[f'{sheet}.tsv.gz'] = score_table(sheet, rows)
            finally:
                book.close()
    return files


def save_files(files, directory):
    """Use a fresh or empty output directory, never replace a prior export."""
    directory.mkdir(parents=True, exist_ok=True)
    require(not any(directory.iterdir()), f'{directory} must be empty')
    for name, data in files.items():
        with (directory / name).open('xb') as out:
            if name.endswith('.gz'):
                with gzip.GzipFile(fileobj=out, mode='wb', mtime=0, filename='') as gz:
                    gz.write(data)
            else:
                out.write(data)


def read_files(directory=DATA):
    files = {'expected.json': (directory / 'expected.json').read_bytes()}
    for s in (*MATCHED, *OUTCOMES):
        name = f'{s}.tsv.gz'
        files[name] = gzip.decompress((directory / name).read_bytes())
    return files


def read_scores(sheet, data):
    columns = SCORE_COLUMNS if sheet in MATCHED else FULL_COLUMNS
    reader = csv.reader(io.StringIO(data.decode()), delimiter='\t')
    require(tuple(next(reader, ())) == columns, f'{sheet}: unexpected header')
    rows = list(reader)
    require(rows and all(len(r) == len(columns) for r in rows), f'{sheet}: invalid table')
    y = [int(r[0]) for r in rows]
    require(set(y) == {0, 1} and min(sum(y), len(y) - sum(y)) >= 2, f'{sheet}: invalid outcomes')
    ranks = list(range(1, len(y) + 1))
    models = []
    for col in range(1, len(columns), 2):
        rank = [int(r[col]) for r in rows]
        score = [float(r[col + 1]) for r in rows]
        require(sorted(rank) == ranks and (col != 1 or rank == ranks),
                f'{sheet}: invalid ranks for {columns[col]}')
        order = sorted(range(len(y)), key=rank.__getitem__)
        require(all(math.isfinite(s) and 0 <= s <= 2 for s in score) and
                all(score[i] >= score[j] for i, j in zip(order, order[1:])),
                f'{sheet}: invalid or misordered scores')
        models.append((order, score))
    return y, models


def ranking(y, order, score, *, threshold_ap=True):
    """Calculate AUROC placements, AP, and positive ranks for one prediction vector."""
    npos, nneg = sum(y), len(y) - sum(y)
    placement = [0.] * len(y)
    blocks = []
    seen = positive = 0
    for _, members in groupby(order, key=score.__getitem__):
        indices = list(members)
        hits = sum(y[i] for i in indices)
        misses = len(indices) - hits
        # Event placement is the fraction of non-events ranked below it.
        # Non-event placement is the fraction of events ranked above it.
        v_event = (nneg - (seen - positive) - misses / 2) / nneg
        v_other = (positive + hits / 2) / npos
        for i in indices:
            placement[i] = v_event if y[i] else v_other
        seen += len(indices)
        positive += hits
        blocks.append((indices, seen, positive, hits))
    auc = math.fsum(p for p, event in zip(placement, y) if event) / npos
    hit_ranks = [k for k, i in enumerate(order, 1) if y[i]]
    if threshold_ap:
        ap = math.fsum(h * pos / size for _, size, pos, h in blocks) / npos
    else:
        ap = math.fsum(tp / rank for tp, rank in enumerate(hit_ranks, 1)) / npos
    counts = {k: sum(r <= k for r in hit_ranks) for k in (100, 500, 1000, 2000)}
    return (auc, ap, counts, placement, blocks)


def leave_one_out_ap(y, blocks):
    """All delete-one AP values in linear time after grouping score ties.

    A deletion changes precision at its threshold and every lower one. Keep
    original contributions above, and accumulate the adjusted suffix in reverse.
    """
    total = sum(y)
    prefix, running = [], 0.
    for _, size, positive, hits in blocks:
        prefix.append(running)
        running += hits * positive / size
    result = [0.] * len(y)
    for event in (0, 1):
        suffix = 0.
        for k in range(len(blocks) - 1, -1, -1):
            indices, size, positive, hits = blocks[k]
            precision = (positive - event) / max(1, size - 1)
            suffix += hits * precision
            value = (prefix[k] + suffix - event * precision) / (total - event)
            for i in indices:
                if y[i] == event:
                    result[i] = value
    return result


def normal_p(delta, variance):
    require(variance > 0, 'Paired variance must be positive for these comparisons')
    return math.erfc(abs(delta) / math.sqrt(2 * variance))


def exact_mcnemar(a, b):
    n = a + b
    tail = sum(math.comb(n, k) for k in range(min(a, b) + 1))
    return min(1., (2 * tail) / (1 << n))


def paired_p(y, temporal, static, a, b):
    """DeLong, Wald using the paired delete-one AP jackknife, and exact McNemar."""
    differences = [t - s for t, s in zip(temporal[3], static[3])]
    variance = 0.
    for event in (0, 1):
        values = [v for v, e in zip(differences, y) if e == event]
        variance += statistics.variance(values) / len(values)
    loo = [t - s for t, s in zip(leave_one_out_ap(y, temporal[4]), leave_one_out_ap(y, static[4]))]
    ap_variance = (len(y) - 1) * statistics.pvariance(loo)
    return (normal_p(temporal[0] - static[0], variance), normal_p(temporal[1] - static[1], ap_variance),
            exact_mcnemar(a, b))


def fisher_two_sided(a, n, b, m):
    """Fisher exact P for a of n vs. b of m, summing equally or less likely tables."""
    hits = a + b
    weight = math.comb(n, a) * math.comb(m, b)
    total = 0
    for k in range(max(0, hits - m), min(n, hits) + 1):
        w = math.comb(n, k) * math.comb(m, hits - k)
        if w <= weight:
            total += w
    return total / math.comb(n + m, hits)


def holm(p):
    adjusted, prior = [0.] * len(p), 0.
    for j, i in enumerate(sorted(range(len(p)), key=p.__getitem__)):
        prior = adjusted[i] = min(1., max(prior, (len(p) - j) * p[i]))
    return adjusted


def matched_results(files, sections):
    for sheet, interval in MATCHED.items():
        y, models = read_scores(sheet, files[f'{sheet}.tsv.gz'])
        temporal, static, pooled = [ranking(y, *model) for model in models]
        nt, ns = temporal[2][500], static[2][500]
        both = sum(y[i] for i in set(models[0][0][:500]) & set(models[1][0][:500]))
        events = sum(y)
        sections['S6e'].append([interval, events, both, nt - both, ns - both, events - nt - ns + both,
                                 nt, ns, nt / ns - 1])
        ps = paired_p(y, temporal, static, nt - both, ns - both)
        for metric, t, s, p in zip(METRICS, (*temporal[:2], nt / 500), (*static[:2], ns / 500), ps):
            sections['S6d'].append([interval, metric, len(y), events, t, s, t - s, p])
        for name, design, (auc, ap, counts, _, _) in (
                ('Static, matched', 'Within fold', static), ('Static, matched', 'Pooled', pooled),
                ('Temporal, matched', 'Full list', temporal)):
            sections['S6f'].append([interval, name, 241, design, auc, ap, counts[100], counts[500],
                                    counts[1000] / events, counts[2000] / events])


def reference_results(files, sections):
    for sheet, outcome in OUTCOMES.items():
        y, models = read_scores(sheet, files[f'{sheet}.tsv.gz'])
        auc, ap, counts, _, _ = ranking(y, *models[0], threshold_ap=False)
        rate = sum(y) / len(y)
        sections['S6b'].append([MATCHED['S6l'], outcome, len(y), sum(y), rate, auc, ap, *counts.values()])
        if sheet == 'S10e':
            continue
        for k in ((100, 1000, 2000, None) if sheet == 'S10d' else (100,)):
            if k is None:
                n = m = math.ceil(len(y) / 10)
                a, b = sum(y[:n]), sum(y[-m:])
                group, comparator, fold = 'Highest decile', 'Lowest decile', None
            else:
                n, m, a = k, len(y) - k, counts[k]
                b = sum(y) - a
                group, comparator, fold = f'Top {k:,}', 'Remaining genes', a / n / rate
            sections['S6g'].append([outcome, group, a, n, n - a, comparator, b, m, m - b, rate, fold,
                                    fisher_two_sided(a, n, b, m)])


def calculate(files):
    sections = {s: [] for s in SECTIONS}
    matched_results(files, sections)
    reference_results(files, sections)
    for section in ('S6d', 'S6g'):
        rows = sections[section]
        for row, p in zip(rows, holm([r[-1] for r in rows])):
            row.append(p)
    return sections


def verify(sections, baseline):
    """Compare every recalculated field to supplementary summary rows."""
    checked = 0
    for name in SECTIONS:
        rows, target = sections[name], baseline[name]
        require(len(rows) == len(target), f'{name}: row count differs')
        for i, (row, expected) in enumerate(zip(rows, target), 1):
            require(len(row) == len(expected), f'{name} row {i}: field count differs')
            for (label, value), actual in zip(expected.items(), row):
                # A relative-only threshold avoids treating tiny P values as zero.
                good = (math.isclose(actual, value, rel_tol=1e-8, abs_tol=0.)
                        if isinstance(value, float) else actual == value)
                require(good, f'{name} row {i} {label}: computed {actual!r}, expected {value!r}')
                checked += 1
    return checked


def report(sections):
    print('Reference temporal models, Aug 2020 to Dec 2026')
    print('Outcome                 Events / genes   AUROC       AP       Hits at 100/500/1000/2000')
    for _, outcome, n, events, _, auc, ap, *hits in sections['S6b']:
        print(f'{outcome:23} {events:4} / {n:5}    {auc:.5f}  {ap:.5f}    ' + '/'.join(map(str, hits)))
    print('\nMatched models, temporal minus static')
    print('Interval             Metric             Temporal  Static    Difference   Raw P      Holm P')
    for period, metric, _, _, t, s, diff, p, adj in sections['S6d']:
        period = period.replace('\u2013', '-')
        print(f'{period:20} {metric:18} {t:.5f}   {s:.5f}    {diff:.5f}    {p:9.3g}  {adj:9.3g}')
    print('\nDiscoveries in the top 500')
    print('Interval             Temporal  Static   Both   Pooled static (sensitivity)')
    for period, _, both, _, _, _, t, s, _ in sections['S6e']:
        pooled = next(r[7] for r in sections['S6f'] if r[0] == period and r[3] == 'Pooled')
        period = period.replace('\u2013', '-')
        print(f'{period:20} {t:7}   {s:5}   {both:4}   {pooled:6}')
    print('\nEnrichment, two-sided Fisher tests')
    for outcome, group, a, n, _, other, b, m, _, _, fold, raw, adj in sections['S6g']:
        detail = f'  {fold:.3g}x overall' if fold is not None else ''
        print(f'{outcome} {group} {a}/{n} vs {other} {b}/{m}{detail}  P={raw:.3g}  Holm={adj:.3g}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--supplement', type=Path, help='verify against AJHG_Supplementary_Data.zip')
    parser.add_argument('--write-dir', type=Path, help='export rebuilt records to a new or empty directory')
    args = parser.parse_args(argv)
    if args.write_dir and not args.supplement:
        parser.error('--write-dir requires --supplement')
    try:
        files = read_files()
        if args.supplement:
            rebuilt = derive(args.supplement)
            for name in files:
                require(files[name] == rebuilt[name], f'{name}: data differ from the journal supplement')
            print('PASS  All seven score tables and the result targets match the supplementary workbooks.')
            files = rebuilt
        result = calculate(files)
        count = verify(result, json.loads(files['expected.json']))
        report(result)
        if args.write_dir:
            save_files(files, args.write_dir)
            print(f'Wrote verified tables to {args.write_dir}')
        print(f'\nPASS  {count} fields across {sum(map(len, result.values()))} supplementary summary rows.')
        return 0
    except (ImportError, KeyError, ValueError, TypeError, OSError, EOFError, zipfile.BadZipFile,
            csv.Error, ZeroDivisionError) as exc:
        print(f'FAIL  {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
