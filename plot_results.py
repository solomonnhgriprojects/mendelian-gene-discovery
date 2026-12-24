"""Draw aggregate study results from the repository and optional Data S7."""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from itertools import accumulate
from pathlib import Path

if __name__ == '__main__':
    sys.dont_write_bytecode = True

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import reproduce

ROOT = Path(__file__).resolve().parent
INK, GREY, GRID = '#162D40', '#526576', '#D8E1E7'
TEMP, STATIC, REFERENCE = '#016A77', '#A54C1D', '#345DA5'
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK,
         'axes.labelcolor': INK, 'xtick.color': GREY, 'ytick.color': GREY,
         'axes.spines.top': False, 'axes.spines.right': False,
         'axes.spines.left': False, 'axes.spines.bottom': False,
         'xtick.major.size': 0, 'ytick.major.size': 0, 'axes.axisbelow': True,
         'pdf.fonttype': 42, 'figure.facecolor': 'white', 'axes.facecolor': 'white'}


def heading(fig, title, subtitle):
    fig.text(.045, .946, title, size=17, weight='bold', va='top')
    fig.text(.045, .866 if fig.get_figheight() < 7 else .898,
             subtitle, size=10.5, color=GREY, va='top')


def reference_plot(files, results):
    """Use each outcome's own rank order and eligible population."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 5.6))
    fig.subplots_adjust(left=.069, right=.961, bottom=.25, top=.662, wspace=.222)
    period = results['S6b'][0][0]
    heading(fig, 'Cumulative discoveries in the top 2,000 genes',
            f'{period}    /    Reference temporal models    /    Each panel uses its own eligible gene set')
    names = ['First report', 'Any new gene–phenotype pair', 'Additional phenotype']
    for ax, sheet, summary, name in zip(axes, reproduce.OUTCOMES, results['S6b'], names):
        outcome, models = reproduce.read_scores(sheet, files[f'{sheet}.tsv.gz'])
        _, _, n, events, rate, _, _, _, at500, *_ = summary
        counts = [0, *accumulate(outcome[i] for i in models[0][0][:2000])]
        reproduce.require(counts[500] == at500, f'{sheet}: inconsistent discovery count')
        ax.grid(axis='y', color=GRID, lw=.7)
        ax.set(xlim=(0, 2000), ylim=(0, 215))
        ax.set_xticks([0, 500, 1000, 1500, 2000], ['0', '500', '1,000', '1,500', '2,000'])
        ax.set_yticks(range(0, 201, 50))
        ax.tick_params(labelsize=9, pad=5)
        ax.set_xlabel('Genes selected by rank', labelpad=9)
        ax.text(0, 1.22, name, transform=ax.transAxes, fontsize=11.2, weight='bold')
        ax.text(0, 1.10, f'{events:,} events among {n:,} genes', transform=ax.transAxes, color=GREY)
        ax.plot([0, 2000], [0, 2000 * rate], color=GREY, lw=1.3, ls='--')
        ax.step(range(2001), counts, where='post', color=REFERENCE, lw=1.9)
        ax.vlines(500, 0, at500, lw=1, color=REFERENCE, linestyle=':')
        ax.scatter([500], [at500], s=55, color=REFERENCE, edgecolor='white', zorder=4)
        ax.annotate(f'{at500} in top 500', xy=(500, at500), xytext=(125, at500 + 57),
                    fontsize=10.3, weight='bold', color=REFERENCE,
                    arrowprops=dict(arrowstyle='-', lw=1, color=REFERENCE, shrinkB=5))
    axes[0].set_ylabel('Genes with the outcome', labelpad=8)
    fig.text(.045, .074, 'Dashed lines show expected counts under random ranking. Each gene counts at most once per panel.',
             color=GREY, size=9.7)
    fig.text(.955, .074, 'Data S10d–S10f', ha='right', size=9.7)
    return fig


def matched_plot(results):
    """Pair temporal and within-fold static estimates for the same interval."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 5.6))
    fig.subplots_adjust(left=.205, right=.967, bottom=.228, top=.665, wspace=.235)
    heading(fig, 'Performance across four evaluation intervals',
            'Matched models with 241 predictors    /    First reports among genes eligible at each cutoff')
    markers = [(TEMP, 'o', 'Temporal'), (STATIC, 's', 'Static, ranked within fold')]
    handles = [Line2D([], [], linestyle='', marker=m, color=c, markersize=7, label=l)
               for c, m, l in markers]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.034, .813),
               ncol=2, frameon=False, handletextpad=.2, columnspacing=1.4)
    metrics = [('AUROC', (.704, .83), [.72, .76, .80], '.3f'),
               ('Average precision', (.05, .15), [.06, .09, .12, .15], '.3f'),
               ('Discoveries in top 500', (31, 104), [40, 60, 80, 100], 'd')]
    for idx, (ax, (title, bounds, ticks, fmt)) in enumerate(zip(axes, metrics)):
        ax.set(xlim=bounds, ylim=(3.48, -.48))
        ax.set_title(title, fontsize=11.3, weight='bold', color=INK, pad=11)
        ax.set_xticks(ticks)
        ax.tick_params(axis='x', labelsize=9, pad=6)
        ax.grid(axis='x', color=GRID, linewidth=.8)
        ax.set_yticks(range(4), list(reproduce.MATCHED.values()) if idx == 0 else [''] * 4)
        ax.tick_params(axis='y', labelsize=10, pad=12, colors=INK)
        pairs = ([row[4:6] for row in results['S6d'] if row[1] == reproduce.METRICS[idx]]
                 if idx < 2 else [row[6:8] for row in results['S6e']])
        for j, pair in enumerate(pairs):
            ax.plot(pair, [j, j], color='#92A7B5', lw=1.8)
            for val, (color, marker, _) in zip(pair, markers):
                ax.scatter(val, j, marker=marker, color=color, s=53, zorder=3)
                left = val == min(pair)
                ax.annotate(format(val, fmt), (val, j), xytext=(-7 if left else 7, 0),
                            ha='right' if left else 'left', va='center', textcoords='offset points',
                            fontsize=9.3, weight='bold', color=color)
    fig.text(.045, .084, 'Each line connects estimates for the same candidates. Interval lengths and event rates differ.',
             color=GREY, size=9.7)
    fig.text(.955, .084, 'Data S6i–S6l', ha='right', size=9.7)
    return fig


def ablation_data(path):
    """Read the 18 matched use-alone and omission estimates from Data S7c."""
    import openpyxl
    filename = 'Data_S7_Importance.xlsx'
    with zipfile.ZipFile(path) as archive:
        names = [s for s in archive.namelist() if Path(s).name == filename]
        reproduce.require(len(names) == 1, f'Expected one {filename} in the supplement')
        wb = openpyxl.load_workbook(io.BytesIO(archive.read(names[0])), data_only=True, read_only=True)
    try:
        rows = wb['S7c'].iter_rows(values_only=True)
        keys = next(rows)
        values = {}
        for row in rows:
            r = dict(zip(keys, row))
            tag = (r['Design'], r['Predictor group'])
            if tag[0] in ('Baseline', 'Omit', 'Use alone'):
                reproduce.require(tag not in values and 0 <= r['AUROC'] <= 1, f'Invalid S7c row {tag}')
                values[tag] = r['AUROC']
    finally:
        wb.close()
    baseline = values['Baseline', 'All predictors']
    groups = [name for design, name in values if design == 'Use alone']
    reproduce.require(len(groups) == 18, 'Expected 18 predictor groups in S7c')
    estimates = [(name, values['Use alone', name], baseline - values['Omit', name]) for name in groups]
    return baseline, sorted(estimates, key=lambda r: -r[1])


def ablation_plot(baseline, rows):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 8.8))
    fig.subplots_adjust(left=.296, right=.957, top=.795, bottom=.16, wspace=.19)
    heading(fig, 'Performance for 18 predictor groups',
            f'Aug 2020–Dec 2026    /    Ablation ensemble    /    All 276 predictors together achieved an AUROC of {baseline:.3f}')
    left, right = axes
    for ax, title in zip(axes, ('AUROC using only this group', 'Decrease in AUROC after omission')):
        ax.set_title(title, fontsize=11.3, weight='bold', color=INK, pad=13)
        ax.set_ylim(len(rows) - .5, -.5)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows] if ax is left else [''] * len(rows))
        ax.tick_params(axis='y', labelsize=10, pad=10, colors=INK)
        ax.tick_params(axis='x', labelsize=9.5, pad=8)
        ax.grid(axis='x', color=GRID, linewidth=.7)
    left.set_xlim(.495, .732)
    left.set_xticks([.5, .55, .60, .65, .70])
    right.set_xlim(-.0047, .0126)
    right.set_xticks([-.004, 0, .004, .008, .012])
    right.axvline(0, color=INK, linewidth=.9)
    for j, (_, alone, change) in enumerate(rows):
        for ax, val, origin, color, fmt in ((left, alone, .5, REFERENCE, '.3f'),
                                            (right, change, 0, TEMP if change >= 0 else STATIC, '.4f')):
            ax.hlines(j, origin, val, lw=2.3, color=color, alpha=.65)
            ax.scatter(val, j, s=26, color=color, zorder=3)
            ax.annotate(format(val, fmt).replace('-', '−'), (val, j),
                        xytext=(6 if val >= 0 else -6, 0), ha='right' if val < 0 else 'left',
                        textcoords='offset points', color=color, fontsize=9.1, va='center')
    fig.text(.045, .064, 'A negative decrease means that AUROC rose after omitting the group. All estimates use the smaller ablation ensemble.',
             color=GREY, size=9.4)
    fig.text(.955, .064, 'Data S7c', ha='right', size=9.4)
    return fig


def save(fig, name, out):
    try:
        for ext in ('pdf', 'png'):
            dest = out / f'{name}.{ext}'
            with dest.open('xb') as stream:
                metadata = {'CreationDate': None} if ext == 'pdf' else None
                fig.savefig(stream, format=ext, dpi=300, metadata=metadata)
            print(f'Wrote {dest}')
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path, help='empty or new directory outside the repository')
    parser.add_argument('--supplement', type=Path, help='AJHG_Supplementary_Data.zip for the ablation chart')
    args = parser.parse_args()
    out = args.out.resolve()
    try:
        reproduce.require(not out.is_relative_to(ROOT), 'Choose a directory outside the repository')
        reproduce.require(not out.exists() or (out.is_dir() and not any(out.iterdir())),
                          'The output directory must be new or empty')
        files = reproduce.read_files()
        results = reproduce.calculate(files)
        reproduce.verify(results, json.loads(files['expected.json']))
        ablation = ablation_data(args.supplement) if args.supplement else None
        out.mkdir(parents=True, exist_ok=True)
        with plt.rc_context(STYLE):
            save(reference_plot(files, results), 'reference_discoveries', out)
            save(matched_plot(results), 'matched_performance', out)
            if ablation:
                save(ablation_plot(*ablation), 'predictor_ablation', out)
    except (OSError, ValueError, TypeError, KeyError, ImportError, EOFError, zipfile.BadZipFile,
            StopIteration) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
