"""Error breakdown of every variant against the main model A, as figures: one page per dataset and horizon.

Same numbers as compare_errors.py, drawn instead of printed. No model is run: it reads the saved
results/<setting>/pred.npy and true.npy of each run (test-set order) and the look-back windows of the test split.
Errors are in the normalized scale, as in the reported metrics.

Each page has three full-width panels, one below the other:
  1. MSE per variable
  2. MSE per quarter of the forecast horizon (early to late steps)
  3. MSE per quintile of the level shift |mean(target) - mean(look-back)| of the test windows; under each quintile
     the mean signed error (pred - true) of each run, to see a systematic lag
Variants whose results folder is missing are skipped; a page needs A and at least one variant.

Usage (on the server, where results/ and the data are):
  python scripts/paper/plot_error_breakdown.py
  python scripts/paper/plot_error_breakdown.py --data ETTh1 --pred_lens 96 720 --out cmp_etth1.pdf
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ETT_COLS = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']
# tag, results-folder suffix after the main setting name, label; colours: validated categorical slots 1-4 in order
VARIANTS = [('A', '', 'A: decomposition (main)'),
            ('B', '_nodecomp', 'B: no decomposition'),
            ('C1', '_lintrend_nodecomp', 'C1: no decomp. + linear trend'),
            ('C2', '_lintrend_nodecomp_zinit', 'C2: C1, zero-init trend')]
COLORS = {'A': '#257de0', 'B': '#f47230', 'C1': '#00b894', 'C2': '#f2a600'}
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'


def mse(p, t, axis=None):
    return ((p - t) ** 2).mean(axis=axis)


def breakdown(preds, true, x):
    """Per-run numbers for the three panels. preds: {tag: [n, H, V]}, true: [n, H, V], x: look-back [n, L, V]."""
    n, H, V = true.shape
    shift = np.abs(true.mean(axis=1) - x.mean(axis=1)).mean(axis=1)  # per window, averaged over variables
    edges = np.quantile(shift, [0, .2, .4, .6, .8, 1])
    bins = np.clip(np.searchsorted(edges, shift, side='right') - 1, 0, 4)
    quarters = [slice(q * H // 4, (q + 1) * H // 4) for q in range(4)]
    out = {}
    for k, p in preds.items():
        out[k] = {'overall': mse(p, true),
                  'var': mse(p, true, axis=(0, 1)),
                  'quarter': np.array([mse(p[:, s], true[:, s]) for s in quarters]),
                  'quint': np.array([mse(p[bins == b], true[bins == b]) for b in range(5)]),
                  'bias': np.array([(p[bins == b] - true[bins == b]).mean() for b in range(5)])}
    q_labels = [f'steps {s.start + 1}-{s.stop}' for s in quarters]
    b_labels = [f'Q{b + 1} ({edges[b]:.2f}-{edges[b + 1]:.2f})' for b in range(5)]
    return out, q_labels, b_labels


def bars(ax, groups, values, tags, ylabel):
    """Grouped bars: one group per x label, one bar per run, 2px gap between neighbouring bars."""
    k = len(tags)
    width = 0.8 / k
    xs = np.arange(len(groups))
    for i, t in enumerate(tags):
        pos = xs + (i - (k - 1) / 2) * width
        ax.bar(pos, values[t], width=width * 0.92, color=COLORS[t], label=t, zorder=2)
        if t != 'A':  # the gaps are a few %, too small to read off bar heights: write them above the variant bars
            for xp, v, a in zip(pos, values[t], values['A']):
                ax.text(xp, v, f'{(v - a) / a * 100:+.1f}%', ha='center', va='bottom', fontsize=7, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', color=GRID, lw=0.5, zorder=0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_xlim(-0.5, len(groups) - 0.5)


def draw_page(pdf, data, H, n, res, q_labels, b_labels, cols, notes):
    import matplotlib.pyplot as plt
    tags = [t for t, _, _ in VARIANTS if t in res]
    labels = {t: lab for t, _, lab in VARIANTS}
    fig, axes = plt.subplots(3, 1, figsize=(11, 12))
    a = res['A']['overall']
    summary = '   '.join(f'{t} {res[t]["overall"]:.4f}' + ('' if t == 'A' else f' ({(res[t]["overall"] - a) / a * 100:+.1f}%)')
                         for t in tags)
    fig.suptitle(f'{data}, H = {H}   ({n} test windows)\nOverall MSE: {summary}', color=INK, fontsize=12, y=0.995)

    if len(cols) > 12:  # many variables: the 12 where the first variant loses most to A
        order = np.argsort(-(res[tags[1]]['var'] - res['A']['var']))[:12]
        title1 = f'1. MSE per variable (12 of {len(cols)}, where {tags[1]} loses most)'
    else:
        order = np.arange(len(cols))
        title1 = '1. MSE per variable'
    bars(axes[0], [cols[v] for v in order], {t: res[t]['var'][order] for t in tags}, tags, 'MSE')
    axes[0].set_title(title1, loc='left', color=INK)

    bars(axes[1], q_labels, {t: res[t]['quarter'] for t in tags}, tags, 'MSE')
    axes[1].set_title('2. MSE per quarter of the forecast horizon', loc='left', color=INK)

    bias_rows = ['\n'.join([lab] + [f'{t} bias {res[t]["bias"][b]:+.3f}' for t in tags])
                 for b, lab in enumerate(b_labels)]
    bars(axes[2], bias_rows, {t: res[t]['quint'] for t in tags}, tags, 'MSE')
    axes[2].set_title('3. MSE per quintile of level shift |mean(target) - mean(look-back)|   '
                      '(bias = mean signed error, pred - true)', loc='left', color=INK)

    for ax in axes:
        ax.tick_params(axis='x', labelsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[t]) for t in tags]
    fig.legend(handles, [labels[t] for t in tags], loc='upper center', ncol=len(tags), frameon=False,
               bbox_to_anchor=(0.5, 0.955))
    if notes:
        fig.text(0.01, 0.005, '  '.join(notes), color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.015, 1, 0.94), h_pad=2.5)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    from plot_forecasts import SCRIPTS, paper_args, check_against_wandb
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', nargs='+', default=['ETTh1', 'ETTm2'], choices=sorted(SCRIPTS))
    p.add_argument('--pred_lens', type=int, nargs='+', default=[96, 192, 336, 720])
    p.add_argument('--results', default=os.path.join(ROOT, 'results'))
    p.add_argument('--out', default=os.path.join(ROOT, 'docs', 'experiments', 'error_breakdown.pdf'))
    p.add_argument('--no_check', action='store_true', help='skip the W&B check of the main run A')
    opts = p.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'pdf.fonttype': 42})
    import run
    from data.data_provider import data_provider

    os.makedirs(os.path.dirname(os.path.abspath(opts.out)), exist_ok=True)
    pages = 0
    with PdfPages(opts.out) as pdf:
        for data in opts.data:
            for H in opts.pred_lens:
                args = paper_args(data, H)
                base = run.get_settings(args)
                dirs = {t: os.path.join(opts.results, base + suf) for t, suf, _ in VARIANTS}
                found = [t for t in dirs if all(os.path.isfile(os.path.join(dirs[t], f))
                                                for f in ('pred.npy', 'true.npy'))]
                if 'A' not in found or len(found) < 2:
                    print(f'skip {data} H={H}: found {found or "no runs"}')
                    continue
                notes = []
                if not opts.no_check:
                    try:
                        check_against_wandb(args, dirs['A'])
                    except SystemExit as e:  # A is another run: comparing with it would mislead, so no page
                        print(f'skip {data} H={H}: A is not the main-table run ({e})')
                        continue
                true = np.load(os.path.join(dirs['A'], 'true.npy'))
                preds = {}
                for t in found:
                    pt, tt = np.load(os.path.join(dirs[t], 'pred.npy')), np.load(os.path.join(dirs[t], 'true.npy'))
                    if tt.shape != true.shape or not np.allclose(tt, true, atol=1e-5):
                        print(f'WARNING {data} H={H}: {t} has other test targets than A, left out')
                        continue
                    preds[t] = pt
                if len(preds) < 2:
                    continue
                cwd = os.getcwd()
                os.chdir(ROOT)
                try:
                    test_data, _ = data_provider(args, 'test')
                finally:
                    os.chdir(cwd)
                n, _, V = true.shape
                x = np.stack([np.asarray(test_data[i][0]) for i in range(n)])
                if not np.allclose(np.asarray(test_data[n // 2][1])[-H:], true[n // 2], atol=1e-5):
                    raise SystemExit(f'{data} H={H}: saved targets do not match the test set order')
                res, q_labels, b_labels = breakdown(preds, true, x)
                cols = ETT_COLS if data.startswith('ETT') and V == 7 else [f'var {v}' for v in range(V)]
                draw_page(pdf, data, H, n, res, q_labels, b_labels, cols, notes)
                pages += 1
                print(f'page {pages}: {data} H={H}, runs {list(preds)}')
    print(f'wrote {opts.out} ({pages} pages)')


if __name__ == '__main__':
    main()
