"""Forecast curves of every variant on the same test windows: one page per dataset and horizon, in one PDF.

Each page has three full-width panels, one below the other, one per test window: the look-back and the ground truth
(one dark line) and the forecast of each run (A main, B no decomposition, C1 / C2 linear trend). No model is run: it
reads results/<setting>/pred.npy of each run (memory-mapped, only the plotted windows are read) and the look-back
windows of the test split. Values are in the normalized scale, as in the reported metrics.

Windows are spread over the test set (20%, 50%, 80%) unless given, so they are not picked to favour any run.
A is drawn only if its results folder still holds the main-table run (W&B check); otherwise the page says so.

Usage (on the server, where results/ and the data are):
  python -u scripts/paper/plot_variant_forecasts.py
  python -u scripts/paper/plot_variant_forecasts.py --data ETTh1 --pred_lens 96 720 --windows 500 1500 2500
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ETT_COLS = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']
VARIANTS = [('A', '', 'A: decomposition (main)'),
            ('B', '_nodecomp', 'B: no decomposition'),
            ('C1', '_lintrend_nodecomp', 'C1: no decomp. + linear trend'),
            ('C2', '_lintrend_nodecomp_zinit', 'C2: C1, zero-init trend')]
COLORS = {'A': '#257de0', 'B': '#f47230', 'C1': '#00b894', 'C2': '#f2a600'}  # validated categorical slots 1-4
TRUTH, MUTED, GRID = '#191919', '#666666', '#e6e6e6'


def main():
    from plot_forecasts import SCRIPTS, paper_args, check_against_wandb
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', nargs='+', default=['ETTh1', 'ETTm2'], choices=sorted(SCRIPTS))
    p.add_argument('--pred_lens', type=int, nargs='+', default=[96, 192, 336, 720])
    p.add_argument('--windows', type=int, nargs='*', help='test-window indices (default: 20%%, 50%%, 80%% of the test set)')
    p.add_argument('--variate', type=int, default=-1, help='column to plot; -1 is the last one (the target, e.g. OT)')
    p.add_argument('--results', default=os.path.join(ROOT, 'results'))
    p.add_argument('--out', default=os.path.join(ROOT, 'docs', 'experiments', 'variant_forecasts.pdf'))
    p.add_argument('--no_check', action='store_true', help='skip the W&B check of the main run A')
    opts = p.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
                         'pdf.fonttype': 42})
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
                notes = []
                if 'A' not in found:
                    notes.append('A not shown: its saved predictions are missing.')
                elif not opts.no_check:
                    try:
                        check_against_wandb(args, dirs['A'])
                    except SystemExit as e:
                        print(f'{data} H={H}: A left out ({e})')
                        found.remove('A')
                        notes.append('A not shown: its results folder holds another run, not the main-table one.')
                if not found:
                    print(f'skip {data} H={H}: no runs with saved predictions')
                    continue
                true = np.load(os.path.join(dirs[found[0]], 'true.npy'), mmap_mode='r')
                preds = {t: np.load(os.path.join(dirs[t], 'pred.npy'), mmap_mode='r') for t in found}
                n = len(true)
                windows = opts.windows or [int(n * f) for f in (0.2, 0.5, 0.8)]
                cwd = os.getcwd()
                os.chdir(ROOT)
                try:
                    test_data, _ = data_provider(args, 'test')
                finally:
                    os.chdir(cwd)
                v = opts.variate
                V = true.shape[2]
                name = (ETT_COLS[v] if data.startswith('ETT') and V == 7 else f'variable {v % V}')
                L = args.seq_len
                fig, axes = plt.subplots(len(windows), 1, figsize=(11, 3.6 * len(windows)))
                axes = np.atleast_1d(axes)
                for ax, i in zip(axes, windows):
                    if not 0 <= i < n:
                        raise SystemExit(f'window {i} outside the {n} test windows of {data} H={H}')
                    y = np.asarray(true[i])
                    if not np.allclose(np.asarray(test_data[i][1])[-H:], y, atol=1e-5):
                        raise SystemExit(f'{data} H={H}: saved targets of window {i} do not match the test set')
                    for t in found[1:]:
                        if not np.allclose(np.load(os.path.join(dirs[t], 'true.npy'), mmap_mode='r')[i], y, atol=1e-5):
                            raise SystemExit(f'{data} H={H}: {t} has other test targets than {found[0]}')
                    hist = np.asarray(test_data[i][0])[:, v]
                    t_hist, t_fut = np.arange(-L + 1, 1), np.arange(1, H + 1)
                    ax.plot(np.r_[t_hist, t_fut], np.r_[hist, y[:, v]], color=TRUTH, lw=1.2, label='Ground truth')
                    errs = []
                    for t in found:
                        pr = np.asarray(preds[t][i])
                        ax.plot(np.r_[0, t_fut], np.r_[hist[-1], pr[:, v]], color=COLORS[t], lw=1.4, label=t)
                        errs.append(f'{t} {((pr - y) ** 2).mean():.3f}')
                    ax.axvline(0.5, color=MUTED, lw=0.7, ls=(0, (3, 2)))
                    ax.grid(axis='y', color=GRID, lw=0.5)
                    ax.set_axisbelow(True)
                    for s in ('top', 'right'):
                        ax.spines[s].set_visible(False)
                    ax.margins(x=0)
                    ax.set_title(f'Test window {i}    MSE of this window (all variables): ' + '   '.join(errs),
                                 loc='left', color=TRUTH, fontsize=9)
                    ax.set_ylabel(f'{name} (normalized)')
                axes[-1].set_xlabel('Time step (0 = forecast start; left of it is the look-back)')
                labels = {t: lab for t, _, lab in VARIANTS}
                handles = [plt.Line2D([], [], color=TRUTH, lw=1.2)] + \
                          [plt.Line2D([], [], color=COLORS[t], lw=1.4) for t in found]
                fig.legend(handles, ['Ground truth'] + [labels[t] for t in found], loc='upper center',
                           ncol=len(found) + 1, frameon=False, bbox_to_anchor=(0.5, 0.965))
                fig.suptitle(f'{data}, H = {H}, variable {name}', color=TRUTH, fontsize=12, y=0.995)
                if notes:
                    fig.text(0.01, 0.005, '  '.join(notes), color=MUTED, fontsize=8)
                fig.tight_layout(rect=(0, 0.015, 1, 0.95), h_pad=2)
                pdf.savefig(fig)
                plt.close(fig)
                pages += 1
                print(f'page {pages}: {data} H={H}, runs {found}, windows {windows}')
    print(f'wrote {opts.out} ({pages} pages)')


if __name__ == '__main__':
    main()
