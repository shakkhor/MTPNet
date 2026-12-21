"""Forecast showcases (iTransformer/TimeMixer-style): ground truth and our forecast on a few test windows.

No model is run. Testing already saved the forecasts of every run in results/<setting>/pred.npy and true.npy, in
the order of the test set; the look-back windows are read from the test split of the dataset.

The setting name does not hold the learning rate or the loss, so a later trial with the same name overwrites the
folder. The script therefore checks that results/<setting>/metrics.npy matches the MSE of the run in the main table
(W&B) and stops if it does not; then the paper run has to be tested again from its checkpoint.

Usage (on the server, where results/ and the data are):
  python scripts/paper/plot_forecasts.py --data ETTm2 --pred_len 96
  python scripts/paper/plot_forecasts.py --data Electricity --pred_len 96 --windows 100 900 2000 --variate -1
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import efficiency as eff  # noqa: E402  (reads a dataset's settings from its scripts/exp script)

# validated categorical pair (dataviz palette slots 1 and 2); orange is below 3:1 on white, so a legend is shown
TRUTH, FORECAST, INK, MUTED = '#257de0', '#f47230', '#191919', '#666666'
SCRIPTS = {'ETTh1': 'ETTh1.sh', 'ETTh2': 'ETTh2.sh', 'ETTm1': 'ETTm1.sh', 'ETTm2': 'ETTm2.sh', 'Weather': 'Weather.sh',
           'Electricity': 'Electricity.sh', 'Traffic': 'Traffic.sh', 'Exchange': 'Exchange.sh', 'ILI': 'ILI.sh'}


def paper_args(data, pred_len):
    """run.py args of the paper run of this dataset and horizon."""
    env = dict(eff.OUR_ENV, loss=eff.OUR_LOSS.get(data, eff.OUR_ENV['loss']), pred_lens=str(pred_len), seeds='2023')
    argv = eff.argv_for_horizon(eff.captured_commands(os.path.join(ROOT, 'scripts', 'exp', SCRIPTS[data]), ROOT, env),
                                pred_len)
    if argv is None:
        raise SystemExit(f'no pred_len {pred_len} command in scripts/exp/{SCRIPTS[data]}')
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        return eff.parsed_args('run.py', argv, "parser = argparse.ArgumentParser", "print('Args in experiment:')")
    finally:
        os.chdir(cwd)


def check_against_wandb(args, folder):
    from make_main_table import our_results
    main, ids = our_results(96, 'factorized')
    key = (args.data, args.pred_len)
    if key not in main:
        raise SystemExit(f'no main-table run for {key} in W&B')
    mse = float(np.load(os.path.join(folder, 'metrics.npy'))[1])
    if abs(mse - main[key][0]) > 1e-4:
        raise SystemExit(f'{folder} holds MSE {mse:.4f}, but the main-table run {ids[key]} has {main[key][0]:.4f}: '
                         f'the folder was overwritten by another run with the same setting name')
    print(f'results match the main-table run {ids[key]} (MSE {mse:.4f})')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True, choices=sorted(SCRIPTS))
    p.add_argument('--pred_len', type=int, default=96)
    p.add_argument('--windows', type=int, nargs='*', help='test-window indices (default: three spread over the test set)')
    p.add_argument('--variate', type=int, default=-1, help='column to plot; -1 is the last one (the target, e.g. OT)')
    p.add_argument('--results', default=os.path.join(ROOT, 'results'), help='folder with results/<setting>/')
    p.add_argument('--out', help='output file (default docs/paper/figures/showcase_<data>_<H>.pdf)')
    p.add_argument('--no_check', action='store_true', help='skip the W&B check (only for testing the script)')
    opts = p.parse_args()

    import run
    from data.data_provider import data_provider
    args = paper_args(opts.data, opts.pred_len)
    setting = run.get_settings(args)
    folder = os.path.join(opts.results, setting)
    if not os.path.isdir(folder):
        raise SystemExit(f'no results folder {folder}')
    if not opts.no_check:
        check_against_wandb(args, folder)
    preds, trues = np.load(os.path.join(folder, 'pred.npy')), np.load(os.path.join(folder, 'true.npy'))

    cwd = os.getcwd()
    os.chdir(ROOT)  # root_path in the args is relative to the repo
    try:
        test_data, _ = data_provider(args, 'test')
    finally:
        os.chdir(cwd)
    n = len(preds)
    windows = opts.windows or [int(n * f) for f in (0.2, 0.5, 0.8)]
    for i in windows:
        if not 0 <= i < n:
            raise SystemExit(f'window {i} outside the {n} saved test windows')
        # the saved true values must be the targets of this test window, else the order is not the dataset order
        if not np.allclose(test_data[i][1][-opts.pred_len:], trues[i], atol=1e-5):
            raise SystemExit(f'saved targets of window {i} do not match the test set')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'pdf.fonttype': 42})
    L, H, v = args.seq_len, opts.pred_len, opts.variate
    fig, axes = plt.subplots(1, len(windows), figsize=(2.4 * len(windows), 1.9), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, i in zip(axes, windows):
        hist = np.asarray(test_data[i][0])[:, v]
        t_hist, t_fut = np.arange(-L + 1, 1), np.arange(1, H + 1)
        # ground truth is one series: history and future joined
        ax.plot(np.r_[t_hist, t_fut], np.r_[hist, trues[i][:, v]], color=TRUTH, lw=1.1, label='Ground truth')
        ax.plot(np.r_[0, t_fut], np.r_[hist[-1], preds[i][:, v]], color=FORECAST, lw=1.1, label='Ours')
        ax.axvline(0.5, color=MUTED, lw=0.6, ls=(0, (3, 2)))
        ax.grid(axis='y', color='#e6e6e6', lw=0.5)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_xlabel('Time step (0 = forecast start)')
        ax.set_title(f'Test window {i}', color=INK, fontsize=8)
        ax.margins(x=0)
    axes[0].set_ylabel('Normalized value')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = opts.out or os.path.join(ROOT, 'docs', 'paper', 'figures', f'showcase_{opts.data}_{H}.pdf')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    fig.savefig(os.path.splitext(out)[0] + '.png', dpi=200, bbox_inches='tight')
    print(f'wrote {out} (windows {windows}, variate {v}, setting {setting})')


if __name__ == '__main__':
    main()
