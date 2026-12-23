"""Where does a variant lose to the main model? Error breakdown of two runs on the same test windows.

No model is run: testing saved results/<setting>/pred.npy and true.npy of every run, in test-set order, and the
look-back windows are read from the test split. Errors are in the normalized scale, as in the reported metrics.

Breakdowns (MSE of the main run A and the variant B, and B - A):
  1. per variable
  2. per quarter of the forecast horizon (early to late forecast steps)
  3. per quintile of the level shift |mean(target) - mean(look-back)| of each window: do we lose on windows where the
     series moves away from its recent level (trend), or everywhere?
  4. the same windows: mean signed error (pred - true), to see a systematic lag

Usage (on the server, where results/ and the data are):
  python scripts/paper/compare_errors.py --data ETTh1 --pred_len 720 --des nodecomp
  python scripts/paper/compare_errors.py --data ETTm2 --pred_len 336 --des nodecomp
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_forecasts import SCRIPTS, paper_args, check_against_wandb  # noqa: E402

ETT_COLS = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']


def mse(p, t, axis=None):
    return ((p - t) ** 2).mean(axis=axis)


def row(name, a, b):
    return f'{name:<22}{a:>9.4f}{b:>9.4f}{b - a:>+9.4f}{(b - a) / a * 100:>+8.1f}%'


def head(title):
    print(f'\n{title}\n{"":<22}{"A":>9}{"B":>9}{"B - A":>9}{"rel":>9}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True, choices=sorted(SCRIPTS))
    p.add_argument('--pred_len', type=int, default=96)
    p.add_argument('--des', required=True, help='des tag of the variant run B, e.g. nodecomp')
    p.add_argument('--results', default=os.path.join(ROOT, 'results'))
    p.add_argument('--no_check', action='store_true', help='skip the W&B check of the main run')
    opts = p.parse_args()

    import run
    from data.data_provider import data_provider
    args = paper_args(opts.data, opts.pred_len)
    setting_a = run.get_settings(args)
    dirs = {'A': os.path.join(opts.results, setting_a), 'B': os.path.join(opts.results, f'{setting_a}_{opts.des}')}
    for k, d in dirs.items():
        if not os.path.isdir(d):
            raise SystemExit(f'no results folder for {k}: {d}')
    if not opts.no_check:
        check_against_wandb(args, dirs['A'])
    pa, ta = np.load(os.path.join(dirs['A'], 'pred.npy')), np.load(os.path.join(dirs['A'], 'true.npy'))
    pb, tb = np.load(os.path.join(dirs['B'], 'pred.npy')), np.load(os.path.join(dirs['B'], 'true.npy'))
    if ta.shape != tb.shape or not np.allclose(ta, tb, atol=1e-5):
        raise SystemExit('A and B targets differ: not the same test windows')

    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        test_data, _ = data_provider(args, 'test')
    finally:
        os.chdir(cwd)
    n, H, V = ta.shape
    x = np.stack([np.asarray(test_data[i][0]) for i in range(n)])  # look-back windows [n, L, V]
    if not np.allclose(np.asarray(test_data[n // 2][1])[-H:], ta[n // 2], atol=1e-5):
        raise SystemExit('saved targets do not match the test set order')

    print(f'{opts.data} H={H}: A = {setting_a}\n{"":>{len(opts.data) + 6}}B = ..._{opts.des}   ({n} windows)')
    head('Overall')
    print(row('MSE', mse(pa, ta), mse(pb, ta)))

    head('1. Per variable')
    cols = ETT_COLS if opts.data.startswith('ETT') and V == 7 else [f'var {v}' for v in range(V)]
    ea, eb = mse(pa, ta, axis=(0, 1)), mse(pb, ta, axis=(0, 1))
    order = np.argsort(-(eb - ea))
    for v in order[:min(V, 12)]:
        print(row(cols[v], ea[v], eb[v]))
    if V > 12:
        print(f'... {V - 12} more; B worse on {(eb > ea).sum()} of {V} variables')

    head('2. Per quarter of the horizon')
    for q in range(4):
        s = slice(q * H // 4, (q + 1) * H // 4)
        print(row(f'steps {s.start + 1}-{s.stop}', mse(pa[:, s], ta[:, s]), mse(pb[:, s], ta[:, s])))

    shift = np.abs(ta.mean(axis=1) - x.mean(axis=1)).mean(axis=1)  # per window, averaged over variables
    edges = np.quantile(shift, [0, .2, .4, .6, .8, 1])
    bins = np.clip(np.searchsorted(edges, shift, side='right') - 1, 0, 4)
    head('3. Per quintile of level shift |mean(target) - mean(look-back)|')
    for b in range(5):
        m = bins == b
        print(row(f'Q{b + 1} ({edges[b]:.2f}-{edges[b + 1]:.2f})', mse(pa[m], ta[m]), mse(pb[m], ta[m])))
    print('\n4. Mean signed error (pred - true) per level-shift quintile')
    print(f'{"":<22}{"A":>9}{"B":>9}')
    for b in range(5):
        m = bins == b
        print(f'{"Q" + str(b + 1):<22}{(pa[m] - ta[m]).mean():>+9.4f}{(pb[m] - ta[m]).mean():>+9.4f}')
    share = [(mse(pb[bins == b], ta[bins == b]) - mse(pa[bins == b], ta[bins == b])) * (bins == b).sum()
             for b in range(5)]
    tot = sum(share)
    if tot > 0:
        print('\nShare of the total MSE gap from each quintile: '
              + '  '.join(f'Q{b + 1} {s / tot * 100:.0f}%' for b, s in enumerate(share)))


if __name__ == '__main__':
    main()
