"""Writes the parameter-sensitivity table (LaTeX) from the runs of scripts/sensitivity/run.sh logged to W&B.

One block of rows per setting (local window w, stride r, width D); each cell is the MSE/MAE at H=720. The value of
the main model is not rerun: its cell is the main-table run (same filter as make_main_table.py) and is marked with
a dagger. A missing run shows [X]. The best value per column within a block is bold.

Usage: python scripts/paper/make_sensitivity_table.py
"""
import argparse
import os
import sys

import wandb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_main_table import our_results, ENTITY_PROJECT, BASE_URL  # noqa: E402
from make_ablation_table import write_into  # noqa: E402

H = 720
DATASETS = [('ETTh1', 'ETTh1'), ('Weather', 'Weather')]
# value of the main model per dataset, as in scripts/sensitivity/run.sh
MAIN = {'ETTh1': {'w': 3, 'r': 7, 'D': 8}, 'Weather': {'w': 3, 'r': 3, 'D': 8}}
PARAMS = [('w', 'Local window $w$', [1, 3, 5, 7]),
          ('r', 'Stride $r$', [1, 2, 3, 5, 7]),
          ('D', 'Width $D$', [4, 8, 16])]


def collect():
    api = wandb.Api(overrides={'base_url': BASE_URL})
    latest = {}
    for r in api.runs(ENTITY_PROJECT, filters={'state': 'finished', 'config.run_type': 'ablation'}):
        c, s = r.config, r.summary._json_dict
        des = c.get('des') or ''
        if not des.startswith('sens_') or c.get('ffn') != 'factorized' or c.get('pred_len') != H or 'MSE' not in s:
            continue
        p, v = des[5], int(des[6:])
        key = (c['data'], p, v)
        if key not in latest or r.created_at > latest[key][0]:
            latest[key] = (r.created_at, float(s['MSE']), float(s['MAE']))
    res = {k: v[1:] for k, v in latest.items()}
    main, _ = our_results(96, 'factorized')
    for data, _ in DATASETS:
        if (data, H) in main:
            for p, v in MAIN[data].items():
                res[(data, p, v)] = tuple(main[(data, H)])
    return res


def make_table(res):
    lines = [
        r'\begin{table}[!htb]',
        r'\centering',
        r'\caption{Parameter sensitivity at horizon $H=720$ with look-back window $L=96$. Each block changes one '
        r'setting of the full model and keeps the others as in the main results; $\dagger$ marks the value used in the '
        r'main results. Values of $w$ and $r$ that the main model does not use on a dataset are run only for this table. '
        r'The best result in each block is in \textbf{bold}.}',
        r'\label{tab:sensitivity}',
        r'\small',
        r'\setlength{\tabcolsep}{3pt}',
        r'\begin{tabular}{ll|' + '|'.join(['cc'] * len(DATASETS)) + '}',
        r'\toprule',
        r'\multirow{2}{*}{Setting} & \multirow{2}{*}{Value} & '
        + ' & '.join(r'\multicolumn{2}{c' + ('|' if i < len(DATASETS) - 1 else '') + '}{' + n + '}'
                     for i, (_, n) in enumerate(DATASETS)) + r' \\',
        r' & & ' + ' & '.join(['MSE & MAE'] * len(DATASETS)) + r' \\',
    ]
    for p, label, values in PARAMS:
        lines.append(r'\midrule')
        best = {}
        for data, _ in DATASETS:
            for i in (0, 1):
                vals = [round(res[(data, p, v)][i], 3) for v in values if (data, p, v) in res]
                best[(data, i)] = min(vals) if vals else None
        for j, v in enumerate(values):
            cells = []
            for data, _ in DATASETS:
                got = res.get((data, p, v))
                for i in (0, 1):
                    if got is None:
                        cells.append('[X]' if v in run_values(data, p) else '--')
                        continue
                    t = f'{got[i]:.3f}'
                    if round(got[i], 3) == best[(data, i)]:
                        t = r'\textbf{' + t + '}'
                    if MAIN[data][p] == v:
                        t += r'$^\dagger$'
                    cells.append(t)
            head = (r'\multirow{' + str(len(values)) + '}{*}{' + label + '}') if j == 0 else ''
            lines.append(f'{head} & {v} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def run_values(data, p):
    """Values that have a run for this dataset: the grid of scripts/sensitivity/run.sh plus the main value."""
    grid = {'w': [1, 3, 5, 7], 'r': [1, 2, 3, 5], 'D': [4, 8, 16]}[p]
    return set(grid) | {MAIN[data][p]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--paper', default='docs/paper/experiments.tex', help='file whose table block is replaced')
    args = p.parse_args()
    res = collect()
    for data, _ in DATASETS:
        for prm, _, values in PARAMS:
            for v in sorted(run_values(data, prm)):
                if (data, prm, v) not in res:
                    print(f'{data} {prm}={v}: no finished run')
    write_into(args.paper, 'sensitivity', make_table(res))
    print(f'updated {args.paper}')


if __name__ == '__main__':
    main()
