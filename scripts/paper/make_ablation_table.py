"""Writes the two ablation tables (LaTeX) from the runs logged to W&B, Dozerformer-style: one part of the full
model is changed at a time (scripts/ablation/run.sh).

  tab:ablation_components  full model, without the Variate Mixer, a single scale (smallest / largest patch)
  tab:ablation_attention   Dozer pattern, local part only, strided part only, full attention

The full-model row is the main-table run of each dataset (same filter as make_main_table.py). Each cell is the
MSE/MAE averaged over the four horizons; a cell is filled only when all four have finished, otherwise [X].
The best value per column is bold.

Usage: python scripts/paper/make_ablation_table.py
"""
import argparse
import os
import re
import sys

import wandb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_main_table import our_results, ENTITY_PROJECT, BASE_URL  # noqa: E402

DATASETS = [('ETTh1', 'ETTh1'), ('ETTm1', 'ETTm1'), ('Weather', 'Weather'), ('electricity', 'Electricity')]
HORIZONS = [96, 192, 336, 720]
# single-scale patch sizes, as in scripts/ablation/run.sh
P_MIN = {'ETTh1': 24, 'ETTm1': 12, 'Weather': 12, 'electricity': 58}
P_MAX = {'ETTh1': 96, 'ETTm1': 16, 'Weather': 96, 'electricity': 96}
FULL = 'FULL'  # the main-table run

TABLES = {
    'ablation_components': (
        'Ablation of the components of our model. Each row changes one part of the full model; all other settings '
        'are those of the main results. Single scale keeps one patch size of the pyramid (the smallest or the largest '
        'of each dataset). Results are MSE and MAE averaged over the horizons $H \\in \\{96, 192, 336, 720\\}$ with '
        'look-back window $L=96$. The best results are in \\textbf{bold}.',
        [(FULL, r'\modelname'), ('noVM', r'w/o Variate Mixer'),
         ('single_min', r'Single scale (smallest $P_h$)'), ('single_max', r'Single scale (largest $P_h$)')]),
    'ablation_attention': (
        'Attention pattern inside each scale. Local only and strided only keep one part of the pattern of '
        'Eq.~\\eqref{eq:dozer-mask}; full attention gives every pair a content-dependent score. Results are MSE and '
        'MAE averaged over the horizons $H \\in \\{96, 192, 336, 720\\}$ with look-back window $L=96$. The best results '
        'are in \\textbf{bold}.',
        [(FULL, r'Dozer (ours)'), ('local', r'Local only'), ('stride', r'Strided only'), ('full', r'Full attention')]),
}


def collect():
    names = {n for _, rows in TABLES.values() for n, _ in rows if n != FULL}
    api = wandb.Api(overrides={'base_url': BASE_URL})
    latest = {}
    for r in api.runs(ENTITY_PROJECT, filters={'state': 'finished', 'config.run_type': 'ablation'}):
        c, s = r.config, r.summary._json_dict
        if c.get('des') not in names or c.get('ffn') != 'factorized' or 'MSE' not in s:
            continue
        key = (c['des'], c['data'], int(c['pred_len']))
        if key not in latest or r.created_at > latest[key][0]:
            latest[key] = (r.created_at, float(s['MSE']), float(s['MAE']))
    main, _ = our_results(96, 'factorized')
    for (data, h), v in main.items():
        latest[(FULL, data, h)] = (None,) + tuple(v)
    avg = {}
    for name in names | {FULL}:
        for data, _ in DATASETS:
            got = [latest.get((name, data, h)) for h in HORIZONS]
            if None not in got:
                avg[(name, data)] = tuple(sum(g[i] for g in got) / len(got) for i in (1, 2))
    return avg


def fmt(v, best):
    if v is None:
        return '[X]'
    t = f'{v:.3f}'
    return r'\textbf{' + t + '}' if round(v, 3) == best else t


def make_table(key, avg):
    caption, rows = TABLES[key]
    best = {}
    for data, _ in DATASETS:
        for i in (0, 1):
            vals = [round(avg[(n, data)][i], 3) for n, _ in rows if (n, data) in avg]
            best[(data, i)] = min(vals) if vals else None
    lines = [
        r'\begin{table}[!htb]',
        r'\centering',
        r'\caption{' + caption + '}',
        r'\label{tab:' + key + '}',
        r'\small',
        r'\setlength{\tabcolsep}{3pt}',
        r'\begin{tabular}{l|' + '|'.join(['cc'] * len(DATASETS)) + '}',
        r'\toprule',
        r'\multirow{2}{*}{Variant} & '
        + ' & '.join(r'\multicolumn{2}{c' + ('|' if i < len(DATASETS) - 1 else '') + '}{' + n + '}'
                     for i, (_, n) in enumerate(DATASETS)) + r' \\',
        r' & ' + ' & '.join(['MSE & MAE'] * len(DATASETS)) + r' \\',
        r'\midrule',
    ]
    for name, label in rows:
        cells = []
        for data, _ in DATASETS:
            v = avg.get((name, data))
            cells += [fmt(v[0] if v else None, best[(data, 0)]), fmt(v[1] if v else None, best[(data, 1)])]
        lines.append(f'{label} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def write_into(path, name, table):
    """Replace the block between '% BEGIN <name>' and '% END <name>' in the paper file with the new table."""
    s = open(path).read()
    m = re.search(r'(% BEGIN ' + name + r'[^\n]*\n).*?(\n% END ' + name + r')', s, flags=re.S)
    if not m:
        raise SystemExit(f'{path}: no "% BEGIN {name}" ... "% END {name}" block')
    s = s[:m.start()] + m.group(1) + table.rstrip('\n') + m.group(2) + s[m.end():]
    with open(path, 'w') as f:
        f.write(s)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--paper', default='docs/paper/experiments.tex', help='file whose table blocks are replaced')
    args = p.parse_args()
    avg = collect()
    for key, (_, rows) in TABLES.items():
        for name, label in rows:
            for data, _ in DATASETS:
                if (name, data) not in avg:
                    print(f'{key}: {name} on {data}: not all horizons finished')
        write_into(args.paper, key, make_table(key, avg))
    print(f'updated {args.paper}')


if __name__ == '__main__':
    main()
