"""Writes the main results table (LaTeX) from the runs logged to W&B.

Our numbers: for each dataset and horizon, the latest finished SVPNet run at the given look-back with the
paper setting of that dataset (PAPER_SETTING below: FFN, loss, learning rate) and the patch sizes in DATASETS.
Ablation runs (des set) are left out.
Baselines: an optional CSV with columns model,data,pred_len,mse,mae (numbers as reported in the papers).
pred_len 'Avg' rows hold a paper's own reported average; without one the average is computed from the horizons.
Columns follow the order of first appearance in the CSV. Best MSE/MAE per row is bold, second best underlined.

Usage:
  python scripts/paper/make_main_table.py                       # our column only
  python scripts/paper/make_main_table.py --baselines docs/paper/baselines.csv
"""
import argparse
import csv
import re
from collections import OrderedDict, defaultdict

import wandb

ENTITY_PROJECT = 'abdullahshakkhor-missouri-state-university/SVPNet'
BASE_URL = 'https://api.forge.coreweave.com'
OURS = 'Ours'

# dataset -> (name in the table, horizons, patch sizes of the full model, from scripts/ablation/common.sh)
DATASETS = OrderedDict([
    ('ETTh1', ('ETTh1', [96, 192, 336, 720], [24, 48, 96])),
    ('ETTh2', ('ETTh2', [96, 192, 336, 720], [24, 48, 96])),
    ('ETTm1', ('ETTm1', [96, 192, 336, 720], [12, 16])),
    ('ETTm2', ('ETTm2', [96, 192, 336, 720], [12, 16])),
    ('Weather', ('Weather', [96, 192, 336, 720], [12, 96])),
    ('electricity', ('Electricity', [96, 192, 336, 720], [58, 96])),
    ('Traffic', ('Traffic', [96, 192, 336, 720], [8, 24, 48])),
    ('Exchange', ('Exchange', [96, 192, 336, 720], [8, 12, 24])),
    ('ILI', ('ILI', [24, 36, 48, 60], [24, 48, 96])),
])

# dataset -> (training loss, learning rate[, embed_dim]) of the runs reported in the paper (scripts/exp/<data>.sh)
PAPER_SETTING = {
    'ETTh1': ('MSE', 2.5e-5),
    'ETTh2': ('L1', 1e-3),
    'ETTm1': ('L1', 8e-5),
    'ETTm2': ('L1', 5e-5),
    'Weather': ('L1', 1e-4),
    'electricity': ('L1', 1e-4),
    'Traffic': ('L1', 5e-4),
    'Exchange': ('L1', 1e-4),
    'ILI': ('L1', 5e-4, 16),
}


def our_results(seq_len, ffn):
    api = wandb.Api(overrides={'base_url': BASE_URL})
    best = {}
    for r in api.runs(ENTITY_PROJECT, filters={'config.model': 'SVPNet', 'state': 'finished'}):
        c, s = r.config, r.summary._json_dict
        data = c.get('data')
        if data not in DATASETS or c.get('des') or c.get('run_type') == 'ablation' or c.get('seq_len') != seq_len \
                or 'MSE' not in s:
            continue
        if list(c.get('patch_size') or []) != DATASETS[data][2]:
            continue
        loss, lr, *dim = PAPER_SETTING[data]
        if c.get('ffn', 'dense') != ffn or c.get('loss') != loss or abs(float(c.get('learning_rate', 0)) - lr) > 1e-12:
            continue
        # variants without a des tag (switches added after the main runs) are not the main model
        if c.get('attn_proj', 'dense') != 'dense' or not c.get('decomp', 1) or c.get('linear_trend', 0) \
                or c.get('mixer_pos', 'after') != 'after' or c.get('variate_layers', 1) != 1 or c.get('variate_topk', 0) \
                or c.get('variate_d_model', 128) != 128 or c.get('variate_d_ff', 256) != 256 \
                or c.get('encoder_depth', 2) != 2:
            continue
        if dim and c.get('embed_dim') != dim[0]:
            continue
        key = (data, int(c['pred_len']))
        if key not in best or r.created_at > best[key][0]:
            best[key] = (r.created_at, float(s['MSE']), float(s['MAE']), r.id)
    return {k: v[1:3] for k, v in best.items()}, {k: v[3] for k, v in best.items()}


def read_baselines(path):
    res, models = {}, []
    with open(path) as f:
        for row in csv.DictReader(f):
            m = row['model'].strip()
            if m not in models:
                models.append(m)
            h = row['pred_len'].strip()
            res[(m, row['data'].strip(), h if h == 'Avg' else int(h))] = (float(row['mse']), float(row['mae']))
    return res, models


def rank_marks(values):
    """Bold the lowest value, underline the second lowest (ties share the mark)."""
    distinct = sorted({round(v, 3) for v in values if v is not None})
    marks = []
    for v in values:
        if v is None:
            marks.append('--')
            continue
        t = f'{v:.3f}'
        if round(v, 3) == distinct[0]:
            t = r'\textbf{' + t + '}'
        elif len(distinct) > 1 and round(v, 3) == distinct[1]:
            t = r'\underline{' + t + '}'
        marks.append(t)
    return marks


def make_table(table, models, seq_len):
    lines = [
        r'\begin{table*}[!t]',
        r'\centering',
        r'\caption{Multivariate forecasting results with look-back window $L=' + str(seq_len) + r'$. '
        r'Lower is better. The best results are in \textbf{bold} and the second best are \underline{underlined}. '
        r'Baseline results are taken from the original papers: TimeXer~\citep{wang2024timexer}, '
        r'TimeMixer~\citep{wang2024timemixer} (its results with the look-back fixed to 96, not the searched ones) '
        r'and iTransformer~\citep{liu2024itransformer}; '
        r'TimesNet, PatchTST~\citep{nie2023patchtst} and DLinear~\citep{zeng2023dlinear} results are from iTransformer (its Table 10), except TimesNet on ILI, which is from TimesNet~\citep{wu2023timesnet} '
        r'with its look-back window of 36. -- means not reported.}',
        r'\label{tab:main_results}',
        r'\small',
        r'\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular}{cc|' + '|'.join(['cc'] * len(models)) + '}',
        r'\toprule',
        r'\multicolumn{2}{c|}{Models} & ' + ' & '.join(
            r'\multicolumn{2}{c' + ('|' if i < len(models) - 1 else '') + '}{' + m + '}' for i, m in enumerate(models)) + r' \\',
        r'\multicolumn{2}{c|}{Metric} & ' + ' & '.join(['MSE & MAE'] * len(models)) + r' \\',
        r'\midrule',
    ]
    for data, (name, horizons, _) in DATASETS.items():
        rows = []
        for h in horizons + ['Avg']:
            if h == 'Avg':
                vals = []
                for m in models:
                    if (m, data, 'Avg') in table:  # the average a paper reports itself
                        vals.append(table[(m, data, 'Avg')])
                        continue
                    got = [table.get((m, data, x)) for x in horizons]
                    vals.append(None if None in got else tuple(sum(g[i] for g in got) / len(got) for i in (0, 1)))
            else:
                vals = [table.get((m, data, h)) for m in models]
            mse = rank_marks([v[0] if v else None for v in vals])
            mae = rank_marks([v[1] if v else None for v in vals])
            cells = ' & '.join(f'{a} & {b}' for a, b in zip(mse, mae))
            rows.append(f'& {h} & {cells} \\\\')
        # leave out a dataset unless at least two models have results on it
        if sum(any((m, data, h) in table for h in horizons) for m in models) < 2:
            print(f'{data}: left out, fewer than two models have results')
            continue
        rows[0] = r'\multirow{5}{*}{\rotatebox{90}{' + name + '}} ' + rows[0]
        lines += rows + [r'\midrule']
    lines[-1] = r'\bottomrule'
    lines += [r'\end{tabular}', r'\end{table*}']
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
    p.add_argument('--seq_len', type=int, default=96)
    p.add_argument('--baselines', default=None, help='CSV: model,data,pred_len,mse,mae')
    p.add_argument('--ffn', default='factorized', choices=['dense', 'factorized'], help='FFN of our runs')
    p.add_argument('--paper', default='docs/paper/experiments.tex', help='file whose table block is replaced')
    args = p.parse_args()

    ours, run_ids = our_results(args.seq_len, args.ffn)
    table = {(OURS, d, h): v for (d, h), v in ours.items()}
    models = [OURS]
    if args.baselines:
        base, base_models = read_baselines(args.baselines)
        table.update(base)
        models += base_models

    write_into(args.paper, 'main_results', make_table(table, models, args.seq_len))
    print('our runs (W&B ids): ' + ', '.join(f'{d}-{h}:{i}' for (d, h), i in sorted(run_ids.items())))
    for data, (_, horizons, _) in DATASETS.items():
        missing = [h for h in horizons if (data, h) not in ours]
        if missing:
            print(f'{data}: no run for horizons {missing}')
    print(f'updated {args.paper}')


if __name__ == '__main__':
    main()
