"""Measures model size and cost: our model against baselines from Time-Series-Library (TSLib).

For each dataset and model it reports trainable parameters, training time per step (forward, backward, optimizer
step), inference time per step and peak GPU memory of a training step. Every model gets the same input: random data
of shape [batch, seq_len, variates] at look-back 96 and horizon 96, so only the model differs.

Settings are not typed in here, they are read from the scripts the results come from:
  ours:      scripts/exp/<dataset>.sh with pred_lens=96 and the paper setting (factorized FFN, its loss)
  baselines: <tslib>/scripts/long_term_forecast/<dir>/<Model>...sh, the pred_len 96 command (TSLib's run.py parses them)
Each model is measured in its own process, so the two repos' `models` and `utils` packages never clash and the GPU
memory counter starts clean.

Usage (on the GPU server, with a clone of https://github.com/thuml/Time-Series-Library):
  python scripts/paper/efficiency.py --tslib ../Time-Series-Library --gpu 1
  python scripts/paper/efficiency.py --tslib ../Time-Series-Library --data ETTh1 --models SVPNet,TimeXer --csv out.csv
  python scripts/paper/efficiency.py --tslib ../Time-Series-Library --params_only --gpu -1   (sizes only, any machine)
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OURS = 'SVPNet'
BASELINES = ['TimeXer', 'iTransformer', 'PatchTST', 'TimeMixer']

# our dataset name -> (our exp script, TSLib script folder, tag in TSLib's ETT script names)
DATASETS = {
    'ETTh1': ('ETTh1.sh', 'ETT_script', 'ETTh1'),
    'ETTh2': ('ETTh2.sh', 'ETT_script', 'ETTh2'),
    'ETTm1': ('ETTm1.sh', 'ETT_script', 'ETTm1'),
    'ETTm2': ('ETTm2.sh', 'ETT_script', 'ETTm2'),
    'Weather': ('Weather.sh', 'Weather_script', None),
    'electricity': ('Electricity.sh', 'ECL_script', None),
    'Traffic': ('Traffic.sh', 'Traffic_script', None),
    'Exchange': ('Exchange.sh', 'Exchange_script', None),
}
# settings of the paper runs that common.sh does not default to (its defaults are the dense FFN and MSE)
OUR_ENV = {'ffn': 'factorized', 'loss': 'L1'}
OUR_LOSS = {'ETTh1': 'MSE'}
MARK_DIMS = {'h': 4, 't': 5, 'd': 3, 'b': 3, 'w': 2, 'm': 1, 's': 6}  # TSLib timeF features per freq


# ---------------------------------------------------------------- reading settings from the scripts

def captured_commands(script, cwd, env=None):
    """Runs a bash script with a fake `python` that records its arguments instead of training."""
    with tempfile.TemporaryDirectory() as tmp:
        log = os.path.join(tmp, 'calls')
        fake = os.path.join(tmp, 'python')
        with open(fake, 'w') as f:
            f.write('#!/bin/bash\nfor a in "$@"; do printf "%s\\0" "$a" >> "{}"; done; printf "\\n\\0" >> "{}"\n'
                    .format(log, log))
        os.chmod(fake, 0o755)
        run_env = dict(os.environ, **(env or {}))
        run_env['PATH'] = tmp + os.pathsep + run_env['PATH']
        subprocess.run(['bash', script], cwd=cwd, env=run_env, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not os.path.exists(log):
            return []
        with open(log) as f:
            parts = f.read().split('\0')
    calls, cur = [], []
    for p in parts:
        if p == '\n':
            calls.append(cur)
            cur = []
        elif p:
            cur.append(p)
    return calls


def argv_for_horizon(calls, pred_len):
    """The run.py arguments of the first command with this horizon."""
    for c in calls:
        if 'run.py' in c and '--pred_len' in c and c[c.index('--pred_len') + 1] == str(pred_len):
            return c[c.index('run.py') + 1:]
    return None


def tslib_script(tslib, model, data):
    folder, tag = DATASETS[data][1], DATASETS[data][2]
    files = sorted(glob.glob(os.path.join(tslib, 'scripts', 'long_term_forecast', folder, model + '*.sh')))
    files = [f for f in files if os.path.basename(f)[len(model)] in '._']  # TimeXer.sh, not TimeXerX.sh
    if tag:
        exact = [f for f in files if tag in os.path.basename(f)]
        # TSLib has no iTransformer script for ETTh1: its ETTh2 script has the same shape (7 variates, hourly)
        same_shape = [f for f in files if tag[:4] in os.path.basename(f)]
        files = exact or same_shape
    return files[0] if files else None


def parsed_args(run_py, argv, start, end):
    """Executes the part of a run.py that builds `args`, from the line holding `start` to the one holding `end`."""
    lines = open(run_py).read().splitlines()
    i = next(n for n, l in enumerate(lines) if start in l)
    j = next(n for n, l in enumerate(lines) if n > i and end in l)
    code = textwrap.dedent('\n'.join(lines[i:j + 1]))
    old_argv = sys.argv
    sys.argv = [run_py] + argv
    try:
        scope = {}
        exec('import argparse, os, json, random\nimport numpy as np\nimport torch\n' + code, scope)
    finally:
        sys.argv = old_argv
    return scope['args']


# ---------------------------------------------------------------- measuring one model (child process)

def measure(model, step, inputs, device, iters, warmup):
    import torch
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == 'cuda' else (lambda: None)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    def train_step():
        opt.zero_grad()
        out = step(*inputs)
        out.mean().backward()
        opt.step()

    model.train()
    for _ in range(warmup):
        train_step()
    sync()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    t = time.perf_counter()
    for _ in range(iters):
        train_step()
    sync()
    train_ms = (time.perf_counter() - t) / iters * 1000
    mem_mb = torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == 'cuda' else float('nan')

    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            step(*inputs)
        sync()
        t = time.perf_counter()
        for _ in range(iters):
            step(*inputs)
        sync()
    infer_ms = (time.perf_counter() - t) / iters * 1000
    return {'params': params, 'train_ms': train_ms, 'infer_ms': infer_ms, 'peak_mem_mb': mem_mb}


def child(job):
    import torch
    device = torch.device('cuda:{}'.format(job['gpu']) if torch.cuda.is_available() and job['gpu'] >= 0 else 'cpu')
    B, L, H = job['batch_size'], 96, 96
    if job['model'] == OURS:
        sys.path.insert(0, ROOT)
        os.chdir(ROOT)
        args = parsed_args(os.path.join(ROOT, 'run.py'), job['argv'],
                           "parser = argparse.ArgumentParser", "print('Args in experiment:')")
        args.use_gpu = device.type == 'cuda'
        from models import SVPNet
        model = SVPNet.Model(args).float().to(device)
        D, label_len = args.data_dim, args.label_len
        x = torch.randn(B, L, D, device=device)
        dec = torch.cat([torch.randn(B, label_len, D, device=device), torch.zeros(B, H, D, device=device)], 1)
        inputs, step = (x, dec), lambda a, b: model(a, b)
        config = {'embed_dim': args.embed_dim, 'patch_size': args.patch_size, 'local_window': args.local_window,
                  'stride': args.stride}
    else:
        sys.path.insert(0, job['tslib'])
        os.chdir(job['tslib'])
        args = parsed_args(os.path.join(job['tslib'], 'run.py'), job['argv'],
                           "parser = argparse.ArgumentParser", "args = parser.parse_args()")
        import importlib
        model = importlib.import_module('models.' + job['model']).Model(args).float().to(device)
        D, M, label_len = args.enc_in, MARK_DIMS.get(args.freq[-1].lower(), 4), args.label_len
        x = torch.randn(B, L, D, device=device)
        x_mark = torch.randn(B, L, M, device=device)
        dec = torch.cat([torch.randn(B, label_len, D, device=device), torch.zeros(B, H, D, device=device)], 1)
        dec_mark = torch.randn(B, label_len + H, M, device=device)
        inputs, step = (x, x_mark, dec, dec_mark), lambda a, b, c, d: model(a, b, c, d)
        config = {'d_model': args.d_model, 'd_ff': args.d_ff, 'e_layers': args.e_layers, 'n_heads': args.n_heads}
    if job.get('params_only'):
        nan = float('nan')
        res = {'params': sum(p.numel() for p in model.parameters() if p.requires_grad),
               'train_ms': nan, 'infer_ms': nan, 'peak_mem_mb': nan}
    else:
        res = measure(model, step, inputs, device, job['iters'], job['warmup'])
    res.update(variates=D, device=str(device), config=json.dumps(config))
    print('RESULT ' + json.dumps(res))


# ---------------------------------------------------------------- driver

def job_for(model, data, opts):
    if model == OURS:
        script = os.path.join(ROOT, 'scripts', 'exp', DATASETS[data][0])
        env = dict(OUR_ENV, loss=OUR_LOSS.get(data, OUR_ENV['loss']), pred_lens='96', seeds='2023')
        argv = argv_for_horizon(captured_commands(script, ROOT, env), 96)
    else:
        script = tslib_script(opts.tslib, model, data)
        if script is None:
            return None, 'no TSLib script'
        argv = argv_for_horizon(captured_commands(script, opts.tslib), 96)
    if argv is None:
        return None, 'no pred_len 96 command in ' + script
    return {'model': model, 'argv': argv, 'tslib': opts.tslib, 'gpu': opts.gpu, 'batch_size': opts.batch_size,
            'iters': opts.iters, 'warmup': opts.warmup, 'params_only': opts.params_only}, os.path.relpath(script, opts.tslib if model != OURS else ROOT)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tslib', help='path to a Time-Series-Library clone (needed for the baselines)')
    p.add_argument('--data', default='Weather,Traffic', help='comma-separated datasets')
    p.add_argument('--models', default=','.join([OURS] + BASELINES), help='comma-separated models')
    p.add_argument('--batch_size', type=int, default=32, help='same batch for every model')
    p.add_argument('--gpu', type=int, default=0, help='gpu index, -1 for cpu')
    p.add_argument('--iters', type=int, default=50)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--csv', help='also write the results here')
    p.add_argument('--params_only', action='store_true', help='count parameters only, no timing (fast, any device)')
    p.add_argument('--_job', help=argparse.SUPPRESS)
    opts = p.parse_args()
    if opts._job:
        return child(json.loads(opts._job))

    models = opts.models.split(',')
    if any(m != OURS for m in models) and not opts.tslib:
        p.error('--tslib is needed for the baselines')
    if opts.tslib:
        opts.tslib = os.path.abspath(opts.tslib)
    rows = []
    for data in opts.data.split(','):
        for model in models:
            job, source = job_for(model, data, opts)
            row = {'data': data, 'model': model, 'source': source}
            if job is None:
                print('{:12s} {:13s} skipped: {}'.format(data, model, source))
                continue
            env = dict(os.environ, OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '4'))
            out = subprocess.run([sys.executable, os.path.abspath(__file__), '--_job', json.dumps(job)],
                                 capture_output=True, text=True, env=env)
            line = [l for l in out.stdout.splitlines() if l.startswith('RESULT ')]
            if not line:
                err = (out.stderr.strip().splitlines() or ['unknown error'])[-1]
                print('{:12s} {:13s} failed: {}'.format(data, model, err))
                row['error'] = err
            else:
                row.update(json.loads(line[0][7:]))
                print('{:12s} {:13s} params {:>11,}  train {:8.2f} ms  infer {:8.2f} ms  mem {:8.1f} MB  ({})'.format(
                    data, model, row['params'], row['train_ms'], row['infer_ms'], row['peak_mem_mb'], source))
            rows.append(row)
    if opts.csv:
        keys = ['data', 'model', 'variates', 'params', 'train_ms', 'infer_ms', 'peak_mem_mb', 'device', 'config',
                'source', 'error']
        with open(opts.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows)
        print('wrote', opts.csv)


if __name__ == '__main__':
    main()
