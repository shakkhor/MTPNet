# Ablation scripts

Each script runs one model variant on ETTh1, ETTm1 and electricity, every horizon (96, 192, 336, 720), all with look-back 96. The settings for each dataset (learning rate, patch sizes, window, stride) are copied from `scripts/<dataset>.sh`. Jobs are shared between GPU 0 and GPU 1: whichever GPU is free takes the next job.

```bash
bash scripts/ablation/D_ours.sh             # one ablation, both GPUs
bash scripts/ablation/run_all.sh            # every ablation, one queue over both GPUs
ONLY="A_dozerformer_encdec B_dozer_nodec C_mtpnet_nodec C1_mtpnet_nodec_single D_ours D1_ours_single_patch" \
  bash scripts/ablation/run_all.sh          # only the main ablation rows
bash scripts/ablation/D_ours.sh --list      # print the jobs, run nothing
```

Settings (environment variables): `GPUS` (default `"0 1"`, `"0 0 1 1"` runs two jobs per GPU), `DATASETS`, `SEEDS`, `SINGLE_PATCH`, `RESUME` (default 1: jobs already finished are skipped), `LOG_ROOT` (default `logs/ablation`).

Each run writes a log to `logs/ablation/<ablation>/<data>_sl<lookback>_pl<horizon>_s<seed>.log`. Its result goes to `result.txt` and `results_readable.md`, together with the parameter count, the time per epoch and the peak GPU memory. The ablation name is added to the end of the checkpoint and results folder names, so variants don't overwrite each other.

## Main ablation (from Dozerformer to our model)

| Script | Model | Patch |
|---|---|---|
| `A_dozerformer_encdec` | Dozerformer with decoder, rerun under our protocol (the paper numbers come from the paper) | single |
| `B_dozer_nodec` | Dozerformer without decoder: Dozer encoder, linear head | single |
| `C_mtpnet_nodec` | MTPNet without decoder: pyramid, full attention, no variate mixer | multi |
| `C1_mtpnet_nodec_single` | Same as C, on one patch | single |
| `D_ours` | Full model (SVPNet) | multi |
| `D1_ours_single_patch` | Full model, on one patch | single |
| `D2_ours_largest_patch` | Full model, on the largest patch only | single (largest) |

The single-patch rows all use the same patch size: `SINGLE_PATCH`, or else the finest patch of the dataset (ETTh1: 24, the same as Dozerformer).

## Component ablations (each changes one thing in D)

| Script | Change |
|---|---|
| `E1_no_variate_mixer` | variate mixer off |
| `E2_no_variate_pos` | no positional encoding in the variate mixer |
| `E3_variate_2layers` | 2 variate-mixer layers |
| `F1_full_attention` | full attention instead of Dozer attention |
| `F2_local_only` | stride 0 |
| `F3_stride_only` | local window 0 (electricity skipped: it already uses local window 1) |
| `G1_linear_trend` | trend branch as one linear layer (SVPNet_Linear) |
| `G2_no_decomp` | no trend/seasonal split |
| `H2_no_scale_fusion` | scales encoded separately, no coarse-to-fine fusion |
| `I_no_revin` | RevIN off |
