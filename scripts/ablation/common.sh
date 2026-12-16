#!/usr/bin/env bash
# Shared helpers for the ablation scripts. Not run directly: every ablation script sources it.
#
# Environment (all optional):
#   GPUS="0 1"        GPUs to use, one worker per entry. "0 0 1 1" runs two jobs per GPU at once.
#   DATASETS="..."    datasets to run, default: ETTh1 ETTm1 electricity
#   SEEDS="2023"      random seeds
#   SINGLE_PATCH=24   patch size of the single-patch rows (A, B, C1, D1), default: finest patch of each dataset
#   RESUME=1          1 skips jobs whose log already holds a test result, 0 reruns everything
#   LOG_ROOT=...      where logs go, default logs/ablation
#   PYTHON=...        python to run with, default: python, else python3 (an alias in your shell is not seen here)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR" || exit 1

GPUS=${GPUS:-"0 1"}
# Ablation datasets. The settings of the other datasets stay below, so DATASETS="ETTh2 ..." still works.
ABLATION_DATASETS="ETTh1 ETTm1 electricity"
DATASETS=${DATASETS:-$ABLATION_DATASETS}
SEEDS=${SEEDS:-"2023"}
RESUME=${RESUME:-1}
LOG_ROOT=${LOG_ROOT:-"$ROOT_DIR/logs/ablation"}
PYTHON=${PYTHON:-$(command -v python || command -v python3)}

# Per-dataset settings of the full model, copied from scripts/<dataset>.sh
dataset_config() {
  seq_len=96; label_len=96; embed_dim=8; moving_avg='13, 17'; vary_len=1; batch_size=32
  pred_lens="96 192 336 720"
  case "$1" in
    ETTh1)       lr=5e-6; patch_size='24, 48, 96'; local_window=3; stride=7 ;;
    ETTh2)       lr=1e-3; patch_size='24, 48, 96'; local_window=3; stride=7 ;;
    ETTm1)       lr=8e-5; patch_size='12, 16';     local_window=2; stride=4 ;;
    ETTm2)       lr=5e-5; patch_size='12, 16';     local_window=2; stride=4 ;;
    Weather)     lr=1e-4; patch_size='12, 96';     local_window=3; stride=3 ;;
    Exchange)    lr=1e-4; patch_size='8, 12, 24';  local_window=3; stride=2 ;;
    ILI)         lr=5e-4; patch_size='24, 48, 96'; local_window=3; stride=0; label_len=24; embed_dim=64
                 pred_lens="24 36 48 60" ;;
    electricity) lr=1e-4; patch_size='58, 96';     local_window=1; stride=2 ;;
    Traffic)     lr=5e-4; patch_size='8, 24, 48';  local_window=3; stride=2; batch_size=4 ;;
    *) echo "unknown dataset $1" >&2; return 1 ;;
  esac
  # patch size of the single-patch rows (A, B, C1, D1): SINGLE_PATCH, else the finest patch of the dataset
  single_patch=${SINGLE_PATCH:-${patch_size%%,*}}
  # the coarsest patch of the dataset, used by D2_ours_largest_patch
  largest_patch=${patch_size##*, }
}

# Dropout per horizon (ILI uses 0.4 for the short horizons, as in scripts/ILI.sh)
dropout_for() {
  if [ "$1" = ILI ] && [ "$2" != 60 ]; then echo 0.4; else echo 0.2; fi
}

# Writes one job per dataset x horizon x seed: "<log file><TAB><run.py arguments>".
# Uses ABL_NAME, MODEL, SKIP_DATASETS and the function ablation_args (set by the ablation script).
# ablation_args can change the dataset variables (seq_len, patch_size, local_window, stride, ...)
# and appends extra run.py flags to the array EXTRA.
list_jobs() {
  local data pl seed pls
  for data in $DATASETS; do
    if [[ " $SKIP_DATASETS " == *" $data "* ]]; then
      echo "[$ABL_NAME] skipping $data: ${SKIP_REASON:-not used in this ablation}" >&2
      continue
    fi
    dataset_config "$data" || continue
    pls=$pred_lens
    for seed in $SEEDS; do
      for pl in $pls; do
        dataset_config "$data"
        EXTRA=()
        ablation_args "$data" "$pl"
        local args=(--seed "$seed" --data "$data" --model "$MODEL" --batch_size "$batch_size"
                    --moving_avg "$moving_avg" --seq_len "$seq_len" --label_len "$label_len" --pred_len "$pl"
                    --embed_dim "$embed_dim" --dropout "$(dropout_for "$data" "$pl")" --learning_rate "$lr"
                    --patch_size "$patch_size" --local_window "$local_window" --stride "$stride"
                    --vary_len "$vary_len" --des "$ABL_NAME" --run_type ablation "${EXTRA[@]}")
        printf '%s\t%s\n' "$LOG_ROOT/$ABL_NAME/${data}_sl${seq_len}_pl${pl}_s${seed}.log" "$(printf '%q ' "${args[@]}")"
      done
    done
  done
}

# Runs every job of a job file. One worker per entry in GPUS; each worker takes the next job
# nobody has claimed yet (mkdir is atomic), so both GPUs stay busy until the list is done.
run_queue() {
  local jobfile=$1
  local qdir="$LOG_ROOT/.queue_$(date +%Y%m%d_%H%M%S)_$$"
  mkdir -p "$qdir"
  local total; total=$(wc -l < "$jobfile" | tr -d ' ')
  # stop once here instead of failing every job
  if [ -z "$PYTHON" ] || ! "$PYTHON" -c "import torch" 2>/dev/null; then
    echo "no python with torch found (PYTHON='$PYTHON'). Activate your environment or set PYTHON=/path/to/python"
    return 1
  fi
  echo "python: $PYTHON"
  echo "$total jobs on GPUs: $GPUS (logs in $LOG_ROOT)"

  local pids=()
  for gpu in $GPUS; do
    (
      local i=0 log args
      while IFS=$'\t' read -r log args; do
        i=$((i + 1))
        mkdir "$qdir/$i" 2>/dev/null || continue
        if [ "$RESUME" = 1 ] && [ -f "$log" ] && grep -q '^mse:' "$log"; then
          echo "[gpu $gpu] $i/$total done already, skip: $log"
          continue
        fi
        mkdir -p "$(dirname "$log")"
        echo "[gpu $gpu] $i/$total start: $log"
        if eval "\"\$PYTHON\" -u run.py $args --gpu $gpu" > "$log" 2>&1; then
          echo "[gpu $gpu] $i/$total finished: $(grep '^mse:' "$log" | tail -1)"
        else
          echo "[gpu $gpu] $i/$total FAILED, see $log"
          echo "    $(grep -v '^\s*$' "$log" | tail -1)"
        fi
      done < "$jobfile"
    ) &
    pids+=($!)
  done
  wait "${pids[@]}"
  rm -rf "$qdir"
  echo "all $total jobs processed"
}

# The jobs of one ablation. A script that sweeps a setting can redefine this.
all_jobs() {
  list_jobs
}

usage() {
  echo "usage: bash $0 [--list]"
  echo "  no argument: runs the jobs on the GPUs in GPUS (default \"0 1\")"
  echo "  --list:      only prints the jobs"
  echo "  settings: GPUS, DATASETS, SEEDS, SINGLE_PATCH, RESUME, LOG_ROOT (see scripts/ablation/common.sh)"
}

# Entry point of every ablation script.
#   bash scripts/ablation/<name>.sh          runs this ablation on both GPUs
#   bash scripts/ablation/<name>.sh --list   only prints its jobs (used by run_all.sh)
ablation_main() {
  if [ "$1" = "--list" ]; then
    all_jobs
    return
  fi
  if [ -n "$1" ]; then
    usage
    return 1
  fi
  mkdir -p "$LOG_ROOT"
  local jobfile; jobfile=$(mktemp "$LOG_ROOT/.jobs_${ABL_NAME}_XXXX")
  all_jobs > "$jobfile"
  run_queue "$jobfile"
  rm -f "$jobfile"
}
