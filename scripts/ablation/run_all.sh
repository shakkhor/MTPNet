#!/usr/bin/env bash
# Runs every ablation (A_* to J_*) for every dataset, one job after another on each GPU.
# All jobs go into one queue, so both GPUs stay busy until everything is done.
# Usage: bash scripts/ablation/run_all.sh
#        ONLY="A_dozerformer_encdec B_dozer_nodec C_mtpnet_nodec D_ours" bash scripts/ablation/run_all.sh
#        GPUS="0 1" DATASETS="ETTh1 ETTh2" SEEDS="2023 2024" bash scripts/ablation/run_all.sh
# Finished jobs are skipped on a rerun (RESUME=0 reruns them).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
ABL_DIR="$ROOT_DIR/scripts/ablation"
if [ -n "$1" ]; then
  echo "usage: bash $0   (settings: ONLY, GPUS, DATASETS, SEEDS, SINGLE_PATCH, RESUME, LOG_ROOT)"
  exit 1
fi

if [ -n "$ONLY" ]; then
  scripts=$(for n in $ONLY; do echo "$ABL_DIR/$n.sh"; done)
else
  scripts=$(ls "$ABL_DIR"/[A-Z]_*.sh "$ABL_DIR"/[A-Z][0-9]_*.sh 2>/dev/null | sort)
fi

mkdir -p "$LOG_ROOT"
jobfile=$(mktemp "$LOG_ROOT/.jobs_all_XXXX")
for s in $scripts; do
  bash "$s" --list >> "$jobfile" || { echo "could not list jobs of $s"; exit 1; }
done

run_queue "$jobfile"
rm -f "$jobfile"
