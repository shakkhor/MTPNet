#!/usr/bin/env bash
# RevIN instance normalization off.
# Usage: bash scripts/ablation/I_no_revin.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/I_no_revin.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=I_no_revin
MODEL=SVPNet

ablation_args() {
  EXTRA+=(--use_revin 0)
}

ablation_main "$@"
