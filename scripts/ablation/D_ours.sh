#!/usr/bin/env bash
# Row D: the full model (SVPNet), every component on.
# Usage: bash scripts/ablation/D_ours.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/D_ours.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=D_ours
MODEL=SVPNet

ablation_args() {
  :
}

ablation_main "$@"
