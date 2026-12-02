#!/usr/bin/env bash
# No trend/seasonal split: the whole series goes through one encoder.
# Usage: bash scripts/ablation/G2_no_decomp.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/G2_no_decomp.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=G2_no_decomp
MODEL=SVPNet

ablation_args() {
  EXTRA+=(--use_decomp 0)
}

ablation_main "$@"
