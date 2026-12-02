#!/usr/bin/env bash
# Trend branch as one linear layer (SVPNet_Linear) instead of a Transformer encoder.
# Usage: bash scripts/ablation/G1_linear_trend.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/G1_linear_trend.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=G1_linear_trend
MODEL=SVPNet_Linear

ablation_args() {
  :
}

ablation_main "$@"
