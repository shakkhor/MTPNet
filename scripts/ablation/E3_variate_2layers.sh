#!/usr/bin/env bash
# Variate mixer with 2 layers instead of 1.
# Usage: bash scripts/ablation/E3_variate_2layers.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/E3_variate_2layers.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=E3_variate_2layers
MODEL=SVPNet

ablation_args() {
  EXTRA+=(--variate_layers 2)
}

ablation_main "$@"
