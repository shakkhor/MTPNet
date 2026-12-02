#!/usr/bin/env bash
# Variate mixer without its learnable positional encoding.
# Usage: bash scripts/ablation/E2_no_variate_pos.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/E2_no_variate_pos.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=E2_no_variate_pos
MODEL=SVPNet

ablation_args() {
  EXTRA+=(--variate_pos_embed 0)
}

ablation_main "$@"
