#!/usr/bin/env bash
# Dozer attention with the local part off (local_window 0): each patch sees itself and the strided patches.
# Usage: bash scripts/ablation/F3_stride_only.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/F3_stride_only.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=F3_stride_only
MODEL=SVPNet
SKIP_DATASETS="ILI electricity"
SKIP_REASON="ILI has stride 0 (nothing left to attend to); electricity has local_window 1, same as D_ours"

ablation_args() {
  local_window=0
}

ablation_main "$@"
