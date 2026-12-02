#!/usr/bin/env bash
# Dozer attention with the strided part off (stride 0): each patch sees only its neighbours.
# Usage: bash scripts/ablation/F2_local_only.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/F2_local_only.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=F2_local_only
MODEL=SVPNet
SKIP_DATASETS="ILI"
SKIP_REASON="ILI already uses stride 0, same as D_ours"

ablation_args() {
  stride=0
}

ablation_main "$@"
