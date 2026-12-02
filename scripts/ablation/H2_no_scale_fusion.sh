#!/usr/bin/env bash
# Pyramid kept, but each scale is encoded on its own (no coarse-to-fine fusion).
# Usage: bash scripts/ablation/H2_no_scale_fusion.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/H2_no_scale_fusion.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=H2_no_scale_fusion
MODEL=SVPNet

ablation_args() {
  EXTRA+=(--scale_fusion 0)
}

ablation_main "$@"
