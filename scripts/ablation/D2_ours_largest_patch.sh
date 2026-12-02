#!/usr/bin/env bash
# Row D on one patch size, the largest (coarsest) patch of the dataset: full model, no pyramid.
# Together with D1 (smallest patch) this compares single scale with the multi-scale D_ours.
# Usage: bash scripts/ablation/D2_ours_largest_patch.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/D2_ours_largest_patch.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=D2_ours_largest_patch
MODEL=SVPNet

ablation_args() {
  patch_size=$largest_patch
}

ablation_main "$@"
