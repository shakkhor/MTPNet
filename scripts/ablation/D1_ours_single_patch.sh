#!/usr/bin/env bash
# Row D on one patch size, like the original Dozerformer: full model, no pyramid.
# Same patch size as B_dozer_nodec and C1_mtpnet_nodec_single (SINGLE_PATCH, default: finest patch of the dataset).
# Usage: bash scripts/ablation/D1_ours_single_patch.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/D1_ours_single_patch.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=D1_ours_single_patch
MODEL=SVPNet

ablation_args() {
  patch_size=$single_patch
}

ablation_main "$@"
