#!/usr/bin/env bash
# Row B: Dozerformer without the decoder: one patch size, Dozer encoder, linear head.
# Usage: bash scripts/ablation/B_dozer_nodec.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/B_dozer_nodec.sh
# Patch size: SINGLE_PATCH, default: finest patch of the dataset.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=B_dozer_nodec
MODEL=Dozerformer_NoDec

ablation_args() {
  patch_size=$single_patch
}

ablation_main "$@"
