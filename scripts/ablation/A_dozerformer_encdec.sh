#!/usr/bin/env bash
# Row A: Dozerformer with its decoder, rerun under our protocol (single patch size, look-back 96).
# Compare with the paper numbers only if the paper used the same split and look-back.
# Usage: bash scripts/ablation/A_dozerformer_encdec.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/A_dozerformer_encdec.sh
# Patch size: SINGLE_PATCH, default: finest patch of the dataset.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=A_dozerformer_encdec
MODEL=Dozerformer_Linear

ablation_args() {
  patch_size=$single_patch
}

ablation_main "$@"
