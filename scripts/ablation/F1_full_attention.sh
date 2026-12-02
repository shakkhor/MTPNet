#!/usr/bin/env bash
# Full attention in the encoder instead of the sparse Dozer attention, variate mixer kept.
# Usage: bash scripts/ablation/F1_full_attention.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/F1_full_attention.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=F1_full_attention
MODEL=SVPNet

ablation_args() {
  EXTRA+=(--attn_type full)
}

ablation_main "$@"
