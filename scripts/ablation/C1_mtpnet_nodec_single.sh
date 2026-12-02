#!/usr/bin/env bash
# Row C on one patch size, like the original Dozerformer: full attention, no variate mixer, no pyramid.
# Same patch size as B_dozer_nodec and D1_ours_single_patch (SINGLE_PATCH, default: finest patch of the dataset).
# Usage: bash scripts/ablation/C1_mtpnet_nodec_single.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/C1_mtpnet_nodec_single.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=C1_mtpnet_nodec_single
MODEL=SVPNet

ablation_args() {
  patch_size=$single_patch
  EXTRA+=(--use_variate_mixer 0 --attn_type full)
}

ablation_main "$@"
