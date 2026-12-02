#!/usr/bin/env bash
# Row C: MTPNet without the decoder: multi-scale pyramid, full attention, no variate mixer.
# Usage: bash scripts/ablation/C_mtpnet_nodec.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/C_mtpnet_nodec.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=C_mtpnet_nodec
MODEL=SVPNet

ablation_args() {
  EXTRA+=(--use_variate_mixer 0 --attn_type full)
}

ablation_main "$@"
