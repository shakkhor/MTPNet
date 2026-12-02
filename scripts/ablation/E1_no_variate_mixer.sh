#!/usr/bin/env bash
# Variate mixer removed, everything else as in D (Dozer attention kept).
# Usage: bash scripts/ablation/E1_no_variate_mixer.sh            (both GPUs, all datasets)
#        GPUS="1" DATASETS="ETTh1 ETTm1" bash scripts/ablation/E1_no_variate_mixer.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

ABL_NAME=E1_no_variate_mixer
MODEL=SVPNet

ablation_args() {
  EXTRA+=(--use_variate_mixer 0)
}

ablation_main "$@"
