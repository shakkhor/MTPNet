# ETTm1 trial runs. Defaults: current main settings (scripts/ETTm1.sh) with L1 loss.
# Override any setting from the command line, e.g.  gpu=1 lr=8e-5 bash scripts/exp/ETTm1.sh
data=ETTm1
lr=${lr:-8e-5}
loss=${loss:-L1}
patch_size=${patch_size:-'12, 16'}
local_window=${local_window:-2}
stride=${stride:-4}
source "$(dirname "$0")/common.sh"
