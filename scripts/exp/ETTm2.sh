# ETTm2 trial runs. Defaults: current main settings (scripts/ETTm2.sh) with L1 loss.
# Override any setting from the command line, e.g.  gpu=1 lr=5e-5 bash scripts/exp/ETTm2.sh
data=ETTm2
lr=${lr:-5e-5}
loss=${loss:-L1}
patch_size=${patch_size:-'12, 16'}
local_window=${local_window:-2}
stride=${stride:-4}
source "$(dirname "$0")/common.sh"
