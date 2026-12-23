# ETTh2 trial runs. Defaults: current main settings (scripts/ETTh2.sh) with L1 loss.
# Override any setting from the command line, e.g.  gpu=1 lr=1e-3 bash scripts/exp/ETTh2.sh
data=ETTh2
lr=${lr:-1e-3}
loss=${loss:-L1}
patch_size=${patch_size:-'24, 48, 96'}
local_window=${local_window:-3}
stride=${stride:-7}
source "$(dirname "$0")/common.sh"
