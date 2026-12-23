# Weather trial runs. Defaults: current main settings (scripts/Weather.sh) with L1 loss.
# scripts_new variant: lr=1e-3 bash scripts/exp/Weather.sh
data=Weather
lr=${lr:-1e-4}
loss=${loss:-L1}
patch_size=${patch_size:-'12, 96'}
local_window=${local_window:-3}
stride=${stride:-3}
source "$(dirname "$0")/common.sh"
