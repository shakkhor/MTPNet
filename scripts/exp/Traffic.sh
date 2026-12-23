# Traffic trial runs. Defaults: current main settings (scripts/Traffic.sh) with L1 loss.
# scripts_new variant: batch_size=16 bash scripts/exp/Traffic.sh
data=Traffic
lr=${lr:-5e-4}
loss=${loss:-L1}
patch_size=${patch_size:-'8, 24, 48'}
local_window=${local_window:-3}
stride=${stride:-2}
batch_size=${batch_size:-4}
source "$(dirname "$0")/common.sh"
