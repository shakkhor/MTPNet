# Electricity trial runs. Defaults: current main settings (scripts/electricity.sh) with L1 loss.
# Horizon 720 uses batch 16 for memory, as in the main script.
data=electricity
lr=${lr:-1e-4}
loss=${loss:-L1}
patch_size=${patch_size:-'58, 96'}
local_window=${local_window:-1}
stride=${stride:-2}
batch_size_720=${batch_size_720:-16}
source "$(dirname "$0")/common.sh"
