# Exchange trial runs. Defaults: current main settings (scripts/Exchange.sh) with L1 loss.
# scripts_new variant: embed_dim=32 lr=5e-5 patch_size='58, 96' stride=0 bash scripts/exp/Exchange.sh
data=Exchange
lr=${lr:-1e-4}
loss=${loss:-L1}
patch_size=${patch_size:-'8, 12, 24'}
local_window=${local_window:-3}
stride=${stride:-2}
source "$(dirname "$0")/common.sh"
