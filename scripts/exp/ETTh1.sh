# ETTh1 trial runs. Defaults: paper setting for the factorized FFN (lr 2.5e-5, MSE loss).
# Override any setting from the command line, e.g.  gpu=1 lr=5e-5 bash scripts/exp/ETTh1.sh
data=ETTh1
lr=${lr:-2.5e-5}
loss=${loss:-MSE}  # ETTh1 is the only dataset trained with MSE
patch_size=${patch_size:-'24, 48, 96'}
local_window=${local_window:-3}
stride=${stride:-7}
source "$(dirname "$0")/common.sh"
