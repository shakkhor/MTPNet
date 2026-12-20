# ILI trial runs. Defaults: current main settings (scripts/ILI.sh) with MSE loss.
data=ILI
lr=${lr:-5e-4}
patch_size=${patch_size:-'24, 48, 96'}
local_window=${local_window:-3}
stride=${stride:-0}
embed_dim=${embed_dim:-64}
label_len=${label_len:-24}
dropout=${dropout:-0.4}
pred_lens=${pred_lens:-'24 36 48 60'}
source "$(dirname "$0")/common.sh"
