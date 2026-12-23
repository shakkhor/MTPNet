# ILI runs. Defaults: paper setting (factorized FFN, L1 loss, lr 5e-4, embed_dim 16).
# Pass ffn=factorized; common.sh defaults are dense and L1.
data=ILI
lr=${lr:-5e-4}
loss=${loss:-L1}
patch_size=${patch_size:-'24, 48, 96'}
local_window=${local_window:-3}
stride=${stride:-0}
embed_dim=${embed_dim:-16}
label_len=${label_len:-24}
dropout=${dropout:-0.4}
pred_lens=${pred_lens:-'24 36 48 60'}
source "$(dirname "$0")/common.sh"
