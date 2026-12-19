# ETTh1 trial runs (run_type=exp).
# Defaults follow scripts_new/ETTh1.sh, trained with MSE loss.
# Any setting can be overridden from the command line, e.g.
#   gpu=1 lr=5e-5 bash scripts/exp/ETTh1.sh
#   gpu=1 lr=5e-5 patch_size='24, 48' pred_lens='96 720' bash scripts/exp/ETTh1.sh
seeds=(${seeds:-2023})
data=ETTh1
model=SVPNet
run_type=${run_type:-exp}
gpu=${gpu:-0}
loss=${loss:-MSE}
seq_len=96
label_len=96
embed_dim=${embed_dim:-8}
moving_avg='13, 17'
vary_len=1
lr=${lr:-5e-6}
batch_size=${batch_size:-32}
patch_size=${patch_size:-'24, 48, 96'}
pred_lens=(${pred_lens:-96 192 336 720})
# Dozer attention parameters (scripts_new uses 3 and 7 at every level)
local_window=${local_window:-3}
stride=${stride:-7}

echo "gpu=$gpu loss=$loss lr=$lr patch_size=[$patch_size] local_window=$local_window stride=$stride pred_lens=${pred_lens[*]} seeds=${seeds[*]}"

# shellcheck disable=SC2068
for seed in ${seeds[@]}
do
  for pred_len in ${pred_lens[@]}
  do
      echo "seed $seed, pred_len $pred_len"
      python run.py --seed $seed --data $data --model $model --batch_size $batch_size --moving_avg "$moving_avg" \
      --seq_len $seq_len --label_len $label_len --pred_len $pred_len --embed_dim $embed_dim \
      --learning_rate $lr --patch_size "$patch_size" --local_window $local_window --stride $stride --vary_len $vary_len \
      --loss $loss --gpu $gpu --run_type $run_type
  done
done
