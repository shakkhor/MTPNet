# Shared runner for the trial scripts in scripts/exp (run_type=exp).
# A dataset script sets its defaults with ${var:-value} and then sources this file,
# so any setting can be overridden from the command line, e.g.
#   gpu=1 lr=5e-5 patch_size='24, 48' pred_lens='96 720' bash scripts/exp/ETTh1.sh
#   ffn=factorized pred_lens=96 bash scripts/exp/ETTh1.sh   (factorized encoder feed-forward)
# Limit CPU threads per job: babbage is shared, and many 16-thread jobs fight over the cores.
# Override with e.g. OMP_NUM_THREADS=8 bash scripts/exp/ETTh1.sh
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-$OMP_NUM_THREADS}
seeds=(${seeds:-2023})
model=${model:-SVPNet}
run_type=${run_type:-exp}
gpu=${gpu:-0}
loss=${loss:-L1}
seq_len=${seq_len:-96}
label_len=${label_len:-96}
embed_dim=${embed_dim:-8}
moving_avg=${moving_avg:-'13, 17'}
vary_len=${vary_len:-1}
batch_size=${batch_size:-32}
pred_lens=(${pred_lens:-96 192 336 720})
ffn=${ffn:-dense}
dropout=${dropout:-0.2}
# ablation switches (scripts/ablation/run.sh sets them); defaults are the full model
use_variate_mixer=${use_variate_mixer:-1}
attn_type=${attn_type:-dozer}
linear_trend=${linear_trend:-0}
decomp=${decomp:-1}
attn_proj=${attn_proj:-dense}
attn_rank=${attn_rank:-1}
mixer_pos=${mixer_pos:-after}
variate_layers=${variate_layers:-1}
variate_topk=${variate_topk:-0}
variate_d_model=${variate_d_model:-128}
variate_d_ff=${variate_d_ff:-256}
encoder_depth=${encoder_depth:-2}
des=${des:-}
train_epochs=${train_epochs:-20}

echo "threads=$OMP_NUM_THREADS data=$data gpu=$gpu loss=$loss lr=$lr patch_size=[$patch_size] local_window=$local_window stride=$stride ffn=$ffn dropout=$dropout use_variate_mixer=$use_variate_mixer attn_type=$attn_type linear_trend=$linear_trend decomp=$decomp attn_proj=$attn_proj attn_rank=$attn_rank mixer_pos=$mixer_pos variate_layers=$variate_layers variate_topk=$variate_topk variate_d_model=$variate_d_model variate_d_ff=$variate_d_ff encoder_depth=$encoder_depth train_epochs=$train_epochs des=$des pred_lens=${pred_lens[*]} seeds=${seeds[*]}"

# shellcheck disable=SC2068
for seed in ${seeds[@]}
do
  for pred_len in ${pred_lens[@]}
  do
      echo "seed $seed, pred_len $pred_len"
      # optional smaller batch for the longest horizon (memory), e.g. batch_size_720=16
      bs=$batch_size
      if [ "$pred_len" = 720 ] && [ -n "$batch_size_720" ]; then bs=$batch_size_720; fi
      python run.py --seed $seed --data $data --model $model --batch_size $bs --moving_avg "$moving_avg" \
      --seq_len $seq_len --label_len $label_len --pred_len $pred_len --embed_dim $embed_dim \
      --learning_rate $lr --patch_size "$patch_size" --local_window $local_window --stride $stride --vary_len $vary_len \
      --loss $loss --gpu $gpu --run_type $run_type --ffn $ffn --dropout $dropout \
      --use_variate_mixer $use_variate_mixer --attn_type $attn_type --linear_trend $linear_trend --decomp $decomp --attn_proj $attn_proj --attn_rank $attn_rank --mixer_pos $mixer_pos --variate_layers $variate_layers --variate_topk $variate_topk --variate_d_model $variate_d_model --variate_d_ff $variate_d_ff --encoder_depth $encoder_depth --train_epochs $train_epochs ${des:+--des "$des"}
  done
done
