# Random Seeds
seeds=(2023)
data=electricity
model=SVPNet
seq_len=96
label_len=96
embed_dim=8
moving_avg='13, 17'
vary_len=1
lr=1e-4
batch_size=32
patch_size1='58'
patch_size2='96'
# Dozer attention parameters
local_window=1
stride=2
# shellcheck disable=SC2068

for seed in ${seeds[@]}
do
      echo $seed
      echo $patch_size1
      #----------------------------------predict length 96---------------------------------------
      python run.py --seed $seed --data $data --model $model --batch_size $batch_size --moving_avg "$moving_avg" \
      --seq_len $seq_len --label_len $label_len --pred_len 96 --embed_dim $embed_dim \
      --learning_rate $lr --patch_size "$patch_size1" --local_window $local_window --stride $stride --vary_len $vary_len

      #----------------------------------predict length 192---------------------------------------
      python run.py --seed $seed --data $data --model $model --batch_size $batch_size --moving_avg "$moving_avg" \
      --seq_len $seq_len --label_len $label_len --pred_len 192 --embed_dim $embed_dim \
      --learning_rate $lr --patch_size "$patch_size1" --local_window $local_window --stride $stride --vary_len $vary_len

      #----------------------------------predict length 336---------------------------------------
      python run.py --seed $seed --data $data --model $model --batch_size $batch_size --moving_avg "$moving_avg" \
      --seq_len $seq_len --label_len $label_len --pred_len 336 --embed_dim $embed_dim \
      --learning_rate $lr --patch_size "$patch_size1" --local_window $local_window --stride $stride --vary_len $vary_len

      #----------------------------------predict length 720---------------------------------------
      python run.py --seed $seed --data $data --model $model --batch_size 16 --moving_avg "$moving_avg" \
      --seq_len $seq_len --label_len $label_len --pred_len 720 --embed_dim $embed_dim \
      --learning_rate $lr --patch_size "$patch_size1" --local_window $local_window --stride $stride --vary_len $vary_len

      echo $seed
      echo $patch_size2
      #----------------------------------predict length 96---------------------------------------
      python run.py --seed $seed --data $data --model $model --batch_size $batch_size --moving_avg "$moving_avg" \
      --seq_len $seq_len --label_len $label_len --pred_len 96 --embed_dim $embed_dim \
      --learning_rate $lr --patch_size "$patch_size2" --local_window $local_window --stride $stride --vary_len $vary_len

      #----------------------------------predict length 192---------------------------------------
      python run.py --seed $seed --data $data --model $model --batch_size $batch_size --moving_avg "$moving_avg" \
      --seq_len $seq_len --label_len $label_len --pred_len 192 --embed_dim $embed_dim \
      --learning_rate $lr --patch_size "$patch_size2" --local_window $local_window --stride $stride --vary_len $vary_len

      #----------------------------------predict length 336---------------------------------------
      python run.py --seed $seed --data $data --model $model --batch_size $batch_size --moving_avg "$moving_avg" \
      --seq_len $seq_len --label_len $label_len --pred_len 336 --embed_dim $embed_dim \
      --learning_rate $lr --patch_size "$patch_size2" --local_window $local_window --stride $stride --vary_len $vary_len

      #----------------------------------predict length 720---------------------------------------
      python run.py --seed $seed --data $data --model $model --batch_size 16 --moving_avg "$moving_avg" \
      --seq_len $seq_len --label_len $label_len --pred_len 720 --embed_dim $embed_dim \
      --learning_rate $lr --patch_size "$patch_size2" --local_window $local_window --stride $stride --vary_len $vary_len
done