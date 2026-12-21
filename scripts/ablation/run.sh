# Ablation runs (Dozerformer-style: change one part of the full model at a time).
# Every variant uses the paper setting of its dataset (scripts/exp/<data>.sh, factorized FFN, paper loss)
# and is logged with run_type=ablation and a des tag, so it never mixes with the main-table runs.
#
# Usage:  gpu=0 bash scripts/ablation/run.sh <dataset> [variant ...]
#   dataset: ETTh1 | ETTm1 | Weather | Electricity
#   variant: noVM single_min single_max local stride full   (default: all six)
#   e.g.    gpu=1 pred_lens='96 192' bash scripts/ablation/run.sh ETTm1 local stride
#
#   noVM        Variate Mixer removed
#   single_min  one scale, smallest patch size of the dataset
#   single_max  one scale, largest patch size of the dataset
#   local       Dozer pattern with the local part only (stride 0)
#   stride      Dozer pattern with the strided part only (local window 0)
#   full        full attention instead of the Dozer pattern
# The dense-FFN variant is in Table ablation_ffn (runs of the earlier main table).
# no set -e: one failed run should not stop the remaining variants
data=$1; shift || true
variants=${*:-noVM single_min single_max local stride full}

case $data in
  ETTh1)       script=ETTh1.sh;       loss_=MSE; patches='24, 48, 96' ;;
  ETTm1)       script=ETTm1.sh;       loss_=L1;  patches='12, 16' ;;
  Weather)     script=Weather.sh;     loss_=L1;  patches='12, 96' ;;
  Electricity) script=Electricity.sh; loss_=L1;  patches='58, 96' ;;
  *) echo "unknown dataset '$data' (ETTh1, ETTm1, Weather, Electricity)"; exit 1 ;;
esac
p_min=${patches%%,*}
p_max=${patches##*, }
dir=$(dirname "$0")/../exp

for v in $variants; do
  echo "=== $data: $v"
  case $v in
    noVM)       use_variate_mixer=0 ;;
    single_min) patch_size=$p_min ;;
    single_max) patch_size=$p_max ;;
    local)      stride=0 ;;
    stride)     local_window=0 ;;
    full)       attn_type=full ;;
    *) echo "unknown variant '$v'"; exit 1 ;;
  esac
  # a subshell per variant, so one variant's override never leaks into the next
  ( export ffn=factorized loss=$loss_ run_type=ablation des=$v \
           ${use_variate_mixer:+use_variate_mixer} ${patch_size:+patch_size} ${stride:+stride} \
           ${local_window:+local_window} ${attn_type:+attn_type}
    bash "$dir/$script" )
  unset use_variate_mixer patch_size stride local_window attn_type
done
