# Parameter sensitivity (Dozerformer-style, its Sec. 4.5.1): change one setting of the full model at H=720.
# Every run uses the paper setting of its dataset (scripts/exp/<data>.sh, factorized FFN, paper loss) and is
# logged with run_type=ablation and des=sens_<param><value>, so it never mixes with the main-table runs.
# The value of the main model is not rerun: the table takes it from the main-table run.
#
# Usage:  gpu=0 bash scripts/sensitivity/run.sh <dataset> [param ...]
#   dataset: Weather | ETTh1
#   param:   w (local window) | r (stride) | D (model width, embed_dim)   (default: all three)
# All runs of one call start in parallel (one process each) and the script waits for them.
#   e.g.  gpu=0 nohup bash scripts/sensitivity/run.sh Weather > sens_Weather.log 2>&1 &
data=$1; shift || true
params=${*:-w r D}
H=${H:-720}

case $data in
  Weather) script=Weather.sh; loss_=L1;  main_w=3; main_r=3; main_D=8 ;;
  ETTh1)   script=ETTh1.sh;   loss_=MSE; main_w=3; main_r=7; main_D=8 ;;
  *) echo "unknown dataset '$data' (Weather, ETTh1)"; exit 1 ;;
esac
W_VALUES=${W_VALUES:-'1 3 5 7'}
R_VALUES=${R_VALUES:-'1 2 3 5'}
D_VALUES=${D_VALUES:-'4 8 16'}
dir=$(dirname "$0")/../exp
logs=${logs:-logs/sensitivity}
mkdir -p "$logs"

launch() {  # launch <param> <value> <var>=<value>
  local name=sens_$1$2
  echo "=== $data H=$H: $name ($3)"
  ( export ffn=factorized loss=$loss_ run_type=ablation des=$name pred_lens=$H "$3"
    bash "$dir/$script" ) > "$logs/${data}_${name}_H$H.log" 2>&1 &
}

for p in $params; do
  case $p in
    w) for v in $W_VALUES; do [ "$v" = "$main_w" ] || launch w "$v" local_window=$v; done ;;
    r) for v in $R_VALUES; do [ "$v" = "$main_r" ] || launch r "$v" stride=$v; done ;;
    D) for v in $D_VALUES; do [ "$v" = "$main_D" ] || launch D "$v" embed_dim=$v; done ;;
    *) echo "unknown param '$p' (w, r, D)"; exit 1 ;;
  esac
done
wait
echo "all $data sensitivity runs finished; logs in $logs"
