#!/usr/bin/env bash
# Run experiment jobs one after another, each on the first GPU with enough free memory.
#
# Usage (from the repo root):
#   nohup bash scripts/exp/queue.sh scripts/exp/jobs/<file>.txt > /dev/null 2>&1 &
#   cat queue.log          # what started, where, retries
#
# Jobs file: one job per line, `#` lines and blank lines ignored:
#   <free MB needed>|<log name>|<settings and script, without gpu=>
#   14000|elec_vl3_336|variate_layers=3 ffn=factorized pred_lens=336 bash scripts/exp/Electricity.sh
#
# Safeguards:
# - free memory = the lowest of 3 readings, 1 minute apart (a job that is still loading data looks small);
# - after a launch, wait 15 minutes so that job reaches its peak memory before the next check;
# - a job whose log shows a CUDA out-of-memory error is queued again, up to 3 tries.
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True reduces fragmentation; it does not change results.

jobs_file=${1:?usage: bash scripts/exp/queue.sh <jobs file>}
gpus=(${GPUS:-0 1})          # GPUs to use, e.g. GPUS="1" to keep GPU 0 free
settle=${SETTLE:-900}        # seconds to wait after a launch
poll=${POLL:-300}            # seconds between checks while waiting for memory
qlog=${QUEUE_LOG:-queue.log}
gap=${CHECK_GAP:-60}          # seconds between the 3 memory readings

min_free() {
  local m=999999 f i
  for i in 1 2 3; do
    f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1")
    [ "$f" -lt "$m" ] && m=$f
    [ "$i" -lt 3 ] && sleep "$gap"
  done
  echo "$m"
}

lines=()
while IFS= read -r l; do
  case "$l" in ''|'#'*|' '*'#'*) continue ;; esac
  lines+=("$l")
done < "$jobs_file"
echo "$(date) queue start: ${#lines[@]} jobs from $jobs_file" >> "$qlog"

for line in "${lines[@]}"; do
  IFS='|' read -r need name cmd <<< "$line"
  for attempt in 1 2 3; do
    gpu=""
    while [ -z "$gpu" ]; do
      for g in "${gpus[@]}"; do
        if [ "$(min_free "$g")" -gt "$need" ]; then gpu=$g; break; fi
      done
      [ -z "$gpu" ] && sleep "$poll"
    done
    echo "$(date) start $name (try $attempt) on GPU $gpu: $cmd" >> "$qlog"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup bash -c "gpu=$gpu $cmd" > "$name.log" 2>&1 &
    sleep "$settle"
    grep -q "OutOfMemoryError" "$name.log" || break
    if [ "$attempt" -lt 3 ]; then echo "$(date) $name ran out of memory, queued again" >> "$qlog"
    else echo "$(date) $name ran out of memory 3 times, skipped" >> "$qlog"; fi
  done
done
echo "$(date) queue done: all jobs started" >> "$qlog"
