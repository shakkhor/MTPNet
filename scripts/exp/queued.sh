#!/usr/bin/env bash
# Long-running job queue: starts waiting jobs whenever a GPU has room, until every job is done or failed,
# then keeps watching for new jobs files.
#
#   nohup bash scripts/exp/queued.sh > /dev/null 2>&1 &     # start (from the repo root); one instance only
#   bash scripts/exp/queued.sh status                        # what is done, running, waiting, failed
#   bash scripts/exp/queued.sh stop                          # stop the queue (running jobs keep going)
#   bash scripts/exp/queued.sh retry                         # put every failed job back in the queue
#
# Jobs: every *.txt in $JOBS_DIR (default scripts/exp/jobs/queue), read again on every pass, so a new file or
# line is picked up without a restart. Files are taken in name order, lines top to bottom. One job per line:
#   <free MB needed>|<unique name>|<settings and script, without gpu=>
# `#` lines and blank lines are ignored. A job is identified by its name: a finished name never runs again.
#
# State lives in $STATE_DIR (default queue_state/): <name>.status (running / done / failed), <name>.tries,
# <name>.pid, <name>.exit; job output in $LOG_DIR/<name>.log; the queue's own log in $STATE_DIR/queue.log.
# A restart picks up the state: jobs still running are watched again, jobs that died without an exit code are
# queued again.
#
# Rules: free memory per GPU = lowest of 3 readings; a job starts on the GPU with the most free memory that
# fits it, at most $MAX_PER_GPU queue jobs per GPU; the first waiting job that fits starts, so small jobs are
# not stuck behind big ones; after a launch, wait $SETTLE seconds so the job reaches its peak memory.
# A job that exits with a CUDA out-of-memory error or a lost W&B connection is queued again, up to $MAX_TRIES
# starts; any other error marks it failed (the error line goes to queue.log).

JOBS_DIR=${JOBS_DIR:-scripts/exp/jobs/queue}
STATE_DIR=${STATE_DIR:-queue_state}
LOG_DIR=${LOG_DIR:-logs}
GPUS=${GPUS:-"0 1"}
MAX_PER_GPU=${MAX_PER_GPU:-4}
MAX_TRIES=${MAX_TRIES:-3}
SETTLE=${SETTLE:-300}       # seconds after a launch
POLL=${POLL:-120}           # seconds between passes
CHECK_GAP=${CHECK_GAP:-20}  # seconds between the 3 memory readings

mkdir -p "$STATE_DIR" "$LOG_DIR"
QLOG="$STATE_DIR/queue.log"
LOCK="$STATE_DIR/queue.pid"
log() { echo "$(date '+%F %T') $*" >> "$QLOG"; }
alive() { [ -n "$1" ] && kill -0 "$1" 2>/dev/null; }
status_of() { cat "$STATE_DIR/$1.status" 2>/dev/null || echo waiting; }

# all job lines, name order of files, as need|name|cmd
job_lines() {
  local f l
  for f in "$JOBS_DIR"/*.txt; do
    [ -f "$f" ] || continue
    while IFS= read -r l || [ -n "$l" ]; do
      case "$l" in ''|'#'*) continue ;; esac
      echo "$l"
    done < "$f"
  done
}

show_status() {
  local need name cmd st n_done=0 n_run=0 n_wait=0 n_fail=0
  while IFS='|' read -r need name cmd; do
    st=$(status_of "$name")
    case "$st" in
      done) n_done=$((n_done + 1)) ;;
      running) n_run=$((n_run + 1)); echo "running  $name (GPU $(cat "$STATE_DIR/$name.gpu" 2>/dev/null))" ;;
      failed) n_fail=$((n_fail + 1)); echo "FAILED   $name: $(grep -E 'Error|not found' "$LOG_DIR/$name.log" 2>/dev/null | tail -1 | cut -c1-150)" ;;
      *) n_wait=$((n_wait + 1)) ;;
    esac
  done < <(job_lines)
  echo "done $n_done | running $n_run | waiting $n_wait | failed $n_fail"
  if alive "$(cat "$LOCK" 2>/dev/null)"; then echo "queue: running (pid $(cat "$LOCK"))"; else echo "queue: NOT running"; fi
}

case "${1:-run}" in
  status) show_status; exit 0 ;;
  retry)  # put every failed job back in the queue
    for f in "$STATE_DIR"/*.status; do
      [ -f "$f" ] && [ "$(cat "$f")" = failed ] && rm -f "$f" "${f%.status}.tries" && echo "requeued $(basename "$f" .status)"
    done; exit 0 ;;
  stop) p=$(cat "$LOCK" 2>/dev/null); alive "$p" && kill "$p" && echo "queue stopped (jobs keep running)"; exit 0 ;;
  run) ;;
  *) echo "usage: $0 [run|status|stop|retry]"; exit 1 ;;
esac

# jobs inherit this shell's environment: make sure python is the project's (a queue started without the venv
# made every job exit 127, "python: command not found")
if ! command -v python > /dev/null && [ -f .venv/bin/activate ]; then . .venv/bin/activate; fi
if ! command -v python > /dev/null; then echo "python not found: activate the project's environment first"; exit 1; fi
if alive "$(cat "$LOCK" 2>/dev/null)"; then echo "queue already running (pid $(cat "$LOCK"))"; exit 1; fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"; log "queue stopped"; exit 0' TERM INT
log "queue started (pid $$), jobs from $JOBS_DIR"

min_free() {
  local m=999999 f i
  for i in 1 2 3; do
    f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" | tr -dc '0-9')
    [ -n "$f" ] && [ "$f" -lt "$m" ] && m=$f
    [ "$i" -lt 3 ] && sleep "$CHECK_GAP"
  done
  echo "$m"
}

# look at every job marked running: finished, still going, or died
reap() {
  local need name cmd pid code tries lg
  while IFS='|' read -r need name cmd; do
    [ "$(status_of "$name")" = running ] || continue
    pid=$(cat "$STATE_DIR/$name.pid" 2>/dev/null)
    alive "$pid" && continue
    lg="$LOG_DIR/$name.log"
    code=$(cat "$STATE_DIR/$name.exit" 2>/dev/null)
    tries=$(cat "$STATE_DIR/$name.tries" 2>/dev/null || echo 0)
    # one job = one run; run.py prints mse:..., mae:... only after the test, so that line means done whatever the
    # exit code (a script edited on disk while it runs can make bash exit with an error after the run finished)
    if [ -n "$code" ] && grep -q "mse:" "$lg" 2>/dev/null; then
      echo done > "$STATE_DIR/$name.status"; log "done $name"
    elif [ -z "$code" ] || grep -qE "OutOfMemoryError|CUDA out of memory|wandb.*(timed out|Timed out|HTTP 5)" "$lg" 2>/dev/null; then
      if [ "$tries" -ge "$MAX_TRIES" ]; then
        echo failed > "$STATE_DIR/$name.status"; log "FAILED $name after $tries tries: $(grep -E 'Error' "$lg" | tail -1 | cut -c1-200)"
      else
        rm -f "$STATE_DIR/$name.status"; log "retry $name (try $tries ended: ${code:-no exit code}, $(grep -oE 'OutOfMemoryError|CUDA out of memory|wandb' "$lg" | head -1))"
      fi
    else
      echo failed > "$STATE_DIR/$name.status"; log "FAILED $name (exit $code): $(grep -E 'Error|not found' "$lg" | tail -1 | cut -c1-200)"
    fi
  done < <(job_lines)
}

running_on() {  # queue jobs running on GPU $1
  local n=0 f name
  for f in "$STATE_DIR"/*.status; do
    [ -f "$f" ] || continue
    [ "$(cat "$f")" = running ] || continue
    name=$(basename "$f" .status)
    [ "$(cat "$STATE_DIR/$name.gpu" 2>/dev/null)" = "$1" ] && n=$((n + 1))
  done
  echo "$n"
}

launch() {  # $1 name, $2 gpu, $3 cmd
  local name=$1 g=$2 cmd=$3 tries
  tries=$(( $(cat "$STATE_DIR/$name.tries" 2>/dev/null || echo 0) + 1 ))
  echo "$tries" > "$STATE_DIR/$name.tries"
  echo "$g" > "$STATE_DIR/$name.gpu"
  rm -f "$STATE_DIR/$name.exit"
  echo running > "$STATE_DIR/$name.status"
  nohup bash -c "gpu=$g $cmd; echo \$? > '$STATE_DIR/$name.exit'" > "$LOG_DIR/$name.log" 2>&1 &
  echo $! > "$STATE_DIR/$name.pid"
  log "start $name on GPU $g (try $tries): $cmd"
}

while true; do
  reap
  # free memory and open slots per GPU, measured once per pass
  # entries gpu:free MB:open slots; every launch in this pass is charged its declared need, so several jobs can
  # start at once without overfilling a GPU before they reach their peak memory
  free_list=""
  for g in $GPUS; do
    slots=$((MAX_PER_GPU - $(running_on "$g")))
    if [ "$slots" -gt 0 ]; then free_list="$free_list $g:$(min_free "$g"):$slots"; fi
  done
  started=0
  while IFS='|' read -r need name cmd; do
    [ "$(status_of "$name")" = waiting ] || continue
    best=""; best_free=0
    for gfs in $free_list; do
      g=${gfs%%:*}; rest=${gfs#*:}; f=${rest%%:*}; s=${rest#*:}
      if [ "$s" -gt 0 ] && [ "$f" -gt "$need" ] && [ "$f" -gt "$best_free" ]; then best=$g; best_free=$f; fi
    done
    [ -n "$best" ] || continue
    launch "$name" "$best" "$cmd"; started=$((started + 1))
    new_list=""
    for gfs in $free_list; do
      g=${gfs%%:*}; rest=${gfs#*:}; f=${rest%%:*}; s=${rest#*:}
      if [ "$g" = "$best" ]; then f=$((f - need)); s=$((s - 1)); fi
      new_list="$new_list $g:$f:$s"
    done
    free_list=$new_list
  done < <(job_lines)
  if [ "$started" -gt 0 ]; then sleep "$SETTLE"; else sleep "$POLL"; fi
done
