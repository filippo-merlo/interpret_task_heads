#!/usr/bin/env bash
# The whole study over the given GPUs (nvidia-smi indices): each stage of scripts/pipeline.py as one queue of
# tasks (largest first, one task per job), with the CPU steps in between: the five best instructions after
# ``instructions``, the task words after ``prepare``, the shared set after ``patch``, the report at the end.
# Done steps are skipped, so the run can be restarted. STEPS limits the run to some steps.
#   scripts/run.sh 0 3 5
#   STEPS="instructions choose" scripts/run.sh 0 3 5
#   setsid nohup scripts/run.sh 0 3 5 > logs/run.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || { echo "usage: scripts/run.sh GPU [GPU ...]"; exit 1; }
mkdir -p logs
PY=.venv/bin/python
STEPS=${STEPS:-"instructions choose prepare lists patch sets shared report"}
want() { [[ " $STEPS " == *" $1 "* ]]; }

stage() {
    local name=$1 Q=logs/queue_$1
    shift
    $PY scripts/pipeline.py "$name" --pending > "$Q" || exit 1
    echo "[$(date '+%F %T')] $name: $(wc -l < "$Q") tasks queued"
    next_task() {
        ( flock 9; line=$(head -n 1 "$Q"); [ -n "$line" ] && sed -i 1d "$Q"; echo "$line" ) 9> "$Q.lock"
    }
    worker() {
        local gpu=$1 task
        while task=$(next_task) && [ -n "$task" ]; do
            $PY scripts/pipeline.py "$name" --gpu "$gpu" --tasks "$task" > "logs/${name}_$task.log" 2>&1
            echo "[$(date '+%F %T')] $name $task on GPU $gpu: exit $?"
        done
    }
    for gpu in "$@"; do worker "$gpu" & done
    wait
}

want instructions && stage instructions "$@"
want choose && $PY scripts/instructions.py
if want prepare; then
    [ -f data/readings/wikitext.npz ] || $PY scripts/task_words.py read --gpu "$1" --wikitext --tasks
    stage prepare "$@"
fi
want lists && $PY scripts/task_words.py lists
want patch && stage patch "$@"
want sets && $PY scripts/shared.py sets
want shared && stage shared "$@"
want report && $PY scripts/report.py
echo "[$(date '+%F %T')] done: $STEPS"
