#!/usr/bin/env bash
# The whole pipeline: the 14 tasks as one queue over the given GPUs (nvidia-smi indices), one task per job
# (scripts/pipeline.py), then the report. Done stages are skipped, so the run can be restarted.
#   scripts/run.sh 0 3 5
#   setsid nohup scripts/run.sh 0 3 5 > logs/run.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || { echo "usage: scripts/run.sh GPU [GPU ...]"; exit 1; }
mkdir -p logs
Q=logs/queue
# largest datasets first, so the GPUs finish together
printf '%s\n' english-spanish english-german english-french synonym antonym landmark-country park-country \
    product-company present-past next_item prev_item singular-plural country-capital country-currency > "$Q"
next_task() {
    ( flock 9; line=$(head -n 1 "$Q"); [ -n "$line" ] && sed -i 1d "$Q"; echo "$line" ) 9> "$Q.lock"
}
worker() {
    local gpu=$1 task
    while task=$(next_task) && [ -n "$task" ]; do
        .venv/bin/python scripts/pipeline.py --gpu "$gpu" --tasks "$task" > "logs/$task.log" 2>&1
        echo "[$(date '+%F %T')] $task on GPU $gpu: exit $?"
    done
}
for gpu in "$@"; do worker "$gpu" & done
wait
.venv/bin/python scripts/report.py
