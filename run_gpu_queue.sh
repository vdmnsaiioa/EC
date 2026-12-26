#!/bin/bash
#SBATCH --job-name=gpu_queue
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=7-00:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --array=0-9
#SBATCH --output=logs/gpu_queue_%A_%a.out
#SBATCH --error=logs_error/gpu_queue_%A_%a.err

# One worker a GPU for 7 days (25 Dec 2026). A worker takes the tasks of queue/todo one after another, in name order, so
# work can be added while it runs: put a bash file into queue/todo (write it elsewhere, then mv it in).
#   queue/todo -> queue/running -> queue/done or queue/failed; a task's output: queue/logs/<task>.log
# A task that is running when the job ends goes back to queue/todo (the trainings continue from their checkpoints).
# A worker with nothing to do for QUEUE_IDLE_HOURS (24) ends and frees its GPU.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
Q=queue; mkdir -p $Q/todo $Q/running $Q/done $Q/failed $Q/logs
W=${SLURM_ARRAY_TASK_ID:-0}; IDLE=$(( ${QUEUE_IDLE_HOURS:-24} * 3600 )); POLL=${QUEUE_POLL:-60}
CUR=""; PID=""
back() {
    trap - TERM INT
    if [ -n "$CUR" ]; then
        [ -n "$PID" ] && { pkill -TERM -P "$PID" 2>/dev/null; kill -TERM "$PID" 2>/dev/null; sleep 5; }
        mv "$Q/running/$CUR" "$Q/todo/$CUR" 2>/dev/null && echo "== $(date): $CUR handed back"
    fi
    exit 0
}
trap back TERM INT
echo "worker $W on $(hostname), $(date), job ${SLURM_JOB_ID:-none}"
nvidia-smi -L 2>/dev/null || true
LAST=$(date +%s)
while true; do
    CUR=""
    for f in "$Q"/todo/*.sh; do
        [ -e "$f" ] || continue
        n=$(basename "$f")
        if mv "$f" "$Q/running/$n" 2>/dev/null; then CUR=$n; break; fi
    done
    if [ -z "$CUR" ]; then
        [ $(( $(date +%s) - LAST )) -ge "$IDLE" ] && { echo "== $(date): nothing to do, worker $W ends"; exit 0; }
        sleep "$POLL" & wait $!
        continue
    fi
    echo "== $(date): $CUR starts"
    bash "$Q/running/$CUR" >> "$Q/logs/${CUR%.sh}.log" 2>&1 &
    PID=$!; wait "$PID"; S=$?; PID=""
    if [ "$S" -eq 0 ]; then mv "$Q/running/$CUR" "$Q/done/$CUR"; else mv "$Q/running/$CUR" "$Q/failed/$CUR"; fi
    echo "== $(date): $CUR ended, exit $S"
    LAST=$(date +%s)
done
