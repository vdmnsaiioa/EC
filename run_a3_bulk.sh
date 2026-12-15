#!/bin/bash
#SBATCH --job-name=e4_a3_bulk
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=48:00:00
#SBATCH --array=0-13
#SBATCH --output=logs/e4_a3_bulk_%A_%a.out
#SBATCH --error=logs_error/e4_a3_bulk_%A_%a.err

# Exploratory (15 Dec 2026): the bulk diagnosis (scripts/e4_a3_bulk.py, configs/e4_a3_bulk.yaml,
# notes/e4-a3-bulk-diagnosis.md). One task a "variant:arm:seed" of the config's task list (or of A3B_TASKS, a
# space-separated list of the same): a variant's run is trained, then scored; "a3" (a registered run) is only scored.
# Training data only (A1's clusters and cells, training and validation splits); no test structure, no guard needed.
#   sbatch --reservation=<its name> run_a3_bulk.sh                                      # Phase 1: tasks 0-13
#   A3B_TASKS="f128:ours_calibrated:0" sbatch --reservation=<name> --array=0 run_a3_bulk.sh   # Phase 2, by hand
#   python scripts/e4_a3_bulk.py report                                                  # login node, afterwards
# A task whose run and score exist exits at once, so the array can be sent again.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
T=${SLURM_ARRAY_TASK_ID:-0}
if [ -n "${A3B_TASKS:-}" ]; then
    read -r -a TASKS <<< "$A3B_TASKS"
else
    read -r -a TASKS <<< "$(python - <<'PY'
import yaml
print(" ".join(yaml.safe_load(open("configs/e4_a3_bulk.yaml"))["tasks"]))
PY
)"
fi
TASK=${TASKS[$T]:?no task $T (${#TASKS[@]} tasks)}
IFS=: read -r VARIANT ARM SEED <<< "$TASK"
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Task $T: $VARIANT $ARM seed $SEED"
nvidia-smi -L || true
STATUS=0
if [ "$VARIANT" != "a3" ]; then
    python -u scripts/e4_a3_bulk.py train --variant "$VARIANT" --arm "$ARM" --seed "$SEED" || STATUS=$?
fi
if [ "$STATUS" -eq 0 ]; then
    python -u scripts/e4_a3_bulk.py score --variant "$VARIANT" --arm "$ARM" --seed "$SEED" || STATUS=$?
fi
echo "== done: $(date), exit $STATUS"
exit $STATUS
