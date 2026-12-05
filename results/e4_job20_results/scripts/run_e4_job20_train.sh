#!/bin/bash
#SBATCH --job-name=e4_job20_train
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your address>
#SBATCH --partition=sm3090el9_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=02:30:00
#SBATCH --array=0-3
#SBATCH --output=logs/e4_job20_train_%A_%a.out
#SBATCH --error=logs_error/e4_job20_train_%A_%a.err

# E4, job 20 (notes/e4-job20-preregistration.md, v0.0.51): the range-separated response (M_16C2pm_us_d20_rs), trained
# as job 19's arms with job 19's read-outs held (job18.readout_from: nothing is matched).  Two arms, two seeds each:
#   0, 1  rs: job 19's "ours" read-out (results/e4_job19)            -> results/e4_job20
#   2, 3  rs_calibrated: job 19's "calibrated" read-out (results/e4_job19c) -> results/e4_job20c
# Each run is read on job 18's test clusters of 6, 16 and 32 (the model's energies), the probes and the far trimers.
# ~70-90 min a task on a 3090 (job 19's same training: 68-70 min).  On the GPU for job 19's reason: the L-BFGS stage
# stops at a 180-minute wall-clock limit that CPU runs would reach, so the arms would not be trained alike.  A trained
# run's parameters are saved before its readings, so a task that stops is finished by submitting it again
# (sbatch --array=<task> ...).
#
#   mkdir -p results/e4_job20 results/e4_job20c logs logs_error
#   sbatch run_e4_job20_train.sbatch
#
# When every task is done:
#   grep -h "^==\|FAILED\|Traceback\|held from\|test clusters\|seed [01]: " logs/e4_job20_train_<job ID>_*.out
# and send me the output; then run_e4_job20_read.sbatch.

set -uo pipefail
# Leave a venv the submitting shell had active (sbatch copies its PATH): with ~/myenv first on PATH, conda activate
# would leave myenv's python in front of ec's.
if [ -n "${VIRTUAL_ENV:-}" ]; then
    PATH=$(echo "$PATH" | tr : '\n' | grep -vx "$VIRTUAL_ENV/bin" | paste -sd:); unset VIRTUAL_ENV VIRTUAL_ENV_PROMPT
fi
source ~/anaconda3/etc/profile.d/conda.sh
conda activate ec
[ "$(command -v python)" = "$CONDA_PREFIX/bin/python" ] || { echo "python is $(command -v python), not ec's"; exit 1; }
cd ~/EC
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
TASK=${SLURM_ARRAY_TASK_ID:-0}
FAILED=0
step() {      # label, command...: run it, log its time; a failure is logged and the task goes on
    local label=$1 t0
    shift
    t0=$(date +%s)
    echo "== $label: $(date)"
    if ! "$@"; then
        echo "== $label: FAILED"; FAILED=1; return 1
    fi
    echo "== $label: run time $(( $(date +%s) - t0 )) s"
}
harness() {   # config, out_dir, seed
    local R=M_16C2pm_us_d20_rs
    if [ -f "$2/${R}_seed$3.json" ]; then echo "== $R seed $3 ($2): done already"; return 0; fi
    step "$R seed $3 ($2)" python -u scripts/e4_job18.py train --config "$1" --rungs "$R" --seeds "$3" --out_dir "$2"
}

echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Task $TASK"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for f in data/e4/job19_clusters.npz data/e4/probes_wb97mv.npz; do
    [ -f "$f" ] || { echo "no $f (job 19's assemble)"; exit 1; }
done
ls results/e4_job19/matched_M_16C2pm_us_d20_*.pkl results/e4_job19c/matched_M_16C2pm_us_d20_*_liq*.pkl \
    || { echo "job 19's read-out caches are missing"; exit 1; }
mkdir -p results/e4_job20 results/e4_job20c

case "$TASK" in
    0|1) harness configs/e4_job20.yaml results/e4_job20 "$TASK" ;;
    2|3) harness configs/e4_job20c.yaml results/e4_job20c $((TASK - 2)) ;;
    *) echo "unknown task $TASK"; exit 1 ;;
esac
echo "Completed at $(date)"
exit $FAILED
