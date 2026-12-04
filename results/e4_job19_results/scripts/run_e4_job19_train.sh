#!/bin/bash
#SBATCH --job-name=e4_job19_train
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your address>
#SBATCH --partition=sm3090el9_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/e4_job19_train_%A_%a.out
#SBATCH --error=logs_error/e4_job19_train_%A_%a.err

# E4, job 19 (notes/e4-job19-preregistration.md): our arms trained on the reference's labels of job 18's clusters of
# 1-6 molecules, with the pins fitted to its monomer (configs/e4_job19.yaml, configs/e4_job19c.yaml).  Two seeds each:
#   0, 1  ours: E4's model's rung, its read-out matched on the reference's far probes (seeds 0, 1)
#   2, 3  ours calibrated: the same, then on the 60 calibration clusters' whole polarisability (seeds 0, 1)
#   4     the dagger: the pins, no response (seeds 0 and 1)
#   5     our learned charges and E_0 alone (seeds 0 and 1)
# Each run is read on the test clusters of 6, 16 and 32 molecules (the model's energies; the reference's labels come
# after), the probes and the far trimers.  ~1-2 h a task on a 3090 (job 18: 30-70 min a training; its readings now stop
# at 32 molecules).  Why not CPUs: the L-BFGS stage stops at a wall-clock limit (180 min) that a GPU run never reaches;
# on CPUs it would, and the arms would no longer be trained alike (a local timing of E_0 alone, ~1 s an Adam step on two
# cores, puts its L-BFGS stage near or past that limit even on 24).  A step whose output exists is skipped and a
# trained run's parameters are saved before its readings, so a task that stops is finished by submitting it again
# (sbatch --array=<task> ...).  A failed step is logged and the task goes on.
#
# Needs data/e4/job19_clusters.npz and data/e4/probes_wb97mv.npz (python scripts/e4_job19.py assemble, run AFTER the
# calibration labels for tasks 2-3: they stop if the calibration clusters' polarisability is missing) and the env ec.
#
#   mkdir -p results/e4_job19 results/e4_job19c logs logs_error
#   sbatch run_e4_job19_train.sbatch
#
# When every task is done:
#   grep -h "^==\|FAILED\|Traceback\|test clusters\|seed [01]: \|final" logs/e4_job19_train_<job ID>_*.out
# and send me the output.

set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate ec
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
harness() {   # config, out_dir, rung, seed
    if [ -f "$2/${3}_seed$4.json" ]; then echo "== $3 seed $4 ($2): done already"; return 0; fi
    step "$3 seed $4 ($2)" python -u scripts/e4_job18.py train --config "$1" --rungs "$3" --seeds "$4" --out_dir "$2"
}

echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Task $TASK"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ ! -f data/e4/job19_clusters.npz ]; then
    echo "no data/e4/job19_clusters.npz: run python scripts/e4_job19.py assemble"; exit 1
fi
mkdir -p results/e4_job19 results/e4_job19c

case "$TASK" in
    0|1) harness configs/e4_job19.yaml results/e4_job19 M_16C2pm_us_d20 "$TASK" ;;
    2|3) harness configs/e4_job19c.yaml results/e4_job19c M_16C2pm_us_d20 $((TASK - 2)) ;;
    4) for S in 0 1; do harness configs/e4_job19.yaml results/e4_job19 M_16pm_us_d20 $S; done ;;
    5) for S in 0 1; do
           harness configs/e4_job19.yaml results/e4_job19 M_1w100 $S
           harness configs/e4_job19.yaml results/e4_job19 M_inf $S
       done ;;
    *) echo "unknown task $TASK"; exit 1 ;;
esac

echo "Completed at $(date)"
exit $FAILED
