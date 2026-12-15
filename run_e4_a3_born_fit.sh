#!/bin/bash
#SBATCH --job-name=e4_a3_bornfit
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/e4_a3_bornfit_%A_%a.out
#SBATCH --error=logs_error/e4_a3_bornfit_%A_%a.err

# Phase A, A3, exploratory (15 Dec 2026): the read-out of ours_calibrated seed 0 refitted with VASP's Born charges on
# 15 of A1's 20 WP5 cells, the torques read on the other 5 (scripts/e4_a3_born_fit.py).  One variant a task:
#   0 last, w_born 0.1    1 last, w_born 1e-3    2 readout, w_born 0.1    3 readout, w_born 1e-3
# A 3090, not CPUs: one force evaluation of a 64-molecule cell takes ~15 s on 8 cores (11491173), and one evaluation
# of the objective needs ~16 of them for each of the 15 cells (forces at four fields and their gradients), ~1 h a step.
# On the s004 reservation, behind ELECTRA:  sbatch --reservation=<its name> --nice=100000 run_e4_a3_born_fit.sh
# BORNFIT_ARGS adds arguments (e.g. "--resume" after a run stopped on the clock: it starts from its checkpoint).

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_autotune_level=0"
VARIANTS=(last last readout readout)
WEIGHTS=(0.1 0.001 0.1 0.001)
T=${SLURM_ARRAY_TASK_ID:-0}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Task: $T"
nvidia-smi -L || true
python -u scripts/e4_a3_born_fit.py fit --variant "${VARIANTS[$T]}" --w_born "${WEIGHTS[$T]}" ${BORNFIT_ARGS:-}
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
