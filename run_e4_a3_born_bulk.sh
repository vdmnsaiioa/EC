#!/bin/bash
#SBATCH --job-name=e4_a3_bornbulk
#SBATCH --partition=xeon24el9_512,xeon24el9_week,xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/e4_a3_bornbulk_%A_%a.out
#SBATCH --error=logs_error/e4_a3_bornbulk_%A_%a.err

# Phase A, A3, exploratory (16 Dec 2026): the Born-refitted read-out put back into ours_calibrated seed 0, E_0
# unchanged, scored at zero field on A1's training and validation cells and clusters (scripts/e4_a3_born_bulk.py).
#   0: the output layers' refit (w 0.1)   1: the whole read-out's refit (w 0.1)   2: control, the registered read-out
# CPU: one force evaluation of a 64-molecule cell is ~15 s on 8 cores (11491173); 210 cells and 2020 clusters.

set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
cd ~/EC
conda activate ec
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export JAX_PLATFORMS=cpu
FITS=(last_w0.1 readout_w0.1 last_w0.1)
EXTRA=("" "" "--control")
T=${SLURM_ARRAY_TASK_ID:-0}
echo "e4_a3_bornbulk task $T (${FITS[$T]} ${EXTRA[$T]}) on $(hostname), $(date), $(git rev-parse --short HEAD)"
python -u scripts/e4_a3_born_bulk.py --fit "results/e4_a3_born/fit/ours_calibrated_seed0_${FITS[$T]}" ${EXTRA[$T]}
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
