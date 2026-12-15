#!/bin/bash
#SBATCH --job-name=e4_a3_read
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512,xeon24el9_week,xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --array=0-26
#SBATCH --output=logs/e4_a3_read_%A_%a.out
#SBATCH --error=logs_error/e4_a3_read_%A_%a.err

# Phase A, A3: every arm's predictions on A2a's test structures (scripts/e4_a3_read.py; model-only, positions only,
# never a label), on CPUs as job 19's readings ran (CLAUDE.md: the readings run on CPUs).  The readings themselves are
# NumPy on the login node afterwards: python scripts/e4_a3_read.py read.
#   tasks 0-11   our four arms x seeds 0-2 (task = 3 * arm + seed; arms ours, ours_calibrated, dagger, learned_q):
#                scripts/e4_a3_read.py predict, every part (T0, the pairs and test clusters, the response set, the
#                test cells with eps_inf, the slabs, the cells under T5's field); A3_PARTS=a,b to send some only
#   tasks 12-26  the five MACE arms x seeds 0-2 (task = 12 + 3 * arm + seed; arms mace, maceles, maceles_patched,
#                lesdip, polarmace), each <arm>_s<seed>_stagetwo.model (job 19's choice):
#                baselines/mace/job19_read.py (T1, T8, T2's response set) and its --t0, then
#                baselines/mace/a3_periodic.py (the cells, the slabs; PolarMACE's field input)
# Every step skips what it has written, and a model not trained yet is skipped, so the array can be sent again.
#   sbatch run_e4_a3_read.sh                       # all
#   sbatch --array=16,17 run_e4_a3_read.sh         # MACE-LES seeds 1 and 2, once trained
# Seeds 3-4 (section 1's top-up): A3_SEEDS="3 4", as run_a3_mace.sh (task % 3 picks from the list), e.g. LES with
# dipoles and PolarMACE:  A3_SEEDS="3 4" sbatch --array=21,22,24,25 run_e4_a3_read.sh
# Sizes (14 Dec): job 19's readings took 1-25 min a task on 24 cores; the periodic parts are new, hence 6 h.

set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
cd ~/EC
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export JAX_PLATFORMS=cpu
mkdir -p results/e4_a3_read/mace/read results/e4_a3_read/mace/t0 results/e4_a3_read/mace/periodic
TASK=${SLURM_ARRAY_TASK_ID:-0}
read -r -a SEEDS <<< "${A3_SEEDS:-0 1 2}"
SEED=${SEEDS[$((TASK % 3))]:?no seed for task $TASK}
echo "e4_a3_read task $TASK on $(hostname), $(date)"
if [ "$TASK" -lt 12 ]; then
    ARMS=(ours ours_calibrated dagger learned_q)
    conda activate "${A3_ENV:-ec}"
    python -u scripts/e4_a3_read.py predict --arm "${ARMS[$((TASK / 3))]}" --seed "$SEED" \
        ${A3_PARTS:+--parts "$A3_PARTS"}
    exit $?
fi
MARMS=(mace maceles maceles_patched lesdip polarmace)
ARM=${MARMS[$(((TASK - 12) / 3))]}
TAG=${ARM}_s${SEED}
MODEL=results/e4_a3_mace/$TAG/${TAG}_stagetwo.model
if [ ! -f "$MODEL" ]; then echo "$MODEL: not trained yet, skipped"; exit 0; fi
conda activate mace-polar
FAILED=0
step() {      # label, command...: run it, log its time; a failure is logged and the task goes on
    local label=$1 t0
    shift
    t0=$(date +%s)
    echo "== $label: $(date)"
    if ! "$@"; then echo "== $label: FAILED"; FAILED=1; return 1; fi
    echo "== $label: run time $(( $(date +%s) - t0 )) s"
}
if [ -f "results/e4_a3_read/mace/read/${TAG}_stagetwo.npz" ]; then echo "== $TAG: read already"
else step "$TAG: clusters" python -u baselines/mace/job19_read.py "$MODEL" --device cpu \
    --out_dir results/e4_a3_read/mace/read; fi
if [ -f "results/e4_a3_read/mace/t0/${TAG}_stagetwo.npz" ]; then echo "== $TAG: T0 read already"
else step "$TAG: T0" python -u baselines/mace/job19_read.py "$MODEL" --device cpu --t0 \
    --t0_dir results/e4_a3_read/mace/t0; fi
step "$TAG: periodic" python -u baselines/mace/a3_periodic.py "$MODEL" --device cpu
exit $FAILED
