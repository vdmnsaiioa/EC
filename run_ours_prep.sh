#!/bin/bash
#SBATCH --job-name=ours_prep
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=16:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/ours_prep_%A_%a.out
#SBATCH --error=logs_error/ours_prep_%A_%a.err

# Our electrostatics with C (26 Dec 2026; scripts/ours_c.py, notes/interface-comparison.md section 2), no GPU: a side's
# calibration on training labels, what it says on B2a's structures, A3's slabs and drops, and MACE's labels less it.
# Task 0 clusters and bulk ("both"), 1 bulk alone, 2 clusters alone.  Then the side's trainings go into the GPU queue
# (run_gpu_queue.sh), seed 0 first.  By run_transfer_prep.sh's times: about 4 h, 2 h and 3 h.  A step already done is
# skipped, so a task sent again continues.
#   sbatch run_ours_prep.sh

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1
export JAX_PLATFORMS=cpu
SIDES=(both bulk clusters)
SIDE=${SIDES[${SLURM_ARRAY_TASK_ID:?an array task, 0-2}]}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  $SIDE"
python -u scripts/ours_c.py fit --side "$SIDE" || exit $?
python -u scripts/ours_c.py labels --side "$SIDE" || exit $?
mkdir -p queue/todo queue/new
for s in 0 1 2; do
    t=03_ours_s${s}_$SIDE.sh
    if [ -z "$(ls queue/*/"$t" 2>/dev/null)" ]; then
        echo "bash run_ours.sh $SIDE $s" > "queue/new/$t" && mv "queue/new/$t" queue/todo/
    fi
done
ls queue/todo
python -u scripts/ours_c.py predict --side "$SIDE" || exit $?
python -u scripts/ours_c.py drops --side "$SIDE" || exit $?
echo "== done: $(date), exit 0"
