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
# The hand-over moved to 3-4.5 A (27 Dec; the note's section 11), seed 0 alone, on the calibration that is there: labels
# about 40 min, then its training goes into the queue, then its reading files, about 50 min:
#   OURS_ARM=oursd OURS_SEEDS=0 sbatch --array=0 --time=04:00:00 run_ours_prep.sh
# The same for ourse (28 Dec; section 13).  Its electrostatics on the films of confined water and the fresh slabs come
# last, about 20 min.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1
export JAX_PLATFORMS=cpu
SIDES=(both bulk clusters)
SIDE=${SIDES[${SLURM_ARRAY_TASK_ID:?an array task, 0-2}]}
ARM=${OURS_ARM:-oursc}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  $SIDE $ARM"
python -u scripts/ours_c.py fit --side "$SIDE" || exit $?
python -u scripts/ours_c.py labels --side "$SIDE" --arm "$ARM" || exit $?
mkdir -p queue/todo queue/new
for s in ${OURS_SEEDS:-0 1 2}; do
    t=03_ours_s${s}_$SIDE.sh
    [ "$ARM" = oursc ] || t=03_${ARM}_s${s}_$SIDE.sh
    if [ -z "$(ls queue/*/"$t" 2>/dev/null)" ]; then
        echo "bash run_ours.sh $SIDE $s $ARM" > "queue/new/$t" && mv "queue/new/$t" queue/todo/
    fi
done
ls queue/todo
python -u scripts/ours_c.py predict --side "$SIDE" --arm "$ARM" || exit $?
if [ "$ARM" = oursc ]; then                                  # the drops' polarisabilities are the same in every arm
    python -u scripts/ours_c.py drops --side "$SIDE" || exit $?
fi
if [ "$SIDE" = both ] && [ -f data/e4/flex/b3_film1.npz ]; then              # adds the arms that are not in the file yet
    python -u scripts/film_read.py ours || exit $?
fi
if [ "$SIDE" = both ] && [ -f data/e4/flex/b3_slabs.npz ]; then
    python -u scripts/film_read.py ours --films 0 --films_path data/e4/flex/b3_slabs.npz \
        --out results/fs/b3slabs/ours_both.npz || exit $?
fi
echo "== done: $(date), exit 0"
