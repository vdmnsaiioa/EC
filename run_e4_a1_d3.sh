#!/bin/bash
#SBATCH --job-name=e4_a1_d3
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=logs/e4_a1_d3_%j.out
#SBATCH --error=logs_error/e4_a1_d3_%j.err

# Phase A, A1, WP3 (notes/e4-a1-runbook.md section 4): D3 for every A1 structure (the match, calibration and training
# clusters, the 210 cells, periodic) with revPBE0's parameters in simple-dftd3 (env d3): zero and Becke-Johnson damping,
# each with and without the ATM term; and the monomer's C6 and C8.  One core: milliseconds a cluster, 73 s a cell on the
# login node (Xeon Gold 6348, the four variants, 7 Dec) but more on the E5-2650 v4 nodes (about 2x): 12 h asked.
#   SETS=all sbatch run_e4_a1_d3.sh          # or SETS="match cells"
# Writes results/e4_a1/d3/<set>.npz.

set -uo pipefail
SETS=${SETS:-all}
cd "$SLURM_SUBMIT_DIR"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate d3
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Sets: $SETS"
python -c "import dftd3; print('simple-dftd3', dftd3.__version__)" || { echo "no simple-dftd3 in env d3"; exit 1; }
STATUS=0
for S in $SETS; do
    python -u scripts/e4_a1.py d3 "$S" || STATUS=1
done
echo "== done: $(date), exit $STATUS"
exit $STATUS
