#!/bin/bash
#SBATCH --job-name=e4_a3_d3
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512,xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=logs/e4_a3_d3_%j.out
#SBATCH --error=logs_error/e4_a3_d3_%j.err

# Phase A, A3: D3 of every test structure (notes/e4-a2-registration.md section 1: revPBE0-D3(0), two-body, simple-
# dftd3's revpbe0 parameters), as A1's WP3 (scripts/e4_a1.py run_d3: zero and BJ damping, with and without ATM, the
# energy and gradient; the cells and slabs periodic in their own boxes), into results/e4_a3/d3/<set>.npz.  It needs
# only the positions, so it can run as soon as the registration is committed, beside the labels.  A1's cells took
# about 2 min each on one core; 30 cells of 128 molecules about twice that: about 4 h in all, so 8 h.  A set whose
# file exists is kept, so a job sent again does the rest.  T3a has none (D3 does not change epsilon_inf).
#   sbatch run_e4_a3_d3.sh                                  # every set
#   SETS="t3b64 t4" sbatch run_e4_a3_d3.sh                  # some
# Nothing runs before the registration: scripts/e4_a3.py d3 refuses until notes/e4-a2-registration.md is committed as
# Registered.  Then assemble each set (scripts/e4_a3.py assemble SET: D3 is added to a file written without it).

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate d3
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
SETS=${SETS:-t3b64 t3b128 t4 t5 test_small test_medium test_large}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Sets: $SETS"
FAILED=0
for s in $SETS; do
    t0=$(date +%s)
    python -u scripts/e4_a3.py d3 "$s" || FAILED=1
    echo "== $s: $(( $(date +%s) - t0 )) s"
done
echo "== done: $(date), failed $FAILED"
exit $FAILED
