#!/bin/bash
#SBATCH --job-name=transfer_prep
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=16:00:00
#SBATCH --output=logs/transfer_prep_%j.out
#SBATCH --error=logs_error/transfer_prep_%j.err

# The transfer test's preparation (24 Dec 2026; scripts/transfer.py, notes/transfer-registration.md section 7), no GPU:
# each side's one fitted number, our electrostatics on the test structures (model only), its own readings (the gate: the
# note's section 5), the truth on one monomer surface, and the training files of both sides. A step already done is
# skipped, so a job sent again continues.
#   sbatch run_transfer_prep.sh

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1
export JAX_PLATFORMS=cpu
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
python -u scripts/transfer.py gamma || exit $?
python -u scripts/transfer.py lr || exit $?
python -u scripts/transfer.py gate || exit $?
[ -s results/transfer/truth_cells.npz ] || python -u scripts/transfer.py truth || exit $?
[ -s results/transfer/data.json ] || python -u scripts/transfer.py data || exit $?
echo "== done: $(date), exit 0"
