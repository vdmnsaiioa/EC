#!/bin/bash
#SBATCH --job-name=e4_ions_check
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/e4_ions_check_%j.out
#SBATCH --error=logs_error/e4_ions_check_%j.err

# The ion-water training data, the design's check (16 Dec 2026; scripts/e4_ions.py check, notes/e4-a2b-design.md
# section 4.3, job 17R's): each bare Na+Cl- pair beyond 5 A (about 40 of the scan's 100), the ionic RKS against a
# broken-symmetry UKS singlet from the neutral atoms, CPU PySCF at A1's settings. A pair whose broken-symmetry singlet
# is lower is dropped by assemble. At def2-SVP the 5.5 A pair already has one (q(Na) +0.48, 4.7 kcal/mol lower). Each
# pair is saved as it finishes; sending the job again continues. Any time after cut; before assemble.
#   sbatch run_e4_ions_check.sh

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${QM_ENV:-qm}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYSCF_TMPDIR=${TMPDIR:-/tmp}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
python -u scripts/e4_ions.py check --backend cpu --max_memory 14000
