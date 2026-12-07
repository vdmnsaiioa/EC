#!/bin/bash
#SBATCH --job-name=preprint_macelesoff
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/preprint_macelesoff_%j.out
#SBATCH --error=logs_error/preprint_macelesoff_%j.err

# The label-free preprint, Proposition 2 (exploratory, not registered): the public MACE-LES model, MACELES-OFF (S)
# (Kim et al., JCTC 2025; github.com/ChengUCB/les_fit, MACELES-OFF/MACELES-OFF_small_converted.model, sha256
# 44c0f363dd577eafc0912341f44e658fcf5d58d02b88da8682562d654889cf80, downloaded 5 Dec 2026 to ~/models/maceles-off).
# Job 17Q's water clusters out to 10^4 A, then job 17R's pairs of molecules (the net latent charge on A at 1000 A is
# molecule A's own).  No labels.  Forward passes only, CPU.
# 8G ran out of memory in the water sweep (job 11406257, after the chemistry part had been written): 16G; the chemistry
# part is skipped when its npz exists.
#
#   sbatch run_preprint_macelesoff.sh

set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate mace-polar
export PYTHONNOUSERSITE=1
cd ~/EC
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
M=~/models/maceles-off/MACELES-OFF_small_converted.model
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
FAILED=0
[ -f results/preprint/les_chem/MACELES-OFF_small_converted.npz ] || python -u baselines/mace/separability_chem.py "$M" --device cpu --out_dir results/preprint/les_chem || FAILED=1
python -u baselines/mace/separability.py "$M" --device cpu --extra_gaps 50,100,200,500,1000,3000,10000 \
    --out_dir results/preprint/les_sweep || FAILED=1
echo "Completed at $(date)"
exit $FAILED
