#!/bin/bash
#SBATCH --job-name=preprint_droplets
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:10:00
#SBATCH --output=logs/preprint_droplets_%j.out
#SBATCH --error=logs_error/preprint_droplets_%j.err

# The label-free preprint, Proposition 2's remark (exploratory, not registered): MACELES-OFF (S) as released on methane
# droplets of 1 to 1024 molecules (5120 atoms), two samples a size: do the molecules' net latent charges add up?
# Forward passes only, CPU.  MACELES-OFF's water sweep ran out of memory at 8G on 96-atom frames (job 11406257), and
# the LES sum here is direct over up to 5120 atoms: 24G.  At 24G every size to 512 ran (job 11407260, its table in
# logs/preprint_droplets_11407260.out; no npz, written only at the end) and 1024 ran out of memory; the LES sum is
# direct, memory ~ N^2, so 1024 alone at 4 x 24G (SIZES=1024, its own seed and output).
#
#   sbatch run_preprint_droplets.sh

set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate mace-polar
export PYTHONNOUSERSITE=1
cd ~/EC
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
python -u preprint/methane_droplets.py ~/models/maceles-off/MACELES-OFF_small_converted.model \
    --sizes "${SIZES:-1,2,4,8,16,32,64,128,256,512,1024}" --seed "${SEED:-0}" \
    --out "results/preprint/les_droplets/methane_MACELES-OFF${SUFFIX:-}"
echo "Completed at $(date)"
