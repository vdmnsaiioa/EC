#!/bin/bash
#SBATCH --job-name=b3_predict
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=08:00:00
#SBATCH --output=logs/b3_predict_%j.out
#SBATCH --error=logs_error/b3_predict_%j.err

# Phase B, B3: every arm's answers on the fresh slabs and the films of confined water, from positions alone
# (notes/phaseb-b3-registration.md section 4; scripts/b3_read.py scores them).  They are committed before any DFT label
# exists.  After run_b3_sample.sh; no GPU:
#   sbatch run_b3_predict.sh
#   1. our electrostatics (ours_c.py b3, env ec) for every arm whose reading files are there: results/fs/lr/*/b3.npz;
#   2. our MACE, the rivals and the control (baselines/mace/b3_predict.py, env mace-polar): results/fs/b3/*.npz.  A
#      full-size model takes a few minutes; one read before on the same structures is skipped.
# When more is trained, send it again.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
for A in oursc oursd ourse; do
    D=results/fs/lr/both; [ "$A" = oursc ] || D=${D}_$A
    [ -f "$D/cells.npz" ] || { echo "$A: no $D/cells.npz (run_ours_prep.sh), left out"; continue; }
    [ -f "$D/b3.npz" ] && { echo "$D/b3.npz: written already"; continue; }
    JAX_PLATFORMS=cpu python -u scripts/ours_c.py b3 --side both --arm "$A" || exit $?
done
conda activate "${A3_MACE_ENV:-mace-polar}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12}
shopt -s nullglob
MODELS=(results/fs/runs/fs_both_*/*_stagetwo.model)
[ "${#MODELS[@]}" -gt 0 ] || { echo "no trained model in results/fs/runs"; exit 1; }
python -u baselines/mace/b3_predict.py "${MODELS[@]}" --device cpu
STATUS=$?
echo "== done: $(date), ${#MODELS[@]} models, exit $STATUS"
exit $STATUS
