#!/bin/bash
#SBATCH --job-name=b3_sample
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/b3_sample_%A_%a.out
#SBATCH --error=logs_error/b3_sample_%A_%a.err

# Phase B, B3's slabs (scripts/phaseb_interface.py sample; notes/phaseb-b3-registration.md section 3): ring-polymer MD
# of 64 q-TIP4P/F waters in the 12.42 x 12.42 x 27.42 A slab box, 32 beads, 300 K (flex_data.py's model and settings),
# 20 ps to form the interfaces, then 40 ps with a frame every 5 ps. Tasks 0, 1: seeds 200, 201. Positions only (no
# label until the registration). Env omm (FLEX_ENV), as run_flex_sample.sh. On a GPU it takes minutes:
#   FLEX_PLATFORM=CUDA sbatch --partition=sm3090el9 --gres=gpu:1 --cpus-per-task=4 --time=01:00:00 run_b3_sample.sh
# Then, env ec:  python scripts/phaseb_interface.py cut

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${FLEX_ENV:-omm}"
export PYTHONNOUSERSITE=1
SEEDS=(200 201)
S=${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Slab seed $S"
python -c "import openmm; print('OpenMM', openmm.__version__)" || { echo "no OpenMM in env ${FLEX_ENV:-omm}"; exit 1; }
python -u scripts/phaseb_interface.py sample --seed "$S" --platform "${FLEX_PLATFORM:-CPU}" \
    --threads "${SLURM_CPUS_PER_TASK:-8}"
