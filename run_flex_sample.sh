#!/bin/bash
#SBATCH --job-name=flex_sample
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=8G
#SBATCH --time=48:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/flex_sample_%A_%a.out
#SBATCH --error=logs_error/flex_sample_%A_%a.err

# Phase B's training structures (17 Dec 2026; scripts/flex_data.py sample, notes/phase-b-flex.md section 7): ring-polymer
# MD of q-TIP4P/F water, 32 beads, 300 K, 0.997 g/cm^3, OpenMM on CPU. Tasks: 0, 1 the 64-molecule box (the cells),
# seeds 0 and 1, 250 ps each; 2, 3 the 256-molecule box (the clusters), seeds 0 and 1, 100 ps each. Checkpointed every
# 15 min and stopped before 46 h: a task sent again continues. Env omm (FLEX_ENV): conda create -y -n omm -c conda-forge
# openmm numpy (the ions' env). Speed on a test machine (2 shared cores, 8 beads, 64 molecules): 57 steps/s; with 32
# beads and 24 cores expect hours for the small box, longer for the big one.
#   sbatch run_flex_sample.sh
# On a GPU it takes minutes (OpenMM CUDA): FLEX_PLATFORM=CUDA sbatch --partition=sm3090el9 --gres=gpu:1 \
#   --cpus-per-task=4 --time=06:00:00 run_flex_sample.sh
# Then, env ec, login node: python scripts/flex_data.py cut
# Phase B's test structures (18 Dec): FLEX_TEST=1 sbatch run_flex_sample.sh samples seeds 100 and 101 the same way;
# then python scripts/flex_data.py cut-test. Their labels wait for notes/phaseb-registration.md.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${FLEX_ENV:-omm}"
export PYTHONNOUSERSITE=1
T=${SLURM_ARRAY_TASK_ID:-0}
SIZES=(64 64 256 256)
SEEDS=(0 1 0 1)
TEST=()
if [ -n "${FLEX_TEST:-}" ]; then                  # Phase B's test seeds (100, 101): positions only until the registration
    SEEDS=(100 101 100 101); TEST=(--test)
fi
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Size ${SIZES[$T]} seed ${SEEDS[$T]}"
python -c "import openmm; print('OpenMM', openmm.__version__)" || { echo "no OpenMM in env ${FLEX_ENV:-omm}"; exit 1; }
python -u scripts/flex_data.py sample --size "${SIZES[$T]}" --seed "${SEEDS[$T]}" --platform "${FLEX_PLATFORM:-CPU}" \
    --threads "${SLURM_CPUS_PER_TASK:-8}" "${TEST[@]}"
