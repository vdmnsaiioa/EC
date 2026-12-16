#!/bin/bash
#SBATCH --job-name=e4_ions_sample
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/e4_ions_sample_%A_%a.out
#SBATCH --error=logs_error/e4_ions_sample_%A_%a.err

# The ion-water training data, sampling (16 Dec 2026; scripts/e4_ions.py, notes/e4-a3-gpu-week2.md section 5): OpenMM's
# TIP4P-Ew + Joung-Cheatham Na+Cl- in a 1.98 nm box, 300 K, NPT, 2 ns a task on CPU (the GPU node's cores are its
# GPUs'). Tasks: 0, 1 the single-ion part (Na-Cl held beyond 10 A), seeds 0 and 1; 2, 3 the pair part, held at 2.2-7 A
# and at 2.2-4.5 A (a 0.3 ns smoke at 2.2-7 A never reached contact; cut deals the pairs evenly over distance).
# A test machine (2 shared cores) did 0.3 ns in 9 min on 4 threads; 6 h asked for 2 ns on 8.
# Env omm (ION_ENV), once: conda create -y -n omm -c conda-forge openmm numpy
#   sbatch run_e4_ions_sample.sh
#   python scripts/e4_ions.py cut                       # then, on the login node: data/e4/ions/clusters.npz

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${ION_ENV:-omm}"
export PYTHONNOUSERSITE=1
T=${SLURM_ARRAY_TASK_ID:-0}
PARTS=(single single pair pair)
SEEDS=(0 1 0 1)
WINDOWS=(2.2,7.0 2.2,7.0 2.2,7.0 2.2,4.5)
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Part: ${PARTS[$T]} seed ${SEEDS[$T]}"
python -c "import openmm; print('OpenMM', openmm.__version__)" || { echo "no OpenMM in env ${ION_ENV:-omm}"; exit 1; }
python -u scripts/e4_ions.py sample --part "${PARTS[$T]}" --seed "${SEEDS[$T]}" --ns "${ION_NS:-2.0}" \
    --window "${WINDOWS[$T]}" --threads "${SLURM_CPUS_PER_TASK:-8}"
