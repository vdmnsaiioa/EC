#!/bin/bash
#SBATCH --job-name=gpu4pyscf_probe
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=03:00:00
#SBATCH --output=logs/gpu4pyscf_probe_%j.out
#SBATCH --error=logs_error/gpu4pyscf_probe_%j.err
# --mem=18G (16 Dec, the GPU week): ten tasks fill the GPU node's 186.5 GB.

# Exploratory (the GPU week of 13 Dec; scripts/gpu4pyscf_probe.py): gpu4pyscf on an RTX 3090 at A1's settings, on
# training-side structures only -- 2 of A1's 6-molecule and 2 of its 3-molecule training clusters against A1's own CPU
# labels, then a 16-molecule cluster cut from a training cell, timed against A0's 748 s on 12 threads.  Decides whether
# A3's PySCF test labels (after the registration) and Phase B's labels can use the 3090s.
#   sbatch --reservation=<s004's name> run_gpu4pyscf_probe.sh       # A3_GPU_ENV=<env> if gpu4pyscf is not in qm

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_GPU_ENV:-qm}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYSCF_TMPDIR=${TMPDIR:-/tmp}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
nvidia-smi -L || true
python -c "import pyscf, gpu4pyscf, cupy; print('PySCF', pyscf.__version__, 'gpu4pyscf', gpu4pyscf.__version__)" \
    || { echo "no gpu4pyscf in env ${A3_GPU_ENV:-qm}"; exit 1; }
python -u scripts/gpu4pyscf_probe.py --backend gpu --max_memory 16000
