#!/bin/bash
# The learned-charge models' Born charges as in a large cell (29 Dec 2026; baselines/mace/large_cell.py), a task of
# run_gpu_queue.sh, about half an hour: bash run_large_cell.sh
# Models read before are skipped.  Then, on the login node: python scripts/b3_side.py
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_MACE_ENV:-mace-polar}"
export PYTHONNOUSERSITE=1
shopt -s nullglob
MODELS=(results/fs/runs/fs_both_{uiu,uiu45,uiun,maceles}_s?/*_stagetwo.model)
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  ${#MODELS[@]} models"
[ ${#MODELS[@]} -gt 0 ] || { echo "no trained model"; exit 1; }
python -u baselines/mace/large_cell.py "${MODELS[@]}"
