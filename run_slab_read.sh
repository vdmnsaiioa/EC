#!/bin/bash
# Every trained MACE-family model on A3's slabs (26 Dec 2026; baselines/mace/slab_read.py,
# notes/interface-comparison.md), a task of run_gpu_queue.sh, minutes: bash run_slab_read.sh
# Models read before are skipped, so it can run again when more are trained.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_MACE_ENV:-mace-polar}"
export PYTHONNOUSERSITE=1
shopt -s nullglob
MODELS=(results/fs/runs/*/*_stagetwo.model results/transfer/runs/*/*_stagetwo.model
        results/flex_mace/{mace,maceles,maceles_uiu_r6,maceles_uiu_r45,maceles_uiun_r6}_s?/*_stagetwo.model)
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  ${#MODELS[@]} models"
python -u baselines/mace/slab_read.py "${MODELS[@]}"
