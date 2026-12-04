#!/bin/bash
#SBATCH --job-name=e4_job19_mace2
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your address>
#SBATCH --partition=sm3090el9_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/e4_job19_mace2_%A_%a.out
#SBATCH --error=logs_error/e4_job19_mace2_%A_%a.err

# E4, job 19 (notes/e4-job19-preregistration.md §3): the laptop queue's last five MACE-family trainings, moved to the
# devel 3090s on 3 Dec (s004, the reservation's node, is draining for its maintenance on 4 Dec 06:46):
#   0, 1, 2  PolarMACE with atomic dipoles (polarmace1), seeds 0, 1, 2
#   3, 4     MACE-LES (maceles), seeds 0, 1
# The registered settings, unchanged: 300 epochs, stage two from 200, batches of 16, EMA, float64; polarmace1 with the
# dipole loss (1000, stage two 100) and job 17P's POLAR string.  A fixed number of epochs: the GPU changes the wall
# time, not what the model is trained to.
#
# Sizing: maceles s2 runs at ~28 s an epoch here (~2.3 h); polarmace1 is ~1.6x polarmace, ~3-3.5 h, near devel's 4 h.
# If a task times out, resubmit it (--array=<task>): train.sh passes --restart_latest, so it continues from its latest
# checkpoint.
#
#   sbatch run_e4_job19_mace_devel2.sh
#   (when done) grep -h "Epoch 299:\|Traceback\|Done\|run time" logs/e4_job19_mace2_<job ID>_*.out

set -euo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate mace-polar
export PYTHONNOUSERSITE=1
cd ~/EC
POLAR1="--atomic_multipoles_max_l=1 --field_feature_max_l=1 --field_feature_widths=[1.0,2.0] --num_recursion_steps=2"
EXTRA=()
case "${SLURM_ARRAY_TASK_ID:?run as an array job}" in
    0|1|2) ARM=polarmace1; SEED=$SLURM_ARRAY_TASK_ID
           EXTRA=(MODEL=PolarMACE DIPOLE=1000 SWA_DIPOLE=100 "POLAR=$POLAR1") ;;
    3|4)   ARM=maceles; SEED=$((SLURM_ARRAY_TASK_ID - 3)); EXTRA=(MODEL=MACELES) ;;
    *) echo "unknown task $SLURM_ARRAY_TASK_ID"; exit 1 ;;
esac
NAME=${ARM}_job19_s$SEED
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  $NAME"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
t0=$(date +%s)
env "${EXTRA[@]}" NAME=$NAME OUT=results/e4_job19_mace/$NAME N0=0 SEED=$SEED \
    EPOCHS=300 SWA=200 BATCH=16 TRAIN=data/e4/job19_train.extxyz VALID=data/e4/job19_valid.extxyz \
    bash baselines/mace/train.sh
echo "== $NAME: run time $(( $(date +%s) - t0 )) s, completed at $(date)"
