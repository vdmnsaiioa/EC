#!/bin/bash
#SBATCH --job-name=e4_job19_mace
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your address>
#SBATCH --partition=sm3090el9_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/e4_job19_mace_%A_%a.out
#SBATCH --error=logs_error/e4_job19_mace_%A_%a.err

# E4, job 19 (notes/e4-job19-preregistration.md §3): four of the MACE family's trainings moved from the laptop's queue
# (README "Job 19, the MACE family on the laptop GPU") to the devel 3090s on 3 Dec, to shorten it:
#   0, 1, 2  MACE (mace), seeds 0, 1, 2
#   3        MACE-LES (maceles), seed 2   (seeds 0 and 1 stay on the laptop)
# The registered settings, unchanged: 300 epochs, stage two from 200, batches of 16, EMA, float64, no dipole loss.  A
# fixed number of epochs: the GPU changes the wall time, not what the model is trained to.  On CPUs ~400 s an epoch
# (the timing job's heaviest arm), so a GPU.
#
# Sizing: both are lighter than lesdip, which took 2.1 h on these GPUs (11396044, ~25 s an epoch); 3 h leaves room.
# 4 cores and 16 GB as lesdip's.  If a task times out, resubmit it (--array=<task>): train.sh passes --restart_latest.
#
#   sbatch run_e4_job19_mace_devel.sh
#   (when done) grep -h "Epoch 299:\|Traceback\|Done\|run time" logs/e4_job19_mace_<job ID>_*.out

set -euo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate mace-polar
export PYTHONNOUSERSITE=1
cd ~/EC
case "${SLURM_ARRAY_TASK_ID:?run as an array job}" in
    0|1|2) ARM=mace;    MODEL=MACE;    SEED=$SLURM_ARRAY_TASK_ID ;;
    3)     ARM=maceles; MODEL=MACELES; SEED=2 ;;
    *) echo "unknown task $SLURM_ARRAY_TASK_ID"; exit 1 ;;
esac
NAME=${ARM}_job19_s$SEED
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  $NAME"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
t0=$(date +%s)
MODEL=$MODEL NAME=$NAME OUT=results/e4_job19_mace/$NAME N0=0 SEED=$SEED \
    EPOCHS=300 SWA=200 BATCH=16 TRAIN=data/e4/job19_train.extxyz VALID=data/e4/job19_valid.extxyz \
    bash baselines/mace/train.sh
echo "== $NAME: run time $(( $(date +%s) - t0 )) s, completed at $(date)"
