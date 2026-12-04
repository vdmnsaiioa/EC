#!/bin/bash
#SBATCH --job-name=e4_job19_lesdip
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your address>
#SBATCH --partition=sm3090el9_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/e4_job19_lesdip_%A_%a.out
#SBATCH --error=logs_error/e4_job19_lesdip_%A_%a.err

# E4, job 19 (notes/e4-job19-preregistration.md §3): MACE-LES with the dipole loss (lesdip), one seed per array task,
# moved from the laptop's queue (README "Job 19, the MACE family on the laptop GPU") to the devel 3090s on 3 Dec to
# shorten it.  The registered settings, unchanged: 300 epochs, stage two from 200, batches of 16, dipole 1000 (stage
# two 100), EMA, float64.  A fixed number of epochs: the GPU changes the wall time, not what the model is trained to.
# On CPUs it would take ~34 h a run (the timing job: ~400 s an epoch on 24 cores), so a GPU.
#
# Sizing: 17-20 s an epoch on a 3090 (README), ~1.5-1.7 h a run; 3 h leaves room.  The laptop's run of the same
# training uses 2.2 GB of RAM and 3.2 GB of GPU memory, hence 4 cores and 16 GB.  If a task times out, resubmit it
# (--array=<seed>): train.sh passes --restart_latest.
#
#   sbatch run_e4_job19_lesdip_devel.sh
#   (when done) grep -h "Epoch 299:\|Traceback\|Done" logs/e4_job19_lesdip_<job ID>_*.out

set -euo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate mace-polar
export PYTHONNOUSERSITE=1
cd ~/EC
SEED=${SLURM_ARRAY_TASK_ID:?run as an array job}
NAME=lesdip_job19_s$SEED
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  seed $SEED"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
t0=$(date +%s)
MODEL=MACELES_DIPOLE DIPOLE=1000 SWA_DIPOLE=100 NAME=$NAME OUT=results/e4_job19_mace/$NAME N0=0 SEED=$SEED \
    EPOCHS=300 SWA=200 BATCH=16 TRAIN=data/e4/job19_train.extxyz VALID=data/e4/job19_valid.extxyz \
    bash baselines/mace/train.sh
echo "== $NAME: run time $(( $(date +%s) - t0 )) s, completed at $(date)"
