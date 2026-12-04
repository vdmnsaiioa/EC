#!/bin/bash
#SBATCH --job-name=e4_job19_polar1m_ft
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your address>
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=16G
#SBATCH --time=13:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/e4_job19_polar1m_ft_%A_%a.out
#SBATCH --error=logs_error/e4_job19_polar1m_ft_%A_%a.err

# E4, job 19 (notes/e4-job19-preregistration.md §3, settled 3 Dec): MACE-POLAR-1 M fine-tuned, 60 epochs, stage two
# from 40, learning rate 1e-4, batches of 16, float64, EMA; one seed per array task (0, 1, 2).  The registered
# settings, unchanged.  On CPUs, not the laptop GPU (README "Job 19, the MACE family on the laptop GPU"): the laptop's
# RTX 4070 (8 GB) ran out of memory at batch 16 in float64 on 3 Dec, with and without expandable_segments.  A fixed
# number of epochs: the hardware changes the wall time, not what the model is trained to.
#
# Sizing from the timing job (11394931, xeon24el9, 24 cores): M's epochs took 659 and 619 s, so 60 epochs ~10.7 h;
# its peak memory was 12.7 GB.  13 h leaves ~20 %.  If a task times out, resubmit that task (--array=<seed>): the
# run resumes from its latest checkpoint (finetune.sh passes --restart_latest).
#
# Needs data/e4/job19_{train,valid}_polar-1-m.extxyz (the timing job made them with finetune_data.py), the checkpoint
# ~/.cache/mace/MACEPOLAR1Mmodel and the env mace-polar.
#
#   mkdir -p results/e4_job19_mace logs logs_error
#   sbatch run_e4_job19_polar1m_ft.sh
#
# When it is done: grep -h "Epoch 59:\|Traceback\|Done" logs/e4_job19_polar1m_ft_<job ID>_*.out
# The models: results/e4_job19_mace/polar-1-m_ft_job19_s<seed>/polar-1-m_ft_job19_s<seed>_stagetwo.model

set -euo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate mace-polar
export PYTHONNOUSERSITE=1
cd ~/EC
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-24}
SEED=${SLURM_ARRAY_TASK_ID:?run as an array job}
NAME=polar-1-m_ft_job19_s$SEED
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  CPUs $OMP_NUM_THREADS  seed $SEED"
t0=$(date +%s)
FOUNDATION=polar-1-m NAME=$NAME OUT=results/e4_job19_mace/$NAME SEED=$SEED EPOCHS=60 SWA=40 DEVICE=cpu \
    TRAIN=data/e4/job19_train_polar-1-m.extxyz VALID=data/e4/job19_valid_polar-1-m.extxyz \
    bash baselines/mace/finetune.sh
echo "== $NAME: run time $(( $(date +%s) - t0 )) s, completed at $(date)"
