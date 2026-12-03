#!/bin/bash
#SBATCH --job-name=e4_job19_timing
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=logs/e4_job19_timing_%j.out
#SBATCH --error=logs_error/e4_job19_timing_%j.err

# E4, job 19 (notes/e4-job19-preregistration.md, section 7): how long the MACE-family trainings take on a 24-core node,
# before any of them is committed to CPUs or GPUs; and MACE-POLAR-1's fine-tuning, timed before it is committed at all.
# On job 19's real training files, two epochs each, on the node's CPUs:
#   1  MACE-POLAR-1 S and M: each model's rigid monomer, its zero-shot error on 200 training clusters' interaction
#      energies, and the training files on its energy scale (baselines/mace/finetune_data.py)
#   2  MACE-POLAR-1 S fine-tuned, 2 epochs (baselines/mace/finetune.sh)
#   3  MACE-POLAR-1 M fine-tuned, 2 epochs
#   4  the heaviest arm trained from scratch, PolarMACE with atomic dipoles, 2 epochs (baselines/mace/train.sh)
# Nothing of the test set is read.  A local timing (two cores, 96 clusters) gave 11 s an epoch for the arm and 22 s for
# MACE-POLAR-1 S, about 0.12 and 0.23 s a cluster; the real files have ~2250 frames.  ~45 min in all.
#
# Needs data/e4/job19_{train,valid}.extxyz (python scripts/e4_job19.py assemble), the MACE-POLAR-1 checkpoints in
# ~/.cache/mace (job 17Q downloaded them) and the env mace-polar.
#
#   mkdir -p results/e4_job19_timing logs logs_error
#   sbatch run_e4_job19_timing.sbatch
#
# When it is done:
#   grep -h "^==\|E_1\|zero-shot\|Started training\|Epoch [01]:\|Traceback" logs/e4_job19_timing_<job ID>.out
# and send me the output.

set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate mace-polar
export PYTHONNOUSERSITE=1
cd ~/EC
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-24}
FAILED=0
step() {      # label, command...: run it, log its time; a failure is logged and the job goes on
    local label=$1 t0
    shift
    t0=$(date +%s)
    echo "== $label: $(date)"
    if ! "$@"; then
        echo "== $label: FAILED"; FAILED=1; return 1
    fi
    echo "== $label: run time $(( $(date +%s) - t0 )) s"
}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  CPUs $OMP_NUM_THREADS"
D=results/e4_job19_timing
mkdir -p $D
for M in polar-1-s polar-1-m; do
    step "$M: data" python -u baselines/mace/finetune_data.py $M data/e4/job19_train.extxyz data/e4/job19_valid.extxyz \
        --device cpu
done
for M in polar-1-s polar-1-m; do
    step "$M: fine-tuning, 2 epochs" env FOUNDATION=$M NAME=timing_$M OUT=$D/$M SEED=0 EPOCHS=2 DEVICE=cpu \
        TRAIN=data/e4/job19_train_$M.extxyz VALID=data/e4/job19_valid_$M.extxyz bash baselines/mace/finetune.sh
done
step "polarmace1: 2 epochs" env MODEL=PolarMACE NAME=timing_polarmace1 OUT=$D/polarmace1 N0=job19 SEED=0 EPOCHS=2 \
    SWA=1 BATCH=16 DEVICE=cpu TRAIN=data/e4/job19_train.extxyz VALID=data/e4/job19_valid.extxyz DIPOLE=1000 SWA_DIPOLE=100 \
    POLAR="--atomic_multipoles_max_l=1 --field_feature_max_l=1 --field_feature_widths=[1.0,2.0] --num_recursion_steps=2" \
    bash baselines/mace/train.sh
echo "Completed at $(date)"
exit $FAILED
