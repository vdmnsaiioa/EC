#!/bin/bash
#SBATCH --job-name=e4_a3_mace
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=24:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/e4_a3_mace_%A_%a.out
#SBATCH --error=logs_error/e4_a3_mace_%A_%a.err
# --mem=18G (16 Dec, the GPU week): ten tasks fill the GPU node's 186.5 GB.

# Phase A, A3: the five MACE arms' training (notes/e4-a2-registration.md sections 3-4), job 19's settings
# (results/e4_job19_results/scripts: EPOCHS 300, SWA 200, BATCH 16; dipoles weighted 1000 then 100) on A1's labels at
# revPBE0-D3(0): data/e4/a3_{train,valid}.extxyz (python scripts/e4_a3_train.py export-mace: the clusters' training
# split and the 180 training cells; the validation split and the 30 validation cells for the checkpoint choice).
#   task = 3 * arm + seed, arms 0 mace, 1 maceles (as deployed), 2 maceles_patched (per molecule), 3 lesdip (MACE-LES
#   with dipoles), 4 polarmace (job 17P's better: polarmace1); seeds 0-2.  Seeds 3-4: A3_SEEDS="3 4", as run_a3_train.sh.
# On the s004 reservation:  sbatch --reservation=<its name> --array=0-11 run_a3_mace.sh
# PolarMACE on an A100 (Vadic, 13 Dec: at batch 16 it needs ~23+ GiB with the 64-molecule cells, more than a 3090's
# 23.6 GiB; job 19's batch 16 is kept):  sbatch -p a100el9 --array=12-14 run_a3_mace.sh
#
# PROBE=1 first (exploratory, before the registration): 2 epochs an arm into results/e4_a3_mace/probe_<arm>/, the
# epoch's time and memory in the log; set --time from it.
#   PROBE=1 sbatch --reservation=<name> --array=0,3,6,9,12 --time=02:00:00 run_a3_mace.sh
# Training refuses until the registration is committed (scripts/e4_a3_train.py guard).  A run continues from its
# latest checkpoint when the array is sent again (train.sh's --restart_latest).

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_MACE_ENV:-mace-polar}"
export PYTHONNOUSERSITE=1
# PyTorch's allocator fragments on the cells' batches (the probe of 13 Dec: MACE-LES out of memory with 7.7 GiB reserved
# but unallocated); expandable segments change no arithmetic.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
ARMS=(mace maceles maceles_patched lesdip polarmace)
T=${SLURM_ARRAY_TASK_ID:-0}
ARM=${ARMS[$((T / 3))]:?task 0-14}
read -r -a SEEDS <<< "${A3_SEEDS:-0 1 2}"
SEED=${SEEDS[$((T % 3))]:?no seed for task $T}
POLAR1="--atomic_multipoles_max_l=1 --field_feature_max_l=1 --field_feature_widths=[1.0,2.0] --num_recursion_steps=2"
case "$ARM" in
    mace)            EXTRA=(MODEL=MACE) ;;
    maceles)         EXTRA=(MODEL=MACELES) ;;
    maceles_patched) EXTRA=(MODEL=MACELES_PATCHED) ;;
    lesdip)          EXTRA=(MODEL=MACELES_DIPOLE DIPOLE=1000 SWA_DIPOLE=100) ;;
    polarmace)       EXTRA=(MODEL=PolarMACE DIPOLE=1000 SWA_DIPOLE=100 "POLAR=$POLAR1") ;;
esac
for f in data/e4/a3_train.extxyz data/e4/a3_valid.extxyz; do
    [ -s "$f" ] || { echo "no $f: python scripts/e4_a3_train.py export-mace first"; exit 1; }
done
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Arm: $ARM  Seed: $SEED  Probe: ${PROBE:-0}"
nvidia-smi -L || true
if [ -n "${PROBE:-}" ]; then
    NAME=probe_${ARM}${A3_PROBE_TAG:+_$A3_PROBE_TAG}; OUT=results/e4_a3_mace/$NAME; EPOCHS=2; SWA=1
else
    python scripts/e4_a3_train.py guard > /dev/null || { echo "REFUSED: A2a is not registered (scripts/e4_a3_train.py guard)"; exit 3; }
    NAME=${ARM}_s${SEED}; OUT=results/e4_a3_mace/$NAME; EPOCHS=300; SWA=200
fi
env "${EXTRA[@]}" NAME="$NAME" OUT="$OUT" N0=0 SEED="$SEED" EPOCHS=$EPOCHS SWA=$SWA BATCH="${A3_BATCH:-16}" \
    TRAIN=data/e4/a3_train.extxyz VALID=data/e4/a3_valid.extxyz bash baselines/mace/train.sh
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
