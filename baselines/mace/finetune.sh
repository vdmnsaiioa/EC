#!/bin/bash
# MACE-POLAR-1 fine-tuned on job 19's reference (E4 job 19, v0.0.50; notes/e4-job19-preregistration.md).  Run from ~/EC
# in the mace-polar env, after baselines/mace/finetune_data.py has put the training files on the foundation's energy
# scale (data/e4/job19_{train,valid}_<model>.extxyz).
#
#   FOUNDATION=polar-1-s NAME=polar1s_ft_s0 OUT=results/e4_job19_mace/polar1s_ft_s0 SEED=0 EPOCHS=2 \
#       TRAIN=data/e4/job19_train_polar-1-s.extxyz VALID=data/e4/job19_valid_polar-1-s.extxyz \
#       bash baselines/mace/finetune.sh
#
# FOUNDATION  polar-1-s | polar-1-m | polar-1-l (mace-torch downloads it once to ~/.cache/mace) or a model file
# NAME, OUT, SEED, EPOCHS, TRAIN, VALID   as baselines/mace/train.sh's
# SWA         the first epoch of stage two (unset: none)       LR      the learning rate, both stages (default 1e-4)
# BATCH       the batch size (default 16, the PolarMACE arms')   DEVICE  cuda (default) or cpu
# DIPOLE, SWA_DIPOLE   the dipole loss's weights (default 1000 and 100, the PolarMACE arms')
#
# The architecture, r_max and every element of the foundation are kept (--foundation_model_elements), its weights all
# loaded; its E0s too (--E0s=foundation), so the files' energies must be on its scale (finetune_data.py).  The loss is
# the PolarMACE arms' (energy 10, forces 1000, dipole), single-head: no replay of the foundation's own data.
set -euo pipefail
: "${FOUNDATION:?}" "${NAME:?}" "${OUT:?}" "${SEED:?}" "${EPOCHS:?}" "${TRAIN:?}" "${VALID:?}"
EXTRA=()
if [ -n "${SWA:-}" ]; then
    EXTRA+=(--swa --start_swa="$SWA" --swa_lr="${LR:-1e-4}" --swa_dipole_weight="${SWA_DIPOLE:-100}")
fi
mkdir -p "$OUT"
mace_run_train \
    --name="$NAME" \
    --work_dir="$OUT" \
    --model=PolarMACE \
    --foundation_model="$FOUNDATION" \
    --foundation_model_elements=True \
    --E0s=foundation \
    --train_file="$TRAIN" \
    --valid_file="$VALID" \
    --energy_key=REF_energy \
    --forces_key=REF_forces \
    --dipole_key=REF_dipole \
    --loss=energy_forces_dipole \
    --energy_weight=10 \
    --forces_weight=1000 \
    --dipole_weight="${DIPOLE:-1000}" \
    --stress_weight=0 \
    --lr="${LR:-1e-4}" \
    --batch_size="${BATCH:-16}" \
    --valid_batch_size="${BATCH:-16}" \
    --max_num_epochs="$EPOCHS" \
    ${EXTRA[@]+"${EXTRA[@]}"} \
    --ema --ema_decay=0.99 \
    --scheduler_patience=15 \
    --patience=100 \
    --eval_interval=1 \
    --error_table=PerAtomRMSE \
    --default_dtype=float64 \
    --device="${DEVICE:-cuda}" \
    --seed="$SEED" \
    --restart_latest \
    --save_cpu
