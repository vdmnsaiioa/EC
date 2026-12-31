#!/bin/bash
# E4's MACE and MACE-LES training (notes/e4-plan.md section 7), with the hyper-parameters fixed here for every run:
# baselines/mace/train.sbatch (the baselines) and run_e4_job15_les.sbatch (job 15's MACE-LES arm) call it.  Run from
# ~/EC in the mace-les env (baselines/mace/README.md).
#
#   MODEL=MACELES NAME=maceles_n64_s0 OUT=results/e4_baselines/maceles_n64_s0 N0=64 SEED=0 EPOCHS=500 SWA=350 \
#       bash baselines/mace/train.sh
#
# MODEL   MACE | MACELES
# NAME    the run's name, which tags its checkpoints (<OUT>/checkpoints/<NAME>_run-<SEED>_epoch-<n>[_swa].pt) and its
#         final models (<OUT>/<NAME>.model, <OUT>/<NAME>_stagetwo.model)
# OUT     the run's directory
# N0      the training size: data/e4/{train,valid}_n<N0>.extxyz
# SEED    the training seed
# EPOCHS  the last epoch; SWA: the first epoch of stage two
# LES     MACELES only: the LES options (default baselines/mace/les.yaml)
# TRAIN, VALID   v0.0.43 (E4 job 18): the training and validation extxyz instead of data/e4/{train,valid}_n<N0>.extxyz
# BATCH   v0.0.43: the batch size (default 2)
# v0.0.49 (E4 job 17P), in the mace-polar env (a clone of mace-les with graph_longrange 0.4.4):
#   MODEL=PolarMACE         mace-torch's PolarMACE; POLAR: its options, one string (default: mace-torch's)
#   MODEL=MACELES_DIPOLE    MACE-LES through baselines/mace/train_dipole.py, its latent charges' dipole in the loss
#   DIPOLE   the dipole loss's weight (REF_dipole, e A; loss energy_forces_dipole), SWA_DIPOLE its weight in stage two
#            (default DIPOLE); required for MACELES_DIPOLE, optional for PolarMACE
# Phase A: MODEL=MACELES_PATCHED   MACE-LES, patched, through baselines/mace/les_patch.py: LES (default
#            baselines/mace/les_patched.yaml) with dl = 1 A and zero_net_charge, the latent charges neutral per
#            structure.  MACELES and MACELES_DIPOLE refuse a LES yaml with zero_net_charge (mace-torch ignores the key:
#            they would train an unpatched model).
#
# Phase B (24 Dec): MODEL=MACELES_UIU   MACE-LES with latent dipoles and induced dipoles (LES=baselines/mace/les_uiu.yaml),
#            their read-outs in the optimiser (baselines/mace/train_uiu.py; mace-torch at the pinned commit refuses)
# 26 Dec: MODEL=MACELES_RESP   MACELES_UIU with neutral molecules, trained on RESP's response labels too, at RESP_WEIGHT
#            (baselines/mace/train_resp.py; run_resp.sh)
#   RMAX, LAYERS, CHANNELS, MAXL   the backbone, where an arm's differs from the one below (MACELES-uiu at its published
#            settings: 4.5, 1, 128, 2; run_flex_uiu.sh)
# 31 Dec: E0S   the atoms' own energies where they are not water's zeros (run_hf.sh, HfO2)
#
# --restart_latest: a run continues from its latest checkpoint in <OUT>/checkpoints, if any (a resubmission; job 15's
# releases put a trained run's checkpoints there first).
#
# Hyper-parameters, the same for every model unless RMAX, LAYERS, CHANNELS or MAXL is given:
#   r_max 6 A and 2 interaction layers (the plan's MACE: r_c 6 A, 2 layers);
#   64 channels, max_L 1, correlation 3 (MACE's water defaults);
#   energy weight 10, forces 1000 (eV, eV/A), then stage two (SWA) from epoch SWA with energy weighted up.
set -euo pipefail
: "${MODEL:?}" "${NAME:?}" "${OUT:?}" "${N0:?}" "${SEED:?}" "${EPOCHS:?}" "${SWA:?}"

RUN=(mace_run_train)
ARCH="$MODEL"
case "$MODEL" in
    MACE)    EXTRA=() ;;
    MACELES) EXTRA=(--les_arguments="${LES:-baselines/mace/les.yaml}") ;;
    MACELES_PATCHED)
        RUN=(python -u baselines/mace/les_patch.py); ARCH=MACELES
        EXTRA=(--les_arguments="${LES:-baselines/mace/les_patched.yaml}") ;;
    MACELES_DIPOLE)
        : "${DIPOLE:?MACELES_DIPOLE needs DIPOLE, the weight of the dipole loss}"
        RUN=(python -u baselines/mace/train_dipole.py); ARCH=MACELES
        EXTRA=(--les_arguments="${LES:-baselines/mace/les.yaml}") ;;
    MACELES_UIU)
        RUN=(python -u baselines/mace/train_uiu.py); ARCH=MACELES
        EXTRA=(--les_arguments="${LES:-baselines/mace/les_uiu.yaml}") ;;
    MACELES_RESP)
        : "${RESP:?MACELES_RESP needs RESP, the response labels (scripts/ours_c.py response)}"
        RUN=(python -u baselines/mace/train_resp.py); ARCH=MACELES
        EXTRA=(--les_arguments="${LES:-baselines/mace/les_uiu_neutral.yaml}") ;;
    PolarMACE) read -r -a EXTRA <<< "${POLAR:-}" ;;
    *) echo "MODEL must be MACE, MACELES, MACELES_PATCHED, MACELES_DIPOLE, MACELES_UIU, MACELES_RESP or PolarMACE," \
            "got $MODEL" >&2; exit 1 ;;
esac
# a LES yaml asking for zero_net_charge (les_patch.py) is ignored by mace-torch itself: only MACELES_PATCHED applies it
if [ "$MODEL" = MACELES ] || [ "$MODEL" = MACELES_DIPOLE ]; then
    if grep -Eq '^[[:space:]]*zero_net_charge:' "${LES:-baselines/mace/les.yaml}"; then
        echo "MODEL=$MODEL with ${LES:-}: zero_net_charge is applied by MODEL=MACELES_PATCHED only" >&2; exit 1
    fi
fi
if [ -n "${DIPOLE:-}" ]; then
    EXTRA+=(--dipole_key=REF_dipole --loss=energy_forces_dipole --dipole_weight="$DIPOLE"
            --swa_dipole_weight="${SWA_DIPOLE:-$DIPOLE}")
fi
mkdir -p "$OUT"
WATER='{1: 0.0, 8: 0.0}'

"${RUN[@]}" \
    --name="$NAME" \
    --work_dir="$OUT" \
    --model="$ARCH" ${EXTRA[@]+"${EXTRA[@]}"} \
    --train_file="${TRAIN:-data/e4/train_n${N0}.extxyz}" \
    --valid_file="${VALID:-data/e4/valid_n${N0}.extxyz}" \
    --energy_key=REF_energy \
    --forces_key=REF_forces \
    --E0s="${E0S:-$WATER}" \
    --r_max="${RMAX:-6.0}" \
    --num_interactions="${LAYERS:-2}" \
    --num_channels="${CHANNELS:-64}" \
    --max_L="${MAXL:-1}" \
    --correlation=3 \
    --energy_weight=10 \
    --forces_weight=1000 \
    --stress_weight=0 \
    --batch_size="${BATCH:-2}" \
    --valid_batch_size="${BATCH:-2}" \
    --max_num_epochs="$EPOCHS" \
    --swa --start_swa="$SWA" \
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
