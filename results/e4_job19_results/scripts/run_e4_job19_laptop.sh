#!/bin/bash
# E4 job 19: the MACE family's trainings on the laptop GPU (README: "Job 19, the MACE family on the laptop GPU").
# Registered settings only (notes/e4-job19-preregistration.md §3); nothing here is tuned.  One training at a time, in
# the README's order.  A run whose <NAME>_stagetwo.model exists is skipped; an interrupted one resumes from its latest
# checkpoint (train.sh / finetune.sh pass --restart_latest), so rerunning this script continues the queue.
#
#   ARMS="polarmace polarmace1 lesdip maceles mace" bash run_e4_job19_laptop.sh
#
# Progress: logs/e4_job19_laptop_queue.log (one line per run: start, end, wall time, exit code); each run's own log is
# logs/<NAME>.log.
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mace-polar
export PYTHONNOUSERSITE=1
cd ~/EC
# polar-1-m_ft does not fit in 8 GB at batch 16 in float64 (out of memory, 3 Dec, with and without expandable_segments)
# lesdip moved to Niflheim's sm3090el9_devel 3090s (job 11396044, 3 Dec)
ARMS=${ARMS:-"polarmace polarmace1 maceles mace"}
SEEDS=${SEEDS:-"0 1 2"}
R=results/e4_job19_mace
Q=logs/e4_job19_laptop_queue.log
mkdir -p $R logs
POLAR1="--atomic_multipoles_max_l=1 --field_feature_max_l=1 --field_feature_widths=[1.0,2.0] --num_recursion_steps=2"
COMMON=(N0=0 EPOCHS=300 SWA=200 BATCH=16 TRAIN=data/e4/job19_train.extxyz VALID=data/e4/job19_valid.extxyz)

echo "== queue start $(date '+%F %T')  host $(hostname)  commit $(git rev-parse --short HEAD)  arms: $ARMS  seeds: $SEEDS" >> $Q
FAILED=0
for ARM in $ARMS; do
    for SEED in $SEEDS; do
        NAME=${ARM}_job19_s$SEED
        OUT=$R/$NAME
        if [ -f "$OUT/${NAME}_stagetwo.model" ]; then echo "$NAME: done already, skipped" >> $Q; continue; fi
        case $ARM in
            polarmace)  CMD=(env MODEL=PolarMACE DIPOLE=1000 SWA_DIPOLE=100 "${COMMON[@]}" bash baselines/mace/train.sh) ;;
            polarmace1) CMD=(env MODEL=PolarMACE DIPOLE=1000 SWA_DIPOLE=100 POLAR="$POLAR1" "${COMMON[@]}"
                             bash baselines/mace/train.sh) ;;
            lesdip)     CMD=(env MODEL=MACELES_DIPOLE DIPOLE=1000 SWA_DIPOLE=100 "${COMMON[@]}" bash baselines/mace/train.sh) ;;
            maceles)    CMD=(env MODEL=MACELES "${COMMON[@]}" bash baselines/mace/train.sh) ;;
            mace)       CMD=(env MODEL=MACE "${COMMON[@]}" bash baselines/mace/train.sh) ;;
            polar-1-m_ft)
                # expandable_segments: the CUDA allocator only (8 GB GPU), the same arithmetic
                [ -f data/e4/job19_train_polar-1-m.extxyz ] || python baselines/mace/finetune_data.py polar-1-m \
                    data/e4/job19_train.extxyz data/e4/job19_valid.extxyz >> logs/finetune_data_polar-1-m.log 2>&1
                CMD=(env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True FOUNDATION=polar-1-m EPOCHS=60 SWA=40
                     TRAIN=data/e4/job19_train_polar-1-m.extxyz VALID=data/e4/job19_valid_polar-1-m.extxyz
                     bash baselines/mace/finetune.sh) ;;
            *) echo "$NAME: unknown arm, skipped" >> $Q; FAILED=1; continue ;;
        esac
        t0=$(date +%s)
        echo "$NAME: start $(date '+%F %T')" >> $Q
        env NAME=$NAME OUT=$OUT SEED=$SEED "${CMD[@]}" >> logs/$NAME.log 2>&1
        rc=$?
        echo "$NAME: end $(date '+%F %T')  wall $(( $(date +%s) - t0 )) s  exit $rc" >> $Q
        [ $rc -eq 0 ] || FAILED=1
    done
done
echo "== queue end $(date '+%F %T')  failed=$FAILED" >> $Q
exit $FAILED
