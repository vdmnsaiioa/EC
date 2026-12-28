#!/bin/bash
# MACE on the labels less our electrostatics (26 Dec 2026; notes/interface-comparison.md section 2), a task of
# run_gpu_queue.sh; run_ours_prep.sh first:
#   bash run_ours.sh <both|bulk|clusters> <seed> [oursc|oursd|ourse]
# oursd: the hand-over at 3-4.5 A (scripts/ours_c.py's ARMS; the note's section 11).  ourse: and the near part of the
# Coulomb energy left to MACE (COULOMB_A; section 13).
# The backbone and the schedules are run_fs.sh's (both, bulk) and run_transfer.sh's (clusters).  Continues from its
# checkpoint when run again.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_MACE_ENV:-mace-polar}"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
SIDE=${1:?both, bulk or clusters}; SEED=${2:?seed}; ARM=${3:-oursc}
case "$SIDE" in
    both|clusters) EPOCHS=${OURS_EPOCHS:-300}; SWA=${OURS_SWA:-200}; BATCH=${OURS_BATCH:-16} ;;
    bulk)          EPOCHS=${OURS_EPOCHS:-500}; SWA=${OURS_SWA:-333}; BATCH=${OURS_BATCH:-4} ;;
    *) echo "side $SIDE?"; exit 1 ;;
esac
FILES=data/e4/fs/${SIDE}_$ARM
for f in ${FILES}_train.extxyz ${FILES}_valid.extxyz; do
    [ -s "$f" ] || { echo "no $f: run_ours_prep.sh first"; exit 1; }
done
NAME=fs_${SIDE}_${ARM}_s${SEED}; OUT=results/fs/runs/$NAME
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  $NAME: $EPOCHS epochs, batch $BATCH"
env MODEL=MACE NAME="$NAME" OUT="$OUT" N0=0 SEED="$SEED" EPOCHS="$EPOCHS" SWA="$SWA" BATCH="$BATCH" \
    TRAIN="${FILES}_train.extxyz" VALID="${FILES}_valid.extxyz" bash baselines/mace/train.sh || exit $?
python -u baselines/mace/phaseb_read.py "$OUT/${NAME}_stagetwo.model" --out_dir results/fs/mace || exit $?
python -u baselines/mace/slab_read.py "$OUT/${NAME}_stagetwo.model" || exit $?
STATUS=0
if [ -f data/e4/flex/b3_film1.npz ]; then                                          # the films of confined water, 28 Dec
    python -u baselines/mace/film_read.py "$OUT/${NAME}_stagetwo.model" || STATUS=$?
fi
if [ -f data/e4/flex/b3_slabs.npz ]; then                                          # and the fresh slabs
    python -u baselines/mace/film_read.py "$OUT/${NAME}_stagetwo.model" --films 0 \
        --films_path data/e4/flex/b3_slabs.npz --out_dir results/fs/b3slabs || STATUS=$?
fi
echo "== done: $(date), exit $STATUS"
exit $STATUS
