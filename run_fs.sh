#!/bin/bash
# One training on the cells' corrected energies (scripts/fix_cell_energies.py), a task of run_gpu_queue.sh:
#   bash run_fs.sh <mace|maceles|uiu|uiun|uiu45> <seed> <both|bulk>
# both: clusters and cells (run_flex_mace.sh's schedule); bulk: the cells alone (run_transfer.sh's).  2 layers, 6 A, 64
# channels; uiu45: the published uiu's backbone, as run_flex_uiu.sh's task 0.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_MACE_ENV:-mace-polar}"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
ARM=${1:?arm}; SEED=${2:?seed}; SIDE=${3:?both or bulk}; B=16
case "$ARM" in
    mace)    EXTRA=(MODEL=MACE) ;;
    maceles) EXTRA=(MODEL=MACELES) ;;
    uiu)     EXTRA=(MODEL=MACELES_UIU LES=baselines/mace/les_uiu.yaml) ;;
    uiun)    EXTRA=(MODEL=MACELES_UIU LES=baselines/mace/les_uiu_neutral.yaml) ;;
    uiu45)   EXTRA=(MODEL=MACELES_UIU LES=baselines/mace/les_uiu.yaml RMAX=4.5 LAYERS=1 CHANNELS=128 MAXL=2); B=4 ;;
    *) echo "arm $ARM?"; exit 1 ;;
esac
case "$SIDE" in
    both) FILES=data/e4/fs/flex; EPOCHS=300; SWA=200; BATCH=${FS_BATCH:-$B} ;;
    bulk) FILES=data/e4/fs/bulk; EPOCHS=500; SWA=333; BATCH=${FS_BATCH:-4} ;;
    *) echo "side $SIDE?"; exit 1 ;;
esac
for f in ${FILES}_train.extxyz ${FILES}_valid.extxyz; do [ -s "$f" ] || { echo "no $f"; exit 1; }; done
NAME=fs_${SIDE}_${ARM}_s${SEED}; OUT=results/fs/runs/$NAME
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  $NAME"
env "${EXTRA[@]}" NAME="$NAME" OUT="$OUT" N0=0 SEED="$SEED" EPOCHS="$EPOCHS" SWA="$SWA" BATCH="$BATCH" \
    TRAIN="${FILES}_train.extxyz" VALID="${FILES}_valid.extxyz" bash baselines/mace/train.sh || exit $?
python -u baselines/mace/phaseb_read.py "$OUT/${NAME}_stagetwo.model" --out_dir results/fs/mace
