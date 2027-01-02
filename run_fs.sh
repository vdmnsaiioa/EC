#!/bin/bash
# One training on the cells' corrected energies (scripts/fix_cell_energies.py), a task of run_gpu_queue.sh:
#   bash run_fs.sh <mace|maceles|uiu|uiun|uiunsc|uiunf|uiunscf|uiunscfe|uiu45> <seed> <both|bulk>
# both: clusters and cells (run_flex_mace.sh's schedule); bulk: the cells alone (run_transfer.sh's).  2 layers, 6 A, 64
# channels; uiu45: the published uiu's backbone, as run_flex_uiu.sh's task 0.
# uiunsc (28 Dec 2026; notes/interface-comparison.md section 14): uiun with its induced dipoles solved together
# (baselines/mace/les_sc.py); everything scripts/sc_read.py needs is read after the training.  About 11 h.
# uiunf, uiunscf (30 Dec 2026; section 15 there): uiun and uiunsc with LES's reciprocal sum at 1.25 A in place of 2 A,
# so that clusters and cells are summed alike.  Read like uiunsc.  About 12 h.
# uiunscfe (2 Jan 2027; notes/hfo2-films.md section 15): uiunscf with the liquid's eps_inf given in the loss.
# Continues from its checkpoint when run again.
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
    uiunsc)  EXTRA=(MODEL=MACELES_UIU LES=baselines/mace/les_uiu_neutral_sc.yaml) ;;
    uiunf)   EXTRA=(MODEL=MACELES_UIU LES=baselines/mace/les_uiu_neutral_fine.yaml) ;;
    uiunscf) EXTRA=(MODEL=MACELES_UIU LES=baselines/mace/les_uiu_neutral_sc_fine.yaml) ;;
    uiunscfe) EXTRA=(MODEL=MACELES_UIU LES=baselines/mace/les_uiu_neutral_sc_fine_eps.yaml) ;;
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
M=$OUT/${NAME}_stagetwo.model
python -u baselines/mace/phaseb_read.py "$M" --out_dir results/fs/mace || exit $?
case "$ARM" in uiunsc|uiunf|uiunscf|uiunscfe) ;; *) exit 0 ;; esac
STATUS=0
python -u baselines/mace/slab_read.py "$M" || STATUS=$?
python -u baselines/mace/resp_read.py "$M" || STATUS=$?
python -u baselines/mace/film_read.py "$M" || STATUS=$?                                 # the films of confined water
python -u baselines/mace/film_read.py "$M" --films 0 --films_path data/e4/flex/b3_slabs.npz \
    --out_dir results/fs/b3slabs || STATUS=$?                                           # the fresh slabs
python -u baselines/mace/les_sc.py "$M" || STATUS=$?                                    # its own alphas, atom by atom
echo "== done: $(date), exit $STATUS"
exit $STATUS
