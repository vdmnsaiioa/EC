#!/bin/bash
# One training of the learned model on HfO2 (31 Dec 2026; notes/hfo2-films.md section 14), a task of run_gpu_queue.sh:
#   bash run_hf.sh <one|sc|sce|scr|oner> <bulk|thin> <seed>
# one: neutral uiu, its induced dipoles answering in one step; sc: the same, solved together; sce (2 Jan 2027; section
# 15): and the bulk's eps_inf given in the loss, one number (baselines/mace/train_uiu.py); scr, oner (section 16): sc
# and one with the response labels of our own calibration in the loss too (train_resp.py), those of 12 bulk cells, in
# thin also those of four films.  bulk: the 3,131 public cells alone; thin: with the films of two (111) layers
# (scripts/hfo2_train.py makes the files).  The published models' reach and depth (5 A, 2 layers), our 64 channels, loss
# and precision.  About 9 h on an RTX 3090 by the water runs' times, with the labels 10.  Continues from its checkpoint
# when run again; then reads all films (baselines/mace/hfo2_read.py trained).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}" || exit 1
if [ -z "${HF_NO_CONDA:-}" ]; then
    source ~/anaconda3/etc/profile.d/conda.sh
    conda activate "${A3_MACE_ENV:-mace-polar}"
fi
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
ARM=${1:?one, sc, sce, scr or oner}; SIDE=${2:?bulk or thin}; SEED=${3:?seed}
case "$SIDE" in bulk|thin) ;; *) echo "side $SIDE?"; exit 1 ;; esac
case "$ARM" in
    one|sc|sce) TRAINER=(MODEL=MACELES_UIU LES=baselines/mace/les_hfo2_$ARM.yaml) ;;
    oner|scr)   TRAINER=(MODEL=MACELES_RESP LES=baselines/mace/les_hfo2_${ARM%r}.yaml
                         RESP=results/hfo2/response_$SIDE.npz RESP_WEIGHT="${HF_RESP_WEIGHT:-100}") ;;
    *) echo "arm $ARM?"; exit 1 ;;
esac
FILES=data/hfo2/$SIDE
for f in ${FILES}_train.extxyz ${FILES}_valid.extxyz; do
    [ -s "$f" ] || { echo "no $f: python scripts/hfo2_train.py $SIDE --public ~/extended_les_fit"; exit 1; }
done
NAME=hf_${SIDE}_${ARM}_s${SEED}; OUT=results/hfo2/runs/$NAME
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD 2>/dev/null)  $NAME"
env "${TRAINER[@]}" NAME="$NAME" OUT="$OUT" N0=0 SEED="$SEED" \
    EPOCHS="${HF_EPOCHS:-240}" SWA="${HF_SWA:-160}" BATCH="${HF_BATCH:-4}" RMAX=5.0 LAYERS=2 \
    CHANNELS="${HF_CHANNELS:-64}" MAXL=1 E0S='{8: 0.0, 72: -33.56}' \
    TRAIN="${FILES}_train.extxyz" VALID="${FILES}_valid.extxyz" bash baselines/mace/train.sh || exit $?
python -u baselines/mace/hfo2_read.py trained "$OUT/${NAME}_stagetwo.model"
echo "== done: $(date), exit $?"
