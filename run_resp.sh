#!/bin/bash
# The control of notes/interface-comparison.md section 7 (26 Dec 2026): neutral uiu trained on energies, forces and the
# response labels our electrostatics is calibrated on (baselines/mace/train_resp.py), a task of run_gpu_queue.sh:
#   bash run_resp.sh <10|100> <seed>   # the labels' weight; training and readings, about 12 h (the plain one: 9)
#   bash run_resp.sh read              # the arms trained without the labels: baselines/mace/resp_read.py, minutes
# The labels first (login node, env ec, minutes): python scripts/ours_c.py response --side both
# Files and schedule are run_fs.sh's uiun on clusters and bulk.  When both weights' seed 0 are read, the note's rule
# keeps one (results/fs/resp/kept.json) and its seeds 1 and 2 go into the queue.  Continues from its checkpoint.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_MACE_ENV:-mace-polar}"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
if [ "${1:?10, 100 or read}" = read ]; then
    shopt -s nullglob
    MODELS=(results/fs/runs/fs_*_uiu*_s?/*_stagetwo.model results/transfer/runs/clusters_uiun_s?/*_stagetwo.model)
    [ ${#MODELS[@]} -gt 0 ] || { echo "no trained uiu model"; exit 1; }
    exec python -u baselines/mace/resp_read.py "${MODELS[@]}"
fi
W=$1; SEED=${2:?seed}
FILES=data/e4/fs/flex; RESP=data/e4/fs/response_both.npz
case "$W" in 10|100) ;; *) echo "weight $W?"; exit 1 ;; esac
for f in ${FILES}_train.extxyz ${FILES}_valid.extxyz "$RESP"; do [ -s "$f" ] || { echo "no $f"; exit 1; }; done
NAME=fs_both_uiunr${W}_s${SEED}; OUT=results/fs/runs/$NAME; M=$OUT/${NAME}_stagetwo.model
echo "$NAME"
env MODEL=MACELES_RESP RESP="$RESP" RESP_WEIGHT="$W" NAME="$NAME" OUT="$OUT" N0=0 SEED="$SEED" \
    EPOCHS="${RESP_EPOCHS:-300}" SWA="${RESP_SWA:-200}" BATCH="${FS_BATCH:-16}" \
    TRAIN="${FILES}_train.extxyz" VALID="${FILES}_valid.extxyz" bash baselines/mace/train.sh || exit $?
python -u baselines/mace/phaseb_read.py "$M" --out_dir results/fs/mace || exit $?
python -u baselines/mace/slab_read.py "$M" || exit $?
python -u baselines/mace/resp_read.py "$M" || exit $?
KEPT=$(python baselines/mace/resp_read.py --keep | tail -n 1)
echo "weight kept: ${KEPT:-the other seed 0 is not read yet}"
if [ -n "$KEPT" ] && mkdir results/fs/resp/queued 2>/dev/null; then
    mkdir -p queue/todo queue/new
    for s in 1 2; do
        t=03_resp_w${KEPT}_s$s.sh
        echo "bash run_resp.sh $KEPT $s" > "queue/new/$t" && mv "queue/new/$t" queue/todo/
    done
fi
echo "== done: $(date), exit 0"
