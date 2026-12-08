#!/bin/bash
#SBATCH --job-name=preprint_exfoliation
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/preprint_exfoliation_%j.out
#SBATCH --error=logs_error/preprint_exfoliation_%j.err

# The label-free preprint: exfoliation, registered in preprint/exfoliation_prereg.md (8 Dec 2026).  CPU, forward passes
# only, no labels.  PART selects the backends (default all):
#   mace:   MACE-POLAR-1 S, M, L (mace-polar env)          aimnet: AIMNet2 and AIMNet2-NSE, members 0-3 (aimnet env)
#   other:  MACELES-OFF (mace-polar env), MACE-Field (mace-field env), SpookyNet (~/envs/spookynet)
# SMOKE=1: the systems that are not registered, into $SMOKE_OUT.  DEVICE=cuda: MACE-POLAR-1 on the GPU (float64).
#
#   sbatch run_preprint_exfoliation.sh            PART=mace sbatch run_preprint_exfoliation.sh
set -uo pipefail
cd ~/EC
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${THREADS:-${SLURM_CPUS_PER_TASK:-4}}
PART=${PART:-all}
X="baselines/mace/preprint_exfoliation.py run"
EXTRA=""
[ "${SMOKE:-0}" = 1 ] && EXTRA="--smoke --out ${SMOKE_OUT:?}"
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  PART=$PART SMOKE=${SMOKE:-0}"
git status --porcelain baselines/mace/preprint_exfoliation.py preprint/exfoliation_prereg.md run_preprint_exfoliation.sh
FAILED=0
if [ "$PART" = all ] || [ "$PART" = mace ]; then
    ~/anaconda3/envs/mace-polar/bin/python -s -W ignore -u $X --backend mace --device ${DEVICE:-cpu} ${MODELS:+--models $MODELS} $EXTRA || FAILED=1
fi
if [ "$PART" = all ] || [ "$PART" = aimnet ]; then
    ~/anaconda3/envs/aimnet/bin/python -s -W ignore -u $X --backend aimnet ${MODELS:+--models $MODELS} $EXTRA || FAILED=1
fi
if [ "$PART" = all ] || [ "$PART" = other ]; then
    ~/anaconda3/envs/mace-polar/bin/python -s -W ignore -u $X --backend maceles $EXTRA || FAILED=1
    ~/anaconda3/envs/mace-field/bin/python -s -W ignore -u $X --backend macefield ${MF_RUNS:+--models $MF_RUNS} $EXTRA || FAILED=1
    PYTHONPATH=~/src/SpookyNet ~/envs/spookynet/bin/python -s -W ignore -u $X --backend spookynet $EXTRA || FAILED=1
fi
echo "Completed at $(date)"
exit $FAILED
