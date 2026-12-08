#!/bin/bash
#SBATCH --job-name=exf_devel
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:RTX3090:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/preprint_exfoliation_devel_%j.out
#SBATCH --error=logs_error/preprint_exfoliation_devel_%j.err

# The registered exfoliation runs (preprint/exfoliation_prereg.md, d9ddb02) as one small one-off job on the devel node
# (Vadic, 8 Dec: "u can use the gpu devel partition"; the CPU partitions would start them only on 9 Dec at 04:11).
# MACE-POLAR-1 on the GPU in float64; AIMNet2, MACE-Field, MACELES-OFF and SpookyNet on the CPUs, all three parts at
# once.  Then polar-1-s's smoke test again on the GPU (scratch output) to compare with the CPU smoke test.
set -uo pipefail
cd ~/EC
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"; nvidia-smi -L
unset MODELS MF_RUNS SMOKE SMOKE_OUT
PART=mace DEVICE=cuda THREADS=2 bash run_preprint_exfoliation.sh > logs/preprint_exfoliation_devel_${SLURM_JOB_ID}_mace.out 2>&1 &
PART=aimnet THREADS=3 bash run_preprint_exfoliation.sh > logs/preprint_exfoliation_devel_${SLURM_JOB_ID}_aimnet.out 2>&1 &
PART=other THREADS=3 bash run_preprint_exfoliation.sh > logs/preprint_exfoliation_devel_${SLURM_JOB_ID}_other.out 2>&1 &
FAILED=0
for j in $(jobs -p); do wait $j || FAILED=1; done
PART=mace DEVICE=cuda THREADS=2 SMOKE=1 SMOKE_OUT=${GPU_SMOKE_OUT:?} MODELS=polar-1-s bash run_preprint_exfoliation.sh \
    > logs/preprint_exfoliation_devel_${SLURM_JOB_ID}_gpusmoke.out 2>&1 || FAILED=1
tail -n 3 logs/preprint_exfoliation_devel_${SLURM_JOB_ID}_*.out
echo "Completed at $(date)"
exit $FAILED
