#!/bin/bash
#SBATCH --job-name=preprint_celli
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/preprint_celli_%j.out
#SBATCH --error=logs_error/preprint_celli_%j.err

# The label-free preprint: CELLI (exploratory, 7 Dec 2026; predictions in preprint/celli_predictions.md, written first).
# CPU only, JAX forward passes on open structures of up to 96 atoms, float64, all pairs in the Coulomb sum (a dense
# 96 x 96 QEq solve at most). XLA cannot start its threads on the login node, so even the smoke test runs here
# (SMOKE=1, the xeon24el9_test partition; 2 min for CH4-NH3 and CH4 with both models). The full set is about 1000
# single points per model, two models; the cost
# is mostly XLA compiles, one per structure size.
#   CELLI: github.com/tummfm/celli at 75b8652 in ~/src/celli, env ~/envs/celli (its requirements.txt, jax 0.4.37 CPU).
#
#   SMOKE=1 sbatch -p xeon24el9_test -t 00:20:00 run_preprint_celli.sh;  sbatch run_preprint_celli.sh

set -uo pipefail
cd ~/EC
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export XLA_FLAGS="--xla_force_host_platform_device_count=1"
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
git status --porcelain preprint/ run_preprint_celli.sh
ARGS=""; [ "${SMOKE:-0}" = "1" ] && ARGS="--smoke"
~/envs/celli/bin/python -W ignore -u preprint/celli_tests.py $ARGS 2>&1 | grep -v -E '^(Use a custom|Out irreps|Irreps after|Learn radius|Total charge|Solve two|Add core|Run model|Use non-periodic|Add defaul|Set coulomb)' || exit 1
echo "Completed at $(date)"
