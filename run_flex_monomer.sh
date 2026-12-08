#!/bin/bash
#SBATCH --job-name=flex_monomer
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/flex_monomer_%j.out
#SBATCH --error=logs_error/flex_monomer_%j.err

# Phase B, step 1 (notes/phase-b-flex.md): revPBE0 on single water monomers at A1's PySCF settings (def2-QZVPPD,
# density fitted, grid 4), for the flexible model's monomer surfaces: energy, dipole and polarisability (six more SCFs
# in finite fields) at each geometry of results/flex/geometries.npz (written here first if missing; NumPy, seconds).
# Four processes of three threads each share the node, each taking every fourth geometry; every geometry is its own
# file, so a stopped job is sent again unchanged and skips what is done.
#
# First the timing run, the first 20 geometries and the rigid monomer (A1's WP1 values, 0.3843 e A and 1.4298 A^3,
# as the check):
#   sbatch run_flex_monomer.sh
# Measured here (2 shared threads): 51 s a geometry, 0.6 GB.  On 3 threads a process, expected 15-40 s a geometry, so
# the 20 take a few minutes.  Then read it on the login node:
#   python scripts/flex_monomer.py timing
# The full set (4000) gets its own time from that reading:
#   FIRST=4000 sbatch --time=HH:MM:SS run_flex_monomer.sh

set -uo pipefail
FIRST=${FIRST:-20}
SHARDS=${SHARDS:-4}
cd "$SLURM_SUBMIT_DIR"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate qm
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-12} / SHARDS ))
export PYSCF_TMPDIR=${TMPDIR:-/tmp}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  First: $FIRST  Shards: $SHARDS x $OMP_NUM_THREADS threads"
python -c "import pyscf; print('PySCF', pyscf.__version__)" || { echo "no PySCF in this env"; exit 1; }
[ -f results/flex/geometries.npz ] || python -u scripts/flex_monomer.py geometries || exit 1
for i in $(seq 0 $(( SHARDS - 1 ))); do
    python -u scripts/flex_monomer.py pyscf --first "$FIRST" --shard "$i/$SHARDS" --max_memory 1800 \
        > "logs/flex_monomer_${SLURM_JOB_ID}_shard$i.log" 2>&1 &
done
wait
cat logs/flex_monomer_${SLURM_JOB_ID}_shard*.log
python -u scripts/flex_monomer.py timing
echo "== done: $(date)"
