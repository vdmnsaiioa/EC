#!/bin/bash
#SBATCH --job-name=b3_sample
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --output=logs/b3_sample_%j.out
#SBATCH --error=logs_error/b3_sample_%j.err

# Phase B, B3's structures, positions only (scripts/phaseb_interface.py sample and cut; notes/phaseb-b3-registration.md
# section 2; no label until the registration): ring-polymer MD of q-TIP4P/F water, 32 beads, 300 K (flex_data.py's model
# and settings), 20 ps to form the interfaces, then 40 ps with a frame every 5 ps, seeds 200 and 201 of
#   - the slab: 64 waters in the 12.42 x 12.42 x 27.42 A box;
#   - the films of confined water (27 Dec): 16, 32 and 48 waters, one, two and three layers between two smooth walls.
# Eight runs at once, one core each: 65 ps take 0.4, 0.6 and 0.8 h for the films and 1.1 h for the slab on one core of a
# recent machine, and a second thread does not help.  Then the cuts, data/e4/flex/: b3_slabs.npz, b3_film1.npz,
# b3_film2.npz, b3_film3.npz, and their dispersion (results/phaseb_b3/d3.npz).  A run whose file is there is skipped.
#   sbatch run_b3_sample.sh
# On a GPU, one after another:
#   FLEX_PLATFORM=CUDA sbatch --partition=sm3090el9 --gres=gpu:1 --cpus-per-task=4 --time=02:00:00 run_b3_sample.sh

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${FLEX_ENV:-omm}"
export PYTHONNOUSERSITE=1
P=${FLEX_PLATFORM:-CPU}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Platform: $P"
python -c "import openmm; print('OpenMM', openmm.__version__)" || { echo "no OpenMM in env ${FLEX_ENV:-omm}"; exit 1; }
PIDS=(); FAIL=0
for S in 200 201; do
    for F in "" "--film 1" "--film 2" "--film 3"; do
        python -u scripts/phaseb_interface.py sample --seed "$S" $F --platform "$P" --threads 1 &
        if [ "$P" = CPU ]; then PIDS+=($!); else wait $! || FAIL=1; fi
    done
done
for p in ${PIDS[@]+"${PIDS[@]}"}; do wait "$p" || FAIL=1; done
[ "$FAIL" = 0 ] || { echo "== a run failed (above); the others' files are kept, send the job again"; exit 1; }
conda activate "${A3_ENV:-ec}"
export JAX_PLATFORMS=cpu
for F in "" "--film 1" "--film 2" "--film 3"; do
    python scripts/phaseb_interface.py cut $F || FAIL=1
done
conda activate "${D3_ENV:-d3}"
python scripts/phaseb_interface.py d3 || FAIL=1
echo "== done: $(date), exit $FAIL"
exit $FAIL
