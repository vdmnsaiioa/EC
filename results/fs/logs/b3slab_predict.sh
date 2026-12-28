#!/bin/bash
#SBATCH --job-name=b3slab_pred
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --array=0-3
#SBATCH --output=/home/energy/s234633/EC/logs/b3slab_pred_%A_%a.out
#SBATCH --error=/home/energy/s234633/EC/logs_error/b3slab_pred_%A_%a.err
# The arms on B3's 8 liquid-vapour slabs (data/e4/flex/b3_slabs.npz), positions only, read by the film readers (the
# same file layout; keys f0_*): exploratory, 28 Dec, Vadic: "run the slab comparison on the finished slabs".
# Task 0: our electrostatics (scripts/film_read.py ours).  Tasks 1-3: a third each of the MACE-family runs that
# film_dft.py reads (fs_bulk_oursc and fs_clusters_* left out: their electrostatics is not run here), round robin.
cd /home/energy/s234633/EC
source ~/anaconda3/etc/profile.d/conda.sh
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
T=${SLURM_ARRAY_TASK_ID:-0}
OUT=results/fs/b3slabs
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Task: $T"
if [ "$T" = 0 ]; then
    conda activate ec
    JAX_PLATFORMS=cpu python -u scripts/film_read.py ours --films 0 --films_path data/e4/flex/b3_slabs.npz \
        --out $OUT/ours_both.npz || exit 1
else
    conda activate mace-polar
    mapfile -t ALL < <(ls results/fs/runs/fs_*_s?/fs_*_stagetwo.model | grep -vE "fs_bulk_oursc|fs_clusters_")
    M=()
    for ((i = T - 1; i < ${#ALL[@]}; i += 3)); do M+=("${ALL[i]}"); done
    echo "models: ${#M[@]}"
    python -u baselines/mace/film_read.py "${M[@]}" --device cpu --films 0 --films_path data/e4/flex/b3_slabs.npz \
        --out_dir $OUT 2>&1 | grep -vE "FutureWarning|torch.load|weights_only|_Jd, _W3j" || exit 1
fi
echo "== done: $(date), exit 0"
