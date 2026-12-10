#!/bin/bash
#SBATCH --job-name=e4_a3_probe
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=250G
#SBATCH --time=36:00:00
#SBATCH --output=logs/e4_a3_probe_%j.out
#SBATCH --error=logs_error/e4_a3_probe_%j.err

# Phase A, A3: the cost probe for T3b's 128-molecule cells (notes/e4-a2-registration.md section 9: "128 to be measured
# on one cell first").  One train_n128 frame (frame 0: no arm trains on 128 and it is not a test frame, so this may run
# before the registration), t3b128's INCARs exactly (A1's cell INCARs, NBANDS 528): revPBE, then revPBE0 from its
# wavefunctions, vasp_gam, 12 ranks.
#   Time: A1's 64-molecule cell took 0.5 + 2.1 h; the hybrid's exchange grows about as bands^2 x the grid, so 8x at
#   128 molecules (about 20 h) at worst, section 9's estimate 12 h: 36 h.
#   Memory: A1's cell peaked at 59 GB on 12 ranks; wavefunctions grow 4x: 250 GB, under xeon24el9_512's 21.5 GB a
#   core (258 GB on 12; xeon24el9's is 10.75).  If it runs out, send it again with --cpus-per-task=2 --mem=480G on
#   the sbatch line (the Slurm trap of 7 Dec, results/e4_a1/STATUS.md).
#   sbatch run_e4_a3_probe.sh
#   python scripts/e4_a3.py status         # the probe's hours and memory, T3b's projection, t3b128's --time and --mem
# Results: results/e4_a3/probe/unit_0.npz; sacct's MaxRSS for the job's memory.

export A3_SET=probe A3_UNIT=0
cd "$SLURM_SUBMIT_DIR" && exec bash run_e4_a3_vasp.sh
