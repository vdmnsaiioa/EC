#!/bin/bash
#SBATCH --job-name=e4_a3_t3b128
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=250G
#SBATCH --time=24:00:00
#SBATCH --array=0-29%4
#SBATCH --output=logs/e4_a3_t3b128_%A_%a.out
#SBATCH --error=logs_error/e4_a3_t3b128_%A_%a.err

# Phase A, A3, T3b at 128 molecules (notes/e4-a2-registration.md section 5, D5 proposed): energy and forces of 30
# cells of 128 molecules, as A1's cells (revPBE, then revPBE0 from its wavefunctions; A1's INCARs with NBANDS
# 4 x 128 + 16), vasp_gam, 12 ranks.  Units 0-14 are the 15 test_n128 frames, 15-29 the 15 valid_n128 frames.
#
# SIZE IT FROM THE PROBE FIRST (run_e4_a3_probe.sh, a train_n128 frame): `python scripts/e4_a3.py status` prints the
# probe's hours and the --time and --mem it gives (1.3x).  The defaults here are guesses: 24 h (section 9's 12 h a
# cell, x2) and 250 GB (A1's 64-molecule cell peaked at 59 GB; up to 4x at 128; xeon24el9_512 only: its MaxMemPerCPU
# is 21.5 GB, 258 GB over 12 ranks, against xeon24el9's 10.75).  Above 258 GB add --cpus-per-task=2 on the sbatch
# line (the Slurm trap of 7 Dec: results/e4_a1/STATUS.md).  Section 9's fallback: if a cell costs more than 10 h, only
# the 15 test_n128 cells (--array=0-14).
#   sbatch --time=HH:00:00 --mem=NNNG run_e4_a3_t3b128.sh           # or --array=0-14%4 for the fallback
#
# Nothing runs before the registration: each task's first step is `scripts/e4_a3.py inputs t3b128 K`, which refuses
# until notes/e4-a2-registration.md is committed as Registered.  A task whose results/e4_a3/t3b128/unit_K.npz exists is
# skipped; one whose revPBE finished starts at revPBE0.  Then: python scripts/e4_a3.py assemble t3b128 [--prefix 15]

export A3_SET=t3b128
cd "$SLURM_SUBMIT_DIR" && exec bash run_e4_a3_vasp.sh
