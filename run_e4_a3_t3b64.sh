#!/bin/bash
#SBATCH --job-name=e4_a3_t3b64
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512,xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --array=0-29%15
#SBATCH --output=logs/e4_a3_t3b64_%A_%a.out
#SBATCH --error=logs_error/e4_a3_t3b64_%A_%a.err

# Phase A, A3, the bulk read beside (notes/e4-a2-registration.md section 5; T3b's band dropped by section 7): energy
# and forces of the 30 test_n64 cells, one array task a cell, as A1's cells (run_e4_a1_cells.sh): revPBE writing its wavefunctions, then revPBE0
# from them, A1's two INCARs (LCALCPOL on, WP6), vasp_gam, 12 ranks.  Sized as A1's: 2.2-2.6 h a cell, peak 58.8 GB,
# so 80 GB and 4 h on either partition.  Section 9: about 60 h.
#
# Nothing runs before the registration: each task's first step is `scripts/e4_a3.py inputs t3b64 K`, which refuses
# until notes/e4-a2-registration.md is committed as Registered.
#   sbatch run_e4_a3_t3b64.sh
# A task whose results/e4_a3/t3b64/unit_K.npz exists is skipped; one whose revPBE finished starts at revPBE0.
# Then: python scripts/e4_a3.py assemble t3b64 (after scripts/e4_a3.py d3 t3b64, run_e4_a3_d3.sh).
# Before the registration, the plumbing on training frames (A1's cells: the same INCARs, so the same energies):
#   sbatch --array=0 --export=ALL,A3_DRY=1 run_e4_a3_t3b64.sh

export A3_SET=t3b64
cd "$SLURM_SUBMIT_DIR" && exec bash run_e4_a3_vasp.sh
