#!/bin/bash
#SBATCH --job-name=e4_a3_t5p
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512,xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=24:00:00
#SBATCH --array=0-9%15
#SBATCH --output=logs/e4_a3_t5p_%A_%a.out
#SBATCH --error=logs_error/e4_a3_t5p_%A_%a.err

# Phase A, A3, T5′ (notes/e4-a3-t5p-registration.md, 16 Dec 2026): T5 again on test_n64 frames 10-19, which no run has
# put under a field. Two runs a cell, both T5's dry-run INCAR from scratch in vasp_std at Gamma on 12 ranks: "zero"
# without the field (EFIELD_PEAD and LPEAD_RELAX left out), then "field" at 0.03 V/A along z, exactly T5's. Sized from
# T5's runs (8.2 h, 33 SCF steps, 68 GB MaxRSS for the field run): 90 GB, 24 h for both; a unit that runs out of time
# continues from its finished stage when the array is sent again.
#   A3_FIELD=0.03 sbatch run_e4_a3_t5p.sh
# Nothing runs before both registrations are committed: each task's first step is `scripts/e4_a3.py inputs t5p K
# --field F`, which refuses until notes/e4-a2-registration.md and notes/e4-a3-t5p-registration.md say Registered at
# HEAD. Then: python scripts/e4_a3.py d3 t5p (env d3); python scripts/e4_a3.py assemble t5p.

export A3_SET=t5p
cd "$SLURM_SUBMIT_DIR" && exec bash run_e4_a3_vasp.sh
