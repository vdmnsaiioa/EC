# Phase B, B2a: training done, test labels in (19 Dec 2026)

The registration is `notes/phaseb-registration.md` (9b80984, with addenda in 78861eb and c60ff0a).

**Update, 19 Dec 15:00: the first reading is done**, for every arm except ours_alpha, which is still training.
See `results/phaseb_read/report.txt` and `readings.json`. The readings' code (`scripts/phaseb_read.py`)
came in a95ac6e, before `assemble --test` and `d3 --test` were run. The sections below are the state before
the reading.

**Update, 20 Dec: ours_alpha's reading** (addendum 2's arm, registered before the first reading, so a registered
reading; `results/phaseb_read/report_alpha.txt`, `readings_alpha.json`; `phaseb_read.py read --tag alpha`, which
reads every arm again and leaves the first reading's files untouched).
- **Training:** `results/flex_train_alpha/` (job 11521458_0-2, a100el9). L-BFGS stopped by the rule after 14, 14 and
  15 steps. The final loss was 0.0407 / 0.0426 / 0.0418, against ours' 0.047-0.049.
- **Predictions:** job 11523065_4-6, on CPU (xeon24el9_512, 16 cores; every GPU was taken). About 30 min a seed.
- **Verdicts:** every one as predicted. T0, T1, T2, T3a and T5a pass; T5b fails.
  - T1: 0.050 / 0.048 / 0.049 (ours 0.092-0.098).
  - T2: 0.005 at 6, 16 and 32 molecules (ours 0.06-0.07). Predicted 0.005-0.025.
  - T3a: 0.008 (ours 0.081). Predicted 0.00-0.03.
  - T5a: 0.078 (ours 0.116).
  - T5b: 0.344 (ours 0.601). Predicted 0.15-0.35.
  - Born charges: H +0.367, O -0.734 (VASP +0.478, -0.948).
- **Beside:**
  - T3b cells: E 0.046 kcal/mol per molecule, F 1.105 kcal/mol/A (ours 0.057, 1.396). Addendum 2 predicted the
    cell forces within 15 % of ours'; they are 21 % lower.
  - T8 F at 6 / 16 / 32 molecules: 0.183 / 0.299 / 0.433 (ours 0.194 / 0.340 / 0.511).

**Update, 20 Dec afternoon: v0.0.56's inputs, and one exploratory arm** (all exploratory; addendum 3 makes the test
sets validation, so every reading here carries `--tag`).
- **VASP monomer check** (`flex_monomer.py vasp-inputs`, `vasp-read`, `vasp-fit`; `results/flex/vasp_check.json`,
  `fit_vasp_delta.json`). The 31 inputs in `results/flex/vasp/` stay on Niflheim: they hold POTCARs.
  - VASP against the monomer fit: rms 0.119 kcal/mol, max 0.27, slope 1.0004.
  - `vasp-fit` (degree 2, 6 terms): the energies' rms 0.119 -> 0.008 kcal/mol, the forces' 0.687 -> 0.081
    kcal/mol/A. d(delta)/d(r_OH) at R0 is -8.34e-4 hartree/bohr (the diagnosis estimated 1.4e-3).
  - ALGO Normal, as `vasp-inputs` writes it, crawls on the boxed monomer: about 185 SCF steps against NELM 150. The
    27 calculations not yet started were switched to ALGO All (A0's monomer setting, 21 steps), and the 4 that hit
    NELM were run again with All (Normal at 150 steps was 7-8e-6 eV off). `inputs.json` records it as `algo_note`.
    `vasp-inputs` should write ALGO All, and `vasp-read`'s `done` should check that the SCF converged, not only that
    VASP finished.
- **LCALCEPS on the 20 training cells** (`FLEX_TRAIN=1 run_flex_eps.sh`): job 11523215 on Intel (12 ranks; 11.5-15.9 h
  a cell, two within 10 min of the 16 h limit) and an AMD node packer, 11523242, for cells 156, 157, 193, 196 and 197
  (about 4.8 h each). The outputs are under `results/flex_data/eps_train/`, which `.gitignore` excludes. None failed.
- **The charge flux's gamma** (`flex_born.py fit-gamma`, job 11524171, CPU, 1 h 15; `results/flex_born/gamma.json`):
  gamma = [4.498, -4.608]. On the 5 held-out cells (21, 84, 156, 157, 193), without the flux -> with it (VASP):
  - T5b, the atomic field forces: 0.335 -> 0.114 (band 0.10). Within each molecule only: 0.413 -> 0.130.
  - Born charges: O -0.737 -> -0.937 (-0.936); H +0.368 -> +0.468 (+0.473); H along its O-H +0.444 -> +0.738 (+0.748).
  - T5a, the field torques: 0.073 -> 0.082. Above about 0.05, so by issue 3 (`notes/phase-b-flex.md`) the read-out
    needs T5''s Born step again, on the flexible training cells. It is not built; ours_v2 trains without it.
  - The 15 fitted cells read the same (T5b 0.113, T5a 0.082), so the flux does not over-fit.
- **How many Born-charge cells gamma needs** (Claude's, exploratory; Vadic asked: `scripts/flex_gamma_curve.py`, job
  11534279, CPU, seconds; `results/flex_born/gamma_curve.json`). gamma is linear in the field forces, so
  `field.npz` refits it on any subset of the 15 fitted cells; every reading is on the same 5 held-out cells.
  - **One cell is enough.** Fitted on any single cell: T5b 0.114-0.118 (all 15: 0.114), T5a 0.078-0.088 (0.082),
    H along its O-H +0.729 to +0.744 (+0.738; VASP +0.748). With 3 cells (all 455 subsets) the 10th-90th
    percentiles are 0.114-0.115 for T5b and 0.080-0.083 for T5a.
  - **The linear term is enough.** gamma_1 is 3.76-4.89 from single cells (4.50 from all 15); gamma_2 is not
    determined by the data (-13.6 to +14.4 from single cells). gamma's linear term alone: 4.31 on all 15 cells,
    held-out T5b 0.115, T5a 0.083; on one cell, 4.13-4.66, T5b 0.115-0.118.
  - So the charge flux needs one parameter and the Born charges of one cell (about 170 core-hours on Intel, 90 on
    an AMD node), not 20 cells (about 3,000 core-hours). T5b's remaining 0.114 is the model's form, not the data.
  - The limit: all 20 cells are the same liquid at one state point; nothing here tests gamma at another one. The
    flexible Born step (T5a) refits the read-out and may need more cells.
- **ours_v2** (`configs/flex_train_v2.yaml`): training on s004 since 12:33, Adam (job 11524185_0-2, 1 GPU) then
  L-BFGS and the scores (11524186_0-2, 2 GPUs); then the predictions (`run_phaseb_predict.sh` tasks 7-9, 11524174)
  and `phaseb_read.py read --tag v2` (11524175).
- **ours_v2_noflux** (Claude's, exploratory, not registered; `configs/flex_train_v2_noflux.yaml`): ours_v2 without
  the charge flux, seed 0 only, trained while gamma waited on the cells, to isolate the cell-force fixes (VASP's E1
  shape and the cells' every atomic force). Training job 11524144 (a100el9, 3 h 05 with the scores; L-BFGS stopped
  by the rule after 14 steps; final loss 0.120, not comparable with ours_alpha's 0.04, because the cells' atomic
  forces are now in the loss). Read through a wrapper that adds the arm to `phaseb_read.py`'s tables, leaving the script unchanged:
  `results/phaseb_read/report_noflux.txt`, `readings_noflux.json`.
  - The field readings are identical to ours_alpha's (the same read-out, held): T5b 0.344, still failing.
  - Seed 0 against ours_alpha's seed 0: the cells' atomic forces 0.806 against 1.081 kcal/mol/A (25 % lower; MACE-LES
    0.257, PolarMACE 0.210); the cells' energy 0.053 against 0.049 kcal/mol per molecule.
  - T8 F at 6 / 16 / 32 molecules: 0.198 / 0.315 / 0.452 against 0.184 / 0.295 / 0.431 (5-8 % higher).

**Update, 20 Dec evening: ours_v2's seed 0, the flexible Born step, and ours_v3's field readings** (all exploratory,
read with `--tag`). From 20 Dec new arms are screened on seed 0 only (Vadic), so ours_v2's seeds 1-2 were cancelled.
- **ours_v2, seed 0** (Adam 11524185_0, then L-BFGS and the scores 11524186_0, s004, 2 h 23; L-BFGS stopped by the
  rule after 15 steps, final loss 0.113; peak host memory 29.8 GB. Predictions 11534387, reading 11534391:
  `results/phaseb_read/report_v2_s0.txt`, `readings_v2_s0.json`). Against ours_alpha's seed 0 and ours_v2_noflux:
  - T5b 0.344 -> 0.115 (band 0.10, still failing); within each molecule 0.419 -> 0.128. Born charges O -0.941,
    H +0.471 (VASP -0.948, +0.478). T5a 0.078 -> 0.080.
  - T1 0.050 / 0.048 / 0.049 -> 0.026 / 0.020 / 0.017. T2 and T3a unchanged (the same alpha(geometry) read-out).
  - Cells F 0.806 kcal/mol/A (ours_alpha 1.081, noflux 0.806): the 25 % is the cell-force fixes; the flux adds
    nothing there. Cells E 0.058 kcal/mol per molecule (0.049, 0.053), nearly all a constant offset (mean +0.055).
  - T8 F at 6 / 16 / 32 molecules: 0.186 / 0.293 / 0.360 (ours_alpha 0.184 / 0.295 / 0.431, noflux 0.198 / 0.315 /
    0.452; MACE 0.148 / 0.232 / 0.382, MACE-LES 0.138 / 0.211 / 0.270, PolarMACE 0.103 / 0.150 / 0.202).
- **The flexible Born step** (`flex_born.py born-step`, job 11534324, s004, 1 GPU, 3 h 26;
  `results/flex_born/born_step.json`, `gamma_born_step.json`; the read-out's pickle stays on Niflheim). Both rounds
  stopped at their step limits (150, 50). On the 5 held-out cells, before -> after:
  - T5a 0.083 -> 0.058 (section 13's target 0.05: missed). T5b 0.115 -> 0.082 (target 0.10: met); within each
    molecule 0.131 -> 0.086.
  - Born charges O -0.940 (VASP -0.936), H +0.470 (+0.473); H along its O-H +0.750 (+0.748). The 15 fitted cells read
    the same (T5a 0.059, T5b 0.081).
  - gamma's linear term 4.313 -> 4.331. The anchors' terms rose: far probes 3.02e-6 -> 3.23e-6 (+7 %), calibration
    clusters 8.60e-7 -> 9.59e-7 (+12 %); the clusters' polarisability trace ratio 1.00005. T5b was flat at 0.082
    from round 0's step 140 on. The far probes' line prints nan, as in Phase A's Born-step runs.
- **ours_v3_pre** (Claude's, exploratory; `configs/flex_train_v3_pre.yaml`): ours_v3's read-out and gamma on ours_v2's
  trained seed 0, before v3's E_0 fine-tune (no training). The field readings do not depend on E_0, so its T0-T5b are
  ours_v3's; its T3b and T8 are not. Predictions 11534393, reading 11534394: `report_v3pre.txt`, `readings_v3pre.json`.
  - Every field reading passes, T5b for the first time in our arms: T5b 0.081 (the held-out training cells' 0.082),
    T5a 0.058, T1 0.014 / 0.007 / 0.007 (ratio 1.00), T2 0.004 / 0.006 / 0.006, T3a 0.013 (chi 0.7437 against
    0.7532; v2 0.008). Born charges O -0.946, H +0.473.
  - Beside, on v2's E_0: cells F 0.792, E 0.064; T8 F 0.190 / 0.296 / 0.377.
- **ours_v3, seed 0** (`configs/flex_train_v3.yaml`): on sm3090el9_devel, as s004 was full. Adam 11535176 (1 h 09),
  then L-BFGS and the scores 11535177 (from loss 0.109), the predictions 11534389 (task 10) and `read --tag v3_s0`
  (11534392).

## Training: all arms trained (§3, §4)

- **Ours,** seeds 0-2 (`run_flex_train.sh`, `configs/flex_train.yaml`). Each seed is warm-started from
  `adam30kew1w3` `ours_born` seed 0, with the read-out held. It runs 10k Adam steps, then L-BFGS under A3's rule.
  - L-BFGS stopped by the rule after 14, 14 and 15 steps. The wall time was 11,762 s, 17,665 s and 18,054 s.
  - Records: `ours_seed{0,1,2}.json`. The parameters (`*.params.pkl`) are on Niflheim only, because `.gitignore`
    excludes pickles.
  - A second host-memory fix: seeds 1 and 2 (job 11516051) ran out of 18 GB of host RAM in L-BFGS's second step.
    Seed 0 did the same in its first run.
    - `scripts/flex_train.py` (this commit) saves Adam's end (`stem.adam.pkl`; `FLEX_STAGE=adam` stops there).
    - A run that finds that file skips Adam. With `steps=0` and `params_init` set to Adam's parameters,
      `fit_mixed`'s L-BFGS starts exactly where it would in a single run: a fresh L-BFGS state, the same
      parameters and the same objective.
    - So the training is the same. Only the process boundary between the two stages moved. In a process that runs
      only L-BFGS, host RAM peaked at 20.6-20.8 GB.
    - Seeds 1 and 2 ran Adam (job 11516795) and then L-BFGS (job 11516798) on s004's 3090s.
    - Seed 0 ran both stages in one job (11517608_0) on an A100.
- **The MACE family:** MACE, MACE-LES and PolarMACE, seeds 0-2 (`run_flex_mace.sh`, on sm3090el9_devel in 4 h
  pieces resumed by `--restart_latest`).
- **Validation scores:** `scores/*.json` (`flex_train.py score`, `baselines/mace/lc_score.py`). The warm start is
  `scores/warm_start.json`.

### Validation (training side, §4; not a reading)

Seed means over 3 seeds. The columns:
- **E:** the RMS error of the interaction energy per molecule, in kcal/mol. The ± is the seeds' standard deviation.
- **F:** the RMS error of the atomic forces, in kcal/mol/Å.
- **net F, torque:** the RMS errors of each molecule's net force and torque, relative to the truth's RMS.

The validation set is 288 clusters (1,980 molecules) and 21 cells of 64 molecules. The warm start is the rigid
recipe's parameters in the flexible model, before any flexible training.

| arm | clusters E | clusters F | clusters net F | clusters torque | cells E | cells F | cells net F | cells torque |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ours | 0.0224 ± 0.0003 | 0.300 | 3.9 % | 4.1 % | 0.039 ± 0.002 | 1.29 | 6.5 % | 5.3 % |
| MACE | 0.0375 ± 0.0004 | 0.214 | 3.3 % | 3.4 % | 0.010 ± 0.002 | 0.266 | 3.7 % | 2.8 % |
| MACE-LES | 0.0219 ± 0.0005 | 0.197 | 3.4 % | 3.0 % | 0.009 ± 0.001 | 0.245 | 3.3 % | 2.5 % |
| PolarMACE | 0.0124 ± 0.0011 | 0.147 | 2.7 % | 2.3 % | 0.007 ± 0.0003 | 0.203 | 2.7 % | 2.1 % |
| warm start | 1.02 | 9.82 | 82 % | 46 % | 1.67 | 17.0 | 98 % | 41 % |

Against §6's stated expectations, which are not verdicts and are about the test sets, not validation:
- Ours' atomic-force error on the cells is 4.8-6.4x the MACE family's. §6 expected 1.5-4x.
- Its cells' net force and torque errors are 1.7-2.5x the MACE family's. §6 expected "within 1.5x".

Ours trains on the cells' rigid-body terms only, not their atomic forces (§4).

## Test labels: all in (§2)

| set | structures | labels | where |
| --- | --- | --- | --- |
| test_6, test_16, test_32 | 16 each | E, F, mu; alpha on all 6s and 16s and the first 8 of 32 | `results/flex_data/labels_test_a1/shard_*.npz` |
| test_pairs, test_singles | 24, 16 | E, mu | the same files |
| test_cells | 30 cells of 64 | VASP E, F | `results/flex_data/test_cells/cell_*.npz` |
| the first 10 test cells, LCALCEPS | 10 | epsilon_inf and every atom's Born charges | `results/flex_data/eps_test/cell_*/OUTCAR` (Niflheim only: `.gitignore` excludes `eps_test/` and `vasp_test/`) |

- **Clusters:** gpu4pyscf revPBE0/def2-QZVPPD in env `qmgpu`.
  - The 16-molecule clusters ran on 2 × 3090.
  - The 32s ran on an A100: about 46 min with alpha, 7 min without, with a host peak of 121-124 GB.
- **Checked against `data/e4/flex/test_clusters.npz`:**
  - All 88 clusters are labelled, with 0 failures.
  - alpha is present on exactly the 40 that should have it.
  - Every energy, force and dipole is finite, and the force arrays have the right shapes.
- **The shard files:**
  - The label files are named `shard_K_of_N` only, so two runs with different `FLEX_SETS` and the same N overwrite
    each other. That happened once, and the small sets were labelled again with N = 3 (`shard_*_of_3`).
  - `shard_*_of_2` holds test_32 and one test_16 cluster (16). That cluster is also in `shard_1_of_3`; the two
    labels agree to 1e-9, so `assemble`'s merge by index can take either.
- **VASP:**
  - The test cells ran with A1's recipe. Each cell's `node.txt` records the node it ran on (the addendum's item 2).
  - Each LCALCEPS cell took about 4.7-5 h on 19 AMD ranks. ε∞'s diagonal is 1.72-1.79.

## Next

1. ours_alpha (addendum 2): training 11521458_0-2 on A100s, then `run_phaseb_predict.sh` tasks 4-6, then
   `phaseb_read.py read` again.
