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
