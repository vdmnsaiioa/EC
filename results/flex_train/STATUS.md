# Phase B, B2a: training done, test labels in (19 Dec 2026)

The registration is `notes/phaseb-registration.md` (9b80984, with its addendum in 78861eb). Nothing has been read on
the test sets yet. The readings' code, `scripts/phaseb_read.py`, is not written. §5 requires it to be committed before
the first `flex_data.py assemble --test` or `d3 --test`. Neither has been run.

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

## Next (§8's order)

1. `scripts/phaseb_read.py`, implementing §5 as written, committed.
2. `flex_data.py assemble --test` and `d3 --test`. The cells were already parsed by `cell-parse K --test` inside each
   `run_flex_cells.sh` job. Then the arms' predictions and the reading.
