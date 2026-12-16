# Phase A, A3: why our bulk forces are 5x the MACE family's — exploratory

*15 Dec 2026, after A3's reading (c2123d0, ee0f3ed); section 7, the recipe, 16 Dec (after 6a9f83c's Born refit); section 8, what the runs read, 16 Dec.
Exploratory: no A3 reading or verdict changes. Training data only. `scripts/e4_a3_bulk.py`, `configs/e4_a3_bulk.yaml`, `run_a3_bulk.sh`; scores and the report in
`results/e4_a3_bulk/`.*

## 1. What T3b shows (read beside, no band)

The 30 `test_n64` cells, seed means. Energies in kcal/mol per molecule, forces in kcal/mol/A, torques in kcal/mol.
Each molecule's net force and torque about its centre of mass are the rigid-body forces our arms train on. The atomic
forces include the intramolecular part, which our rigid arms never fit, so that column is not a comparison.

| arm | energy | atomic force | molecular force | molecular torque |
| --- | --- | --- | --- | --- |
| ours, calibrated | 0.020 | 5.698 | 0.586 (11 %) | 0.433 (10 %) |
| ours | 0.026 | 6.214 | 0.782 (15 %) | 0.571 (13 %) |
| dagger | 0.019 | 4.733 | 0.535 (10 %) | 0.365 (9 %) |
| learned charges | 0.020 | 4.261 | 0.605 (11 %) | 0.428 (10 %) |
| MACE | 0.015 | 0.111 | 0.114 (2 %) | 0.087 (2 %) |
| MACE-LES | 0.014 | 0.105 | 0.110 (2 %) | 0.080 (2 %) |
| MACE-LES patched | 0.011 | 0.110 | 0.108 (2 %) | 0.081 (2 %) |
| MACE-LES + dipoles | 0.019 | 0.363 | 0.390 (7 %) | 0.261 (6 %) |
| PolarMACE | 0.004 | 0.108 | 0.106 (2 %) | 0.085 (2 %) |

The percentages are against DFT's own rms: 5.29 kcal/mol/A for the net force, 4.30 kcal/mol for the torque.

- **The energies are as good as anyone's; the forces are not.** Every arm is within 0.004-0.026 kcal/mol per molecule.
  Our rigid-body forces are about 10 %, the MACE family's 2 %.
- **E₀ alone is at about 10 %.** The dagger has no response and is still at 10 %, so most of the gap is E₀ or its
  training, not the long range.
- **The response adds error in the liquid.** The order is dagger 0.535, calibrated 0.586, uncalibrated 0.782. Taken
  as independent errors, the calibrated response adds about 0.24 kcal/mol/A to the net force and 0.23 kcal/mol to the
  torque, two to three times the MACE family's whole error. That is the same kind of shortcoming T5 found
  (`notes/e4-a3-t5-diagnosis.md`): a response that is right in sum and crude at hydrogen-bond range.
- **Dipole training need not cost forces.** PolarMACE trains on dipoles and keeps 2 %; MACE-LES + dipoles does not
  (7 %). The cost is the architecture's, not the dipoles'.
- **Not a seed effect.** The seeds' standard errors on these columns are about 1 % of the values (`report.txt`).

## 2. The hypotheses

- **H1, capacity.** E₀ is PaiNN-style with 32 features and 2 message-passing blocks at 6 A (`sseft/e0.py`). MACE's
  arms are far wider.
- **H2, training length.** Adam takes 3000 steps at 32 clusters and 3 cells a step, about 50 passes over the 180
  training cells; MACE trains 300 epochs. L-BFGS stops when its loss falls by less than 0.1 % over 10 steps, at most
  500 steps.
- **H3, the loss's weights.** Energy 100 against forces 1 (job 20's).
- **H4, the near-range response.** The calibrated read-out has coefficients by species pair alone, matched on far
  probes and calibrated on clusters' polarisabilities. Nothing fits its share-out between molecules in the liquid.

H1-H3 are read on the dagger, which has no response: about 2 h a run at A3's settings, against 12.8 h for the
calibrated arm. H4 is read by putting Phase 1's best E₀ under the calibrated response (Phase 2).

## 3. The rules, before any run

Every score is on A1's validation cells (30 cells of 64 molecules, never trained on), each molecule's net force and
torque as above. "a3" is the registered runs, scored as they are.

- **R1, under- or overfit.** For the registered dagger and calibrated arm: the training cells' torque error over the
  validation cells'. At least 0.8: underfit (capacity or optimisation; H1-H3). At most 0.5: overfit (more data, not
  more capacity). Between: neither cleanly.
- **R2, a lever matters** if it lowers the dagger's validation torque error by at least 15 % from the registered
  dagger's seed mean. One seed is enough: the seeds' spread is about 1 %.
- **R3, the target for Phase B:** validation force and torque errors both within 5 % of DFT's rms. That is 2.5x the
  MACE family's 2 % on the test cells. If no variant reaches it, the knobs here are not enough, and E₀'s architecture
  is the next question (a MACE-style E₀, or MACE itself as E₀).
- **R4, the response's cost.** At the same E₀, the calibrated arm's validation torque error less the dagger's, in
  quadrature. At least 0.15 kcal/mol (3.5 %): the near-range response is a second, separate problem (H4), to be fixed
  with T5's.

`python scripts/e4_a3_bulk.py report` prints the table and each rule's reading.

## 4. The runs

**Phase 1** (`run_a3_bulk.sh`, tasks 0-13, one 3090 each):

| tasks | what | about |
| --- | --- | --- |
| 0-5 | the registered dagger and calibrated arm, seeds 0-2, scored (R1, R2's reference) | minutes each |
| 6 | `adam30k`: Adam 30000 steps (H2) | 2 h plus about 1 h |
| 7 | `lbfgs1500`: L-BFGS to 1500 steps, the rule at 0.01 % over 20 (H2) | up to 6 h |
| 8, 9 | `f64`, `f128`: E₀ 64 and 128 features wide (H1) | f128 several times A3's |
| 10 | `t3`: a third message-passing block (H1) | about 1.5x |
| 11, 12 | `ew10`, `ew1`: the energy's weight 10 and 1 against the forces' 1 (H3) | as A3's |
| 13 | `big`: 128 features, 3 blocks, Adam 30000, L-BFGS to 1500 (H1 and H2 together) | at its cap |

- **Wall-clock cap.** Every variant's L-BFGS stops at 40 h (`a3.lbfgs_max_hours`), so a run is never lost at the
  48 h limit. The cap is recorded with the run (`lbfgs_stopped: budget`); a capped run's score is still read.
- **Memory.** The wider variants split the L-BFGS sums into smaller chunks: 64 and 2 cells for f64, 32 and 1 cell for
  f128 and big. Chunks change how the sums are split, not the objective. If an Adam step runs out of memory at 128
  features, lower `a3.cell_batch` in that variant and send the task again. That changes the optimisation, so say so in
  the variant's note.

**Phase 2**, set by hand after Phase 1's report: the winning variant under the calibrated response,
`A3B_TASKS="<variant>:ours_calibrated:0" sbatch --reservation=<name> --array=0 run_a3_bulk.sh`. Its L-BFGS steps cost
the calibrated arm's 87 s at 32 features times Phase 1's ratio for that variant; at the 40 h cap a wide E₀ may get only
a few hundred steps. Score the dagger at the same variant beside it, for R4.

## 5. What this cannot say

- These are validation-cell scores, not test readings. No variant is read on any test set here, and A3's readings
  stand as registered.
- A model chosen here for Phase B is judged later on data it has not seen: Phase B's own test sets, registered
  before their labels.
- A variant that does better on validation cells may do so on clusters at the cells' cost or the other way round. The
  report prints both splits; the decision weighs the cells, as T3b did.

## 6. Commands

On Niflheim, after `git pull --ff-only`:

```
sbatch --reservation=<name> run_a3_bulk.sh                 # Phase 1
python scripts/e4_a3_bulk.py report                        # afterwards, on the login node
A3B_TASKS="<variant>:ours_calibrated:0 <variant>:dagger:1" sbatch --reservation=<name> --array=0-1 run_a3_bulk.sh
```

Commit `results/e4_a3_bulk/scores/`, `report.json` and the runs' `.json` records. Leave out the `.params.pkl` files,
as A3's runs are kept.

## 7. The recipe: the read-out with the liquid's Born charges, then E₀ under it (16 Dec)

6a9f83c's refit showed that T5's miss is missing data, not the form. Refitting only the calibrated arm's read-out with
VASP's Born charges on 15 WP5 cells, beside its matching objective, takes the held-out torques from 0.130 to 0.023.
But that refit held a trained E₀ fixed, and a new read-out changes the zero-field forces too. The recipe does it in
order, as a new arm, **ours_born** (`configs/e4_a3_bulk.yaml`'s `arms`; never a registered arm):

1. **The read-out.** It is matched on A1's far probes and calibrated on the 60 calibration clusters, exactly as the
   calibrated arm's (the same cache). Then it is refitted beside that matching objective with VASP's torques on
   `e4_a3_born_fit`'s 15 training cells: `born` step, w_born 0.1, the output layers, L-BFGS-B to 200 steps or 6 h. This
   runs once a variant, on E₀ at its initialisation. A field's forces F(E) − F(0) do not depend on E₀, because E₀ never
   sees the external field; `test_born_term_needs_no_e0` checks it with two different E₀s and field heads. The same
   checks as the refit run first: the matching objective at the start equals the cache's to 1e-4, and the Born term's
   gradient matches its finite difference.
2. **E₀ under it.** A3's protocol on the clusters and cells, the read-out held (`train`), seeds 0-2.
3. **The score.** The zero-field scores as before. For every arm, also:
   - the field's torques on the 20 WP5 cells against VASP's Born charges (the 5 held out apart);
   - the far test probes' interaction error.

**The rules, before any run** (`report` prints them):

- **R5, the field.** ours_born's held-out WP5 torque error is at most 0.05 (the calibrated arm's: 0.130). The trained
  runs must read what the Born step ended at, to 1e-6 (E₀'s drop-out); otherwise something in E₀ sees the field, and
  the recipe is broken.
- **R6, the anchors.** ours_born's far test probes' interaction error is at most 1.3x the calibrated arm's at the same
  E₀, and at most 0.10 (T1's band). The calibration clusters' polarisability after the Born step is in its record,
  read beside.
  - **Changed 16 Dec, before any recipe run (Vadic's choice).** The far test probes have no labels: A1 wrote their
    positions only (`data/e4/a1_probes.npz`: "labelled after the registration"), and no registration labelled them,
    so the reading above would be NaN for every arm. R6 is now read from the Born step's record instead: the training
    far probes' matching error after the step is at most 1.3x its error before. Before, the read-out is the calibrated
    arm's, and those probes are far-field-blind, so this is the calibrated arm at the same E₀. The absolute 0.10 has no
    counterpart on this measure and is dropped. The calibration clusters' matching error and polarisability trace
    ratio are read beside. This measure is not blind: 6a9f83c's refit at w_born 0.1 already showed 1.29x for the
    whole read-out and 1.32x for the output layers.
- **R7, the zero-field forces.** ours_born's validation-cell torque error is no worse than the calibrated arm's at the
  same E₀. Its added error over the dagger (R4's measure) is printed beside the calibrated arm's: if the near-range
  response was part of the bulk problem (H4), it shrinks.

**Runs.**

- **At A3's E₀ now (variant `same`), against the registered runs.** The Born step first (about 3-6 h on a 3090),
  then seeds 0-2 (about 13 h each, the calibrated arm's), then score. Score the registered dagger and calibrated arm
  too (tasks 0-5) if Phase 1 has not already: their scores now carry the field and the probes as well.
- **At the bulk sweep's winning E₀** W, once Phase 1's report is in: `W:ours_born:born`, then `W:ours_born:0`,
  `W:ours_calibrated:0` and `W:dagger:0`.
- **w_born.** The 1e-3 refit runs (11493707) hold the anchors tighter. If they reach a similar held-out torque error
  with smaller anchor moves, set w_born 0.001 in the variant (`a3: {arms: {ours_born: {born: {w_born: 0.001}}}}`)
  before its Born step. That choice is made on the refit runs' records, not on these.

- **A variant that changes the energy weight keeps A3's read-out** (16 Dec, before ew1's recipe runs). The read-out's
  matching weighs its probe rows by the training's energy weight (`E4.match_readout`), and its cache's key does not
  hold that weight. Without a rule, ew1 would either match its read-out again at weight 1, with the calibration block
  then 100x heavier against the probes, or fail the Born step's start check against the cache. The read-out is fixed
  before E₀ trains, so it stays A3's: `variant_config` records A3's weight as `matching_energy_weight`; the Born
  step's probe rows use it; and `matching_guard` refuses to match again when A3's cache is not in the variant's
  directory (copy `results/e4_a3_train/matched_M_16C2pm_us_d20_*.pkl` there first, as for `same`). ew1's Born step then
  starts at the cache's objective exactly (3.801667e-6).
- **ew0p1** (the energy's weight 0.1, on the dagger) was added after ew10 and ew1 read -30 % and -42 % (R2).
- **w_born, read on the refit runs' records as this section says** (16 Dec, 03:00). At 1e-3, the output layers' refit
  (11493707_1, 200 steps) took the held-out torques from 0.130 to 0.030 and the net force from 0.42 to 0.25. The
  probes' matching error rose only 1.05x, and the calibration's fell 0.94x. At 0.1 the refit reached 0.023, with
  1.32x and 2.5x. So 1e-3 does about as well with the anchors kept. The w 0.1 Born steps (`same`, `ew1`) had started
  before this record, and they run on. A w 1e-3 recipe runs beside them as variant **ew1w3**: ew1's E₀ settings with
  `born: {w_born: 0.001}`, read against ew1's calibrated arm and dagger through `e0_of: ew1`. `variant_config`
  refuses an e0_of whose E₀ settings differ, and `report` takes its references from `e0_refs`.
- **adam30kew1w3** (16 Dec, 04:50): adam30kew1's E₀ settings with w_born 1e-3, read against adam30kew1's runs through
  `e0_of`. Its Born step ran beside adam30kew1's calibrated arm; its training seed was sent only after ew1's recipe run
  read (06:20), with `--dependency=afterok` on the Born step.

## 8. What the runs read (15-16 Dec; seed 0, validation cells, exploratory)

`python scripts/e4_a3_bulk.py report` prints the whole table and the rules; `results/e4_a3_bulk/report.json` holds it.
The dagger's validation cells (A3's registered seeds 0-2: torque 0.358, 8.3 %; force 0.551, 10.4 %):

| variant | what | torque | force | R2 |
| --- | --- | --- | --- | --- |
| t3 | a third block | 0.376 (8.7 %) | 0.565 | +5 % |
| f64 | 64 features | 0.340 (7.9 %) | 0.510 | -5 % |
| lbfgs1500 | L-BFGS to 1500 steps (9.6 h) | 0.322 (7.5 %) | 0.508 | -10 % |
| f128 | 128 features | 0.290 (6.7 %) | 0.433 | -19 % |
| ew10 | energy weight 10 | 0.252 (5.8 %) | 0.372 | -30 % |
| ew1 | energy weight 1 | 0.208 (4.8 %) | 0.289 | -42 % |
| ew0p1 | energy weight 0.1 | 0.205 (4.7 %) | 0.279 | -43 % |
| adam30k | Adam 30000 | 0.173 (4.0 %) | 0.228 | -52 % |
| f128ew1 | 128 features, weight 1 | 0.172 (4.0 %) | 0.233 | -52 % |
| adam100k | Adam 100000 (6.2 h) | 0.156 (3.6 %) | 0.208 | -57 % |
| **adam30kew1** | **Adam 30000, weight 1** | **0.115 (2.7 %)** | **0.145 (2.7 %)** | **-68 %** |

- **R1:** both registered arms read train/valid 0.99, underfit. **R3** is met by adam30k, f128ew1, adam100k and
  adam30kew1. The two levers that matter are the training's length and the energy's weight, and they stack. Width
  helps less: at weight 1, 128 features (f128ew1, 0.172) do worse than 32 features trained twice as long
  (adam30kew1, 0.115).
- **big diverged; its score is void.** Adam's loss went from 3.9e-2 at step 3000 to 1e63 at step 6000 and never
  recovered (128 features, 3 blocks). Its R2 line (+544 %, "does not matter") reads a broken run, not the lever.
  `results/e4_a3_bulk/scores/big_dagger_seed0.json` is kept as the record of that.
- **R4:** the response's added torque error stays at weight 1 (a3 0.231, ew1 0.246), so H4 is a second problem.
- **The recipe at ew1** (R5-R7 hold for both weights):

| ew1's E₀ | torque | force | added over the dagger | WP5 held-out field torques | probes, calibration (Born step) |
| --- | --- | --- | --- | --- | --- |
| dagger | 0.208 (4.8 %) | 0.289 | | 0.290 | |
| ours_calibrated | 0.322 (7.5 %) | 0.433 | 0.246 | 0.130 | |
| ours_born, w_born 0.1 | 0.251 (5.8 %) | 0.336 | 0.141 | 0.023 | 1.25x, 1.98x |
| ours_born, w_born 1e-3 (ew1w3) | 0.262 (6.1 %) | 0.345 | 0.160 | 0.029 | 1.06x, 0.94x |

  The Born charges take about 40 % of the response's added error away. At 1e-3 most of that is kept and the anchors
  hold. `same`'s Born step (w 0.1) reproduces ew1's exactly (it does not depend on E₀); its training seeds were not
  run.
- **Born bulk check at the registered E₀** (`scripts/e4_a3_born_bulk.py`, CPU, E₀ not retrained): the refit read-outs
  at w 0.1 take the registered calibrated arm's seed 0 from 0.418 to 0.390 (output layers) and 0.385 (whole
  read-out), with a uniform energy offset of +0.05-0.06 kcal/mol per molecule that retraining E₀ absorbs; the control
  reproduces the registered score.
- **Running at the time of writing:** adam30kew1's calibrated arm (11494429) and adam30kew1w3's ours_born seed 0
  (11494448). One seed each throughout: seeds 1-2 of the winning settings come before any of this is relied on.

**What it cannot say.**

- The held-out WP5 cells come from the same MD as the training cells.
- Two of the 20 WP5 frames are A1 validation frames. Their Born charges may be in the Born step's training cells, and
  their zero-field forces are in the validation score. These are different quantities, but not independent ones.
- A clean test is fresh field labels registered before they exist: a T5′ on `test_n64` cells 10-19 (about 85 h of
  VASP), and the zero-field forces on cells no run has seen.
