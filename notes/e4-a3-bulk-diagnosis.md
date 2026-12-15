# Phase A, A3: why our bulk forces are 5x the MACE family's — exploratory

*15 Dec 2026, after A3's reading (c2123d0, ee0f3ed); section 7, the recipe, 16 Dec (after 6a9f83c's Born refit).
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

**What it cannot say.**

- The held-out WP5 cells come from the same MD as the training cells.
- Two of the 20 WP5 frames are A1 validation frames. Their Born charges may be in the Born step's training cells, and
  their zero-field forces are in the validation score. These are different quantities, but not independent ones.
- A clean test is fresh field labels registered before they exist: a T5′ on `test_n64` cells 10-19 (about 85 h of
  VASP), and the zero-field forces on cells no run has seen.
