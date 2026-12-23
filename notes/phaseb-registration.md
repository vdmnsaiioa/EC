# Phase B, B2a: the registration of the battery on flexible water — Registered 19 Dec 2026

*Registered 19 Dec 2026 by this commit (drafted the same day by the planning session on Vadic's request, "preregister
it so we can run it"; §9's defaults stand as written). From this commit the code accepts Phase B's test labels
(`e4_a3.registration` on this note, `flex_data.py require_registration`). After it, nothing in §§2-6 changes, and
anything added later is labelled exploratory, except an arm added by a dated addendum before the first reading (§3).*

## 1. What B2a is

- **Phase A's neutral battery on flexible water.** A2a's tests (T0, T1, T2, T3a, T5; T3b, T7 and T8 read beside)
  are repeated on structures where every molecule's geometry varies: one bead of one frame of the q-TIP4P/F
  ring-polymer sampler (32 beads, 300 K), from the test seeds 100 and 101 only (`notes/phase-b-flex.md` §9).
- **One new reading, T5b:** the field's force on every atom, from VASP's Born charges. A2a's T5 and T5′ read only
  each molecule's torque. With flexible molecules the field also stretches and bends them, and that part is what an
  IR spectrum's intensities measure.
- **The truth:** revPBE0-D3(0) at A1's settings, as A2a §2. Clusters: gpu4pyscf (revPBE0/def2-QZVPPD, A1's grid and
  convergence). Cells: VASP 6.5.1, A1's recipe (hard PAW sets, 1000 eV, Gamma). D3: the intermolecular two-body
  zero-damped term, simple-dftd3's revpbe0 parameters, periodic in the cells (`flex_data.py d3`).
- **What it leaves out:**
  - T4 (slabs): the slab's boundary condition is code, not affected by flexibility, and A3's T4b passed.
  - Ions and the charged slab: A2b.
  - The MD observables against experiment (IR, epsilon_s from both boundary conditions, g_OO, the NPT density): B2b,
    registered once the flexible MD exists and before any of its production runs.
- **No gate** (as A2a §8): the readings are reported against §5's bands, and no decision rule is registered.

## 2. The test sets and their labels (never trained on; labelled after this registration)

Every structure is cut by `flex_data.py cut-test --seed 20261218` from `FLEX_TEST=1 run_flex_sample.sh`'s runs
(seeds 100 and 101: a 256-molecule box for the clusters, a 64-molecule box for the cells). Every molecule lies inside
the surfaces' range, or the structure is drawn again (the count is recorded in the file's meta). No test structure
or label is used for training, early stopping, or choosing among models or settings.

| set | structures | labels | tests |
| --- | --- | --- | --- |
| test_6, test_16, test_32 | 16 compact clusters of each size, each from its own frame | E, F, mu (`flex_data.py label --test`, `assemble --test`, `d3 --test`); alpha (finite field) for all 6s and 16s and the first 8 of 32 | T2, T8 |
| test_pairs, test_singles | 8 pairs of compact 8-molecule clusters from different frames, B turned at random, at 12, 20 and 30 A between the closest atoms (24); their 16 singles (B at its pair place, translated only) | E, mu | T0, T1 |
| test_cells | 30 cells of 64 molecules, at least 2 ps apart | VASP E, F (`FLEX_TEST=1 run_flex_cells.sh`, `cell-parse --test`) | T3b |
| the first 10 test cells | LCALCEPS, A1's WP5 run (`run_flex_eps.sh`) | epsilon_inf (with local field effects) and every atom's Born charges | T3a, T5a, T5b |

**The field's forces from the Born charges.** For a field E along axis j, atom a's force is dF_a = E Z*_a[j, :], with
Z* in the order VASP prints it, the field's index first. T5's dry run checked that order against a real field run
on A1's training cell 0: slope 1.014, correlation 0.99985 (the other order: 0.9967). Its parsing is `e4_a2.born_charges`
and ε∞'s is `e4_a1.parse_run`, both in the readings' code (§5).

## 3. The arms

- **Ours, the headline.** The flexible recipe: `configs/flex_train.yaml` and `run_flex_train.sh` as they stand at the
  registering commit, seeds 0-2. In detail:
  - every water's H1, H2 and M charges are the revPBE0 surfaces' at its own geometry (`results/flex/fit_revpbe0.json`),
    with the charge flux in the forces (`sseft.flexible`);
  - E₀ is warm-started from `adam30kew1w3` `ours_born` seed 0, then trained on the flexible labels: the clusters on
    every atomic force, the cells on their rigid-body terms (`notes/phase-b-flex.md` §8);
  - the read-out is held: the Born step's (`results/e4_a3_bulk/adam30kew1w3/ours_born.born.readout.pkl`, sha256
    `a05ce0fe8106cac9…`), the one that passed T5′;
  - its polarisability is the species' at every geometry. It does not follow the geometry (§7).
- **The rigid recipe, the control.** A3's `ours_born` (`adam30kew1w3`, seed 0, `e4_a3_bulk.load_run`) as it stands:
  - its pins' fixed charges, which are the surfaces' at the rigid geometry (A3's dagger reads Z* O −0.656, H +0.328,
    exactly the surfaces' fixed charges at R0);
  - its E₀, trained on rigid water; the monomer energy from the same surfaces for totals.

  It isolates what the charge flux and the flexible training change. Its read-out is ours', so its T2 and T3a are
  ours' by construction; they are read anyway, as a check.
- **The MACE family:** MACE, MACE-LES as deployed, and PolarMACE, run by `run_flex_mace.sh` as it stands at the
  registering commit (A3's settings; PolarMACE with dipoles weighted 1000, then 100), seeds 0-2. They are trained on
  the same structures as totals, with the dipoles.
- **Read beside, no verdicts:** the warm start (the rigid recipe's parameters in the flexible model before Phase B's
  training, `scores/warm_start.json`'s construction) on T3b and T8. It shows what the training bought.
- **Seeds:**
  - Verdicts are on seed means.
  - Seeds 3 and 4 are added for an arm whose seed mean lies within 2 SE of a band at the first reading (A2a §1's
    rule).
  - Ours' T0, T1, T2, T3a, T5a and T5b do not depend on E₀. E₀ never sees the field. Its two message-passing layers
    reach twice its 6 A cutoff, and at T1's 12 A between the closest atoms no atom of one cluster is within 6 A of
    the other's. So ours' seeds must agree on them to 1e-6, a code check as in T5′. Its T3b and T8 differ by seed.
- **Arms added later:**
  - An arm registered by a dated addendum to this note, committed before the first reading (the first
    `phaseb_read.py read`), is read on these sets as registered.
  - An arm added after that is exploratory on these sets. Its registered reading needs fresh test seeds (102 and 103,
    the same construction).
  - The candidate in view is alpha(geometry) (§7).

## 4. Training (fixed: what the arms saw)

- **Training data:** the sampler's training seeds 0 and 1 only. That is about 2,900 clusters (PySCF) and 210 cells
  of 64 (VASP), with a tenth held out for validation (`notes/phase-b-flex.md` §7).
- **What is already known before any test label:** the arms' validation scores (`flex_train.py report`,
  `baselines/mace/lc_score.py`). These are training-side numbers, and §6 predicts from them.
- **The cells' atomic forces are an open question.** A cell's interaction forces carry any difference between
  VASP's and PySCF's monomer-energy shape. `run_flex_vasp_check.sh` (31 geometries, not run) measures that
  difference. Until it does, ours trains on the cells' rigid-body terms, and T3b's atomic forces are read beside
  (§5), whatever the check says.

## 5. The tests

**Definitions.**
- Every observable is defined without any model's charges: energies, forces, total dipoles, polarisabilities,
  epsilon_inf, Born charges.
- Each arm is read per seed; the verdict is on seed means, with T7's spread beside.
- "Mean relative error" means the mean of |model/DFT − 1|, with the signed mean beside.
- Energies are in kcal/mol per molecule unless stated. chi = trace(epsilon_inf)/3 − 1.

| | reading | pass | qualitative failure |
| --- | --- | --- | --- |
| **T0** | (a) separability: each test pair's B moved along the line through its places at 12 and 30 A to 1000 A between the closest atoms, E_AB − E_A − E_B, rms over the 8 pairs (model only); (b) the first molecule of each of the 16 test singles, alone, in 8 orientations: the largest range of its energy | (a) ≤ 1e-3 kcal/mol; (b) ≤ 1e-6 | either exceeded |
| **T1** | far field: E_AB − E_A − E_B over the 8 test pairs at each gap (12, 20, 30 A); at each gap, rms(model − DFT) / rms(DFT) | ≤ 0.10 at every gap | at any gap: the model's interaction zero, its slope through the origin ≤ 0, or its rms ratio outside 0.5-2x; or the decay exponent of the rms with the gap (12 to 30 A) off DFT's by ≥ 1 |
| **T2** | clamped-nuclei polarisability of the test clusters with alpha (16 of 6, 16 of 16, 8 of 32): alpha_iso's mean relative error per size | ≤ 0.05 at every size | no response, or > 0.25 at any size |
| **T3a** | chi of the 10 LCALCEPS cells: its mean relative error over the cells | ≤ 0.05 | chi = 0, or > 0.25 |
| **T5a** | the field's torques: each molecule's torque about its centre of mass from the field's forces, a field of 0.03 V/A along x, y and z in turn, 10 cells x 64 molecules x 3 directions: rms(model − DFT) / rms(DFT) | ≤ 0.10 | no field dependence, or the rms ratio outside 0.5-2x |
| **T5b** | the field's atomic forces: every atom's, the same fields and cells (10 x 192 atoms x 3 components x 3 directions): rms(model − DFT) / rms(DFT) | ≤ 0.10 | no field dependence, or the rms ratio outside 0.5-2x |
| **T3b** | read beside: the 30 test cells, `e4_a3_bulk.metrics`' measures on totals as `flex_train.py score` computes them (energy per molecule, atomic forces, molecular net force and torque), and the forces' intramolecular part | read, not banded | — |
| **T8** | read beside: the test clusters of 6, 16 and 32, the same measures by size | read, not banded | — |
| **T7** | the seeds' spread on every reading above | reported | — |

**Beside each banded reading:**
- T1: the slope through the origin, and A2a's relative error of the mean.
- T2 and T3a: the signed error.
- T5a: the torques' direction and length errors (T5's split).
- T5b: the molecules' net force, the forces' intramolecular part (atomic less the mass-weighted rigid-body
  projection), and the Born charges by element (isotropic and relative rms).

**T1's measure differs from A2a's.** A2a read the relative error of the mean over about 24 pairs a gap; here there
are 8. Two clusters' far field is mostly dipole-dipole, of either sign, so a mean of 8 can sit near zero. On T1's
construction applied to a training run (`scripts/flex_effect.py`, §7), |mean|/rms is below 0.09 in one set of 8 in
ten. A model whose charges are 8 % off pair by pair then reads anywhere from 0.02 to 0.38 on the mean's measure. The
rms measure needs no sign, is read pair by pair, and is stricter.

**How the models are read.**

- **Ours** (`sseft.flexible`, each structure's charges at its own geometry):
  - energies and forces from `flexible_energy_forces`, with totals adding the sum of E1;
  - alpha from the whole induced dipole's central differences, as A3's `part_response`, on `flexible_batch`;
  - epsilon_inf from `model.dielectric_inf` in the cell's rung;
  - the field's forces from `Rung.field_on_permanent`, (F(+E) − F(−E))/2 at 0.03 V/A along each axis. The flexible
    charges feel the field, so their flux is in those forces.
- **The rigid recipe:** the same, through A3's pins.
- **The MACE family:**
  - on totals;
  - PolarMACE's field as A3 fixed it (`external_field` = −E; no output is read without `external_field_sign = -1`);
  - its alpha from its polarisability output on open clusters.
- **Not read for PolarMACE: T3a.** It has no route for a periodic cell's polarisation (as in A3). This is recorded
  as not read, not as a failure.
- **Qualitative by construction:** MACE and MACE-LES have no field input and no response, so they fail T2, T3a, T5a
  and T5b qualitatively by construction. MACE's interaction across 12 A is zero, a qualitative T1 failure by
  construction.

**The readings' code** is `scripts/phaseb_read.py`. It implements this section as written and is committed before
the first `flex_data.py assemble --test` or `d3 --test`. An ambiguity found while writing it is settled in a dated
addendum here, before the first reading.

## 6. Predictions (this session's, 19 Dec, before any test label)

Verdict (probability) and the expected reading (seed means):

| | ours | rigid recipe | MACE | MACE-LES | PolarMACE |
| --- | --- | --- | --- | --- | --- |
| T0 | pass (95 %) | pass (95 %) | pass (95 %) | pass (85 %) | fail (90 %) |
| T1 | pass (75 %): 0.03-0.07 | pass (55 %): 0.06-0.12, slope about 1.04 | qual. fail (construction) | qual. fail (70 %) | qual. fail (70 %) |
| T2 | pass (60 %): 0.03-0.045, signed −3 to −4 % | as ours | qual. fail (construction) | qual. fail (construction) | fail (90 %) |
| T3a | pass (55 %): 0.02-0.05, signed negative | as ours | qual. fail (construction) | qual. fail (construction) | not read |
| T5a | pass (75 %): 0.03-0.07 | pass (55 %): 0.05-0.10 | qual. fail (construction) | qual. fail (construction) | fail (80 %) |
| T5b | fail (90 %): 0.30-0.50, rms ratio 0.65-0.85 | fail (85 %): 0.20-0.40 | qual. fail (construction) | qual. fail (construction) | fail (80 %) |

**Beside (stated, not verdicts):**
- Each arm's T3b and T8 lie within 25 % of its validation scores (80 %): the test seeds are independent runs of the
  same sampler.
- Ours' atomic force error on the cells is 1.5-4x the MACE family's (70 %), part of it the open VASP-PySCF E1
  question (§4). Its rigid-body terms are within 1.5x of theirs (55 %).
- The rigid recipe is worse than ours on every T3b and T8 measure (90 %).
- On T5b, ours is worse than the rigid recipe (65 %). Its rigid-body part tracks T5a while its intramolecular part
  is too small (that part's rms ratio 0.3-0.6).

**Why:**

- **T0** carries over from A3 by construction: E₀ is intermolecular and the monomer surface is rotation-invariant.
  PolarMACE failed T0a on every seed in A3 (0.073 kcal/mol at 1000 A).
- **T1, ours.** The permanent far field is every molecule's own dipole surface. The read-out's induced part carries
  A3's 3-5 % at range (the calibrated read-out the Born step started from), less a little from the species' alpha
  (§7).
- **T1, the rigid recipe.** Each molecule keeps the rigid geometry's charges while its geometry varies. On T1's
  construction (§7) that alone gives a median 0.08 pair by pair (0.044-0.11, 10th-90th percentile) and a slope of
  1.04, because fixed charges on stretched bonds over-state the dipole. Add the read-out's error and it sits near the
  band.
- **T2 and T3a.** The arms' alpha is the species' at every geometry, while the beads' alpha_iso is on average 3.5 %
  above the rigid geometry's (§7).
  - So T2 should read about −3.4 %, with a per-cluster scatter of 7 %/√n.
  - chi should be under by about 4 %: Clausius-Mossotti at epsilon_inf 1.72 amplifies alpha's error 1.24x, less the
    read-out's own +1 % on rigid cells (A3's calibrated arm, 0.9 %).
  - Both land inside 5 %, by a margin about the size of the uncertainty, hence the low confidence.
- **T5a.** The torques come from each molecule's dipole and the read-out's response; E₀ drops out.
  - Ours follows the dipole's 7.5 % per-molecule variation; the rigid recipe does not, which adds about 5 % per
    molecule in quadrature.
  - The read-out passed T5′ at 0.031 on rigid cells. The risk is that it was refitted on rigid WP5 cells only.
- **T5b.** The liquid's Born charges are far from the gas phase's (§7).
  - VASP's liquid: O −0.858, H +0.437 isotropic.
  - The surfaces' monomer with its charge flux: O −0.504, H +0.252. Along the O-H bond, H's is 0.157, against 0.328
    for fixed charges.
  - Our arms add induction. A3's calibrated arm reached O −0.772, H +0.386 from the fixed charges.
  - Nothing in the flexible model supplies the liquid's enhancement of the stretch's charge: the gas-phase flux
    lowers it, and the polarisability that would raise it ignores the geometry. So the intramolecular part, an
    about 0.009 of the field's 0.0112 eV/A atomic rms in the dry run (estimated), comes out too small.
  - The rigid recipe's fixed charges sit closer on the stretch, by accident.
- **The MACE family.**
  - MACE and MACE-LES have no field input or response.
  - MACE-LES's far field was 0.36-0.62 off at 12-30 A in A3, and qualitative at range.
  - PolarMACE's response differed by seed in A3 (T2 0.42-0.65; T5′ 0.16-0.33), and no field data is in its training
    here either.

## 7. Effect sizes, before registering

`programme-plan.md` §4.4: a test whose signal is below 3x its noise is dropped. Everything here comes from training
data and committed results, never a test label: `scripts/flex_effect.py`, run 19 Dec in the planning session on a
short sampler run at training seed 0 (64 molecules, 32 beads, 16,384 molecules over its beads and frames), and
`results/e4_a2/t5_dry_all/read.json`.

| test | signal | noise | measured | verdict |
| --- | --- | --- | --- | --- |
| T1 | the pairs' far field: rms E_AB of the permanent charges 0.098, 0.030, 0.011 kcal/mol at 12, 20, 30 A | gpu4pyscf's convergence (1e-9 hartree a calculation); A2a's 59.8x at 12 A on job 17's 8 + 8 | far above 3x | kept, 10 % |
| T2 | alpha_iso between models | the finite-field step (WP1: 0.003 %) | as A2a, 3.3e4x | kept, 5 % |
| T3a | chi | LCALCEPS's spread over WP5's 20 cells | as A2a, 430x | kept, 5 % |
| T5a | the field's torques | vasp_std against vasp_gam at zero field | 105x (dry run) | kept, 10 % |
| T5b | the field's atomic forces, 0.0112 eV/A rms at 0.03 V/A | the same, 1.9e-4 eV/A; Z*.E against the field run: slope 1.014, correlation 0.99985 | 60x | kept, 10 % |

**Alpha follows the geometry; our arms' does not.** Over the 16,384 bead molecules, the surfaces' alpha_iso relative
to the rigid geometry's (1.430 A^3):

| | alpha_iso ratio | dipole ratio |
| --- | --- | --- |
| mean | 1.0354 | 1.0015 |
| sd | 0.0705 | 0.0751 |
| range | 0.820-1.404 | 0.671-1.240 |

The beads' O-H bonds are stretched by the quantum spread, and alpha grows with the bond.

**The liquid's Born charges against the monomer's (e):**

| | O, isotropic | H, isotropic | H along its O-H |
| --- | --- | --- | --- |
| fixed charges (the surfaces' at R0, M's charge shared on its atoms; A3's dagger reads the same) | −0.656 | +0.328 | +0.328 |
| the surfaces with the charge flux (gas phase) | −0.504 | +0.252 | +0.157 |
| A3's calibrated arm in the liquid (fixed charges and induction; `results/e4_a3_born/compare.txt`) | −0.772 | +0.386 | — |
| VASP in the liquid (WP5's 20 cells, the same file) | −0.858 | +0.437 | — |

At 0.03 V/A, the field's atomic forces, in eV/A rms. The rigid-body part is the mass-weighted projection that
keeps each molecule's net force and torque; the two parts are not orthogonal, so their squares do not add up.
The liquid's intramolecular part is 0.0088-0.0094 depending on how the two correlate (0.0088 with the gas phase's
correlation).

| | atomic | rigid-body part | intramolecular part |
| --- | --- | --- | --- |
| the gas-phase monomer (random orientations) | 0.0064 | 0.0051 | 0.0033 (fixed charges: 0.0057) |
| the liquid (the dry run) | 0.0112 | about 0.006, estimated from its net force and torque rms | about 0.009, estimated |

**What alpha(geometry) would add.** The surface's d(alpha)/d(r_OH) along the bond is 7.14 bohr². In a local field of
0.02-0.04 au along a donor's O-H, it adds 0.14-0.29 e to H's Born charge along the bond. That is one to two times the
gas phase's value, the direction and the size of the liquid's enhancement. It would also remove T2's and T3a's
−3.5 %. No registered arm has it; it is the obvious next arm (§3's addendum rule).

**T1 on a training run** (60 sets of 8 pairs, T1's construction, the permanent charges only):
- the rigid geometry's charges on flexible clusters read 0.081 / 0.079 / 0.079 at 12 / 20 / 30 A (median; 0.04-0.11,
  10th-90th percentile), with a slope of 1.04;
- in a given set of 8, any one gap lies beyond 0.10 with probability 0.17-0.20;
- |mean|/rms of the reference has a median of 0.28 and a 10th percentile of 0.06-0.09: §5's reason for the rms
  measure.

## 8. Cost and order

| labels | calculations | estimate |
| --- | --- | --- |
| test_6, test_16, test_32 | 48 clusters; alpha on 40 | about 22 GPU-h on gpu4pyscf (the 32s may want an A100, A2a's D4) |
| test_pairs, test_singles | 24 pairs, 16 singles | about 1.5 GPU-h |
| test_cells | 30 VASP cells of 64 | about 80 h of 12 cores (A1's 2.6 h a cell) |
| LCALCEPS | 10 of them | about 100-160 h of 12 cores (WP5's 9.8-16 h a cell, 68 GB) |
| the arms' predictions | ours and the rigid recipe on every set, 7 field evaluations per LCALCEPS cell; the MACE family | a few GPU-h |

That is about 24 GPU-h and 180-240 h of 12-core VASP.

**Order:**
1. This note registered: the commit that says so, pushed and pulled on Niflheim.
2. The test structures, if not yet cut: `FLEX_TEST=1 sbatch run_flex_sample.sh`, then
   `python scripts/flex_data.py cut-test`.
3. The labels, all at once: `FLEX_TEST=1 run_flex_label.sh` (array 0-3), `FLEX_TEST=1 run_flex_cells.sh` (0-29%4),
   `run_flex_eps.sh`.
4. `scripts/phaseb_read.py`, committed before any `assemble --test`.
5. `assemble --test`, `d3 --test`, `cell-parse --test`; the arms' predictions; the reading.

## 9. Before registering

1. ~~The test structures' code~~: `cut-test`, the guard, the LCALCEPS inputs (18 Dec). Positions only; every label
   is refused.
2. ~~The effect sizes~~: §7 (19 Dec, `scripts/flex_effect.py`, `results/flex_data/effect_sizes.json`). Every test is
   kept.
3. ~~The arms fixed~~: `configs/flex_train.yaml`, `run_flex_train.sh` and `run_flex_mace.sh` as committed (18 Dec).
   Their training may still be running: what is fixed is the recipe, not the parameters. A run that changes its
   recipe is a new arm (§3).
4. **Vadic's confirmations** (written in as the defaults):
   - **alpha:** register the arms as trained, with the species' alpha and T2 and T3a predicted marginal. alpha(geometry)
     comes as an addendum arm before the first reading, or on seeds 102 and 103 after it. The alternative is to build
     it first and register both together.
   - **The cells' atomic forces:** read beside (T3b), not banded, whatever `run_flex_vasp_check.sh` shows.
   - **T1's measure:** the rms relative error per gap, with A2a's measure beside (§5).
5. ~~The registration~~: this commit (19 Dec).

## Addendum, 19 Dec 2026 (before any test label and before the first reading)

Vadic, 19 Dec. Neither item changes §§2-6.

1. **Ours' training: a memory fix, not a recipe change (`scripts/flex_train.py`, this commit).**
   - At the registering commit, `flex_train.py train` padded every training cluster to the largest's 48 atoms. An Adam
     step needed about 19 GiB and the L-BFGS objective 41.5 GiB (compile-time measures, job 11512946; both smoke runs,
     11511928 and 11512553, ran out of memory there). A 3090 gives JAX about 16.8 GiB by default.
   - From this commit the clusters are two groups, 2-6 molecules (at most 18 atoms, 1,854) and 12-16 (738). Adam
     draws 24 + 8 clusters and 3 cells a step, 32 clusters as before. L-BFGS is chunked 128 / 16 / 3. XLA's autotuner
     is off (outputs unchanged, `e4_job17.no_gpu_autotune`), and JAX may use 95 % of the GPU.
   - `fit_mixed` adds every group's sums and counts before taking the means, and scales each group's draws by N/B.
     So the objective, the optimiser, the step counts, the learning rate and the L-BFGS rule are the registered ones.
     Only Adam's random draws are now stratified by cluster size.
   - Seeds 1 and 2 (job 11516051) started on 19 Dec at 00:36 from this code before it was committed; their logs name
     a06ab28. Seed 0 starts from this commit. All three are §3's arm "ours".
2. **The test cells' VASP build.** §1 names VASP 6.5.1. Vadic, 19 Dec: the test labels may run on any CPU nodes,
   AMD included, where Niflheim has only VASP 6.6.1-foss. The training cells already used both builds (124 cells
   with 6.6.1-foss on AMD, 86 with 6.5.1-intel), with A1's recipe in both. On 18 Dec (job 11506286), training cells
   1-8 run again on AMD matched 6.5.1-intel to 1e-8 eV and 1e-3 meV/A, with the same SCF step counts. Each test
   cell records its node and build (`node.txt`, its log).

## Addendum 2, 19 Dec 2026: the arm ours_alpha (before any test label is assembled and before the first reading)

*Written by the planning session on 19 Dec, before the test labels were in, and committed after a0b039a (training
done, every test label in, none assembled or read). One test number was public before this commit: that commit's
`results/flex_train/STATUS.md` gives ε∞'s diagonal on the 10 LCALCEPS cells as 1.72-1.79. The predictions below were
written before it and are not changed.*

Vadic, 19 Dec: build alpha(geometry) and register it before the first reading (§3's addendum rule), so it is read on
these sets. Nothing in §§2-6 changes; this adds one arm, read with §5's readings and bands.

**The arm** (`notes/phase-b-flex.md` §11; v0.0.55).
- Ours' recipe unchanged, with alpha(geometry) on: `configs/flex_train_alpha.yaml` as it stands at this commit
  (`configs/flex_train.yaml` plus `model: {alpha_geometry: true}` and its own `out`), seeds 0-2.
  `FLEX_CONFIG=configs/flex_train_alpha.yaml sbatch run_flex_train.sh` trains it.
- Each water's polarisability is the read-out's at the rigid geometry plus the revPBE0 surface's change with its
  geometry. The read-out's own intramolecular extrapolation is replaced. The correction is shared equally by the
  molecule's three atoms, and its gradient enters the forces.
- Read by `phaseb_read.py predict --arm ours_alpha` (`run_phaseb_predict.sh` tasks 4-6). Its field readings do not
  depend on E₀ (the correction is the held read-out's and the surface's), so its seeds must agree on them to 1e-6, as
  ours'.

**Predictions** (this session's, 19 Dec, before any test label is assembled; seed means):

| | ours_alpha |
| --- | --- |
| T0 | pass (95 %) |
| T1 | pass (75 %): 0.03-0.07 |
| T2 | pass (80 %): 0.005-0.025, the signed error within ±2 % |
| T3a | pass (75 %): 0.00-0.03 |
| T5a | pass (75 %): 0.03-0.07 |
| T5b | fail (70 %): 0.15-0.35, rms ratio 0.8-1.0 |

**Beside (stated, not verdicts):**
- Its T5b is better than ours' (80 %), and the intramolecular part's rms ratio is closer to 1 (0.6-0.9, against ours'
  predicted 0.3-0.6).
- Its T2 and T3a are better than ours' (80 %).
- Its T3b and T8 are within 25 % of its validation scores (80 %), and its atomic forces on the cells within 15 % of
  ours' (60 %).

**Why:**
- **T2 and T3a.** The correction removes the expected −3.5 % (§7): the surface follows each bead's alpha. What
  remains is the read-out's own error on rigid clusters (A3's calibrated arm: 0.2-0.3 % on T2, +0.9 % on χ), and
  how well a gas-phase alpha surface carries over into a cluster.
- **T5b.** The correction adds about 0.14-0.29 e to H's Born charge along O-H in a liquid's local field, the size of
  the gap §7 found. It still fails the 10 % band, for three reasons:
  - the Born step fitted torques only, and A3's atom-by-atom Born charges were 0.19 (O) and 0.37 (H) off even after
    it;
  - an equal share on the three atoms puts the correction where the field is not the bond's;
  - the gas-phase d alpha / dr need not be the liquid's.
- **T0, T1, T5a** are ours' by construction, give or take the correction's small share of the induced dipoles.

**A correction to §3's description of ours, found while building this arm.** §3 says ours' polarisability "is the
species' at every geometry". It is not quite: the read-out's local polarisabilities sum over pairs within its cutoff,
the molecule's own O-H and H-H pairs included. Rigid training data held those pairs fixed, so how ours' alpha moves
with a molecule's geometry is the read-out's untrained extrapolation, not zero. The recorded predictions in §6 stand
as written, and so does their reasoning's premise, now known to be an approximation.

**Effect size, beside.** `flex_effect.py --readout` (Niflheim, training data, the base run's read-out) measures how
far ours' read-out already moves a molecule's alpha with its geometry, against the surface. It is reported beside
whenever it runs and changes no prediction here or in §6.

## Addendum 3, 19 Dec 2026: these sets are validation from here (after the first reading)

Vadic, 19 Dec, after the first reading (80d2b6b): no fresh test set is sampled for each change to the model. From
here on, these sets are Phase B's validation sets; a test set comes later, for the final model, if one is needed.

- **What stays registered:**
  - The first reading (`results/phaseb_read/readings.json`, `report.txt`) is B2a's registered result, and its
    verdicts stand.
  - ours_alpha (addendum 2) was registered before it, so its reading on these sets is a registered reading too.
  - `phaseb_read.py read` never writes over the first reading's files; every later reading carries a `--tag`.
- **What is validation:**
  - Every arm built after the first reading (from ours_v2, `configs/flex_train_v2.yaml`) is read here as validation,
    with no registered prediction.
  - Its numbers are reported as validation numbers, chosen with these sets in view, not as held-out results.
- **What it costs:** these sets can no longer give an unbiased estimate for a model tuned against them. The final
  model's claims need the later test set, sampled and labelled once, after its last change, with its own
  registration.

## Addendum 4, 24 Dec 2026: three MACE-LES arms added after the reading (`phaseb-uiu-registration.md`)

MACELES-uiu at two backbones, and the MACE-LES models read again through their Born charges. They are read on these
sets as validation (addendum 3), with predictions and a decision rule written before the trainings ran. Nothing above
changes. One sentence of §5 was too strong: MACE-LES is "qualitative by construction" on T5a and T5b only because this
note gave it no field route. Its authors read its Born charges, and the arm `maceles_z` now does so too.
