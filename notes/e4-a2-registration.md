# Phase A, A2a: the registration of the neutral battery — Registered 14 Dec 2026

*Registered 14 Dec 2026 by this commit (drafted 9 Dec by the planning session; §10's list done 13-14 Dec; Vadic's go of
13 Dec). The gate (section 8) is not registered; after it, nothing in §§2–8 changes, and anything added later is
labelled exploratory.*

## 1. What A2 is

A2 fixes, before any test label exists, what Phase A's battery measures, what passes and fails, and what we expect
(`programme-plan.md` §4; the order rule: after the training labels, before any test label). Vadic's decisions of
9 Dec:

- **Two parts.** A2a (this note): T0-T5, T7, T8, the tests on neutral water. A2b: T6 (ions, unconditional since
  7 Dec) and the charged slab, registered later, before any of their test labels. A3 starts on A2a's tests.
- **D3 with zero damping** in every label: revPBE0-D3(0), two-body, simple-dftd3 1.7.0's revpbe0 parameters
  (s6 1.0, s8 0.792, rs6 0.949, rs8 1.0, alpha 14). ATM left out: on the 22 A1 cells checked on 8 Dec it was
  +0.102 to +0.107 kcal/mol per molecule, a near-constant. BJ numbers are kept beside, for information.
- **The plan's nine arms** (seeds: below, 10 Dec evening).
- **The registered text** is this note; a short Claude Doc summarises it for the supervisor.

Vadic's decisions of 10 Dec:

- **The gate is not registered.** The decision to go to Phase B is taken on the registered readings when they are in.
  The tests, their bands and the predictions (§§5-6) are registered; the gate's rule (§8) is not.
- **D1:** "ours, calibrated" is calibrated on the calibration clusters only, as job 20's rs_calibrated. The liquid's
  epsilon_inf is a prediction.
- **D3:** T5 is kept if a one-cell dry run shows VASP's Berry-phase field works at §2's settings (§10), and dropped if
  not.
- **D4:** the 32-molecule test set on an A100 (gpu4pyscf, job 19's route).
- **The patched MACE-LES** makes its latent charges neutral per water molecule, not per structure. The per-structure
  shift is not local: two clusters 1000 A apart keep a 0.16-0.7 kcal/mol offset, so the arm would fail T0 by the
  patch itself (`baselines/mace/les_patch.py`).
- **Ions deferred** (Vadic, 10 Dec, evening; his earlier "one training with ions" withdrawn): A2a trains and tests on
  water alone and is registered without waiting for ions. A2b (ions, the charged slab; `notes/e4-a2b-design.md`) comes
  later, with its own training.

Vadic's decisions of 10 Dec, evening:

- **D2:** the headline arm is ours, calibrated; ours is read beside.
- **D5:** T3b on 30 cells of 128 molecules (the 15 `test_n128` and the 15 `valid_n128`), its band max(0.01, 3 x the
  drift's standard error) from the effect-size job; 15 cells if the cost probe shows more than 10 h a cell. Moot since
  the effect-size job dropped T3b (below).
- **Seeds:** 0-2 for every arm; seeds 3 and 4 added for an arm whose seed mean on a banded test lies within 2 standard
  errors of the band's edge (`notes/e4-a2-new-decisions.md` §1). Our arms' long range is pinned and matched before
  training, so their T1 and T2 do not depend on the seed.
- **L-BFGS:** a stopping rule instead of the clock: stop when the training loss falls by less than 0.1 % over 10 steps,
  at most 500 steps. The same on any hardware. The hardware follows the CPU timing (11462185, 11462186).

The effect-size job (10 Dec, late; §7), applied by the rules written before it ran:

- **T3b dropped** by §7's 3x rule. The artefact it was there to catch, MACE-LES's drift between 64 and 128 molecules
  (job 16's models on MB-pol's Phase A frames), is -0.0037 kcal/mol per molecule against a standard error of 0.0053 on
  30 + 30 frames: a ratio of 0.7. D5's band, 3 standard errors (0.016), is wider than the artefact. Reaching 3x would
  take about 20 times the cells. With it go the 128-molecule cells and their cost probe (about 360 h of VASP). The 30
  `test_n64` cells stay, read beside: the bulk's energy and force errors, not banded.
- **T4a on frames 3 and 2**, the two of T4b's 8 with the largest |M_z| from the pins' charges (5.6 and 5.0 e A;
  positions only, never a label), as the draft allowed before the job ran. On frames 0 and 1 (|M_z| 1.2-1.3 e A) a
  wrong boundary condition moves the energy by 0.006-0.007 kcal/mol per molecule between 9 and 24 A, inside the 0.01
  band; on frames 3 and 2 by 0.127 and 0.103. The band stays 0.01.

## 2. The truth and the labels

| | clusters (PySCF 2.15.1) | cells, slabs (VASP 6.5.1) |
| --- | --- | --- |
| functional | revPBE0, `0.25*HF + 0.75*GGA_X_PBE_R, GGA_C_PBE` | GGA = RE, AEXX 0.25 |
| basis / PAW | def2-QZVPPD, density fitted (def2-universal-jkfit), grid 4, conv_tol 1e-9 | O_h, H_h, 1000 eV, PRECFOCK Normal, ALGO Normal, Gamma (T5's field runs: ALGO All and one ionic step, §5) |
| dispersion | D3(0), two-body, added after (simple-dftd3) | the same |

The training labels are A1's (`notes/e4-a1-runbook.md`): job 18's 2020 clusters of 1-6 molecules (energy, forces,
dipole); the far probes' matching set and the monomer; the 60 calibration clusters' polarisability; 210 cells of 64
molecules (180 training, 30 validation; energy, forces, the Berry-phase dipole where WP6 gave it); epsilon_inf on 20
training cells (WP5). The pins are A1's (`results/e4_a1/pins.json`): site charges and gamma from the monomer's
electrostatic potential, its alpha, D3's C6 and C8.

## 3. The arms

| arm | long range | told | code |
| --- | --- | --- | --- |
| **ours** (rs) | pins; the range-separated response matched on the far probes (job 20's form) | monomer, far probes | v0.0.54 |
| **ours, calibrated** (rs_calibrated) | the same, then calibrated on the calibration clusters' polarisability (job 20; D1: clusters only) | + calibration set | v0.0.54 |
| the dagger | pins, no response | monomer | v0.0.54 |
| our learned charges | learned, each molecule neutral, no response | — | exists |
| MACE | none | — | exists |
| MACE-LES, as deployed | LES's defaults | — | exists |
| MACE-LES, patched | dl = 1 A; latent charges neutral per water molecule | — | `baselines/mace/les_patch.py` (MODEL=MACELES_PATCHED) |
| MACE-LES with dipoles | `baselines/mace/train_dipole.py` | dipoles | exists |
| PolarMACE | learned charges, polarisability, field response; job 17P's better of polarmace and polarmace1 | dipoles | exists |

**The headline arm** (D2, decided 10 Dec): ours, calibrated, the Phase B candidate (job 20); ours is read beside.

**The pins' dispersion is D3's** (v0.0.54, `sseft.water.d3_dispersion_pins`): pins.json's C6 and C8 between the
monomer's atoms, C8 times the zero damping's s8 = 0.792, reproduced exactly by the dispersion bands, with the C8 band
switched on. The far tail of the three pinned arms is then D3's own, -C6/r^6 - s8 C8/r^8. Without it the harness fell
back to MB-pol's C6 and no C8 (found 13 Dec). Our learned charges pin no dispersion (job 19's arm), unchanged.

## 4. Training

Every arm on the same structures, labelled revPBE0 plus D3(0): the training split of the 2020 clusters (job 18's
rule, every tenth held out) and the 180 training cells. The held-out clusters and the 30 validation cells serve the
MACE arms' checkpoint choice and nothing else. Water only: ions come with A2b, later. Seeds 0-2, with 3 and 4 as the
top-up (§1). Rigid molecules throughout, as in E4.

- **Our arms** (`scripts/e4_a3_train.py`, `configs/e4_a3.yaml`): job 20's protocol on the clusters and the cells
  together, one parameter set for the open and the periodic structures (`sseft.train.fit_mixed`, v0.0.54). The
  objective is job 20's over the union: energies per atom with each structure once, rigid-body forces, energy weight
  100 against forces 1. Adam 3000 steps with 32 clusters and 3 cells a step, then L-BFGS to §1's stopping rule, at
  most 500 steps. The read-out is matched on A1's far probes (D3 added to their labels) and held; the calibrated arm's
  is also calibrated on the calibration clusters.
- **The MACE arms** (`run_a3_mace.sh`): job 19's settings (300 epochs, stage two from 200, batch 16; dipoles weighted
  1000, then 100), on `data/e4/a3_{train,valid}.extxyz` (`scripts/e4_a3_train.py export-mace`). Unlike job 19's, the
  MACE files hold no far probes: the probes are what our arms are told (§3).
- **Hardware:** RTX 3090s (the s004 reservation, 13-26 Dec), and PolarMACE on an A100 40 GB (Vadic, 13 Dec): with the
  64-molecule cells it needs more than a 3090's 24 GB at batch 16, and batch 16 is kept. The timing probes (13 Dec,
  exploratory, on the training set) set two things that change how a sum is split, not the objective or the batch:
  our arms' L-BFGS in chunks of 128 clusters and 3 cells (`configs/e4_a3.yaml`; job 20's 256 and the draft's 6 ran
  out of a 3090's memory), and the MACE arms with PyTorch's expandable segments (`run_a3_mace.sh`).

## 5. The test sets (never trained on; labelled in A3, after the registration)

| test | structures | labels | where from |
| --- | --- | --- | --- |
| T0 | job 19's label-free checks | none | job 19's definitions |
| T1 | job 17's pairs: 8 + 8 molecules at 7-30 A (84), 16 + 16 at 9-30 A (72), and their singles | energy | `e4_job19.py label --set test_medium, test_large` at §2's settings |
| T2, T8 | job 18's test clusters: 16 each of 6, 16 and 32 molecules | energy, dipole; polarisability (6 and 16 all, 32 the first 8) | `--set test_small, test_medium, test_large` |
| T3a | 10 of the 30 `test_n64` cells (the first 10) | epsilon_inf (LCALCEPS, WP5's settings) | VASP |
| T3b (read beside) | the 30 `test_n64` cells (the 128-molecule cells dropped with T3b's band, §7) | energy, forces | VASP |
| T4 | liquid-vapour slabs of 64 molecules, A0's construction (a cell's frame with vacuum added along z): the first 8 `test_n64` frames at a 15 A gap, at 0 and 0.1 V/A (T4b); frames 3 and 2, the two of the 8 with the largest |M_z| from the pins' charges (§7), also at 9 and 24 A, at zero field (T4a) | energy, dipole | VASP, LDIPOL, IDIPOL = 3, EFIELD (A0's slab) |
| T5 | T3a's 10 `test_n64` cells under a uniform field along z of 0.03 V/A, the dry run's (§10) | forces, energy, the Berry-phase dipole | VASP, EFIELD_PEAD with LPEAD_RELAX, ALGO All, one ionic step (NSW 1, IBRION 1, ISIF 0), vasp_std at Gamma (§10's dry run, `scripts/e4_a2.py dry_incar`); F(0) from T3a's zero-field run |

## 6. The tests

**Definitions.** Every observable is defined without any model's charges: energies, forces, the total dipole of a
neutral system, polarisabilities, epsilon_inf. Read per seed; the verdict on seed means, with T7's spread beside.
Errors in kcal/mol per molecule unless stated. chi = epsilon_inf - 1.

| | reading | pass | qualitative failure |
| --- | --- | --- | --- |
| **T0** | job 19's T0a, T0b (separability at 1000 A; a lone molecule's orientation) | T0a <= 1e-3, T0b <= 1e-6 | either exceeded |
| **T1** | far field: E_AB - E_A - E_B of job 17's pairs, relative error of the mean at each gap >= 12 A | <= 10 % at every gap | at any gap: zero, the wrong sign, or outside 0.5-2x; or a decay exponent off by >= 1 between 12 and 30 A |
| **T2** | clusters' clamped-nuclei polarisability, alpha_iso, mean relative error per size | <= 5 % at every size | no response, or > 25 % at any size |
| **T3a** | epsilon_inf of the test cells: chi's mean relative error | <= 5 % | chi = 0, or > 25 % |
| **T3b** | read beside: the bulk's energy error per molecule and force error (rms) on the 30 `test_n64` cells | read, not banded (§7 dropped the drift's band) | — |
| **T4** | slabs: (b) the dipole's change dmu_z at 0.1 V/A, mean relative error over the 8 slabs; (a) on frames 3 and 2, the energy per molecule at 9 and 24 A less at 15 A, the model's change less DFT's | (b) <= 10 %; (a) abs <= 0.01 | (b) the wrong sign or outside 0.5-2x; (a) more than 5x the band |
| **T5** | bulk under a field: each molecule's field-induced torque, from F(E) - F(0), rms relative error | <= 10 % | no field dependence, or outside 0.5-2x |
| **T7** | seeds: T1, T2, T3a, the bulk read beside and T8, the spread over the seeds (three, five where topped up) | reported | — |
| **T8** | control: job 18's test clusters, interaction rms per size (and T8b) | read, not banded | — |

T2 tests a missing or mis-scaled response, not the local field: on the calibration clusters alpha_iso is additive per
molecule within 1.2 % (the effect-size job), so a model without local-field effects would still pass its 5 % band. The
models read T4 and T5 with v0.0.53: slabs with `Rung.slab_dipole_correction`, the bulk field with
`Rung.field_on_permanent` (the field acts on the permanent charges too, as VASP's Berry-phase field does). T4a is
void, reported and not banded, if DFT's own readings (either gap, either frame) exceed a third of the band, 0.0033
kcal/mol per molecule: VASP's own gap dependence with the dipole correction on is T4a's noise (§7), measured only in
A3, and a correct boundary condition must pass by a margin. T5's field is capped by VASP's Zener condition: in a 12.4
A cell at Gamma, e E a < E_gap / 10 allows about 0.065 V/A, so the plan's 0.05-0.2 V/A cannot be reached. T5 reads
torques, not energies: a uniform field puts no net force on a neutral molecule to first order, and the field's energy
-Omega E.P depends on the Berry phase's branch.

**Predictions** (seed means; the probabilities are ours, before any label):

| | ours, cal. | ours | dagger | learned q | MACE | LES | LES patched | LES + dipoles | PolarMACE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T0 | pass | pass | pass | pass | pass | pass (85 %) | pass (85 %) | pass (85 %) | fail (90 %) |
| T1 | pass (85 %) | pass (75 %) | fail (85 %) | fail (60 %) | qual. fail | qual. fail (85 %) | fail (60 %) | fail (60 %) | qual. fail (70 %) |
| T2 | pass (85 %) | fail (85 %) | qual. fail | qual. fail | qual. fail | qual. fail | qual. fail | qual. fail | fail (90 %) |
| T3a | pass (65 %) | fail (70 %) | qual. fail | qual. fail | qual. fail | qual. fail | qual. fail | qual. fail | fail (60 %) |
| T4a | pass (85 %) | pass (85 %) | pass (85 %) | pass (80 %) | pass (80 %) | fail (60 %) | fail (55 %) | fail (60 %) | fail (50 %) |
| T4b | pass (60 %) | pass (55 %) | qual. fail | qual. fail | qual. fail | qual. fail | qual. fail | qual. fail | fail (55 %) |
| T5 | pass (60 %) | pass (55 %) | fail (70 %) | fail (65 %) | qual. fail | qual. fail | qual. fail | qual. fail | fail (55 %) |

**Why:**

- **Ours.** T0 and T1 carry over from jobs 17-20 by construction and measurement:
  - the far field to 1 % in vacuum (job 17);
  - at wB97M-V (jobs 19 and 20): the calibrated read-out's T1 at 0.038-0.044 and T2 within 1 %; the matched one's T1
    within 10 % and its T2 just over 10 % (K19.4 failed by 0.003), so it fails T2's 5 % band here.
- **The dagger** has the pins' permanent far field without induction: T1 at least 0.15 at wB97M-V (K19.2).
- **Ours on the bulk.** Matched on far probes, the response over-polarises dense environments by about 16 % in chi
  (jobs 1 and 18); hence ours fails T3a and the calibrated arm is the headline. T3a for the calibrated arm is its
  first condensed-phase test, a prediction (D1): its 32-molecule clusters' polarisability was right to 1 % at
  wB97M-V, and VASP and PySCF differ by about 1 % on the monomer's alpha.
- **The arms without a response.** A model without a polarisability cannot answer T2, T3a or T4b: a qualitative
  failure by construction, recorded as such, not as a finding.
- **How a field reaches each arm (T4b, T5).** Our four harness arms through `Rung.field_on_permanent` (-E.M on their
  sources, the molecules whole) and, where they have one, their response. PolarMACE through its field input. MACE and
  the three MACE-LES arms have no field input, so they show no field dependence: a qualitative failure by construction.
- **T5 for the dagger and our learned charges.** Their fixed charges do feel the field, so T5's torques are not zero.
  They come out low by about the liquid's dipole enhancement (s = 1.49 on A1's cells) and the local field's factor,
  about 0.5-0.6x: outside the band, near the qualitative edge.
- **The learned long range.**
  - MACE-LES as deployed: net latent charges, 1.9-24x off at range (job 17), yet separable to 3.5e-5 to 1.6e-4 at
    1000 A on job 19's arms (T0a holds).
  - PolarMACE: a distance-independent offset (job 17Q); fails T0a and T0b on every seed (job 19); its response
    differs 4-43x between seeds (job 17P) and fails T2's 10 % band (K19.5).
  - The patched MACE-LES is the open case: it pre-empts the obvious fix, and its T1 is the most uncertain reading
    here.
- **T4a.** Our harness reads every slab with the dipole correction (v0.0.53), so its four arms carry the right boundary
  condition; MACE has nothing across 9 A of vacuum. The LES arms sum their latent charges in the 3D-periodic box without
  a slab correction, so any latent M_z moves their energy with the gap; how much depends on how large their latent
  dipoles are, hence the low confidence. PolarMACE's boundary condition is the least known.

## 7. Effect sizes, before registering

`programme-plan.md` §4.4: a test whose signal is below 3x its noise is dropped. Computed from labels that exist and
from MB-pol, never from a test label: `scripts/e4_a2.py effect-sizes`, run on Niflheim on 10 Dec.

| test | signal | noise | from | measured | verdict |
| --- | --- | --- | --- | --- | --- |
| T1 | the far field's share of E_AB at each gap | PySCF's convergence (1e-9 hartree a calculation) and D3's share | job 19's wB97M-V pair labels; the pins' multipoles | 59.8x at 12 A, the worst gap: 3x the noise is 5 % of the signal there, less beyond | kept, 10 % |
| T2 | alpha_iso's spread between models | the finite-field step and convergence (WP1's check: 0.003 %) | A1's calibration set | 3.3e4x; alpha_iso additive per molecule within 1.2 % (non-additive 0.11-0.24 %) | kept, 5 % (§6: it tests a missing or mis-scaled response) |
| T3a | chi | LCALCEPS's convergence, and its spread over the 20 training cells | WP5 | chi 0.7168, sd 0.0017: 430x | kept, 5 % |
| T3b | the drift between 64 and 128 for a model with a 1/L error (job 16's MACE-LES) | the drift's standard error on 30 + 30 frames | MB-pol's 64 and 128 frames, job 16's arms | -0.0037 against 0.0053: 0.7x | **dropped**; the 30 cells of 64 read beside |
| T4b | dmu_z at 0.1 V/A (A0's slab; eps_perp,eff 1.56 against the bulk's 1.72) | the dipole's convergence, below 1e-3 e A | A0's slab | 0.375 e A: above 300x | kept, 10 % |
| T4a | the energy's change with the gap for a model with a net charge or a wrong boundary condition: 2 pi M_z^2 / V from the pins' site dipoles | VASP's own change with the gap, the dipole correction on | test_n64's positions; A1's pins | 9 less 24 A: frames 0, 1 0.006-0.007 (inside the band); frames 3, 2 0.127, 0.103 (2.2x more with the liquid's electronic enhancement); the noise in A3 (§6's void rule) | kept on frames 3 and 2, 0.01 |
| T5 | the field-induced torques | vasp_std against vasp_gam at zero field | §10's dry run | torques 6.9e-3 eV rms against 6.6e-5 eV: 105x (14 Dec) | kept, 10 % |

## 8. The gate: not registered (Vadic, 10 Dec)

The decision to go to Phase B is taken on the registered readings when they are in, with A2b's. For reference,
`programme-plan.md` §4.6's rule, which is not binding here: go to B if ours passes T1-T5 and every learned arm fails
at least two of them qualitatively; pivot if PolarMACE passes the same tests within the bands. Whatever is decided,
the readings are reported against §6's bands as registered, and the paper does not call the decision pre-registered.

## 9. A3's test labels and their cost (estimates, to be measured on the first of each)

| set | calculations | estimate |
| --- | --- | --- |
| test_small (PySCF) | 16 clusters of 6 with alpha; 24 singles of 8; probes, trimers | about 5 node-hours |
| test_medium | 16 clusters of 16 with alpha (112 SCFs), 84 pairs, 24 singles | about 45 node-hours (A0: 748 s an SCF) |
| test_large | 16 clusters of 32 (8 with alpha), 72 pairs: about 136 SCFs | about 5 A100-hours (job 19's; D4) |
| T3a (VASP) | 10 cells, LCALCEPS | about 100-160 h of 12 cores (WP5's first cell outran its first limit; reruns get 16 h) |
| T3b, read beside | 30 cells of 64 | about 60 h (A1's cells: 2.2-2.6 h each) |
| T4 | 20 slab runs of 64 molecules (8 slabs at 0 and 0.1 V/A; 2 at two more gaps) | about 340 h (A0's slab: 16.9 h a run) |
| T5 | 10 cells under a field | about 85 h (the dry run: 8.2 h on 12 ranks, 33 SCF steps, 68 GB) |

About 590-650 h of 12-core VASP, about 50 node-hours of CPU PySCF, and about 5 A100-hours. Dropping T3b's
128-molecule cells saved about 360 h. If the gpu4pyscf probe on a 3090 (`run_gpu4pyscf_probe.sh`, exploratory) shows
the 3090s fast and exact enough, test_small and test_medium move to them. The probe (13 Dec, job 11479815, A1's
training clusters): 4.2x 12 CPU threads on 16 molecules; forces within 1.6e-6 hartree/bohr of A1's; interaction
energies 0.9-1.9e-3 kcal/mol from A1's, about 3e-4 kcal/mol per molecule.

Training (§4): 12 runs of our arms and 15 of the MACE arms at seeds 0-2. The timing probes (13 Dec, exploratory):
ours and ours calibrated about 12.5-12.8 h a run at L-BFGS's cap of 500 steps (86-88 s a step), the dagger and our
learned charges about 2 h; MACE and the three MACE-LES arms about 50-65 s an epoch on a 3090, about 5-6 h a run;
PolarMACE about 50 s an epoch on an A100, about 4-5 h a run. About 150 3090-hours and 15 A100-hours at the cap; the
stopping rule ends our arms' L-BFGS earlier.

## 10. Before registering

1. ~~A1 done~~ (10 Dec, 552ffcd): WP5's epsilon_inf 1.7168 on 20 cells; the training labels complete.
2. ~~A0's slab read~~ (10 Dec, `results/e4_a0/SUMMARY.md`): dmu_z 0.375 e A at 0.1 V/A, a slab run 16.9 h; T4 resized
   to 64 molecules and 20 runs.
3. ~~The effect-size job~~ (10 Dec, §7): T1, T2, T3a and T4b kept at their bands; T3b dropped (0.7x) and the
   128-molecule cells with it; T4a moved to frames 3 and 2 (§1). T5 waits for its dry run (item 4).
4. ~~D2, D5~~ (decided 10 Dec, §1; D5 moot).
   - ~~**T5's dry run (D3)**~~ (14 Dec, job 11480240, `results/e4_a2/t5_dry_all/read.json`): `scripts/e4_a2.py
     t5-dry-inputs`, `run_e4_a2_t5_dry.sh`: A1's training cell 0 (never a test cell) at 0.03 V/A along z, WP5's INCAR
     with EFIELD_PEAD in place of LCALCEPS. It reads: whether it converges with the hybrid, and its cost; chi_zz from
     the field-induced dipole against WP5's own for cell 0 (within 2 %); the field-induced torques against the
     zero-field noise (vasp_std against vasp_gam, from WP5's cell 0 run), at least 3x. T5 kept on all three, dropped
     otherwise. **Kept on all three:** converged in 33 SCF steps, 8.2 h on 12 ranks; chi_zz 0.7059 against WP5's
     0.7114 (-0.8 %); torques 105x the noise. Beside: F(E) - F(0) 1.12e-2 eV/A rms against WP5's Born charges times
     E, slope 1.01, correlation 0.9998. The first two dry runs (`t5_dry`, `t5_dry_relax`, kept as evidence) printed
     no field in the forces: without LPEAD_RELAX VASP's forces omit the field, and with it under ALGO Normal VASP
     6.5.1 prints none (revPBE checks on cell 0, `~/t5_pead_check`, jobs 11479671 and 11480223). Hence ALGO All and
     one ionic step for T5 (§5); ALGO All is the same calculation as Normal (A0d), about 1.4x the cost.
5. ~~The patched MACE-LES~~ built and tested (10 Dec; neutral per molecule). ~~Checked on Niflheim~~ (14 Dec, job
   11480715, the mace-polar env `run_a3_mace.sh` trains in): mace-torch 0.3.18, LES 0.2.0, torch 2.5.1;
   `pytest tests/test_les_patch.py` 11 passed, single-threaded (its bit-for-bit check of the unpatched arm needs the
   test and its child process on the same thread count).
6. ~~A3's training~~: the seeds and L-BFGS decided (§1); the hardware: the s004 reservation's 3090s (Vadic, 13 Dec),
   PolarMACE on an A100 (Vadic, 13 Dec, §4). v0.0.54 (13 Dec): D3's C6 and C8 as the pins (§3) and the trainer on
   clusters and cells together (§4), `scripts/e4_a3_train.py`, `run_a3_train.sh`, `run_a3_mace.sh`. The timing
   probes (13 Dec, `PROBE=1`, exploratory, on training data) sized the runs (§§4, 9). T5's predictions split from
   T4b (§6, 13 Dec).
7. A3's code is written (`scripts/e4_a3.py`, `run_e4_a3_*.sh`; the training's above); it refuses every test structure,
   and the training, until this note says "Registered" in a committed version.
8. ~~Vadic's go~~ (13 Dec: "once it is done, do the read, push the local edits, and start the training"). The commit
   that marks this note registered is the registration.
