# E4, job 19: the fair comparison, against a reference our model cannot represent — pre-registration

*Registered 2 Dec 2026, v0.0.50, before any label of the test set exists and before any arm is trained. The design is
`e4-job19-plan.md`; its stage 1 (the training and matching labels, our model's pins) is read there, §7. Vadic's go of
2 Dec: three seeds for the learned arms and two for ours; the arm calibrated on small clusters, with its calibration
fixed; no PolarMACE trained on polarisabilities, the asymmetry registered; the polarisability of 8 of the 32-molecule
clusters; one-sided finite fields; MACE-POLAR-1's fine-tuning timed before it is committed. This is Phase A's
open-boundary part (`programme-plan.md` §4): T0, T1, T2 and T8.*

## 1. What job 19 asks

Jobs 17, 17P and 18 tested our model against MB-pol with MB-pol's own site charges and C₆ pinned. MB-pol's long range
(point charges, self-consistent Thole dipoles, pairwise C₆) lies inside our model's form, so our 1 % on job 17's far
field was partly built in. **Job 19's truth is ωB97M-V/def2-TZVPPD**, which has charge penetration, every multipole,
charge transfer along hydrogen bonds, non-linear and quadrupolar polarisation and VV10's non-local dispersion. None of
it is exactly in our model's form.

Every arm trains on the same reference energies and forces of job 18's clusters of 1–6 molecules (1818 to train, 202
to validate). Our model's long range comes only from the monomer (its electrostatic potential and VV10's atomic
polarisabilities, `e4-job19-plan.md` §7) and the far probes. Nothing comes from MB-pol, and nothing from the test
structures.

The questions, in order:
1. **T0, label-free:** does each arm separate into its fragments, and is it invariant to rotation?
2. **T1, the far field:** does ours still get job 17's cluster pairs right when the truth is not in its form, and does
   any learned arm?
3. **T2, the response:** the clusters' polarisability, which no arm is trained on.
4. **T8, size extrapolation** from 1–6 molecules to 32, read beside: job 18 found the arms close there on MB-pol.

## 2. The reference and the data

**The reference:** ωB97M-V/def2-TZVPPD, density fitted (def2-universal-jkfit), grid level 3, VV10's grid level 1, PySCF
(CPU) or gpu4pyscf (A100), `scripts/e4_job19.py`. Its own noise, measured before this registration:

- a lone molecule's energy over 20 orientations spreads by 3.6 × 10⁻⁴ kcal/mol (the grid);
- VV10's grid at level 1 against 3: 2 × 10⁻⁴ kcal/mol on a pair at 2.67 Å O–O;
- two neutral clusters at 100 Å: 1.5 × 10⁻⁶ to 3.6 × 10⁻⁵ kcal/mol (job 17R, K17R.4);
- the one-sided finite-field polarisability (field 10⁻³ au, each field's SCF started from the field-free density)
  agrees with the central one to O(field), about 0.1 % for water (checked in `tests/test_job19_label.py`).

**Labelled before this registration (stage 1):** the training set (energy, forces, dipole), the matching set (the
monomer, two monomers at 6–20 Å, the far probes' training split and its cores). Nothing of the test set.

**Labelled after it** (`label --set test_small|test_medium|test_large`, and `--set calibration` for the calibrated
arm):

| set | structures | labels |
|---|---|---|
| test_small | job 18's 16 test clusters of 6 molecules | energy, dipole, polarisability |
| | job 17's 24 single clusters of 8 (12 A, 12 B) | energy, dipole |
| | the far probes' 80 test probes, their cores, each probe molecule with each core molecule; the far trimers and their pairs | energy |
| test_medium | job 18's 16 test clusters of 16 | energy, dipole, polarisability |
| | job 17's 24 single clusters of 16; its 8 + 8 pairs at 7–30 Å (84) | energy (and dipole for the singles) |
| test_large | job 18's 16 test clusters of 32 | energy, dipole; polarisability for the first 8 |
| | job 17's 16 + 16 pairs at 9–30 Å (72) | energy |
| calibration | job 18's 60 calibration clusters of 1–6 molecules | polarisability (their energy and dipole are in training) |

The 64-molecule clusters are out (1.3 TB of density-fitting tensors, `e4-job19-plan.md` §6). The 16 + 16 pairs start at
9 Å: 7 Å is not in T1's registered gaps (job 17P's definition), so its twelve 32-molecule calculations are not made. The
8 + 8 pairs keep 7 Å, read beside.

**Effect sizes, before registration** (`programme-plan.md` §4.4). The reference's test labels do not exist yet; MB-pol
stands in, since stage 1 found the two truths within 2 % in the interaction's size:

- **T1:** job 17's pairs' interaction falls from 0.288 kcal/mol rms at 9 Å to 0.023 at 30 Å (MB-pol), 600 times the
  reference's separation noise at 100 Å. MB-pol's induced share is 0.28 at every gap. The dagger's band (0.15) is about
  half of that.
- **T2:** the monomer's polarisability is 1.451 Å³ (principal values 1.410, 1.443, 1.499). A model without a response
  reads 0, an error of 1. A charges-only model's out-of-plane deficit is about a third.
- **T0:** at 1000 Å the true interaction of two of job 17's clusters is about 10⁻⁶ kcal/mol (R⁻³ from 30 Å).

## 3. The arms

| arm | long range | trained on | seeds |
|---|---|---|---|
| **ours** (`configs/e4_job19.yaml`, M_16C2pm_us_d20) | site charges and dispersion pinned from the monomer; the read-out's response matched on the far probes | energies, forces; the probes match the read-out | 2 |
| **ours, calibrated** (`configs/e4_job19c.yaml`) | the same, the read-out's order-zero columns then matched on the 60 calibration clusters' whole polarisability (weight 0.1, job 18's) | + the calibration clusters' polarisability | 2 |
| the dagger (M_16pm_us_d20) | the pins, no response | energies, forces | 2 |
| our learned charges (M_1w100) | learned, each molecule neutral, no response | energies, forces | 2 |
| E₀ alone (M_inf) | none (6 Å, two layers) | energies, forces | 2 |
| MACE | none | energies, forces; + the probes | 3 |
| MACE-LES | latent charges, LES's defaults | energies, forces; + the probes | 3 |
| MACE-LES with dipoles (lesdip) | the same, a dipole loss | + the probes, every structure's dipole | 3 |
| PolarMACE (polarmace) | mace-torch's defaults: charges, field features to l = 0 | + the probes, dipoles | 3 |
| PolarMACE with atomic dipoles (polarmace1) | multipoles to l = 1, field features to l = 1, two recursion steps | + the probes, dipoles | 3 |
| MACE-POLAR-1 M, as released | the foundation model (charges and atomic dipoles, learned response) | OMol25 (ωB97M-V/def2-TZVPD) | 1 |
| MACE-POLAR-1 M, fine-tuned (`baselines/mace/finetune.sh`) | the same, all its weights fine-tuned here | + energies, forces, dipoles; the probes | 3 |

- **The MACE family trains on the clusters and the far probes** (the 384 training probes and their 48 cores, with
  forces and dipoles: job 17P's choice, so that every arm sees at least what ours is matched on). Validation: the 202
  clusters. Ours, the dagger, learned charges and E₀ train on the clusters, as in job 18.
- **The MACE family's settings are jobs 18's and 17P's** (`baselines/mace/train.sh`): r_max 6 Å, 2 layers, 64 channels,
  max_L 1, correlation 3; energy 10, forces 1000, dipole 1000 (stage two 100); 300 epochs, stage two from 200; batches
  of 16; EMA; float64. None is tuned further.
- **MACE-POLAR-1 fine-tuned:** the foundation's architecture, elements, weights and atomic energies kept; the training
  energies put on its scale (each frame's reference interaction plus n times the foundation's own rigid monomer,
  `baselines/mace/finetune_data.py`), so only the interactions are learned; the PolarMACE arms' loss; learning rate
  10⁻⁴ in both stages; single-head, no replay of its own data. **Its size (M unless the timing rules it out, then S)
  and its epochs are fixed by the timing job (§7) before any test label is read,** and recorded in the results.
  > **Settled 3 Dec, from the timing job (`run_e4_job19_timing.sbatch`), before any test value is read:**
  > - **M, fine-tuned 60 epochs, stage two from 40** (the arms' last third), learning rate 10⁻⁴, batches of 16, three
  >   seeds, on RTX 3090s. Two epochs already took M's validation error from its zero-shot level to 0.20 and then 0.13
  >   meV/atom (forces 1.13, 1.04 meV/Å), so 60 is ample.
  > - **The MACE family on 3090s, not CPUs.** On a 24-core node an epoch takes 6.8 min (polarmace1), 5.0 min
  >   (MACE-POLAR-1 S) and 10.5 min (M): 300 epochs would be about 34 h a training, ~20 times a 3090's 17–20 s.
  > - **Zero-shot, on the first 200 training clusters' interactions:** M 0.017 kcal/mol per molecule rms (mean −0.0005),
  >   S 0.034 (mean +0.009). Training data, not a reading.
- **MACE-POLAR-1 S and L as released** are read beside (§6), not in the registered readings.
- **Our arms' settings are job 18's** (`configs/e4_job19.yaml`: job 18's with the reference's files, the read-out on
  the probes alone as job 18p's): 3000 Adam steps, 500 L-BFGS steps, energy 100 per atom against forces 1 (rigid), the
  read-out matched before training and held.

**The asymmetries, registered:**

1. **Polarisabilities.** No arm is trained on a polarisability except the calibrated one (60 small clusters).
   mace-torch 0.3.18's PolarMACE takes energies, forces and dipoles together, or dipoles and polarisabilities without
   energies, so a PolarMACE on all four would need a custom loss. **Ours and every learned arm are matched on equal
   terms in T2:** ours' response is set by energies alone (the far probes), PolarMACE's by energies, forces and dipoles.
   The calibrated arm is read against T2 knowing it saw small clusters' polarisability.
2. **The monomer.** Ours is told the monomer's electrostatic potential and VV10's atomic dispersion; no learned arm is.
   This is the method: physics pinned from the smallest calculation.
3. **The basis.** MACE-POLAR-1 was trained at def2-TZVPD, the reference here is def2-TZVPPD (more diffuse functions,
   which raise polarisabilities by a few per cent). As released, its readings carry that difference; fine-tuning
   removes it from energies and dipoles, not necessarily from its response.
4. **Seeds:** three for the learned arms, two for ours (job 18p's two seeds agreed to the printed digits).
5. **Dipoles:** ours and our learned charges do not use the training dipoles (as in job 18); lesdip, both PolarMACEs and
   the fine-tuned MACE-POLAR-1 do.
6. **Not here:** MACE-LES patched (charge-constrained, `programme-plan.md` §4.2) needs a patch to LES that does not
   exist yet. A MACE-LES failure read here is therefore not yet shown to survive that fix.

## 4. What v0.0.50 adds for this

- `scripts/e4_job19.py label`: the test sets (`test_small`, `test_medium`, `test_large`, by the memory a calculation
  needs) and the calibration clusters (`alpha1`: one-sided finite fields, each from the field-free density).
- `scripts/e4_job19.py assemble`: the calibration clusters' polarisability into `data/e4/job19_clusters.npz` once
  labelled (their induced dipole is undefined for the reference and left out).
- `scripts/e4_job18.py`:
  - **the calibration fixed:** the model's whole response (`whole_induced_dipole` and its field derivative), not the
    interaction's alone, the bug that broke job 18's calibrated arm;
  - rows whose induced dipole is undefined weighted zero; a clusters file without the polarisabilities refused;
  - `job18.test_sizes`: the test sizes read (6, 16, 32 here).
- `scripts/e4_job17.py harness --pins <file> --slabs none`: job 17's pairs read with another truth's pins (job 19's),
  without slabs.
- `baselines/mace/finetune_data.py`, `finetune.sh`: MACE-POLAR-1's fine-tuning. `train.sh` takes `DEVICE`.
- Tests: `tests/test_job18.py` (the calibration's rows are the whole response, the interaction's plus each molecule's
  alone; undefined M weighted zero), `tests/test_job17.py` (the harness with other pins: the Coulomb band scales as the
  charges squared), `tests/test_job19_label.py` (the test sets, the one-sided polarisability).

## 5. Registered

**Definitions:**

- **The pairs' reading (T1)** is the relative rmse of the interaction E(AB) − E(A) − E(B) against the reference's,
  over job 17's 24 pairs, both sizes pooled, at each gap. "From 9 Å" is the gaps 9, 12, 16, 20, 25 and 30 Å. Seed
  means unless stated.
- **The polarisability's reading (T2)** is the relative rms error of the isotropic polarisability (the trace over 3),
  each model's whole response (clamped nuclei), over each group: the monomer; job 18's test clusters of 6, 16 and 32
  (16, 16 and 8 clusters).
- **Separability (T0a)** is the interaction's rms over job 17's 24 pairs with B moved along its direction to 1000 Å
  (`baselines/mace/separability.py`'s construction), pooled, kcal/mol. **Rotation (T0b)** is the spread (max − min) of a
  lone molecule's energy over 8 orientations (job 17R's), kcal/mol.
- **The learned arms** are MACE-LES, lesdip, polarmace, polarmace1, MACE-POLAR-1 M as released and fine-tuned, and our
  learned charges. **The best learned arm** at a gap is the one with the lowest seed-mean T1 reading there.
- **The better PolarMACE** is whichever of polarmace and polarmace1 has the lower seed-mean T1 reading averaged over the
  gaps from 9 Å (job 17P's definition).

| | reading | band | prediction |
|---|---|---|---|
| **K19.0a** | T0a, every arm, seed by seed | at most 10⁻³ | holds for ours, the calibrated arm, the dagger, learned charges, E₀, MACE, lesdip; **fails** for both PolarMACEs and MACE-POLAR-1 (released and fine-tuned); MACE-LES uncertain (about 50 %) |
| **K19.0b** | T0b, every arm, seed by seed | at most 10⁻⁶ | holds for every arm with charges alone or none; **fails** for polarmace1 and MACE-POLAR-1 M (released and fine-tuned) |
| **K19.1** | ours, T1, every gap from 9 Å, both seeds | at most 0.10 | holds (about 60 %) |
| **K19.2** | the dagger, T1, every gap from 9 Å | at least 0.15 | holds |
| **K19.3** | ours below the best learned arm, every gap from 9 Å | ours lower | holds (about 75 %) |
| **K19.4** | ours, T2, every group, both seeds | at most 0.10 | holds (about 65 %) |
| **K19.5** | the better PolarMACE, T2, every group | at most 0.10 | **fails** |
| **K19.6** | the calibrated arm: T1 every gap from 9 Å and T2 every group | at most 0.10 both | holds (about 55 %) |

**Why these bands and predictions:**

- **K19.0a, K19.0b** repeat jobs 17Q–17R on the arms trained here. They need no reference.
  - PolarMACE's charge equilibration moves charge between disconnected fragments, a plateau at 1000 Å (17Q–17R:
    polarmace1's two seeds 0.039 and 0.25, MACE-POLAR-1 M 0.0045). Fine-tuning does not change the mechanism.
  - MACE-LES's latent charges sum to a few hundredths of an e per cluster: job 18's two seeds read 0.0010 and 0.0011
    pooled at 1000 Å, at the band.
  - Real-space l = 1 multipoles (graph_longrange) break rotation invariance (17R, a lone water: polarmace1 0.0095–0.014,
    MACE-POLAR-1 M 0.006, S 1.6 × 10⁻⁷); charges alone are exact (polarmace, 10⁻¹³).
- **K19.1, the question.** On MB-pol ours read 0.009–0.011 from 9 Å (K17P.1). Against the reference:
  - **For:** every molecule's dipole is exact (q_H fitted to it); the dispersion is the functional's own C₆ at long
    range; at gaps from 9 Å charge penetration and overlap are gone; the read-out is matched on the reference's own far
    probes, which carry the induction of clusters of 3–5 molecules.
  - **Against:**
    - each cluster's dipole carries more than linear dipole induction in the reference: charge transfer along hydrogen
      bonds and non-linear polarisation. It enters the far interaction at first order. Our model's E₀ makes no dipoles;
    - each molecule's quadrupole is 5–11 % small (the site model's, as MB-pol's), its potential 6.3 % off;
    - our response stops at the dipole sector self-consistently (`e4-job19-plan.md` §7).
  - A 10 % error in the clusters' net dipoles would put the reading near 0.10–0.15. Hence about 60 %.
  - **Read beside to locate a failure:** the clusters' dipoles (ours against the reference, for the 48 single clusters
    of job 17 and the 48 test clusters), and the interaction's power law.
- **K19.2:** the dagger misses induction. MB-pol's induced share is 0.28; the reference's is not smaller (its
  polarisability is 3 % larger). The band is about half of it.
- **K19.3:** on MB-pol the best learned arm read 0.082–0.107 from 9 Å (lesdip, K17P.2), against ours 0.009–0.011.
  Ours could lose its margin if K19.1 fails near 0.15 while lesdip stays near 0.1. MACE-POLAR-1, trained on OMol25 with
  its own response, is new here: released, it carries the basis difference and a plateau; fine-tuned, it is the
  strongest learned arm a referee would ask for.
- **K19.4:** on MB-pol ours read 0.044–0.053 (17P). The read-out matched on the reference's probes sets the response;
  ωB97M-V's monomer is 3 % more polarisable and less anisotropic than MB-pol's. The risk is the dense groups: on MB-pol
  ours' polarisability per molecule fell with size less than the truth's (1.433 against 1.361 at 64), and the
  reference's intermolecular response (charge transfer, exchange repulsion's quenching) is not in our form.
- **K19.5:** on MB-pol the better PolarMACE read 0.68–2.81 (K17P.4), its response unidentified by energies, forces and
  dipoles (17P: seeds 4–43 times apart, α from the energy ≠ α from the dipole). Nothing here constrains it better.
- **K19.6, job 18's question with the bug fixed:** matching the order-zero columns to small clusters' whole
  polarisability should bring the monomer and the small groups to the reference. It may cost the far field, as job 18's
  calibration did through the wrong quantity, or the dense groups. About 55 %.

## 6. Read beside, not registered

- **T8:** every arm's error per molecule (rms and mean) on the test clusters of 6, 16 and 32, against the reference;
  its growth from 6 to 32. Job 18 on MB-pol: MACE-LES 0.018 / 0.047 / 0.082, ours (probes) 0.030 / 0.064 / 0.102, the
  dagger 0.038 / 0.049 / 0.125 kcal/mol.
- **T1 at 7 Å** (the 8 + 8 pairs); every arm's T1 seed by seed; the interaction's decay exponent from 16 to 30 Å.
- **The far probes' test split** (the non-additive energy left, by distance) and **the far trimers** (the three-body
  slope).
- **The clusters' dipoles** at zero field: every arm against the reference, the 48 test clusters and job 17's 48
  singles.
- **PolarMACE's two polarisabilities** (from its energy, from its dipole); the net charge of each cluster at 30 Å and
  1000 Å.
- **MACE-POLAR-1 S and L as released:** T0, T1, T2, T8.
- **The calibrated arm's response on its own calibration clusters** (`read_calibration`).
- **The reference against MB-pol** on every test structure: where the two truths differ, and by how much.

## 7. Where it runs, and what it costs (minimal allocation, CPU first)

| work | where | why | cost |
|---|---|---|---|
| test_small (2 shards), calibration (1) | 24-core CPU nodes | 6–8 molecules, a few GB | ~5 node-hours |
| test_medium (6 shards) | 24-core CPU nodes, 40 GB | 16 molecules, ~31 GB each | ~20 node-hours |
| test_large (2 shards) | A100 | 32 molecules: 245 GB and ~35 min each on a CPU node; ~3 min on an A100 | ~5 A100-hours (on CPUs ~56 node-hours of 300 GB nodes, `run_e4_job19_test_cpu.sbatch` 9–21) |
| the MACE family's timing | 24-core CPU node | decides CPU or GPU for 15 trainings, and MACE-POLAR-1's fine-tuning | ~1 node-hour |
| ours, calibrated, dagger, learned, E₀ (10 runs) | RTX 3090 | the L-BFGS stage stops at 180 min of wall clock: a GPU run never reaches it, a CPU run would, and the arms would no longer be trained alike | ~10–12 GPU-hours |
| MACE family (15 runs) | RTX 3090, or CPUs if the timing shows them close | 17–20 s an epoch on a 3090 (dry run) | ~25 GPU-hours |
| MACE-POLAR-1 M fine-tuned (3 runs) | decided by the timing | | |
| the readings (energies of the test structures, the response, T0) | CPU | forward passes only | a few node-hours |

**The order:**
1. This registration, committed. Then the test and calibration labels start (`run_e4_job19_test_cpu.sbatch`,
   `run_e4_job19_test_gpu.sbatch`), and the timing job (`run_e4_job19_timing.sbatch`).
2. When the calibration labels are done: `python scripts/e4_job19.py assemble` again (the polarisabilities into
   `job19_clusters.npz`); then our arms (`run_e4_job19_train.sbatch`) and the MACE family (`run_e4_job19_mace.sbatch`).
3. After the timing: MACE-POLAR-1's size and epochs recorded, its fine-tuning submitted (tasks 15–17).
4. When the test labels are done: the reference's test files in the harness's and MACE's formats, and the readings.

## 8. The gate (`programme-plan.md` §4.6, the open-boundary part)

- **Toward B:** K19.1 and K19.4 hold, and every learned arm fails at least one of T0, T1 (a reading ≥ 0.5 from 9 Å, or
  a plateau) or T2 (no response, or ≥ 0.25 off) qualitatively. Phase A's periodic part (A0) then decides.
- **The pivot signal:** the better PolarMACE or the fine-tuned MACE-POLAR-1 passes T0 and holds K19.1's and K19.4's
  bands. The programme is re-scoped before the periodic labels (`programme-plan.md` §3).
- **K19.1 or K19.4 fails:** our form is short of the reference's. Which part (the clusters' dipoles, the response, the
  power law) says what Phase B must add (non-linear response, charge flow inside a molecule's hydrogen bonds,
  quadrupolar induction) before any claim of correctness by construction is made outside MB-pol's form.
