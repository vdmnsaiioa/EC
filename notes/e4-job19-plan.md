# E4, job 19: the fair comparison, against a reference our model cannot represent — plan

*28 Nov 2026. Not a pre-registration: the design, and stage 0, the dry run that measures what the reference costs at the
real sizes before anything is registered. Vadic's go of 28 Nov: the fair comparison before the hybrid arm; hybrid DFT on
clusters; PolarMACE added; PySCF.*

## 1. Why

Jobs 17 and 18 test our model against MB-pol with MB-pol's own site charges and C₆ pinned, and MB-pol's long range (point
charges and a polarisable model) lies inside our model's function space. Our model's 0.6 % in job 17 is then largely
built in (`e4-job17-results.md`). What does not depend on it — MACE-LES's class, the learned charges' sum rule — stands.
Job 19 removes the circularity:

- **The truth is ωB97M-V/def2-TZVPPD.** It has charge penetration, every multipole, anisotropic and non-linear
  polarisation, and nonlocal (VV10) dispersion. None of them is exactly in our model's form.
- **Our model's long range is matched only on small calculations at that level:**
  - the monomer's charges, fitted to its multipoles or electrostatic potential;
  - its polarisability, by finite fields;
  - C₆ from the VV10 energy of two monomers at long range;
  - the read-out on far probes (a core of 3–5 molecules and one more). (Calibrating it on 60 small clusters' response
    was dropped after job 18.)
  Nothing is fitted to the test structures, and nothing comes from MB-pol.
- **Every model trains on the same reference energies and forces of job 18's clusters of 1–6 molecules.** The test
  structures are held out.

## 2. The arms

| arm | long range | extra data it uses |
|---|---|---|
| MACE-LES, as deployed | latent charges learned from energies and forces | none |
| MACE-LES with dipoles (`baselines/mace/train_dipole.py`) | the same, with a dipole loss | every training cluster's dipole |
| PolarMACE (mace-torch[polar]) | charges, polarisability, a field response, learned | every training cluster's dipole |
| our model | pinned from the monomer, response matched on the far probes | the monomer's properties; far probes |
| the dagger | pinned from the monomer, no response | the monomer's properties |
| our learned charges | learned, each molecule neutral, no response | none (optionally the dipoles) |

E₀ alone is read beside, as a diagnostic. MACE plus our long range (the hybrid arm) comes later.

> **Revised 29 Nov, after job 18's read (`e4-job18-results.md`), before anything of job 19 is registered:**
> - **The dagger is an arm:** the pins from the DFT monomer, no response. On MB-pol it tied MACE-LES at 128 and 256
>   molecules, with consistent seeds.
> - **Our model's read-out is matched on the far probes alone.** Job 18's calibration on small clusters' response broke
>   the far field and over-bound the large clusters by 60 %. The probes-only read-out over-bound them by 3 %; that is
>   read, not assumed away.
> - **The 60 clusters' response is not used to train any arm.** It stays a reading.
> - *30 Nov: job 18's calibration failure was a bug: it matched the model's interaction-only response to MB-pol's whole
>   (`e4-job18-results.md`, the correction). Whether the read-out is calibrated on small clusters' whole response is
>   decided at job 19's registration.*

**What is fair here.** Every arm sees the same energies and forces. The dipoles go to every arm that can use them.
Polarisabilities go to our model alone: PolarMACE's loss in mace-torch 0.3.18 takes energies, forces and dipoles
together, or dipoles and polarisabilities without energies. The pre-registration will say how that asymmetry is read,
and whether our model is also run without the clusters' response (the probes alone).

## 3. The structures (all open, gas phase)

- **Training:** job 18's 2020 clusters of 1–6 molecules (1818 to train, 202 to validate): energies, forces, dipoles.
- **Matching:** the monomer; two monomers at 8–20 Å for C₆; the far probes and trimers (E3's recipe, at the
  reference); the 60 calibration clusters' dipole and polarisability.
- **Test:**
  - job 17's cluster pairs (8 and 16 molecules, 7–30 Å apart): the far field with nothing screening it;
  - job 18's test clusters of 6, 16, 32 (and 64, if affordable) molecules: extrapolation in size;
  - the test clusters' polarisability: a response observable that PolarMACE and our model have and MACE-LES has not.
- *No slabs or liquid cells:* a Gaussian basis does not do periodic hybrids cheaply. A periodic check (VASP) can come
  later.

## 4. Stage 0, the dry run (v0.0.48)

One of each calculation the job needs, at the reference level, on the real structures, with its time and memory:

- `scripts/e4_job19.py dryrun`:
  - the monomer (energy, gradient with and without the grids' response, dipole, finite-field polarisability);
  - two monomers 10 Å apart;
  - VV10's grid checked on the closest pair of a training cluster (below);
  - a 6-molecule training cluster (energy, gradient, polarisability);
  - job 18's first test cluster of 16, 32 and 64 molecules (energies);
  - job 17's 16 + 16 pair at 12 Å (energy).

  They run smallest first. Each is written as started before it runs, so one the scheduler kills leaves its trace and
  everything before it. Each is tried on its own, and a failure is recorded without stopping the rest.
- **`run_e4_job19_dry_cpu.sbatch`:** PySCF on an EPYC node (epyc96el9, 96 cores, 768 GB), to 32 molecules.
- **`run_e4_job19_dry_gpu.sbatch`:** gpu4pyscf on an A100 (a100el9; 80 GB, 240 GB of the node's 512 GB host memory), to
  64 molecules. Only if the group is authorised for it; the 3090s' double precision is too slow.

**Two costs found here, before sending:**

- **VV10 dominates PySCF's SCF on the CPU.** It is a double sum over its grid, quadratic in the atoms: 87 s an
  evaluation for 18 atoms in def2-SVP on two threads, against 3 s for the rest of the exchange-correlation. Its grid's
  level 1 (PySCF 2.15's default is 3) has a third of the points and takes a tenth of the time. In def2-SVP:
  - the monomer's energy changes by 2 × 10⁻⁷ hartree;
  - two monomers' interaction at 10 Å changes by 10⁻⁶ kcal/mol;
  - two molecules' interaction at 3.45 Å O–O (−0.92 kcal/mol) changes by 1.2 × 10⁻⁴ kcal/mol.

  The dry run uses level 1 and checks it again in def2-TZVPPD.
- **PySCF's density fitting stores its three-index tensors dense, two of them for a range-separated hybrid.** At
  def2-TZVPPD / def2-universal-jkfit (74 basis and 113 auxiliary functions a molecule) that is 20 GB at 16 molecules,
  162 GB at 32 and 1.3 TB at 64. The CPU run stops at 32. Its sbatch shows how to try 64 from the node's local disk.
  gpu4pyscf screens its tensors and may reach 64.
- **`run_e4_job19_dry_mace.sbatch`:** PolarMACE and MACE-LES with dipoles, trained 3 epochs on job 18's clusters (zero
  dipoles: the plumbing), then evaluated on job 18's test clusters up to 256 molecules.

**Checked here before sending** (a CPU container, def2-SVP, toy clusters):

- PySCF 2.15's ωB97M-V includes VV10. Turning it off changes a monomer's energy by 0.043 hartree.
- The gradient agrees with finite differences to 5 × 10⁻⁶ hartree/bohr. That is the grids' response, which production
  gradients will include.
- The finite-field polarisability is positive and anisotropic (def2-SVP, without diffuse functions, underestimates it).
- PolarMACE (with graph_longrange 0.4.4) and MACE-LES with the dipole loss each train a few epochs on open toy clusters
  with mace-torch 0.3.18's own training loop, stage two included.

## 4b. Stage 0 read (29 Nov)

The CPU run went to a 24-core node (x178; 448 GB to PySCF; commit c8c14288, v0.0.49 there), the GPU run to an A100 of
40 GB (sd654). The MACE run went to an RTX 3090.

| ωB97M-V/def2-TZVPPD | atoms | basis | CPU, 24 threads | A100 40 GB | CPU peak memory |
|---|---|---|---|---|---|
| monomer: energy, gradient, dipole, α (7 SCFs) | 3 | 74 | 35 s | 71 s (start-up) | 0.5 GB |
| two monomers at 10 Å | 6 | 148 | 10 s | 2 s | 0.8 GB |
| VV10's grid on a pair at 2.67 Å O–O (6 SCFs) | 6 | 148 | 59 s | 7 s | 1.0 GB |
| 6 molecules: energy and gradient | 18 | 444 | 50 + 17 s | 3 + 8 s | 5.5 GB |
| 6 molecules: α (6 SCFs) | 18 | 444 | 298 s | 17 s | 5.5 GB |
| 16 molecules: energy | 48 | 1184 | 435 s | 20 s | 31 GB |
| 32 molecules: energy | 96 | 2368 | 2132 s | 181 s | 238 GB |
| 16 + 16 at 12 Å: energy | 96 | 2368 | 1801 s | 162 s | 245 GB |
| 64 molecules | 192 | 4736 | not run (1.3 TB of tensors) | started, result pending | |

- **The reference is sane.** The monomer's α is 1.451 Å³ (MB-pol's 1.4075; experiment about 1.47), and its dipole
  1.864 D (experiment 1.855). The CPU and the GPU agree on both, and on the check pair's interaction (−1.6539
  kcal/mol).
- **VV10's grid at level 1 costs 2 × 10⁻⁴ kcal/mol** on a pair at 2.67 Å O–O, against level 3 (CPU and GPU alike).
- **The A100 is 10–20 times faster than 24 CPU cores** above 16 molecules. gpu4pyscf held 32 molecules in 50 GB of host
  memory, against PySCF's 238 GB.
- **The MACE arms run:**
  - PolarMACE and MACE-LES with the dipole loss train an epoch of the 1818 clusters in 17–20 s on a 3090, so 300
    epochs take about 1.5–2 h;
  - each predicts job 18's 96 test clusters, up to 256 molecules, in under 20 s.

**Stage 1's cost, from these** (the A100; a 24-core node about ten times longer):

- **Training:** 2020 clusters of 1–6 molecules, energy, gradient and dipole, about 4 h.
- **The pins and the read-out:**
  - the monomer;
  - two monomers at 8–20 Å;
  - E3's far probes: 384 to match, 80 to test, cores of 3–5 molecules and one more.

  Under an hour.
- **The test set:**
  - 16 clusters of each of 6, 16 and 32 molecules, about 1 h;
  - their polarisability, about 5 h by finite fields (less analytically);
  - job 17's pairs (12 of each size, 7 gaps): 168 pair calculations and 48 single clusters, about 4.5 h.
- **About 15 GPU-hours in all,** without the 64-molecule clusters.

## 5. After the dry run

1. **The cost** at each size, on each backend, then the stage-1 plan: how many calculations, which nodes, how long. The
   64-molecule test clusters stay only if affordable.
2. **The harness's pins from the reference:**
   - a site model (charges on O, H and the M-site) fitted to the monomer;
   - site polarisabilities fitted to its tensor;
   - C₆ from VV10. At long range the reference's dispersion is VV10's alone, and VV10's C₆ is a double integral over
     the monomer's density (its kernel's large-R limit), exact for the functional. The dimer tail checks it.

   They replace MB-pol's in `pin_rigid_site_model` and the dispersion pins.
3. **The pre-registration of job 19:** its readings (the far field of the pairs, size extrapolation, the clusters'
   polarisability, the probes) and predictions. It is registered after the dry run and before any reference label of
   the test set exists.

## 6. Stage 1, the labels (1 Dec)

**The 64-molecule clusters are out.** The GPU dry run was stopped inside the 64-molecule cluster, which needs about
1.3 TB of density-fitting tensors. Size extrapolation reads 6, 16 and 32 molecules.

**Labelled before the registration: only what no test reads** (`scripts/e4_job19.py label`,
`run_e4_job19_label.sbatch`, two A100 tasks).

| set | structures | labels |
|---|---|---|
| train | job 18's 2020 clusters of 1–6 molecules (training and validation) | energy, forces, dipole |
| match | the monomer, and a turned copy | energy (the copy: the grid's turn dependence) |
| | two monomers at O–O 6, 8, 10, 12, 15 and 20 Å, parallel and turned | energy |
| | the far probes' training split (384) and its 48 cores | energy, forces, dipole |

- **The monomer's properties,** computed on the CPU, which our model's pins are fitted to:
  - its dipole, second moments and polarisability;
  - the electrostatic potential at Merz–Kollman points (1.4–2.0 × van der Waals radii);
  - VV10's atomic polarisabilities at imaginary frequencies and C₆.
- **VV10's dispersion by atom.** VV10's local polarisability is n/(ω₀² + u²). Each atom's α(iu) is its integral over the
  atom's Becke cell, and C₆ follows from the Casimir–Polder integral, exact for the functional at long range. Checked:
  the frequency quadrature equals the double integral to 4 × 10⁻¹² relative, and the grid converges to 10⁻⁶.
- **Forces without the grids' response** (1 Dec, revised for a minimal allocation).
  - At grid level 3 the response moves the forces by about 5 × 10⁻⁶ hartree/bohr, forty times below a learned model's
    force error (10–20 meV/Å).
  - The run measures it once, on the first cluster, for the record. `--grid_response` turns it on.
- **Deferred: the 60 calibration clusters' polarisability** (`--set calibration`). Their energy and dipole are in
  `train`. The polarisabilities are labelled only if job 19 registers the arm calibrated on them, about 90 core-hours
  saved otherwise.
- **A folder resumes only the list it was made for:** `manifest.json` records the structures and the chunk size.
- **On CPUs, the minimal allocation** (`run_e4_job19_label_cpu24.sbatch`): twelve whole 24-core nodes, one shard each
  (`--shard i/n`, every n-th chunk).
  - The training set in eight shards (about 2.8 h each), the matching set in four (about 1.5 h).
  - About 28 node-hours, or 690 core-hours, in all.
  - A 96-core variant (`run_e4_job19_label_cpu.sbatch`) and the A100 one remain.
- **Labelled after the registration: the test set.**
  - job 18's test clusters of 6, 16 and 32 molecules, and their polarisability;
  - job 17's pairs;
  - the far probes' test split and the far trimers.

**Next, while the labels run:**
1. Our model's pins from the monomer.
2. The files in job 18's formats (clusters, probes, extxyz with dipoles).
3. The pre-registration, with T0 (`programme-plan.md`) and the arms of jobs 17P–17R:
   - MACE-POLAR-1 as it is and fine-tuned;
   - a PolarMACE with polarisability labels, if mace-torch can train one;
   - five seeds for the learned arms.

## 7. Stage 1 read, and our model's pins (2 Dec)

**The labels** (twelve 24-core nodes, `run_e4_job19_label_cpu24.sbatch`): 2020 training clusters and 446 matching
structures, none failed.
- **ωB97M-V against MB-pol on the training clusters:** the mean interaction per molecule differs by 0.000–0.014
  kcal/mol at every size (2–6 molecules), the rms by 0.021–0.027 kcal/mol per molecule, about 2 % of the interaction.
  The two truths agree in size. Job 19 tests the form of the long range: charge penetration, anisotropic and nonlinear
  polarisation, VV10 dispersion.
- **The reference's own noise:** a lone molecule's energy over 20 orientations spreads by 3.6 × 10⁻⁴ kcal/mol (the
  grid). The grids' response moves the forces by 0.7–1.4 × 10⁻⁵ hartree/bohr.
- **Two monomers at 6–20 Å** fall as R⁻³: 2.34 and 2.28 from 15 to 20 Å, against 2.37.

**The monomer** (CPU):

| | ωB97M-V | MB-pol | experiment |
|---|---|---|---|
| dipole (D) | 1.864 | 1.864 (its charges at E4's geometry) | 1.855 |
| polarisability (Å³), mean; principal values | 1.451; 1.410, 1.443, 1.499 | 1.4075; 1.313, 1.414, 1.496 | about 1.47 |
| quadrupole about the centre of mass, in-plane / out-of-plane / bisector (au) | 1.907 / −1.815 / −0.092 | (its charges) 1.875 / −1.671 / −0.204 | |
| C₆ (au), the molecule | 42.81 (VV10) | 43.10 | 45.3 |

**Our model's pins** (`e4_job19.py assemble`, `fit_pins`):
- **Charges:** MB-pol's form (TTM: none on O, q_H on each H, −2 q_H on the M-site).
  - The dipole is exact. γ (the M-site's place) minimises the potential's error at 1810 Merz–Kollman points.
  - Result: q_H = +0.5577 e, γ = 0.4061, against MB-pol's +0.5777 and 0.4267. The potential's rms error is 6.3 % (MB-pol's charges: 6.5 %).
  - The quadrupole is 5–11 % small in-plane and out-of-plane, as MB-pol's is.
  - **Not kept:**
    - freeing q_O: 5.9 %, with +0.9 e on O and −2.1 e on the M-site;
    - matching the quadrupole exactly: +1.2 e and −2.4 e, 6.6 %.

    Large opposite charges a few tenths of an ångström apart would rewrite the short-range Coulomb that E₀ learns
    against.
- **Dispersion:** VV10's atomic polarisabilities at imaginary frequencies, by Becke cell.
  - C₆ O–O 14.68, O–H 5.17, H–H 1.86 au, against MB-pol's 17.22, 5.01, 1.46. The molecule's is 42.81 against 43.10.
  - The harness's grid (K = 8) reproduces them to 10⁻⁴.
- **The polarisability is not a pin.** Our model's dipole response is its read-out, matched on the far probes as in
  jobs 17P and 18. The monomer's 1.451 Å³ and the clusters' polarisability are readings, as in K17P.5.

The pins move by a few per cent from MB-pol's. What job 19 changes is the truth, not the model's inputs.

**v0.0.50:**
- `sseft.water.pin_rigid_site_model(..., dispersion=)` takes a table of atomic polarisabilities
  (`table_dispersion_pins`). A data file that carries one (`disp_u`, `disp_alpha_O`, `disp_alpha_H`) passes it on at
  every call site: job 18's clusters, the probes, job 17's and 17P's harnesses, `e4_structures`. Without one, MB-pol's
  pins, as before.
- `e4_job19.py assemble` writes:
  - `data/e4/job19_clusters.npz` (job 18's format, the test clusters' positions only);
  - `data/e4/probes_wb97mv.npz` (the training split labelled);
  - MACE's `job19_{train,valid}.extxyz` (with dipoles);
  - `results/e4_job19/pins.json`.

## 8. Registered (2 Dec)

`e4-job19-preregistration.md`, before any test label and any training. Vadic's go of 2 Dec on the open decisions:

- **Arms:** ours (read-out on the probes), ours calibrated on the 60 clusters' whole polarisability (the bug fixed),
  the dagger, learned charges, E₀; MACE, MACE-LES, MACE-LES with dipoles, both PolarMACEs; MACE-POLAR-1 M as released
  and fine-tuned. Two seeds for ours, three for the learned arms.
- **Registered:** T0 (separability at 1000 Å, rotation) for every arm; T1 on job 17's pairs from 9 Å (ours ≤ 0.10,
  the dagger ≥ 0.15, ours below the best learned arm); T2 on the monomer and the test clusters of 6, 16 and 32 (ours ≤
  0.10, the better PolarMACE predicted to fail); the calibrated arm on both. T8, the probes and the far trimers beside.
- **Not done:** a PolarMACE trained on polarisabilities (mace-torch's loss cannot take them with energies; the
  asymmetry is registered), MACE-LES patched (no patch exists yet).
- **Where it runs, CPU first:** the test labels on 24-core nodes except the 32-molecule tier (A100, or 56 node-hours of
  300 GB CPU nodes); our arms on 3090s (the L-BFGS stage's wall-clock limit would bind on CPUs); the MACE family after a
  one-node timing job that also times MACE-POLAR-1's fine-tuning.

## 9. The test labels, and the readings' tools (3 Dec)

**Every label is in** (24-core CPU nodes; no A100): 522 test_small, 124 test_medium, 88 test_large, 60 calibration, none
failed.

| set | tasks | time a task | peak memory | requested | node-hours |
|---|---|---|---|---|---|
| test_small | 2 | 2.5–2.6 h | 4.8 GB | 12 GB | 5 |
| calibration | 1 | 2.7 h | 3.8 GB | 12 GB | 3 |
| test_medium | 6 | 4.3–7.6 h | 26–38 GB | 40 GB | 37 |
| test_large | 13 | 3.0–6.9 h | 198–289 GB | 300 GB | 56 |

About 100 node-hours against the ~80 estimated: test_medium took twice the estimate (the finite-field
polarisabilities), test_large as estimated.

**The calibration clusters' polarisability** (3–6 molecules, the calibrated arm's training data, not a test reading):
per molecule ωB97M-V 1.456–1.461 Å³, 0.3–0.7 % above its monomer (1.451); MB-pol 1.385–1.391, 1.2–1.6 % below its
own (1.4075). The two truths move in opposite directions in a cluster. A damped point-dipole response, ours as
MB-pol's, depolarises; the reference does not.

**MACE's timing** (`run_e4_job19_timing.sbatch`): recorded in the pre-registration, §3, before any test value was
read. The MACE family trains on 3090s; MACE-POLAR-1 M is fine-tuned 60 epochs.

**v0.0.50, the readings' tools:**
- `e4_job19.py assemble-test` (NumPy, counts only): `data/e4/job17_wb97mv.npz` (job 17's pairs, job 17's format),
  `job19_test_truth.npz` (the test clusters, probes and trimers, the monomer), `job19_response.npz` and `.extxyz`
  (the monomer and the 40 test clusters with a polarisability).
- `baselines/mace/job19_read.py <model | polar-1-s/m/l>`: a MACE-family model's energies on the pairs and the test
  clusters (each molecule alone too) and its dipole and polarisability on the response set.
- Ours: `e4_job17.py harness --pins data/e4/job19_clusters.npz --truth data/e4/job17_wb97mv.npz --slabs none` and
  `e4_job17p.py harness --clusters data/e4/job19_clusters.npz --resp data/e4/job19_response.npz`.
- `e4_job19.py read`: T1, T8 and T2 for every arm there, and K19.1–K19.6 when their arms are read (K19.3 marked
  provisional until every learned arm is). T0 (K19.0) follows.
- `run_e4_job19_read.sbatch`: all of it on CPUs (forward passes and field derivatives only).

## 10. T0 and the over-binding's diagnosis (4 Dec, v0.0.50)

- **T0 (K19.0), registered and now built.** `e4_job19.py t0 --run <run>` (ours) and `baselines/mace/job19_read.py
  <model> --t0` (the MACE family): job 17's pairs with B moved to 1000 Å along its direction (job 17Q's construction),
  the interaction's rms; E4's monomer turned into 8 random orientations (seed 19, the same for every arm), the spread of
  its energy (ours: `whole_energy`, nothing subtracted). `read` gives K19.0a (≤ 10⁻³ kcal/mol) and K19.0b (≤ 10⁻⁶) arm
  by arm.
- **The test clusters by term (exploratory, `e4-job19-results.md` §6):** `e4_job19.py decompose --run <run>` splits
  each test cluster's interaction into the model's terms (E₀, Coulomb, dispersion, the response and its mutual part,
  E₀'s field term), each the whole cluster's less every molecule's alone. `read` prints them per molecule by size. It
  locates the over-binding that grows with size: the response's first-order part, its mutual (cooperative) part, or
  E₀'s cancellation.
- `run_e4_job19_read.sbatch` runs both (tasks 0–3 add them when submitted again).
- Niflheim's uncommitted fixes are in: `*.fit.json` skipped by the readers, the GPU autotuner off for the harnesses;
  the calibrated runs' line says "of the truth's".
