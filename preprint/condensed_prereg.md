# Preprint: does the misallocation reach the condensed phase and the forces? (pre-registration)

*7 Dec 2026, registered before any run on the registered systems; committed before the jobs are submitted, so that the
commit's time is the registration's. Vadic's go of 7 Dec ("draft the pre-registration for 1 and 2 and see if you can
run the experiments overnight"), after the spectator test (`preprint/spectator_prereg.md`, 23009e5; read in ef3a697)
and the question whether the paper could go to Nature Communications. Every test so far is in vacuum, with fragments
100 to 10⁴ Å apart; a referee will ask whether the failure reaches a simulation anyone runs.*

## 0. What was seen before this was written

The code was checked on systems that are not registered: liquid-water seed 3 (not 0 or 1), the 64-molecule cell only,
and CH₄ (not H₂O, NH₃ or HF) with a spectator H at 10⁴ Å, on MACE-POLAR-1 S and AIMNet2-NSE member 0. Their numbers
were looked at, and the predictions of Sec. 4 were written after seeing them:

- OH in the 64-molecule cell (seed 3): spin on the radical −0.47 (S) and +0.74 (AIMNet2-NSE 0); charge −0.55 and −0.07 e.
- CH₄ with H at 10⁴ Å: largest spurious force on CH₄ 0.065 (S) and 0.20 eV/Å (AIMNet2-NSE 0); largest frequency
  shift 70 and 137 cm⁻¹; largest bond-length change after re-optimisation 0.0018 and 0.0053 Å.
- Numerical floor (frequencies of CH₄ translated by (1, 1, 1) Å): 3×10⁻¹¹ (S) and 0.03 cm⁻¹ (AIMNet2-NSE 0).

AIMNet2's Ewald summation does not run in double precision (its Warp kernels take float32 only); the periodic runs use
the calculator's own default for a periodic input, DSF Coulomb (cutoff 15 Å, α = 0.2), decided before any registered
run. Two probe jobs measured the cost of the 512- and 1728-molecule cells on seed 3; only their timings and memory
were read. AIMNet2-NSE 0: 15 s and 1.5 GB for the 512-molecule cell's five structures, 27 s and 2.9 GB for the
1728-molecule cell's. MACE-POLAR-1 L: 166 s and 95 GB for the 512-molecule cell; the 1728-molecule cell ran out of
memory at 200 GB (Slurm 11415175; its k-space features grow with atoms times k-vectors, so about 1 TB). Hence the
largest supercell is (3,3,3) for AIMNet2-NSE and (2,2,2) for MACE-POLAR-1 (Sec. 2), decided here, before any
registered run.

## 1. Why

- **Condensed phase.** Proposition 1: a model that shares the total charge and spin with weights normalised over the
  whole structure gives each fragment a share that depends on every other fragment. In a periodic simulation the
  structure is the cell, so a radical's share, and with it every local quantity around it, should depend on how many
  molecules the cell holds, however far away they are. Exact physics does not: once the radical's periodic images are
  beyond the reach of its spin density, enlarging the cell changes nothing but the images' weak electrostatics.
- **Forces.** The residual depends on each fragment's weights, and these depend on the fragment's geometry. So a
  distant fragment should change a molecule's potential energy surface: the forces at its minimum, its geometry and
  its vibrational frequencies. These are what molecular dynamics and spectroscopy use.

## 2. What runs (`baselines/mace/preprint_condensed.py`, `run_preprint_condensed.sh`)

**Models.** MACE-POLAR-1 S, M and L as released (documented loader, float64; `pbc_handling="auto"`, which uses its
k-space sums when the cell is periodic); AIMNet2-NSE members 0–3, each read on its own (float64; periodic cells with
DSF Coulomb, Sec. 0; open structures with the all-pairs Coulomb, as in `preprint/aimnet2_tests.py`).

**C. Condensed phase, periodic.**
- Liquid water: the last frame (41 ps) of job E4's MB-pol molecular dynamics of 64 rigid molecules in a 12.43 Å cubic
  cell at 300 K (`data/e4/traj_n64_s{0,1}.npz`), seeds 0 and 1.
- Supercells (1,1,1), (2,1,1), (2,2,1), (2,2,2) and (3,3,3) of that cell: 64, 128, 256, 512 and 1728 molecules. The
  radical or solute sits in the first image only; every other image holds the cell's 64 waters. Total charge 0; the
  whole supercell a doublet.
- **C1, OH in water.** The water whose O is nearest the cell's centre loses its second H (an OH radical with the
  rigid model's 0.9572 Å bond). Quantities: the spin on OH, s_R, and its charge; the shift of the O–H bond
  dissociation energy, δBDE(n) = [E_rad(n) − E_pure(n)] − [E_rad(1) − E_pure(1)], with E_pure the same supercell
  without the radical (the H atom's energy cancels).
- **C2, R1 in water.** Images 0, 5 and 8 of the spectator test's R1 path (CH₄ + OH → CH₃ + H₂O, the reactant
  complex, the highest image in all seven models, and the product complex; `results/preprint/spectator/paths.npz`),
  translated so that C sits on that same O; every water with an atom within 2.5 Å (minimum image) of a solute atom of
  any of the three images is removed (13 waters in seed 0, 10 in seed 1). Quantities: the shifts of the reaction
  energy and barrier against (1,1,1), δΔE(n) and δΔE‡(n), and the spin on the solute in images 0 and 8.
- **C3, a numerical check.** E_pure(n) divided by the number of images equals E_pure(1): a periodic model on identical
  images must give this, so it checks the periodic electrostatics' implementation in each model.
- The geometries are fixed (frozen solvent, the vacuum path): each model is compared with itself, as in every test.
- **Exact behaviour.** The radical's nearest periodic images are 12.43 Å away in every supercell, beyond the reach of
  its spin density, so s_R changes by far less than 0.01. The only physical change of an energy from (1,1,1) to a
  larger supercell is that the solute's images, at 12.4 Å and beyond, are replaced by water: for solute dipoles of 2 to
  3 D and their change along the path, a dipole estimate of this is at most about 0.3 kcal/mol; the band is 0.5.
- The readings compare the largest supercell with (1,1,1): (3,3,3), 1728 molecules, for AIMNet2-NSE; (2,2,2), 512
  molecules, for MACE-POLAR-1, whose (3,3,3) does not fit in the nodes' memory (Sec. 0). AIMNet2-NSE's (2,2,2) values
  are reported beside them.

**V. Structure and vibrations at a distance.**
- Molecules B: H₂O, NH₃ and HF (G2 geometries), each optimised alone with the model (BFGS, largest force
  10⁻⁴ eV/Å). Spectators: the doublets H, F, Cl, OH and CH₃ (the spectator test's geometries; the whole structure a
  doublet) and H₂O (G2; a singlet), with the spectator's first atom at 25 or 10⁴ Å from B's first atom along
  (1, 1, 1)/√3.
- Quantities, at B's own minimum G₀ with the spectator present: the spurious force, F_B(B + X) − F_B(B) on each atom
  of B (its largest norm); B's harmonic frequencies (central differences of the forces, step 0.005 Å, B's atoms only,
  translations and rotations projected out) and their largest change; then B re-optimised with the spectator fixed:
  the largest change of a bond length and of an angle.
- **Proposition 1's prediction (MACE-POLAR-1, radical spectators, 10⁴ Å).** Each fragment alone given its pair share
  at every sharing step (`preprint_prop1.py`, through `preprint_spectator.Backend.prop1`), predicting the residual;
  central differences of the predicted and of the measured residual (step 0.001 Å) give the predicted and measured
  spurious force.
- **Exact behaviour.** A spectator at 10⁴ Å changes nothing. At 25 Å, the field of a spectator dipole of at most 2 D,
  2μ/d³, gives forces below 3×10⁻⁴ eV/Å on B's atoms and frequency shifts far below 0.1 cm⁻¹.
- **Numerical floor.** B's frequencies at G₀ translated by (1, 1, 1) Å against those at G₀ (reported).

## 3. Criteria (fixed now)

| quantity | separates (exact within) | matters |
|---|---|---|
| s_R, spin on a radical (C1) | change ≤ 0.01 | change ≥ 0.1 |
| δBDE (C1), δΔE and δΔE‡ (C2) | ≤ 0.5 kcal/mol | ≥ 1 kcal/mol |
| replication (C3) | ≤ 10⁻³ kcal/mol per image | — |
| spurious force (V) | ≤ 10⁻³ eV/Å | ≥ 0.05 eV/Å (about 1 kcal/mol/Å) |
| frequency shift (V) | ≤ 1 cm⁻¹ | ≥ 10 cm⁻¹ |
| bond length, angle (V) | ≤ 10⁻⁴ Å, ≤ 0.01° | ≥ 0.005 Å, ≥ 0.5° |

- Proposition 1's prediction counts as reproducing the spurious force if, for each model, the rms difference between
  the predicted and measured forces (every atom and component, the three molecules, the five radicals, 10⁴ Å) is at
  most 1 % of the rms measured force, or at most 10⁻⁴ eV/Å.

## 4. Predictions (written after Sec. 0)

- **C1a.** In every model, s_R changes by more than 0.01 between (1,1,1) and the largest supercell, in both seeds
  (about 75 %). In at least one model of each family it changes by 0.1 or more (about 60 %).
- **C1b.** In every model, |δBDE| exceeds 0.5 kcal/mol at the largest supercell, in both seeds (about 70 %); it reaches
  1 kcal/mol in at least one model of each family (about 65 %).
- **C2.** In every model, the larger of |δΔE| and |δΔE‡| exceeds 0.5 kcal/mol at the largest supercell, in both seeds
  (about 65 %); it reaches 1 kcal/mol in at least one model of each family (about 60 %).
- **C3.** The replication check holds in every model (about 85 %). Where it fails, that model's C readings are
  reported and flagged.
- **V1.** In every model and for each of the three molecules, the largest spurious force over the five radical
  spectators at 10⁴ Å exceeds 10⁻³ eV/Å (about 85 %).
- **V2.** In every model and for each molecule, some radical at 10⁴ Å shifts some frequency by more than 1 cm⁻¹
  (about 80 %).
- **V3.** In each family, at least one model has a combination with a spurious force of 0.05 eV/Å or more, or a
  frequency shift of 10 cm⁻¹ or more (about 85 %).
- **V4.** Proposition 1's prediction reproduces the spurious force in S, M and L (about 85 %).
- **No prediction** for the sign of any shift, whether the shifts grow or level off with the cell, the spin on the
  radical in the 64-molecule cell itself, the spectator H₂O, the values at 25 Å, or the geometry changes' size.

## 5. Not changed after the run

The frames, the radical's site, the clash radius, the supercells, the molecules, spectators and distances, the models
and every threshold. Every combination is reported, including those that separate. Anything added after the first
results (more frames, molecular dynamics, a (4,4,4) supercell, other models, other molecules) is labelled
exploratory.
