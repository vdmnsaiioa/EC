# Phase B: flexible water (started 9 Dec 2026)

The design is the note "Phase B design: flexible water" (Claude Doc, 7 Dec; project copy `claude/phase-b-design.md`).
Vadic, 9 Dec: start the branch while A1's labels run, with the design note's recommended choices; the parts that do
not touch v0.0.52 first, then v0.0.52 (Phase A's periodic near-response, slabs and field), then join the two;
rehearse the whole pipeline against MB-pol before any DFT monomer data; prepare the PySCF timing job.

## 1. The design in one paragraph

A molecule flexes only through its own internal coordinates (r1, r2, theta), and every long-range quantity stays a
function of one molecule alone. The pins become three surfaces of the isolated monomer, fitted to the reference and
frozen: its energy E1, its charges, and its polarisability. E0 is made strictly intermolecular (each molecule's E0
alone subtracted), and the model's D3 keeps intermolecular pairs only, the monomer's own D3 going into E1's target.
The response, its range separation and job 20's calibration carry over.

## 2. The choices (Vadic, 9 Dec: the design note's recommendations)

- **Fit form:** polynomials invariant under the H1 <-> H2 swap, in Morse variables of the two O-H lengths and in
  cos theta (all polynomials in s = y1 + y2, (y1 - y2)^2, c), times (y1 - y2) for the antisymmetric parts. Linear
  least squares; degrees chosen by validation on the last 20 % of the geometries.
- **M-site:** TTM's, at r_O + gamma/2 (r_H1 + r_H2 - 2 r_O), gamma fixed (MB-pol's 0.4267 in the rehearsal).
- **Charges:** on H1, H2 and M, none on O, q_M = -(q_H1 + q_H2). With two in-plane dipole components and two charges,
  the reference's dipole fixes the charges exactly at each geometry, so the charge fit is a fit of the dipole surface
  (the route of TTM2-F, Burnham and Xantheas, J. Chem. Phys. 116, 5115).
- **Polarisability:** the molecular tensor in the molecule's frame (bisector, in-plane perpendicular, normal): bb, pp,
  nn symmetric, bp antisymmetric.
- **i-PI** for path integrals (sampling with MBX under i-PI; dynamics with our model as a Python client); TRPMD and
  CMD both for the O-H stretch; job 20's calibration kept unless eps_inf fails; E1 from PySCF with a VASP check of its
  shape.

## 3. The geometry range (changed from the design note)

O-H 0.65-1.45 A and H-O-H 65-145 deg, not the note's 0.8-1.3 A and 85-130 deg. With quantum nuclei every bead of a
path-integral run carries the zero-point spread: about 0.07 A in O-H (stretch 3400-3700 cm^-1, reduced mass 0.95 amu)
and 9 deg in the angle (bend 1600 cm^-1, the G-matrix element of the rigid geometry). A 64-molecule cell of 32 beads
(4096 O-H, 2048 angles a frame) would put about 21 beads a frame below 0.8 A (a liquid's O-H about 0.985 A) and about
1 a frame below 75 deg; at 0.65 A and 65-145 deg it is about 0.01 a frame each. 4000 geometries, seed 20261209: 40 %
Gaussian about the expansion's centre (0.07 A, 9 deg), the rest uniform, r1 and r2 independent; random order, so a
prefix is a random subset. A structure outside the range is flagged by `MonomerSurfaces.in_range`, not extrapolated.

## 4. Step 1: the monomer surfaces

Code: `sseft/monomer.py` (the surfaces, their fits, the sampler, harmonic frequencies), `scripts/flex_monomer.py`
(geometries, MB-pol, PySCF, D3, fit), `tests/test_monomer.py`, `run_flex_monomer.sh`. Nothing existing changes; the
version stays 0.0.51 so that v0.0.52 remains Phase A's near-response release.

The tests: the swap symmetry, neutrality at every geometry, rotation and translation covariance of the dipole and of
alpha, exact recovery of a truth inside the basis (1e-10), a smooth truth outside it (Morse stretches, a coupled bend,
exponential charges: energy 1.8e-8 hartree rms, dipole 8e-6 e bohr, alpha 1.4e-4 bohr^3, harmonic frequencies to
0.01 cm^-1), forces and dipole derivatives against finite differences, charges recovered exactly from a site model's
dipole, and the fit script end to end.

### 4.1 The PySCF side (revPBE0 at A1's settings)

`pyscf_monomer` reuses job 19's `molecule`, `scf`, `dipole_au` and `polarisability` (finite fields of 1e-3 au) at A1's
settings (revPBE0 as "0.25*HF + 0.75*GGA_X_PBE_R, GGA_C_PBE", def2-QZVPPD, def2-universal-jkfit, grid 4), with
conv_tol 1e-11 (A1's 1e-9 is enough for energies; alpha's derivatives give Raman intensities). Checked here on the rigid
E4 monomer: dipole 0.3843 e A and alpha_iso 1.4298 A^3, A1's WP1 values to the digits printed. One flexible geometry:
51 s on 2 shared threads (SCF 7 s, alpha 44 s), 132 basis functions, 0.6 GB.

The timing job (`sbatch run_flex_monomer.sh`, 12 cores as 4 processes of 3 threads, 8 GB, 1 h): the first 20
geometries and the rigid monomer; `python scripts/flex_monomer.py timing` reads it and projects the full set. Its
result sets the full run's time (`FIRST=4000 sbatch --time=... run_flex_monomer.sh`). CPU only.

### 4.2 The MB-pol rehearsal

MB-pol is flexible: its monomer is the Partridge-Schwenke surface, its charges TTM4-F's from the Partridge-Schwenke
dipole surface on H1, H2 and M. `flex_monomer.py mbpol` reads, at each geometry, MBX's monomer energy (1-body
polynomial on), its four sites and charges, the M-site's gamma, the dipole (permanent plus induced) and alpha (MBX's
external-field response). The fit then has a known answer: the charges recovered from MB-pol's dipole must be MB-pol's
own, and the fitted surfaces must reproduce MB-pol's monomer.

Results: section 5.

## 5. Readings

### 5.1 The MB-pol rehearsal (9 Dec, in the cloud session; MBX v1.4.0, its check passed)

The 4000 geometries (`results/flex/geometries.npz`, committed so that every reference sees the same set) labelled by
MB-pol in 31 s; fitted with degrees chosen on the last 800 (`results/flex/fit_mbpol.json` and `_report.json`):

| surface | degrees tried | chosen | validation rms | validation max |
| --- | --- | --- | --- | --- |
| E1 | 6, 8, 10, 12 | 12 | 3.1e-4 kcal/mol | 1.4e-3 kcal/mol |
| dipole | 4, 6, 8, 10 | 10 | 2.6e-6 D | 1.9e-5 D |
| alpha | 3, 4, 5, 6, 8 | 8 | 1.6e-3 A^3 (0.1 %) | 1.3e-2 A^3 |

- **The charges.** MB-pol's M-site sits at gamma = 0.426706882 at every geometry (spread 3e-16), on the bisector to
  2e-16 A; an isolated molecule's induced dipoles are exactly zero. The charges recovered from MB-pol's dipole are
  MB-pol's own to 1e-15 e: the construction the flexible model uses is the one MB-pol's charges satisfy. The fitted
  charges match MB-pol's to 1.2e-6 e rms on the validation set.
- **The vibrations.** The fit's minimum is r = 0.95784 A, 104.509 deg (MB-pol's, by BFGS on MBX: 0.95784 A,
  104.508 deg). Harmonic frequencies 1648.86, 3832.56, 3944.20 cm^-1 against MB-pol's own by central differences of
  MBX's gradient, 1649.07, 3832.76, 3944.32: within 0.2 cm^-1.
- **Where the errors sit.** By energy above the minimum: 0-5 kcal/mol, E1 rms 1.7e-4 kcal/mol and alpha's largest
  error 0.038 bohr^3 (0.4 %); above 50 kcal/mol (a third of the uniform set: both bonds near 1.4 A), E1 rms
  1.5e-3 kcal/mol and alpha's largest 0.44 bohr^3 (5 %), at the range's corners. alpha (Thole-coupled atomic
  polarisabilities in MB-pol) is the hardest surface; its frame form leaves out 1.7e-3 bohr^3, MBX's induced-dipole
  tolerance.
- **For the DFT run.** A third of the uniform set lies above 50 kcal/mol, where nothing at 300 K goes. If the timing
  job makes 4000 PySCF geometries costly, the first 2000 (a random half) are enough for degree 12 (252 coefficients).

### 5.2 The revPBE0 read (9 Dec, on Niflheim; PySCF 2.15.1, simple-dftd3 1.7.0)

**The labels:** all 4000 geometries, none failed, by `run_flex_monomer.sh` (11430012, `FIRST=4000`, 40.2 s a geometry on
3 threads). A second full run, 11430010, worked through the same files and timed out at 9 h; every file loads. Its check
on the rigid E4 monomer: 0.3843 e A (-0.009 %) and alpha_iso 1.4298 A^3 (+0.003 %), A1's WP1 values. `run_flex_read.sh`
(11438342, test partition, 4 cores, 2 min) then wrote three files:
- `results/flex/pyscf.npz`, from `collect`;
- `results/flex/pyscf_d3.npz`, the monomer's own D3 in four variants;
- three fits, `results/flex/fit_revpbe0{,_d3zero,_d3bj}.json`, each with its `_report.json`.

**The three targets** (Vadic, 9 Dec: the damping is A2's choice, so all three are fitted side by side):
- revPBE0 alone;
- revPBE0 plus the monomer's own two-body D3 with zero damping. With D3, E1's target is section 1's.
- the same with Becke-Johnson damping.

**gamma = 0.40722,** A1's revPBE0 ESP-fitted M-site fraction (`results/e4_a1/pins.json`). revPBE0 has no sites of its
own, so the fit is not left at TTM's default. With gamma fixed, the dipole, E1 and alpha surfaces do not depend on it;
only the stored charges do.

**The fits,** with degrees chosen on the last 800. They pick the same degrees as the rehearsal: E1 12, dipole 10,
alpha 8, each the highest tried, so the validation still falls at the top of every range.

| surface | target | validation rms | validation max |
| --- | --- | --- | --- |
| E1 | revPBE0 | 2.7e-5 kcal/mol | 2.1e-4 kcal/mol |
| E1 | + D3 (zero) | 3.6e-4 kcal/mol | 1.4e-3 kcal/mol |
| E1 | + D3 (BJ) | 1.4e-3 kcal/mol | 5.3e-3 kcal/mol |
| dipole | all three | 4.9e-6 D | 5.4e-5 D |
| alpha | all three | 4.8e-5 A^3 (0.003 %) | 4.9e-4 A^3 |

- **The validation is optimistic by about tenfold (checked 9 Dec, the planning session).** The last 800 geometries
  happen to miss most of the high-energy corners (up to 235 kcal/mol above the minimum). Holding out the first 800
  instead gives E1 (revPBE0) 2.4e-4 kcal/mol rms and 4.8e-3 max; the fit on all 4000 has 7.8e-5 rms on them. All under
  0.01 kcal/mol, so nothing changes physically.
- **D3 makes E1 harder to fit.** The monomer's own D3 spans -6.9e-4 to -2.3e-7 hartree (zero damping) and -1.64e-3
  to -8.6e-4 hartree (BJ) over the set. It raises E1's validation rms 13-fold (zero) and 54-fold (BJ). BJ's largest
  error is 3.9 times the MB-pol rehearsal's.
- **alpha** is far smoother than MB-pol's (Thole-coupled atomic polarisabilities): rms 35 times smaller. The part
  outside the frame form, which the molecular plane's symmetry makes zero, is at most 2.1e-3 bohr^3 (0.02 %): the
  finite-field noise.

**The minimum and the harmonic frequencies,** with the MB-pol rehearsal's fit beside them:

| fit | r (A) | theta (deg) | bend, sym., antisym. stretch (cm^-1) | dipole (D) | alpha_iso (A^3) |
| --- | --- | --- | --- | --- | --- |
| revPBE0 | 0.95776 | 104.734 | 1643.47, 3862.39, 3966.62 | 1.8428 | 1.4312 |
| + D3 (zero) | 0.95778 | 104.750 | 1642.80, 3861.24, 3965.97 | 1.8426 | 1.4313 |
| + D3 (BJ) | 0.95776 | 104.731 | 1643.55, 3860.54, 3964.27 | 1.8428 | 1.4312 |
| MB-pol | 0.95784 | 104.509 | 1648.86, 3832.56, 3944.20 | 1.8643 | 1.4072 |

- **Against MB-pol** (whose monomer is the Partridge-Schwenke surface): revPBE0's stretches are 30 and 22 cm^-1
  higher, its bend 5 cm^-1 lower, its angle 0.23 deg wider.
- **D3's effect** is at most 2.4 cm^-1 on a frequency, 2e-5 A on r and 0.02 deg on the angle.
- **The charges.** At E4's rigid geometry, all three fits give q_H = 0.5532 e from the dipole, A1's ESP-fitted pin to
  four digits. The MB-pol fit gives 0.5776 there, against its pin's 0.5777.

## 6. Next

1. Done (section 5.2): the full revPBE0 set, its D3 and the three fits.
2. v0.0.52 (Phase A): the periodic near-response term, slabs with the dipole correction, the field.
3. The flexible site model in the harness: charges and the M-site from `MonomerSurfaces` inside the energy (so the
   charge-flux forces come by autodiff), E0 made intermolecular, the read-out's order-zero alpha from the surface, and
   the rigid-limit regression test.
4. Flexible MB-pol sampling (MBX under i-PI) and the rehearsal's training against flexible MB-pol cells.

### Step 3: the flexible site model in the harness (10 Dec; model.py, periodic.py unchanged)

**Built.** `sseft/flexible.py` sits on top of the model. At every call it computes the site model's charges from
`MonomerSurfaces`, inside the JAX function of the positions: `pin_q_site` (O 0, H1, H2) and `vs_q` (M), on whole
molecules (`periodic.make_whole` in a cell). It then calls `model.energy_single` with them, so the charge-flux forces
come by autodiff. `pin_flexible_site_model` lays out the batch as `pin_rigid_site_model` does, with the M-site at the
surface's gamma and the charges at the structure's own geometry. The API:
- `flexible_energy_forces`: the interaction energy and its forces;
- `total_energy`, `total_energy_forces` (`absolute=True` adds n e_ref);
- `energy_forces`: the batched version;
- `flexible_labels`;
- `check_batch`.

**E1 and the interaction.** `energy_single` subtracts every molecule alone, at its own geometry and with its own
charges. Everything intramolecular cancels: E_0's site energies, the molecule's own sites' band, its own response.
So E_0 is intermolecular with no change to the model, and E1 is added outside: total = interaction + sum E1.
`flexible_labels` does the inverse, E_total - sum [E1(geometry) + e0]. e0 is the fit's e_ref when the totals come from
the fit's own reference. For another code it comes from that code's monomer at one geometry (`monomer=(E, pos)`); for
VASP's cells this is A1's convention, with E1's shape taken from the PySCF fit.

**Tests** (`tests/test_flexible.py`, 8 tests, 7 min on 2 shared cores). The rung is a frozen M_16C2pm_us with
job 20's range-separated response, r_cut 3 A, E_0 at a 1e-3 hartree scale.
- *Rigid limit.* Constant charges give the rigid model's energy and forces exactly.
- *Forces.* They agree with finite differences. Forces with the charges held fixed are off by more than 1000 times
  that error. The flux term carries no net force or torque on any molecule.
- *Isolated molecule.* The interaction is 0 and there are no forces, while the model's own energy of the molecule
  changes by more than 1e-3 hartree between two geometries. The total is E1 + e_ref. A pair of molecules 1000 bohr
  apart gives an interaction and forces below 1e-8.
- *Invariance.* Rotation, translation and the H1/H2 swap.
- *Padded batches.* A batch with padding atoms and padding fragments matches the separate structures.
- *Labels.* They return the model's own interaction, including with another code's zero and with wrapped molecules;
  a molecule outside the fit's range is refused.
- *Cell.* 3 molecules in 6.5 A: equal to the rigid path with the charges pinned, and to finite differences; unchanged
  when a molecule is split across a face or the cell is translated; a 2x1x1 supercell gives twice the energy.

**The VASP check of E1's shape** (`flex_monomer.py vasp-inputs`, `run_flex_vasp_check.sh`, then `vasp-read`; not run).
- *Geometries.* The fit's minimum, plus the 30 geometries of the fixed set nearest a grid: r in {0.86, 0.94, 1.02,
  1.10} A with r1 <= r2, theta in {90, 105, 120} deg. Each lies within 0.51 bead spreads (0.07 A, 9 deg) of its grid
  point. E1 is 0.3-24 kcal/mol above the minimum (median 11).
- *Settings.* A1's: revPBE0, O_h and H_h, 1000 eV, PRECFOCK Normal, ALGO Normal, Gamma only, a 20 A box with the
  dipole correction, EDIFF 1e-7.
- *Cost.* 31 x 0.17 h (A0's hard monomer) = 5.3 h on 12 ranks; asked 7 h and 80 GB on xeon24el9.
- *Read.* `vasp-read` gives VASP minus the fit, both relative to the minimum's calculation: rms, max, mean and the
  slope, plus the fit's own error against PySCF at the same points.
- *Band.* None is fixed yet; it should be set before the read.

**Remaining.**
1. *The read-out's order-zero alpha from the surface.* The response's order-0 polarisabilities still come from the
   species (bf_species) and job 20's calibration. alpha(r1, r2, theta) has to enter the read-out. That needs model.py,
   for example a per-molecule pin that the order-0 sector reads. The dispersion pins are still the rigid ones: atomic,
   with no dependence on geometry.
2. *The flexible training data.*
   - Flexible MB-pol cells (MBX under i-PI), labelled with `flexible_labels` against `fit_mbpol.json`.
   - A training loop on `flexible.energy_forces`: `train.py` calls `model.energy_forces`.
   - e4_water's `response_constants` precomputes the read-out's forces with the pins fixed, so it would miss the
     flux.
   - E1's D3 variant must match the D3 in the labels.
3. *The MD.* An i-PI client on `total_energy_forces`, with `in_range` monitored: the energy itself extrapolates
   without a flag. Then TRPMD and CMD.

## 7. Step 4: the training structures and their labels (17 Dec)

**The decision (Vadic, 17 Dec).** Phase B is pushed ahead of the rest of the GPU week. The design's sampler (flexible
MB-pol under i-PI, section 2) is replaced by one that runs today: ring-polymer MD of q-TIP4P/F in OpenMM. As for the
ions, the sampler only chooses which geometries are labelled; the labels are revPBE0's at A1's settings. q-TIP4P/F
was made for path integrals (Habershon, Markland and Manolopoulos, J. Chem. Phys. 131, 024501 (2009)), so its beads
carry a realistic zero-point spread of the O-H lengths and the angle, the spread section 3 widened the surfaces for.

**The code** (`scripts/flex_data.py`, `run_flex_sample.sh`, `run_flex_label.sh`, `tests/test_flex_data.py`):

- `sample`: q-TIP4P/F built as an OpenMM System (quartic O-H, harmonic bend, TIP4P/2005's LJ, charges and M-site,
  nothing within a molecule, PME), checked against a hand sum to 1e-3 kcal/mol. `RPMDIntegrator`, 32 beads, PILE,
  300 K, 0.5 fs, at 0.997 g/cm^3; reciprocal space contracted to the centroid. Classical start (minimised, 5 ps), 10 ps
  of RPMD, then every bead's O, H, H every 0.5 ps. Checkpointed; a task sent again continues. Seeds from 100 are kept
  for Phase B's test sets and refused without `--test`.
- `cut`: from the two 256-molecule runs, the clusters (one bead of one frame each); from the two 64-molecule runs, 210
  cells at least 2 ps apart. Every molecule inside the surfaces' range (`fit_revpbe0.json`), or the structure is drawn
  again; the count of those is recorded.

| set | structures | labels |
| --- | --- | --- |
| train | 2-6 molecules, 400 a size, half compact, half sparse (within 9 A): job 18's design, flexible | E, F, mu |
| large | 12 and 16 molecules, compact, 400 a size | E, F, mu |
| calibration | 60 compact clusters of 3-6 molecules | E, F, mu, alpha |
| calibration_large | 20 compact clusters of 16 | E, F, mu, alpha |
| cells | 210 cells of 64 molecules | VASP, as A1's (next) |

- `refs`, `label`: job 19's labeller (`e4_ions.label`) on gpu4pyscf, 10 shards, the largest first, each cluster saved
  as it finishes; `refs` labels the surfaces' minimum on the same backend, the e0 of `flexible_labels`.
- `assemble`: `results/flex_data/labels_a1.npz`, with the totals and the interaction labels
  E_int = E - sum_m [E1(m) + e0] and F_int = F + grad sum_m E1(m) (fit_revpbe0, no D3), and beside them the
  intermolecular two-body D3, zero and BJ: the cluster's less each molecule's at its own geometry.

- `cell-inputs K`, `cell-parse K` (`run_flex_cells.sh`): A1's VASP recipe on flexible cell K (revPBE, then revPBE0
  from its wavefunctions, the hard PAW sets at 1000 eV, Gamma, LCALCPOL as WP6 decided), parsed with A1's parser into
  `results/flex_data/cells/cell_K.npz`. The run directories are not committed (POTCARs).

**The smoke (17 Dec, 2 shared cores):** 64 molecules, 32 beads, 1 ps of RPMD then 2 ps sampled. O-H 0.979 A mean (sd
0.071, range 0.72-1.39); the angle 104.7 degrees (sd 9.0, range 71-138). None of the 16,384 bead molecules lies outside
the surfaces' range. About 32 RPMD steps a second on the 2 cores; the 64-molecule run (250 ps) is a few hours on 24
cores, the 256-molecule run (100 ps) several.

**Cost.** The clusters are about 45 GPU-h on the 3090s (s004's probe: 6 molecules 8-25 s, 16 molecules 177 s). The
cells are VASP on CPU, A1's 2.6 h a cell: about 550 node-h, the long pole.

**What a model trained on these can be checked against without new labels:** WP5's Born charges atom by atom (not
only the torques), T3a's liquid epsilon_inf, T5 and T5''s field runs, and A1's rigid cells (rigid geometries lie inside
the surfaces' range).

## 8. Step 5: the first training (18 Dec)

Vadic, 18 Dec: the training data are finalized (the clusters labelled and assembled, the 210 cells through VASP); our
flexible recipe and the MACE family are trained on them, ours warm-started.

**Ours** (`scripts/flex_train.py`, `configs/flex_train.yaml`, `run_flex_train.sh`). The recipe that passed T5'
(`adam30kew1w3`, `ours_born`), made flexible:

- the same rung, pins and D3 pins; every water's H1, H2 and M charges the revPBE0 surfaces' at its own geometry, the
  charge flux in the forces (`sseft.flexible`);
- the read-out held: the Born step's, as the rigid run holds it. E_0 never sees the field, so the field's response is
  the pins' and the read-out's, and T5''s 0.031 carries over at the rigid geometry;
- E_0 warm-started from the rigid run's seed 0 (Vadic, 18 Dec), then 10,000 Adam steps at 1e-3 and the L-BFGS
  polish under A3's stopping rule, seeds 0-2;
- `sseft.train.fit_mixed` gained `surfaces=` (flexible interaction energies and forces), `params_init=` (the warm
  start) and a force mode per group.

**The labels.** Clusters: PySCF's E_int and F_int (`flex_data.py assemble`) plus the intermolecular two-body D3
(`flex_data.py d3`). Cells: VASP's totals made the same way, e0 from A1's VASP monomer and E1's shape from the PySCF fit
(`flexible_labels`' monomer=), plus the periodic intermolecular D3.

**One caveat, and the setting it sets.** A cell's interaction forces are VASP's plus the PySCF fit's grad E1, so any
difference between the two codes' E1 shapes lands in the cells' intramolecular forces (and, summed over 64 molecules,
in their energies). A molecule's net force and torque are free of it. So the cells train on their rigid-body terms
for now (`forces: [atomic, rigid]`) while the clusters train on every atomic force. `run_flex_vasp_check.sh` (31
geometries, about 5 h on CPU, inputs ready since 10 Dec) measures the difference; if it is small, the cells go to
atomic forces.

**The MACE family** (`flex_train.py export-mace`, `run_flex_mace.sh`): MACE, MACE-LES and PolarMACE, seeds 0-2, A3's
settings, on the same structures as totals (relative to the monomer at the fit's minimum, E0s zero) with the dipoles.
Their clusters' intramolecular part is PySCF's and their cells' VASP's, as in A3.

**The scores** (`flex_train.py score`, `baselines/mace/lc_score.py`, `flex_train.py report`): the validation tenth,
clusters and cells apart, e4_a3_bulk's measures on totals (sum E1 cancels): energy per molecule, atomic forces,
molecular net force and torque. Beside ours, the rigid recipe's parameters on the flexible model before this training
(`scores/warm_start.json`).

**Not yet in it:** alpha's dependence on the geometry (the read-out's order-zero alpha stays the species'), a read-out
matched on flexible probes, and the flexible MD.

## 9. The test structures (18 Dec)

Vadic, 18 Dec: prepare Phase B's test structures. Positions only: no test label exists before Phase B's registration
(`notes/phaseb-registration.md`, B2a, drafted 19 Dec), and the code refuses every test label until that note says
"Registered <date>" in a commit (`e4_a3.registration`'s rule: `flex_data.py label --test`, `assemble --test`,
`d3 --test`, `cell-inputs --test`, `eps-inputs`).

**Where they come from.** The sampler's test seeds, 100 and 101, as the training's (q-TIP4P/F, 32 beads, 300 K, a
256-molecule and a 64-molecule box each): `FLEX_TEST=1 sbatch run_flex_sample.sh`, then `flex_data.py cut-test`. The
training never reads those runs (seeds below 100 only), and the test sets never read the training's.

| set | structures | labels (after the registration) | cost |
| --- | --- | --- | --- |
| test_6, test_16, test_32 | 16 compact clusters of each size, each from its own frame | E, F, mu; alpha for all of 6 and 16 and the first 8 of 32 (A2a's T2 and T8) | about 22 GPU-h on gpu4pyscf; the 32s may want an A100 (A2a's D4) |
| test_pairs, test_singles | 8 pairs of compact 8-molecule clusters, B turned at random, at 12, 20 and 30 A between the closest atoms, and their 16 singles (B's at its pair place, translated only) | E, mu (A2a's T1, job 17's 8 + 8) | about 1.5 GPU-h |
| test_cells | 30 cells of 64 at least 2 ps apart | VASP E, F (A1's recipe, `FLEX_TEST=1 run_flex_cells.sh`): T3b's flexible version, every atomic force | about 80 h of 12 cores |
| the first 10 test cells | LCALCEPS (`run_flex_eps.sh`, A1's WP5 run) | epsilon_inf and every atom's Born charges: T3a, and T5's field forces as Z*.E (T5's dry run: within 1 % of a field run) for every atom, not only the torques | about 100-160 h of 12 cores |

Every molecule of every structure lies inside the surfaces' range, or the structure is drawn again (the count is
recorded).

**What the registration has to fix, before any of these labels:** the readings and bands (flexible T2, T1, T3a, T3b with
atomic forces, the field's atomic forces from Z*), the predictions per arm (ours flexible, the MACE family, the
rigid recipe as the control), whether the cells' atomic forces are read given the VASP-PySCF E1 shape question
(`run_flex_vasp_check.sh`), and the MD observables against experiment (IR, epsilon_s from both boundaries, g_OO,
density at NPT), with their protocols. The Born charges' parser comes with it.

## 10. B2a's readings' code (19 Dec)

`scripts/phaseb_read.py`, committed before any `assemble --test` (the registration's §8 order). It implements
`notes/phaseb-registration.md` §5 as written; nothing in it was settled by looking at a test label.

- `predict --arm ours|rigid --seed S` (`run_phaseb_predict.sh`, GPU): our arms on every test structure, model-only;
  `baselines/mace/phaseb_read.py` (`run_phaseb_mace.sh`, env mace-polar) does the MACE family. Both can run as soon
  as an arm is trained, before the labels are in.
- `truth` (login node, after `assemble --test`, `d3 --test`, `cell-parse --test` and the LCALCEPS runs): the
  clusters' interaction labels with D3, the cells' (`flex_train.cell_labels` on `test_cells/`), ε∞ and the Born
  charges (`e4_a1.parse_run`, `e4_a2.born_charges`, the field's index first), and every structure's sum of E1, which
  the MACE arms' totals are read less.
- `read`: every arm and seed found, against §5's bands and §6's predictions, into `results/phaseb_read/readings.json`
  and `report.txt`, with T7's seed spreads, the top-up flags (A2a's 2 SE rule) and ours' seed check (1e-6).
- `tests/test_phaseb_read.py`: a small flexible model read against a truth made of its own predictions reads zero
  and passes everything; an arm without a response fails T2, T3a, T5a and T5b qualitatively; the Born charges'
  index order; T0's construction.

## 11. alpha(geometry): the arm ours_alpha (19 Dec)

Vadic, 19 Dec: build alpha(geometry) while the test labels run, so it can be registered as an addendum before the
first reading. The registration's effect sizes (§7 there) say the surfaces' alpha_iso is 3.5 % above the rigid
geometry's on the beads (sd 7 %), and that d alpha / d r_OH (7.14 bohr² along the bond) in a liquid's local field would
add 0.14-0.29 e to H's Born charge along O-H.

- **What it is** (v0.0.55; `sseft.flexible.with_alpha_geometry`, `model.py`'s `C_add`). Each water's local
  polarisabilities get the correction δ(p) = [α_surf(p) − α_lone(p)] − [α_surf(p0) − α_lone(p0)], shared equally by
  its three atoms. α_lone is the read-out's own polarisability of the molecule alone (its atoms' order-0 tensors from
  its intramolecular pairs), p0 the rigid geometry in the molecule's frame. So a molecule's polarisability is the
  read-out's at the rigid geometry, its environment terms included, plus the surface's change with the geometry; the
  read-out's own intramolecular extrapolation (learned on rigid water only) is replaced.
- **What it keeps:** at the rigid geometry δ = 0 and the energy is the model's without it; the forces then differ
  only by δ's intramolecular derivatives (no net force, no torque). δ turns with the molecule. The read-out, the
  pins, the charges and the recipe are ours'.
- **What it adds to the forces:** d δ / dx. In a field, −E_ext · δ(x) · E_loc moves the atoms: the response's share
  of the liquid's Born charges, which the gas-phase charge flux alone does not give (T5b).
- **Training:** `configs/flex_train_alpha.yaml` is `configs/flex_train.yaml` with `model: {alpha_geometry: true}` and
  its own `out`; the same warm start, steps, weights and stopping rule, seeds 0-2:
  `FLEX_CONFIG=configs/flex_train_alpha.yaml sbatch run_flex_train.sh`. E₀ trains under it: the induction energy
  changes with δ.
- **Readings:** `phaseb_read.py predict --arm ours_alpha` (`run_phaseb_predict.sh` tasks 4-6).
- **The read-out's own alpha** (`flex_effect.py --readout`, Niflheim, training data): how much ours' read-out already
  moves a molecule's alpha with its geometry, against the surface. The registered predictions for ours assumed it
  does not.
- `tests/test_flex_alpha.py`: the rigid limit, a lone molecule's alpha following the surface's to 1e-8, rotation,
  forces against finite differences in a field, a cell, the training's loss.

## 12. After B2a's reading: the fixes (19 Dec)

B2a's reading (`results/phaseb_read/SUMMARY.md`) failed ours on T2, T3a, T5a and T5b. Vadic, 19 Dec: issue 1
(α's geometry) is ours_alpha, registered and training; build the fixes for the other three. All of this comes after
the reading, so it is exploratory on B2a's sets; the recipe that comes out of it (`configs/flex_train_v2.yaml`,
ours_v2) is read on B2a's sets as validation (Vadic, 19 Dec: no fresh test set for every patch; a test set comes
later, for the final model, if needed; the registration's addendum 3).

**Issue 2, T5b: the hydrogen-bond charge flux** (v0.0.56, `sseft.flexible.with_charge_flux`).
- **The diagnosis:** every Born-charge component is right except H's along its own O-H: VASP +0.78, set by its
  hydrogen bond, against ours' +0.19.
- **The term:** each H gets dq = (r_OH − R0)·Σ_k γ_k E∥^k, with the opposite charge on its own M site.
  - E∥ is the field along the O-H at the H from the other molecules' surface charges, each molecule weighted by a
    5-6 Å taper on its O's distance to the H, at the nearest image.
  - The charges are permanent, so the field acts on them through `field_on_permanent`: d(dq)/dx enters the Born
    charges, and the clamped-nuclei α is unchanged (T2 and T3a are untouched).
  - Each molecule stays neutral. dq vanishes at R0 and beyond the taper. It enters the electrostatics, so E₀
    retrains under it.
- **γ** (`scripts/flex_born.py fit-gamma`): E₀ never sees the field, so the field's forces are the surfaces', the
  read-out's and the flux's alone, and they are linear in γ. So γ is a least-squares fit, done before any training,
  of every atom's field forces against VASP's Z*·E.
  - The data: LCALCEPS on 20 training cells (`FLEX_TRAIN=1 run_flex_eps.sh`, `flex_data.eps_train_cells()`).
  - 15 cells are fitted and 5 held out (`default_rng(19122026)`).
- **Why not in C:** a stretch term in the read-out's C would also raise the clamped-nuclei α by 3-4 % on the beads
  (mean O-H 0.979 Å against R0's 0.957 Å) and undo ours_alpha's fix of T2 and T3a.

**Issue 3, T5a (0.116 against T5′'s 0.031).**
- `flex_born.py` reads the torques on the 5 held-out training cells with γ fitted.
- If they stay above about 0.05, the read-out gets T5′'s Born step again, on the flexible training cells' torques.
  It is not built yet, because the held-out torques decide whether it is needed.

**Issue 4, the cells' forces: VASP's E1 shape** (`flex_monomer.py vasp-fit`, `MonomerSurfaces.with_energy_delta`).
- **The diagnosis:** a constant O-H stretch force of 1.4e-3 hartree/bohr on the VASP cells and none on the PySCF
  clusters, about half of ours' cell force error.
- **The fit:** `run_flex_vasp_check.sh`'s 31 monomers give VASP's E1 less the PySCF fit's, a degree-2 polynomial in the
  fit's symmetric variables, fitted to their energies and forces and shifted to vanish at the rigid monomer.
  - So a cell's total is unchanged and only its split into Σ E1 and the interaction moves.
  - The MACE family's totals, and so their models, are unchanged.
- `flex_train.cell_surfaces` uses it for the cells' labels (`data.vasp_e1_delta`), and v2 trains the cells on every
  atomic force.

**Tests:** `tests/test_flex_flux.py`: the flux is neutral, zero at R0 and past the taper, the same at every image and
under rotation; forces match finite differences in a field; the field's forces are linear in γ; α is unchanged; the
fits recover a known γ and a known VASP shape; the training cells are a seeded draw.

## 13. The read-out's Born step on flexible cells, and ours_v3 (21 Dec)

The 20 Dec results (`results/flex_train/STATUS.md`):
- **ours_alpha** passed T0, T1, T2, T3a and T5a (registered).
- **The charge flux** took held-out T5b from 0.335 to 0.114, but T5a went from 0.073 to 0.082, above issue 3's
  0.05.
- **The γ curve:** one cell and one parameter are enough (γ₁ = 4.31 on all 15 cells); γ₂ is not determined by the
  data. From here the flux is linear only.

Vadic, 21 Dec: "build the born step now".

- **The step** (`scripts/flex_born.py born-step`, `run_flex_born_step.sh`, one 3090) is T5′'s Born step on the
  flexible training cells:
  - **What moves:** the read-out's output layers (3,729 numbers), refitted by L-BFGS-B from the held read-out.
  - **The Born term:** VASP's field torques and atomic field forces (Z*·E at 0.03 V/Å along x, y, z), each
    normalised by the truth's sum, weight 1e-3 each.
  - **The anchors:** the matching's own objective, as T5′'s (`e4_a3_bulk.born_setup`: A1's far probes and the 60
    calibration clusters).
  - **The model:** the flexible one, with α(geometry) and the charge flux; its field forces differentiate both.
  - **The split:** fit-gamma's, the same 15 fitted cells and 5 held out.
- **γ with it**, by block coordinate descent: round 0 refits the read-out at γ₁ = 4.31 (150 steps); then γ₁ is the
  closed-form fit of the atomic field forces at that read-out; round 1 refits the read-out at the new γ₁ (50 steps);
  then γ₁ once more.
- **Checks:** the Born term's gradient against a central finite difference on one cell, before any step (stops if
  above 1e-3). On the held-out cells every 5 steps: T5b.
- **Written:** `results/flex_born/born_step.json` (start, rounds, end: T5a, T5b, the within-molecule part, the Born
  charges, H along O-H, the anchors, the calibration's read, the far probes), `born_step.readout.pkl` and
  `gamma_born_step.json`.
- **ours_v3** (`configs/flex_train_v3.yaml`): ours_v2's recipe with that read-out and γ₁. E₀ is fine-tuned from
  ours_v2's same seed (`warm_start`, `flex_train.start_params`), with 3,000 Adam steps and then the L-BFGS rule.
  Read as validation (`run_phaseb_predict.sh` tasks 10-12, `read --tag v3`).
- **Targets on the held-out training cells:** T5a ≤ 0.05 and T5b ≤ 0.10.
  - The within-molecule part (0.13) is the flux's form, and the read-out may not move it.
  - If T5b stays at the band, the next lever is the flux's E∥: the induced dipoles' field too, or an angle factor.
- `tests/test_flex_born_step.py`: the Born term vanishes at the read-out that made the truth; its gradient matches a
  finite difference; γ's refit recovers a known γ; the training's start (`start_params`).

## 14. The energy-weight screen, and the headline's order (20 Dec)

Vadic, 20 Dec, after Park et al. (Nat. Commun., 19 Dec): "the headline"; one paper, the interface first. Exploratory,
seed 0 (Vadic, 20 Dec: new arms are screened on seed 0).

**The cells' energy offset.** On B2a's sets and on the training side's validation tenth, our flexible arms' cells come
out under-bound and the 32-molecule clusters over-bound. ours_v2 reads +0.055 kcal/mol per molecule on the test cells
(sd 0.017) and −0.035 on the 32s. The validation tenth reads +0.031 to +0.036 on cells and 0.001 to 0.004 on clusters.
MACE-LES reads +0.004. The cells' energy error is almost all this shift: without it 0.017 is left.

**The cause, from the training records** (the history's [step, total, energy term, force term]):

| run | energy weight | energy share of the loss | cells' mean offset (validation) |
| --- | --- | --- | --- |
| Phase A ew0p1 (rigid, 3,000 steps) | 0.1 | 0.04 % | +0.016 |
| Phase A ew1 (rigid, 3,000 steps) | 1 | 0.45 % | +0.001 |
| Phase A adam30kew1 | 1 | 0.78 % | −0.002 |
| ours_v2 (flexible, atomic forces) | 1 | 0.05 % | +0.035 |

- **The flexible fit's atomic forces made the force term about 10 × larger.** At weight 1 the energy is back at
  ew0p1's share, and the cells shift as ew0p1's did.
- **Forces cannot see a shift between bulk and clusters.**

**The screen:** `configs/flex_train_v3_ew10.yaml` is v3's recipe at energy weight 10, warm-started from v2, seed 0:

```
FLEX_CONFIG=configs/flex_train_v3_ew10.yaml sbatch --reservation=<name> --mem=24G --array=0 run_flex_train.sh
sbatch --reservation=<name> --array=15 run_phaseb_predict.sh       # arm ours_v3_ew10, once trained
python scripts/phaseb_read.py read --tag ew10
```

The report now prints each set's mean energy offset. The rule is set before the run:

- **Adopt ew10** if the cells' mean offset on the validation tenth falls below 0.01 kcal/mol per molecule, and the
  cells' and clusters' atomic force errors rise by at most 5 % over ours_v3 seed 0's.
- **Otherwise freeze ours_v3** and state the offset as a limit.

The field readings do not depend on E₀, so the frozen model's T0–T5b are v3_pre's either way.

**The order to the headline (one paper):**

*Superseded 21 Dec by `notes/programme-plan.md` §5.4: one paper on what energy and force labels determine in a model's
electrostatics, and when it transfers. Item 1 below carries over as is; item 2 runs only on an idle reserved GPU; item
3 stays, re-framed as that paper's decisive test; item 4 comes earlier, on seed 0; item 5 stays Phase C's.*

1. **Freeze the model:** ours_v3 s0, and the screen beside it.
2. **The speed bench on slabs** (`run_flex_speed.sh`, `speed_bench.py flex`): double and single precision on 256–4096
   molecule slabs, single's forces against double's (MD's rule), ns/day at 0.5 fs, the projection to 10⁴ atoms.
3. **B3, the interface against DFT** (`notes/phaseb-b3-registration.md`, DRAFT; `scripts/phaseb_interface.py`): the
   dry run, sampling and cut now; the registration once §11's list is done; then the labels.
4. **The MACELES-uiu arm:** after these, to be read on B2a's sets and on B3.
5. **Phase C:** the neat interface's SFG first, then a charged layer with counter-ions.

**The model in a slab** (`tests/test_flex_slab.py`): v3's parts (the flexible charges, α(geometry), the charge flux, the
response switched on) under the
slab's boundary condition give forces that match finite differences under a normal field. The field forces are
exactly linear in the field, so ±E differences have no quadratic part. Moving the slab along its normal, or wrapping
it in the plane, changes nothing.
