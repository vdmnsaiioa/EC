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

## 6. Next

1. The PySCF timing job (Niflheim), then the full revPBE0 set; its D3 (`flex_monomer.py d3`, env d3) and fit.
2. v0.0.52 (Phase A): the periodic near-response term, slabs with the dipole correction, the field.
3. The flexible site model in the harness: charges and the M-site from `MonomerSurfaces` inside the energy (so the
   charge-flux forces come by autodiff), E0 made intermolecular, the read-out's order-zero alpha from the surface, and
   the rigid-limit regression test.
4. Flexible MB-pol sampling (MBX under i-PI) and the rehearsal's training against flexible MB-pol cells.
