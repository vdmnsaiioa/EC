# Phase A, A1: the planning session's code

The runbook's A1 (`notes/e4-a1-runbook.md`) has two halves: the training labels (the Niflheim session, WP1-WP7) and
the model's code (the planning session, delivered as patches). The code was listed as one release, v0.0.52: the
periodic near-response term, slabs with the dipole correction and the field, ion pins, the charged slab. It comes in
three, in the order A3 needs them.

| release | what | needed for | status |
| --- | --- | --- | --- |
| v0.0.52 | the range-separated response (job 20's form) in periodic cells | training on A1's 210 cells | 9 Dec |
| v0.0.53 | slabs: the dipole correction and a uniform field along the normal | T4's slabs, the field tests | 10 Dec |
| v0.0.54 | D3's C6 and C8 as the pins; one model trained on clusters and cells together; L-BFGS's stopping rule | A3's training | 13 Dec |
| v0.0.55 | ion pins; the charged slab (A2b's "v0.0.54") | T6, the charged-slab test | after A2b's decisions |

## v0.0.52 (9 Dec): the near term in a cell

`model._near_response` took the read-out's response to the near sources alone (job 20: the other molecules within
5-6 A, each weighted whole by the product of its sites' tapers) only in open structures. In a cell it now takes every
other fragment whole at its image nearest the atom (`periodic.near_sources_pbc`, the minimum image of the fragment's
first atom, as E_0's field term does in a cell, `periodic.local_field_pbc`), the field tensors of that per-atom source
set (`bandfields.band_field_tensors_from` with sources (N, S, 3)), and the induced dipoles' coupling through the dipole
tensor on the minimum image's pair vectors (`bandfields.band_dipole_tensor_D`), tapered over the same distances. The
open path is unchanged (its arithmetic as before).

It holds in cells at least 2 bf_near_off wide: `_total_energy`'s NaN guard now takes the larger of E_0's cutoff and
bf_near_off. A1's 64-molecule cells (12.4 A) hold job 20's taper (6 A) and E_0's 6 A.

Tests (`tests/test_periodic_near.py`; E3's frozen model at r_c = 3 A, the near taper over 3-4.5 A):
- a cluster in a 20 A cell is the open cluster, per atom, to 1e-10 (self-consistent);
- a 9.5 A cell's per-atom term is its central copy's in the open 3x3x3 replica (first order: nothing couples beyond the
  taper), to 1e-9;
- a 2x1x1 supercell has twice the cell's term and energy; wrapping a hydrogen across a face or translating every atom
  changes neither; forces against five-point differences;
- the cell's induced dipole and its field derivative are the base model's (no external field in the near term);
- an 8.5 A cell (narrower than 2 x 4.5 A) is NaN, a 9.2 A cell is not.

Also in v0.0.52, Phase B's step 1 fixes: `flex_monomer.py pyscf` claims each geometry (two jobs on one folder split it;
a claim older than an hour is taken over) and writes each file whole; `timing` prints the parallel wall time.

## v0.0.53 (10 Dec): slabs, the dipole correction and a field along the normal

`Rung.slab_dipole_correction` (cells only). The cell holds a slab with vacuum along the normal n of its first two
lattice vectors (z in A0's and T4's orthorhombic cells). Tin-foil sums give the cell a mean field of zero. The slab's
boundary condition (Yeh-Berkowitz; VASP's LDIPOL with IDIPOL = 3) gives zero field in the vacuum. The difference is a
uniform field -(4 pi / V)(M.n) n and the energy (2 pi / V)(M.n)^2. M is the cell's dipole: the pinned (or learned)
sources' and the induced dipoles', with the molecules whole, so it is the sum of the molecular dipoles and does not
change when a molecule is wrapped across a face.

- **The permanent sources:** (2 pi / V)(M_perm.n)^2 is added to the energy, and their depolarising field to the band
  field the read-out reads (`periodic.slab_energy`, `depolarising_field`, `slab_normal`, `cell_dipole`).
- **The induced dipoles:** a rank-one addition, -(4 pi / V) n n^T, to the dipole tensor between every two of them, the
  own dipole and the own fragment's included. It is in `dipole_tensor_pbc` (the direct solve) and `dipole_matvec_pbc`
  (GMRES), with `slab=True`. At the stationary point the energy is the tin-foil one plus (2 pi / V)(M.n)^2, with M the
  whole cell's.
- **The field:** b["E_ext"] acts on the whole cell, the permanent sources included (-E_ext.M_perm). Its component along
  n is the field in the vacuum: D, VASP's EFIELD with the dipole correction. In the plane it is the field in the slab
  (E), as in a bulk cell. So in a slab -dE/dE_ext is the cell's whole dipole (aux `M_cell`, plus the read-out's orders
  >= 1, which do not depend on the field), and its change between two fields is T4b's dmu_z. With R = -d^2E/dE_ext^2,
  1 - 1/eps_perp,eff = 4 pi R_zz / (A d) (A0's reading). `dielectric_inf` is for bulk cells.
- **The interaction energy** is `_periodic_interaction`'s: the cell under the slab's condition less every fragment
  alone, open, at zero field.
- **Mode off:** v0.0.52 bit for bit. Checked against 44e8941 in one container (jax 0.11.2, CPU): energies, forces,
  induced dipoles and eps_inf, with both solvers and on the range-separated rung.

Limits:
- Neutral cells; the charged slab's terms are v0.0.54's. With net charges on fragments, M depends on where they sit,
  so the slab must stay unwrapped along n.
- The read-out's orders >= 1 read the permanent sources' depolarising field, which is in the band field. They are not
  a source of it, just as they are not a source of any field in a bulk cell.
- Only the charges source the band field. Atomic dipoles (Rung.dipoles) enter M_perm's energy but not the read-out's
  field, as in a bulk cell.
- Tested on orthorhombic cells. The formulas hold for any cell whose first two vectors span the slab's plane; VASP's
  convention for a tilted third vector is not checked.
- The k grid is a cube set by the longest lattice vector. A0's slab (12.4 x 12.4 x 27.4 A) costs about 11 times the
  bulk cell's grid, where 2.2 times would do.
- In a bulk cell E_ext still acts on the response alone (clamped nuclei). T5's field-induced torques need it on the
  permanent sources too, as here.

Tests (`tests/test_slab.py`; E3's frozen model at r_c = 3 A with the band edge at 1.5 A; 3.6 min on one core):
1. **The gap.** Four waters at gaps of 15, 30 and 60 bohr. With the correction the electrostatics and the response
   converge: 1.3e-6 hartree from 15 to 60 bohr, and 2.6e-9 from 30 (as exp(-2 pi g / a)). Without it the energy drifts
   by -(2 pi / V) M_tf M_slab: 3.0e-3 hartree from 15 to 60 bohr. This holds to 4e-15 with the read-out at order 0,
   and within 1.4 % with its orders >= 1. The dispersion band's own image tail (1 / L_z^4, 2.4e-5 hartree at 15 bohr)
   is the same in both modes and is not the boundary condition's.
2. **The response.**
   - The rank-one term is the dipoles' slab energy.
   - A point site in a cubic cell: mu_z = alpha E0 / (1 + 4 pi alpha / V - 4 pi alpha / 3V) to 1e-10, with both
     solvers. That is the depolarisation plus the Lorentz field of the site's images. E0 / mu is tin-foil's plus
     4 pi / V exactly, and the in-plane response is tin-foil's.
   - One water in 12 and 18 A cells: R_slab^-1 = R_tf^-1 + (4 pi / V) z z^T to 3e-17 (GMRES's R is the direct
     solve's to 1e-10). The point-dipole answer holds to 2e-4 of alpha at 12 A and falls off as L^-5. R_zz tends
     to alpha_zz, and its distance from alpha_zz / (1 + 4 pi alpha_zz / V) is the Lorentz term, within 5 %.
3. **Forces and the field.** Forces match five-point differences in a field of (0.002, -0.001, 0.004) a.u., and
   GMRES's match the direct solve's to 1e-9. -dE/dE_ext is M_cell in every component (the read-out at order 0).
4. **Mode off.** test_periodic's 8 A cell in a field: energy and forces are v0.0.52's bit for bit (recorded bits; on
   another platform, within 1e-12 with a warning).
5. **Translation.** The slab translated along z, with molecules split across the face: the energy is unchanged to
   3e-16 hartree, and M_cell too.

### v0.0.53, integration (10 Dec, the planning session)

- `Rung.field_on_permanent` (default off): `b["E_ext"]` also acts on the permanent site charges, -E_ext.M_perm, so every
  molecule in a cell feels the torque mu x E as in VASP's Berry-phase field (T5). Off, the field polarises the response
  alone, as before. A slab has the coupling already. In open clusters the term cancels in the interaction energy
  (each fragment alone sees it too); in a cell the fragments alone are taken at zero field, so it stays.
  Test: `tests/test_slab.py::test_field_on_permanent_gives_each_molecule_mu_cross_E` (energy -E.M_perm, no net force,
  torque mu x E per molecule).

## v0.0.54 (13 Dec): D3's dispersion as the pins, and A3's trainer

Found while setting A3's training up for the GPU week: pins.json holds D3's C6 and C8 (WP4), but nothing in the harness
read them. A cluster file without VV10 (`dispersion_table` None) made `pin_rigid_site_model` fall back to MB-pol's C6,
with no C8 at all. And no trainer took A1's clusters and cells together: job 18's trains on open clusters, E4's driver
on cells.

- **`sseft.water.d3_dispersion_pins`, `pin_d3_dispersion`.** In the Casimir-Polder inner product
  <a, b> = (3/pi) sum_k w_k a_k b_k, two orthonormal shapes (one-oscillator shapes at 0.5 and 1.5 hartree); the
  dipole polarisabilities are L e, L the Cholesky factor of the 2 x 2 matrix of s6 C6 (O, H), so C6 holds exactly;
  the quadrupole ones in the same span, the minimum-norm solution of C8's three equations (times s8). D3's monomer
  is positive definite (C6_OH^2 = 29.6 < C6_OO C6_HH = 32.2). The values at single frequencies mean nothing alone;
  only the pair coefficients do. The rungs need `dispersion8` and `pin_alpha2` on (`scripts/e4_a3_train.with_d3`).
- **`sseft.train.fit_mixed`.** Groups of (rung, structures) sharing one parameter set: the open clusters with the rung,
  the cells with it made periodic. The objective is fit's over the union (sums and counts added, then the means).
  Adam draws each group's batch and scales its sums by N_g / B_g, so a step estimates the full objective; with one group
  it is fit's arithmetic and batches. A band-field read-out must come matched and is held (job 20). `make_chunked_sums`
  is `make_chunked_loss`'s sums before the means. Padded rows of a periodic chunk now take the first structure's cell,
  not a 1e6 box: a cell rung's reciprocal grid on that box was NaN, and zero weights cannot mask NaN.
- **`polish_lbfgs(stop_window, stop_rel)`**: A2a's rule, stop when the loss falls by less than stop_rel over
  stop_window steps; `stats` records how it stopped.
- **`scripts/e4_a3_train.py`**: probe (exploratory timing), train (guarded), export-mace, guard, data.
  `run_a3_train.sh`, `run_a3_mace.sh` for the 3090s; `scripts/gpu4pyscf_probe.py`, `run_gpu4pyscf_probe.sh`.

Tests: `tests/test_d3_pins.py` (C6 and C8 to 1e-12 on three grids; two monomers 12-30 A apart give D3's own tail to
1e-9), `tests/test_fit_mixed.py` (one group is fit to 1e-9; the objective is the union's; both groups improve; the
stopping rule; a held read-out stays put), `tests/test_e4_a3_train.py` (D3 added to A1's labels, the splits, the MACE
files' units and Lattice, the arms' rungs, the guard). The driver ran end to end on small fake A1 files for the dagger,
our learned charges and, up to training, ours; ours' training in a cell exceeds this cloud container's 7 GB on CPU:
the probes on the 3090s are its first full run.
