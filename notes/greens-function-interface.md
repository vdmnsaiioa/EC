# The Green's-function interface: one object per boundary condition — DESIGN NOTE

*11 Dec 2026, the planning session, at Vadic's request. **A design, scheduled after A3** (§6): a refactor of the
harness's long-range terms that changes no physics. The registered arms keep the code they were registered with
(v0.0.52, v0.0.53 for T4 and T5); §5's round-off test shows the new code reproduces it, so the paper can state one
code. Decisions for Vadic: §7 (G1-G4).*

## 1. Why

The boundary condition lives only in the long-range kernel. E₀, the read-out, the near response and E₀'s field term
are local: by Theorem 3 their terms are analytic and do not see the boundary. So a new boundary condition should be
one new kernel, with nothing else touched and nothing retrained.

The harness is not built that way today. Every long-range term has an open twin and a periodic twin, and the slab
and the applied field are flags inside the periodic path. `model._total_energy` chooses among up to four branches
per term (open or periodic, atoms or site model). A third geometry would add a third twin to every term below.

| term | open | periodic |
| --- | --- | --- |
| Coulomb band energy (charges, dipoles) | `bands.coulomb_band` | `periodic.coulomb_pbc` |
| band field and its derivatives at the atoms | `bandfields.band_field_tensors`, `band_field_tensors_from` | `bandfields.band_field_tensors_pbc`, `periodic.site_band_field_pbc` |
| the response's dipole tensor | `bandfields.band_dipole_tensor` (`_D`) | `periodic.dipole_tensor_pbc`, `dipole_matvec_pbc` |
| the self-consistent response | `bandfields.mutual_response` | `periodic.mutual_response_pbc` (direct, GMRES) |
| dispersion bands, p = 6 and 8 | `bands.dispersion_band`, `dispersion8_band` | `periodic.dispersion_band_pbc`, `dispersion8_band_pbc` |
| the k = 0 term, applied fields | — | `periodic.slab_normal`, `depolarising_field`, `slab_energy`, `cell_dipole`; the `slab` and `field_on_permanent` blocks in `model._total_energy`; `slab=` in the response |

What stays outside, local by design: E₀ (minimum image), E₀'s field term (`bandfields.local_field_tensors`,
`periodic.local_field_pbc`), the near response (`model._near_response`, `periodic.near_sources_pbc`), the read-out,
and the cell-width guard (cells at least twice the largest local reach). `ewald.py`'s unchunked sums stay too, as the
tests' independent reference. The analytic band of M_A (`bands.analytic_band`, `ewald.analytic_band_pbc`) is a legacy
rung (G3).

## 2. The object

A `Boundary` is a frozen dataclass, static under `jit`, so each boundary condition compiles to its own code with no
runtime branching. `model._total_energy` builds one per structure, `bc = boundary_for(rung, b)`, and calls it once
per term.

| method | returns | replaces |
| --- | --- | --- |
| `coulomb_energy(X, q, on, mu=None)` | ½ Σ q_i q_j G_ℓ(r_i, r_j) over every pair and image, self terms as today | the Coulomb twins |
| `field_tensors(points, X, q, on, excl, order)` | E, ∇E, ∇∇E at the points from the sources through G_ℓ, the excluded sources left out | the four band-field functions |
| `dipole_matvec(mu, X, mask, excl)`, `dipole_tensor(X, mask, excl)` | T μ and T = ∇∇G_ℓ between induced dipoles, the excluded pairs left out | the dipole-tensor twins |
| `uniform(M)` | the k = 0 term's energy U(M) and the uniform field E_mac(M) it puts at every point | the slab's correction and depolarising field |
| `uniform_block()` | the rank ≤ 3 term the k = 0 mode adds to T between every two induced dipoles | `slab=` in the response |
| `applied(M)` | the applied field's energy on the permanent sources | `field_on_permanent`, `−E_ext·M_perm` |
| `dispersion_energy(alpha, w, X, mask, p)` | the p = 6 and 8 bands (Free and Periodic only; other boundaries raise) | the dispersion twins (G2) |
| `guard(cell)` | NaN where the reciprocal grid does not reach k_max | `periodic._guard` |

**One exclusion convention.** `excl` is the own fragment at n = 0, given as (own_idx, own_on) in every boundary. The
open boundary is the same rule with no images. Today the open path takes a pair mask and the periodic path takes
own_idx; one convention removes that difference.

**One solver.** `mutual_response(C, E, X, mask, excl, bc, solver)` solves (1 − C T) μ = C E with T from
`dipole_tensor` + `uniform_block` (direct) or `dipole_matvec` + `uniform_block` (GMRES, implicit differentiation as
today), for any boundary.

## 3. The boundary conditions

**The uniform mode per axis.** The k = 0 term is fixed by the ensemble on each axis of the cell:

- **E-type:** the macroscopic field is held at E_a (tin-foil when E_a = 0); applied(M) = −E_a M_a;
- **D-type:** the displacement is held at D_a; U = (V/8π)(D_a − 4πM_a/V)², the constant VD_a²/8π dropped, so
  U = 2πM_a²/V − D_a M_a, with the uniform field E_mac,a = D_a − 4πM_a/V.

Today's slab is exactly the D-type axis along n with D = the vacuum field (Yeh–Berkowitz: 2πM_n²/V, −(4π/V)M_n n, and
−E_ext·M as VASP's EFIELD with the dipole correction holds D). Bulk tin-foil is E-type on every axis.

| class | kernel | uniform mode | exists as |
| --- | --- | --- | --- |
| `Free` | erf(r/ℓ)/r, real-space pairs | none (an isolated structure) | the open paths |
| `Periodic(cell, axes=EEE, E)` | Ewald, reciprocal space (`periodic.ksum`, chunked) | E-type on every axis | the periodic paths |
| `Periodic(cell, axes=EED, D)`, the slab | the same | D-type along the slab's normal | v0.0.53's slab |
| `Periodic(cell, axes=DDD, D)`, fixed D | the same | D-type on every axis | **new** (G4) |
| `Embedded(slab, continuum)` | the slab's, plus the continuum's reaction (below) | the normal axis set by a continuum electrolyte | **planned**, Phase C |
| `Electrode` | constant-potential electrode charges | — | **not planned** (below) |

**Fixed D in bulk** (Stengel, Spaldin and Vanderbilt, Nat. Phys. 5, 304 (2009); Zhang and Sprik, PRB 93, 144201
(2016); from memory, to verify). Holding D clamps the longitudinal macroscopic mode: ε_s follows from ⟨E⟩ at a finite D,
or from the fluctuations at D = 0, in MD that converges on the longitudinal time scale (about 0.5 ps for water, `nuclear-eft-ir-sector.md` §6.2)
instead of the Debye time (about 8 ps). Cheap here: one uniform term. Useful for T6d.2's ε_s and for Phase B's MD.

**Embedded (Phase C; specified in its own design note).** The explicit slab (monolayer, Stern layer, a few nm of
water) inside a continuum electrolyte beyond z_b, for the ionic strengths an explicit box cannot hold (A2b §1). What
it asks of this interface:

- `uniform` may be nonlinear and carry internal unknowns: a 1D Poisson–Boltzmann solve for the laterally uniform
  mode, fed by the explicit region's M and net charge. The continuum carries whatever charge the explicit region does
  not.
- Its energy is a maximum over the continuum's potential (the Poisson–Boltzmann functional, as the band
  electrostatics in `nuclear-eft-ir-sector.md` (2)), so forces follow by the envelope theorem with no extra
  derivative.
- The lateral modes (q ≥ 2π/L) are screened across the continuum: neglected with a bound e^(−q·d), or a layered
  kernel if the bound is not small.
- The continuum takes the model's own ε_s and λ_D (T6d.2), or the explicit/continuum boundary carries a spurious jump.

**Electrode (not planned).** Siepmann–Sprik electrode charges at fixed potential are a Legendre transform of the same
quadratic functional as the induction solve, so they would enter as extra unknowns with their own block of the same
linear system. The interface keeps that door open (the solver acts on a state vector, not only on μ), but metals are
outside the model's domain and nothing is built.

## 4. What changes in the code

- **New:** `sseft/boundary.py` (the protocol, `Free` and `Periodic`; a few hundred lines, mostly moved).
- **Moved, not rewritten:** the bodies of the functions in §1's table become the methods. The reciprocal sums,
  chunking, rematerialisation and the n_max guard keep their code.
- **`model._total_energy`:** each term's branches collapse to one call; `Rung.periodic`, `slab_dipole_correction` and
  `field_on_permanent` become what `boundary_for` reads, with their meanings unchanged.
- **Where the choice lives:** the axes are static, on the `Rung` as the slab flag is today; the applied E or D stays
  in the batch, as `b["E_ext"]` does.
- **Unchanged:** `energy_single`'s signature (`sseft/flexible.py` calls it with position-dependent pins), the
  parameter trees (trained parameters load as they are), the local terms of §1, `ewald.py`.
- **Deprecated, kept one release:** the old function names, as thin wrappers over the methods, so scripts and tests of
  E4 run unchanged.

## 5. The round-off test (the acceptance criterion)

**The reference, written before the refactor** on the release it replaces, by `scripts/gf_reference.py` into
`tests/data/gf_reference.npz`: energy, forces, the band field at the atoms, the induced dipoles, and ε∞
(`dielectric_inf`), for:

- **structures:** A1 clusters of 1, 3 and 6 molecules; a job 17 pair at 12 Å; two A1 cells of 64; a slab of A0's
  construction at 0 and 0.1 V/Å; a cell under E_ext with `field_on_permanent`; an ion and water once v0.0.54 exists;
- **rungs:** ours (rs), ours calibrated, the dagger, the learned charges, and one rung with every long-range term on
  (dispersion p = 6 and 8, the mutual response, the near response), at seeded random parameters and at A3's trained
  parameters where they exist;
- **solvers:** direct and GMRES in the cells.

**Pass:**

| quantity | tolerance (float64) |
| --- | --- |
| energy per structure | 1 × 10⁻¹¹ hartree |
| forces | 1 × 10⁻¹⁰ hartree/bohr, largest component |
| band field, induced dipoles | 1 × 10⁻¹⁰ (atomic units) |
| ε∞ | 1 × 10⁻¹² relative |
| GMRES at tol 10⁻¹², against the direct solve and the reference | 1 × 10⁻⁹ |

The tolerances allow for a changed order of summation, nothing more.

**Also:**

- every existing test passes with no change beyond imports;
- `jax.grad` against central differences on one structure per boundary condition;
- jit-compiled energy and forces on the 64-molecule cell and a 16-molecule cluster within 10 % of the old run time,
  compile time within 25 %;
- fixed D: at D = 0 a cell's uniform term is 2πM²/V on every axis; the slab as `Periodic(axes=EED)` is today's slab,
  term by term.

## 6. When, and what it costs

- **After A4** (A2a's readings in) and before Phase B's MD and training, as **v0.1.0**, on its own branch, merged when
  §5 passes.
- **About 4-6 working days:** the code 2-3, the tests 1-2, the reference file and the timings 1.
- **No cluster time** beyond a timing run: the reference and the tests run on the login node or the laptop.
- **The order with v0.0.54** (A2b's ions), which touches the same terms: G1.

## 7. Decisions for Vadic

1. **G1. The order with v0.0.54:** the refactor first, then the ions written once against the interface (proposed;
   A2b is deferred anyway); or the ions first, if A2b comes before A4.
2. **G2. Dispersion in the same object:** yes, Free and Periodic only (proposed); or its twins left as they are.
3. **G3. The analytic band (M_A):** left untouched outside the interface, a legacy rung (proposed); or retired.
4. **G4. Fixed D in v0.1.0:** yes (proposed; one uniform term and its tests); or later, with Phase B's MD.
