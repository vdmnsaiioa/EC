# Phase A, A2b: ions and the charged slab — DESIGN NOTE

*10 Dec 2026, worker W5 of the planning session, for Vadic to decide on. **A design, not a registration.** Once §8 is
decided, A2b is written as a registration in the style of `e4-a2-registration.md` (A2a) and registered after its
training labels and before any of its test labels. "Fixed" means fixed elsewhere, with the source. Everything else is
a proposal. Numbers marked "general physics" are textbook estimates, not facts from this repository.*

*11 Dec: T6d added at Vadic's request (perfect screening, the Stillinger–Lovett zeroth moment, read on each arm's own
MD; §§1, 5, 7, B13). §0's seeds and §7's A2a figures brought up to date.*

## 0. Fixed and proposed

| | what | source |
| --- | --- | --- |
| fixed | T6 unconditional: Na⁺ and Cl⁻ first, each with a pinned charge and polarisability, their clusters in the DFT labels | Vadic, 7 Dec (A2a §1) |
| fixed | a charged-slab test: water with counter-ions beside a fixed charged layer; the neutral slab under a normal field | Vadic, 7 Dec |
| fixed | A2b registered after its training labels, before any of its test labels | A2a §1; `programme-plan.md` §4 |
| fixed | the truth: revPBE0-D3(0), two-body; PySCF and VASP at A2a §2's settings | A2a §§1-2 |
| fixed | every ion and charged-slab structure counts as a test structure until it is designed (§4 reclassifies the training sets) | runbook §5 |
| fixed | observables defined without any model's charges; φ(z) never compared | plan §4.4; A2a §6 |
| fixed | slabs and fields are transfer tests: no arm sees an interface or a field in training | plan §4.3 |
| fixed | the nine arms; seeds 0-2, with 3 and 4 as a top-up near a band's edge; the gate is not registered | A2a §§1, 3, 8 |
| fixed | v0.0.54 carries the ion pins and the charged slab, after v0.0.53 (slabs with the dipole correction and the field) | `e4-a1-code.md` |
| fixed | a test whose signal is below 3× its noise is dropped | plan §4.4 |
| proposed | everything else in §§1-7 | this note |

## 1. What A2b can test, and what it cannot

**The Phase C target** (the planning session's brief of 10 Dec; not yet in `programme-plan.md` §6). Interfacial water
under a double layer's field at a charged interface, read by phase-resolved SFG/DFG against ionic strength (Thämer's
group, FHI Berlin): charged phosphate and ammonium monolayers on water, NaCl from 10⁻⁵·⁵ to 10⁻¹ M. The bonded
interfacial layer's signal changes by more than 40 %, non-monotonically. A linear response of that layer to the
10⁷-10⁸ V/m field is "likely to fail".

**What a revPBE0 cell can hold.** The Debye length of a 1:1 salt at 25 °C is about 0.304 nm / √c (general physics):

| c (M) | λ_D | waters per ion pair |
| --- | --- | --- |
| 10⁻¹ | 0.96 nm | 555 |
| 10⁻³ | 9.6 nm | 5.6 × 10⁴ |
| 10⁻⁵·⁵ | 170 nm | 1.8 × 10⁷ |
| one pair in 64 waters (0.87 M) | 0.33 nm | 64 |
| two pairs in 64 waters (1.7 M) | 0.23 nm | 32 |

A 64-molecule slab takes 16.9 h a run (A0) and a 128-molecule cell about 6× a 64-molecule one (A2a §9). A diffuse
layer at 0.1 M needs about 3 λ_D of water and 555 waters per ion pair, far beyond reach. **So A2b does not test the
ionic-strength dependence.** That is Phase C's job, with the model at scale. A2b tests the ingredients the model must
get right first:

| ingredient of the target | test |
| --- | --- |
| an ion's field on water far from it | T6a |
| water polarised by an ion's strong near field, where linear response may fail | T6b |
| charged fragments kept whole: no spurious transfer, the Coulomb tail exact | T6c |
| water under a strong normal D-field (σ = ε₀E), oriented by it | T9a |
| a discrete charged layer and its counter-ions: the compact part of a double layer | T9b |
| the solution screens: the ions' charge fluctuations vanish at long wavelength, as in any electrolyte | T6d |

The charged slab is numbered **T9**, after A2a's T0-T8.

## 2. The ion pins

### 2.1 Charge

Integer, by construction: Na⁺ +1 e, Cl⁻ −1 e. Each ion is a one-atom fragment whose charge is declared
(`Structure.frag_charges`). Nothing is fitted.

### 2.2 Polarisability

**How it is computed.** PySCF at A2a §2's settings: revPBE0 (`0.25*HF + 0.75*GGA_X_PBE_R, GGA_C_PBE`), def2-QZVPPD
density fitted with def2-universal-jkfit, grid 4, conv_tol 1e-9. Closed-shell RKS, charge ±1 (Na⁺ 10 electrons,
Cl⁻ 18), the ion at the origin. α_ij = dμ_i/dF_j by central differences at F = 10⁻³ au, job 19's `FIELD` and
`polarisability()`: 7 SCFs an ion, minutes. An ion's dipole depends on the origin, but its field-induced change does
not (the electron count is fixed and the nucleus clamped), so α is well defined.

**Checks** (proposed; they report and never change the pin, which is the truth's number at the truth's settings):
- isotropy: the three diagonal elements agree within 0.1 % (the grid);
- the step: F = 5 × 10⁻⁴ au changes α by less than 0.1 %;
- the basis: def2-QZVPPD plus one more even-tempered shell (diffuse s, p, d for Cl⁻; tight d, f for Na⁺): reported;
- VASP's PAW sets: A0i (§6.6) compares a neutral NaCl cluster's α_zz between VASP and PySCF.

**Expected magnitudes:**

| | Q | α expected | MB-nrg's α (MBX v1.4.0, `src/bblock/sys_tools.cpp`) | note |
| --- | --- | --- | --- | --- |
| Na⁺ | +1 | about 0.15 Å³ | 0.1476 Å³ | a core (2p⁶) property: VASP needs Na's semicore (Na_pv or Na_sv) |
| Cl⁻ | −1 | brief: about 3.5 Å³ | 5.3602 Å³ | see below |

**Cl⁻'s expectation needs a flag.** The Paesani group's value for the isolated ion, in MBX, is 5.36 Å³. The brief's
3.5 Å³ looks like a solvated, confined value. A free anion's density is diffuse, and confinement in water reduces
its response (general physics), so the isolated Cl⁻ in PySCF should come out nearer 5.4 than 3.5. revPBE0's
delocalisation error makes a free anion more diffuse still (general physics; size unknown until computed). The pin
is whatever PySCF gives (B1). T6b then tests whether the model, with the isolated pin, gives the right polarisability
for a Cl⁻ shell. That is the classic over-polarisation risk of polarisable anion models, and a real test of ours.

### 2.3 Dispersion: D3's C₆ and C₈

- simple-dftd3 1.7.0, revpbe0, zero damping (A2a §1). C₆ and C₈ by element pair (Na-O, Na-H, Cl-O, Cl-H, Na-Cl,
  Na-Na, Cl-Cl), read from the far pair's pairwise energies as A1 did for water (runbook log, 7 Dec): the ion alone
  at coordination number CN = 0, the monomer at its own.
- **D3 is charge-blind** (general physics). Its sodium references are the neutral atom's, so the C₆ it gives a bare
  Na is far above a sodium cation's. That is part of the truth's definition (revPBE0-D3), so the labels and the pins
  carry it alike.
- D3's C₆ depends on CN, and a solvated ion has CN > 0. Proposed (B2): pin at CN = 0, A1's convention, and report
  the values at the median CN of the 6-water training clusters beside. It should matter little at range. In T6a the
  ion is bare (CN = 0), and D3's dispersion at 8 Å is small against the charge-dipole term (the effect-size job
  computes both).
- The ion's entry enters the model in the same form as A1's water dispersion pins (`pins.json`), extended to the
  ion pairs.

### 2.4 The ion in our site model (proposed)

- **One site at the nucleus:** charge Q, isotropic α, the same smearing kernel as water's sites (no new width), and a
  dispersion entry.
- **Its induced dipole is α_ion times the local field,** through the same dipole tensor. The read-out has no learned
  coefficients for Na or Cl, and it is not matched on ion probes (B3).
- **E₀ learns Na and Cl** in its embedding. `n_species = 56` already indexes Z = 11 and 17, so no array grows.
- **The near-response term** (job 20: whole fragments within 5-6 Å) takes an ion as a source fragment, like a
  molecule.

### 2.5 MB-nrg in MBX (checked 10 Dec)

- **MBX v1.4.0's source supports both ions:**
  - one-site monomers "na+" and "cl-" with charge ±1 and the α above;
  - 2-body polynomials for Na⁺-H₂O, Cl⁻-H₂O, Na⁺-Na⁺, Cl⁻-Cl⁻ and Na⁺-Cl⁻;
  - 3-body polynomials for H₂O-H₂O-Na⁺ and Cl⁻-H₂O-H₂O;
  - its README's cutoffs when ions are present: 2-body 9.0 Å, 3-body 7.0 Å.
- **A scratch check on the scratchpad build** (not committed, not a registered reading). Na⁺ on the monomer's C₂ axis
  at the O side, Cl⁻ at the H side: −1.30 kcal/mol at 10 Å and −0.32 at 20 Å for both ions. That is the
  charge-dipole tail: 332.06 × 0.384 / R² gives 1.28 and 0.32.
- **The repo's wrapper is water only.** `sseft/mbpol.py` accepts whole waters only (`_ensure`) and declares every
  monomer "h2o", so the sampler needs an ion-aware wrapper (§3). MB-nrg only samples geometries; it never labels.
- **No MB-nrg for headgroups.** MBX has no ammonium or phosphate (it has neutral "nh3"), so option (b) of §6 has no
  MB-nrg sampler.

## 3. What the code needs

### 3.1 v0.0.54, the harness (proposed list)

1. **Ion pins:** `results/e4_a2b/ion_pins.json` holds Q, α, D3's C₆ and C₈ by pair, the isolated ions' energies,
   the settings and the commit. `pin_rigid_site_model` takes one-site ion fragments.
2. **Fragments with net charge:**
   - a general `ion_structure` for real ions, with species per fragment (`total_charge` and `frag_charges` have
     existed since v0.0.8; today's `ion_structure` serves the toy PW truth only);
   - the learned-charges arm's per-fragment shift then fixes an ion's charge exactly (exists).
3. **The ion's response:** α_ion times the local field, coupled through the same smeared dipole tensor; no read-out
   coefficients for ion species.
4. **The interaction energy:** E(all) minus each fragment alone, ions included (an ion alone is zero), open and in
   cells (`_periodic_interaction`).
5. **Charged fragments in cells: neutral cells only, by counter-ions.**
   - The Ewald sum then needs no background.
   - An ion's interaction with its own images is kept, not excluded as intra-fragment.
   - A cell whose total charge is not zero raises an error. No A2b label uses a background; a later release may add
     one explicitly.
6. **Slabs with ions,** on v0.0.53's dipole correction and field:
   - the dipole includes Q_I z_I at the nuclei, every atom in the slab's contiguous image along z;
   - the energy is unchanged when the whole neutral slab is translated under a field.
7. **Dipoles of charged open structures about a declared origin** (the ion's nucleus). A charged fragment's energy in
   a uniform field, −Q E·r, cancels in the fragment subtraction (`energy_single` subtracts each fragment in the same
   field); a test holds it.
8. **Readers**, NumPy only: T6a-c, T9a-b.
9. **Tests:**
   - an ion pair at 30 and 1000 Å: −1/R plus the two ions' mutual induction, solved exactly, to 10⁻¹⁰;
   - an ion and a pinned monomer at 30 Å: the analytic charge-dipole and induction terms;
   - an isolated ion's α from the model's finite field equals its pin;
   - a neutral cell of one Na⁺ and one Cl⁻ in the CsCl arrangement: the Ewald energy against the textbook Madelung
     constant; a 2×1×1 supercell has twice the cell's energy; wrapping an ion across a face changes nothing;
   - a charged cell raises an error;
   - rotating or translating a charged cluster leaves its energy unchanged.

### 3.2 Beside the harness

- **The labeller** (`scripts/e4_job19.py`'s functions, or a new `scripts/e4_a2b.py`):
  - `molecule()` takes element symbols and a charge (today it tiles O, H, H);
  - RKS for the closed-shell ions;
  - each charged structure translated so that its ion sits at the origin, the dipole recorded about it (B10);
  - the label checks of §4.3.
- **The sampler:**
  - an MBX wrapper with "na+" and "cl-" monomers and the ion cutoffs (9.0 and 7.0 Å);
  - rigid MD with frozen atoms (the sheet ions);
  - an external field for T9a (the wrapper already has `set_external_field`).
- **T6d's MD:** `scripts/e4_md.py` (S1's driver on `sseft/rigidmd.py`: velocity Verlet with RATTLE, the Bussi
  thermostat, checkpointed) extended to one-site ions, an ASE route for the MACE arms, and S_ion(k) beside S0's
  estimators in `scripts/e4_sumrules.py`.
- **The MACE patch** (A2a §10.5):
  - LES's latent charges constrained to the structure's declared total charge, not to zero;
  - the extxyz files carry `charge` (and `spin` 0), as `baselines/mace/preprint_common.py` reads them.
- **VASP inputs:**
  - `e4_a0.py`'s `poscar`, `vasp_order` and `potcar` take species beyond O and H;
  - PAW sets Na_pv (or Na_sv) and Cl (or Cl_h) at 1000 eV, chosen by A0i (B11).

## 4. Ion training data (training-side; reclassified from runbook §5 by Vadic's decision, B5)

### 4.1 The sets (proposed, mirroring job 18's water clusters)

| set | structures | count | labels |
| --- | --- | --- | --- |
| ions alone | Na⁺, Cl⁻ | 2 | E, α (the pins) |
| ion + water | Na⁺ or Cl⁻ with 1-6 waters, half compact (the ion and its nearest waters), half sparse (waters within 9 Å) | 200 per size per ion: 2,400 | E, F, μ about the ion |
| ion pairs | Na⁺Cl⁻ with 0-4 waters, Na-Cl 2.2-7 Å | 100 per n: 500 | E, F, μ |
| ion calibration | Na⁺ or Cl⁻ with 3-6 waters, compact | 20 per ion: 40 | E, μ, α (finite fields) |

- Every tenth structure is held out for the MACE arms' validation (job 18's rule).
- **Like-charge pairs are left out.** Two Cl⁻ with a few waters may not bind the second electron in vacuum (general
  physics), and in T9b like-charge ions meet only at 12.4 Å, beyond every arm's cutoff.

### 4.2 Sampling

- **MB-nrg through MBX** (§2.5): rigid E4 monomers, 300 K, a periodic box of 256 waters with one Na⁺Cl⁻ pair.
  - Single-ion clusters are cut when the other ion is more than 9 Å away.
  - Pairs come from a second run with a flat-bottom Na-Cl restraint at 2.2-7 Å.
  - The bare pair (n = 0) is a scan over 2.2-7 Å in random orientations, as `ion_monomer_scan` does.
- **Separate trajectories:** training clusters from one set of seeds, T6b's test clusters from another, as job 18
  took its test clusters from test frames.
- **Fallback** if MBX's ions fail in MD: a classical fixed-charge ion with MB-pol water. Only geometries are used, so
  the sampler decides which configurations are labelled, not their labels.

### 4.3 Labels

- **PySCF at A2a §2's settings,** charge ±1 or 0, singlet RKS; D3 in both dampings, as WP3.
- **The interaction energy:** E minus each water monomer and each ion alone, all in PySCF.
- **Checks** (proposed):
  - no failed SCF;
  - the bare pairs beyond 5 Å run from a second, neutral-atom start (job 17R's check). If it finds a lower state,
    the structure is reported and dropped: the ionic state must be the ground state of every labelled pair.

### 4.4 Cost

Scaled from WP1's train set (2020 clusters with E, F and μ in 23.6 h). The cost is taken to grow as n^2.15 (A0: 16
molecules 748 s, 32 molecules 0.92 h), and an ion counts as about 0.6 of a water in basis functions:

| set | estimate (12-thread PySCF) |
| --- | --- |
| ion + water | about 31 h |
| ion pairs | about 4 h |
| ion calibration | about 7 h |
| pins and checks | under 1 h |
| **total** | **about 40-50 h** (Cl⁻'s diffuse functions add; measured on the first 20 before the rest) |

### 4.5 Who trains on it

- **Every arm** (B4):
  - all arms take energies and forces;
  - LES with dipoles and PolarMACE also take dipoles;
  - PolarMACE and the patched LES take the total charge.
- **Our arms:**
  - E₀ learns the ion-water short range;
  - the pins and the read-out are unchanged (matched on water probes);
  - the calibrated arm is calibrated on water clusters only (B3).
  - The ion calibration set gives T6b's effect size before registration and serves as a diagnostic.
- **Optional (B6): 30 bulk cells** of one Na⁺Cl⁻ pair in 62 waters (MB-nrg frames, VASP as A1's cells, about 80 h).
  - They give every arm a solvated ion in a condensed phase before T9b.
  - Their energies need VASP's isolated charged ions (IDIPOL = 4), which A0i checks.

## 5. T6: the ion tests

### 5.1 Test sets (labelled in A3b, after the registration)

| | structures | labels | cost |
| --- | --- | --- | --- |
| T6a | 4 cores of 8 and 4 of 16 waters: new compact clusters from job 18's test frames, not its test clusters. Na⁺ and Cl⁻ at the same points, the ion's nearest atom at d = 8, 10, 12, 15, 20 Å, 2 random directions per core and d. The cores alone. | E; the cores' μ | 168 SCFs, about 24 h |
| T6b | Na⁺ or Cl⁻ with its 6, 16 or 32 nearest waters, cut from MB-nrg test trajectories: 8 per ion and size. For 6 and 16, the same waters without the ion. | E, μ about the ion, α (6 and 16 on CPU, 32 on the A100) | about 55 h CPU, 4-8 A100-h |
| T6c | NaCl at 1000 Å (4 placements); T6a's cores with each ion at 1000 Å; T6b's 6-water clusters, rotated (8) and translated (3); NaCl at 2.39 (R_e), 4, 7, 10, 20, 50 and 1000 Å | none | model evaluations only |
| T6d | a periodic box of 512 rigid waters and 16 Na⁺Cl⁻ pairs (1.7 M, T9b's concentration; L ≈ 25 Å), started from an MB-nrg frame; each arm's own MD at 300 K, 100 ps of equilibration and 1 ns of sampling, seed 0 (B13) | none | each arm's MD (§7) |

**Why d ≥ 8 Å.** Every ion-water pair is then beyond E₀'s 6 Å cutoff and MACE's r_max of 6 Å, so the interaction is
all long range in every arm. The vacuum between ion and core also stops MACE's message passing.

### 5.2 The readings (proposed bands, in A2a §6's style)

Seed means, with T7's spread beside. kcal/mol. Relative errors are of the mean over the structures at each d or size.

| | reading | pass | qualitative failure |
| --- | --- | --- | --- |
| **T6a.1** | far field: E_int(d) = E(I + core) − E(core) − E(I), each ion, every d ≥ 10 Å | ≤ 10 % at every d | at any d: zero, the wrong sign, or outside 0.5-2×; or a decay exponent off by ≥ 1 between 10 and 20 Å |
| **T6a.2** | the core's response to the ion: S(d) = E_int(Na⁺) + E_int(Cl⁻) at the same point, every d ≥ 10 Å | ≤ 20 % [the effect-size job sets it] | zero, the wrong sign, or outside 0.5-2× |
| T6a.3 | diagnostic: A(d) = [E_int(Na⁺) − E_int(Cl⁻)]/2 against the monopole-dipole limit 332.06 q μ_c·R̂/R², with the core's DFT dipole; DFT's ratio and each arm's | read | — |
| **T6b.1** | the ion clusters' clamped-nuclei α_iso, per size and ion | ≤ 5 % | no response, or > 25 % |
| **T6b.2** | μ′, the dipole about the ion's nucleus: mean \|μ′_model − μ′_DFT\| / \|μ′_DFT\|, per size and ion | ≤ 10 % | no dipole, or > 2× |
| T6b.3 | diagnostic, at 6 and 16: the shell's increments Δα = α(I+W) − α(W) − α(I) and Δμ = μ′(I+W) − μ(W); the ion's binding energy E(I+W) − E(W) − E(I) per size | read | — |
| **T6c.1** | an ion pair at 1000 Å: \|E_int + 332.06/R\|, R in Å | ≤ 10⁻³ | exceeded |
| **T6c.2** | an ion and a neutral core at 1000 Å: \|E_int − 332.06 q μ_c·R̂/R²\|, with the core's DFT dipole | ≤ 10⁻³ | exceeded |
| **T6c.3** | a charged cluster's energy over 8 rotations and 3 translations: the spread | ≤ 10⁻⁶ | exceeded |
| T6c.4 | NaCl with no fragments declared, from R_e to 1000 Å: an arm's energy against its own ionic limit, and its charge on Na where it has one | reported | — |
| **T6d.1** | perfect screening: the intercept c₀ of S_ion(k) = c₀ + c₂k² + c₄k⁴, fitted over the box's shells with k ≤ 0.6 Å⁻¹ (about 5), where S_ion(k) = ⟨\|Σ_I Q_I e^(−ik·r_I)\|²⟩ / N_ion with the declared Q_I = ±1; an uncorrelated ion gas gives 1 | c₀ ≤ 0.05 [the effect-size job sets it] | c₀ ≥ 0.25 [the same] |
| T6d.2 | the second moment: c₂ against λ_D² = ε_s k_BT / 4π n_ion e², which gives each arm's own ε_s of the solution | reported | — |
| T6d.3 | diagnostic: each arm's own charges, all counted (ions, sites, induced dipoles), lim 4πβ⟨\|ρ_k\|²⟩ / Vk² against 1 (no response) or 1/ε∞ (with one), the model's own ε∞; the same on pure water against 1/ε∞ − 1/ε_s | read | — |

- **S and A split the response from the permanent field without any model's charges.** At d ≥ 8 Å the two ions
  differ only in the sign of q, and in their own small polarisabilities and dispersion. So the terms even in q
  (the core's induction, −½α_c q²/d_c⁴) add in S, and the odd ones (the core's permanent multipoles) add in A.
- **T6c.4 is reported, not banded.**
  - The exact answer is neutral atoms beyond the crossing near 9.4 Å (job 17R), but no arm has seen a neutral Na
    or Cl.
  - Our model's charge state is an input: it is diabatic and follows the ionic curve by construction, so for ours
    T6c.4 is T6c.1. That is a limitation to state in the paper: no charge transfer between fragments.
  - revPBE0, a global hybrid, is expected to have fractional-charge states near the crossing. Job 17R found them for
    ωB97M-V at 10 Å; 25 % global exchange should do worse (general physics).
- **T6d is the Stillinger–Lovett zeroth moment, read on the ions' declared charges.**
  - Exact: in any system whose energy carries the full Coulomb sum (tin-foil Ewald), the total charge fluctuations
    vanish as k² at long wavelength (Stillinger and Lovett, JCP 48, 3858 (1968)). The ions' part is the total less
    the bound charge −ik·P of neutral molecules, which also vanishes at k = 0, so S_ion(0) = 0, whatever the model's
    water charges.
  - With Q_I = ±1 declared, T6d needs no DFT label and no model's charges, like T0 and T6c. It reads what the model
    does, through its MD.
- **What it adds to T6a and T6c.** They test the Coulomb tail between fragments in vacuum; T6d tests its collective
  consequence in the solution, that the ions screen each other at long wavelength. A cutoff model can screen within
  its receptive field (12 Å for MACE's two layers) but not as k → 0, so its c₀ > 0. For a model with the full tail
  and its fragments' charges right, T6d.1 is an identity: it separates the classes, not accuracy within one.
- **Why not the all-charge form.** Counted over every charge, the k² coefficient is 1 without a response and 1/ε∞
  with one, for a conductor; for pure water it is 1/ε∞ − 1/ε_s. The two differ by 1/ε_s ≈ 2 %, the conditioning
  problem of `nuclear-eft-ir-sector.md` §3.4, so T6d.3 is read, never banded. It is also the only reading of whether
  water molecules that carry net charge (LES as deployed, PolarMACE) make pure water a conductor.
- **The second moment (T6d.2)** is the ion-only Stillinger–Lovett condition, ε_s's Debye length. Its exact form with
  an explicit molecular solvent is to be checked in the literature before registering; T6d.1, the zeroth moment, does
  not depend on it.
- **The box.** The smallest k is 2π/L ≈ 0.25 Å⁻¹ against 1/λ_D ≈ 0.4-0.5 Å⁻¹ at 1.7 M (general physics), so the
  limit is reached through the fit; 4096 waters halve k_min at 8× the cost (B13). The ions' charge fluctuations relax
  on the Maxwell time ε_s/4πσ, tens of ps at 1.7 M (general physics), so 1 ns holds some 30 of them.
- **Seed 0 only.** T6d.1 is qualitative, read on one seed, an exception to A2a §6's seed means, stated as such.

### 5.3 Effect sizes (before registering; from MB-nrg and training labels, never from a test label)

| | signal | noise | from |
| --- | --- | --- | --- |
| T6a.1 | one water: 1.30 at 10 Å, 0.32 at 20 Å (§2.5); a core's E_int scales with its dipole as 1/R² | SCF 10⁻⁹ hartree (6 × 10⁻⁷ kcal/mol) | MB-nrg on T6a's geometries |
| T6a.2 | S ≈ −332.06 α_c/d_c⁴. A 16-water core (α_c ≈ 23 Å³ = 16 × A1's 1.43): −0.20 at d_c 14 Å (d = 10), −0.02 at d_c 24 Å (d = 20) | the same | MB-nrg; general physics |
| T6b.1 | Cl⁻'s non-additive Δα. If Cl⁻ responds in its shell like 3.5 Å³ rather than 5.4, that is 13 % of α at 6 waters, 7 % at 16, 4 % at 32 | 0.003 % (WP1's finite-field check) | the ion calibration set |
| T6b.2 | the first shell's field: about 2.5 V/Å at 2.4 Å from Na⁺ (14.40 V Å / 2.4²), inducing about 0.25 e Å per water (A1's α), largely cancelling around a symmetric shell | the same | MB-nrg on T6b's geometries |
| T6c.1 | 0.332 at 1000 Å: 330× the band | exact | — |
| T6c.2 | a charge δ moved between ion and core shifts E_int by 0.332 δ, so δ ≥ 0.003 e fails | exact | — |
| T6d.1 | c₀ of MB-nrg with its long range cut at 9 Å (a proxy for a cutoff model) against MB-nrg's own, 0 by the sum rule | c₀'s standard error on 1 ns, by blocks | MB-nrg MD on T6d's box (MBX, CPU) |

**What follows:**
- **T6a.1 alone may not separate response from none.** For a core dipole near 1 e Å (an assumption the effect-size
  job replaces), induction is about 6 % of E_int at d = 10 Å and 2 % at 20 Å. So the dagger may pass T6a.1; T6a.2
  separates it qualitatively.
- **T6b.1 for Na⁺, and at 32 waters for Cl⁻, may fall below the 5 % band's reach.** The effect-size job decides
  whether they stay.
- **T6d.1 lives or dies by the cut MB-nrg.** If cutting MB-nrg's long range at 9 Å leaves c₀ below 3× its noise in
  the 512-water box, the box grows to 4096 waters or T6d is dropped.

### 5.4 Predictions (seed means; the probabilities are the planning session's, before any label; for Vadic to revise)

| | ours, cal. | ours | dagger | learned q | MACE | LES | LES patched | LES + dipoles | PolarMACE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T6a.1 | pass (80 %) | pass (75 %) | fail (55 %) | fail (65 %) | qual. fail | qual. fail (75 %) | fail (60 %) | fail (60 %) | qual. fail (65 %) |
| T6a.2 | pass (65 %) | pass (60 %) | qual. fail | qual. fail | qual. fail | qual. fail | qual. fail | qual. fail | fail (70 %) |
| T6b.1 | pass (55 %) | fail (80 %) | qual. fail | qual. fail | qual. fail | qual. fail | qual. fail | qual. fail | fail (85 %) |
| T6b.2 | pass (50 %) | fail (55 %) | fail (75 %) | fail (70 %) | qual. fail | fail (70 %) | fail (65 %) | fail (55 %) | fail (65 %) |
| T6c.1 | pass | pass | pass | pass | qual. fail | fail (80 %) | fail (75 %) | fail (75 %) | fail (80 %) |
| T6c.2 | pass | pass | pass | pass | pass (85 %) | fail (70 %) | fail (60 %) | fail (60 %) | fail (85 %) |
| T6c.3 | pass | pass | pass | pass | pass | pass (85 %) | pass (85 %) | pass (85 %) | fail (90 %) |
| T6d.1 | pass (95 %) | pass (95 %) | pass (95 %) | pass (90 %) | qual. fail (70 %) | fail (60 %) | pass (60 %) | fail (60 %) | fail (55 %) |

**Why:**
- **Ours.**
  - The ion's monopole is exact by construction, and the cores' permanent field from the pins carries over from T1
    (jobs 17-20).
  - The core's response to the ion is the read-out's response to a band field. It was matched on water probes,
    whose fields are weak; here it meets 0.04-0.2 V/Å at the core (T6a) and about 2.5 V/Å in a first shell (T6b).
    T6b is where a linear read-out may fail.
  - The Cl⁻ pin at its isolated α (§2.2) is the main risk.
  - The matched arm fails T6b.1's 5 % band as it is predicted to fail T2's (A2a §6).
- **The arms without a response:** S(d) is about dispersion alone, a qualitative failure of T6a.2, yet T6a.1 may pass
  (§5.3). A2a's rule holds: a model without a polarisability cannot answer α, a failure by construction, not a
  finding.
- **MACE:** exactly zero beyond 6 Å with vacuum between, so T6a and T6c.1 fail by construction. At 1000 Å its zero
  lies inside T6c.2's band.
- **LES:** its latent charges are not conserved per fragment. The ion's effective charge and the core's net latent
  charge set 1/R terms (job 17's 1.9-24× at range). The patch fixes the total, not the split.
- **PolarMACE:** charge equilibration runs across disconnected fragments. Job 17R found hetero pairs interacting at
  1000 Å, and NaCl at +0.94 e on Na at 1000 Å (MACE-POLAR-1). It also fails T0b on every seed (job 19).
- **T6d.1:** our arms and the learned charges carry the declared ±1 and neutral waters through the full Ewald sum, so
  perfect screening is an identity for them; the 5-10 % left is the MD itself. MACE has nothing beyond its receptive
  field. The LES arms screen their latent charges, which for an ion are not ±1 unless the patch fixes each fragment's
  charge. PolarMACE moves charge between fragments.

## 6. The charged-slab test, T9

### 6.1 How to make a fixed charged layer in VASP

A0's slab, the base for every option: a 64-molecule cell frame (12.4 Å) with 15 Å of vacuum along z, LDIPOL,
IDIPOL = 3, DIPOL 0.5 0.5 0.5, and EFIELD for a field. One run takes 16.9 h on 12 ranks; the field run took 77 SCF
steps.

| option | what | pros | cons | cost a frame |
| --- | --- | --- | --- | --- |
| (a) ion sheet, one face | one Na⁺ (or Cl⁻) per cell frozen at one face; one counter-ion in the water | only T6's species; discrete charges; a counter-ion | σ fixed at 1 e per 153.8 Å² = 0.104 C/m². The layer and its counter-ion make a dipole: 1.18 V across the vacuum per e Å, about 7 V at 6 Å apart before screening, so electrons may spill into the vacuum. Where the counter-ion sits decides the field region. | 1 run, about 17 h |
| (b) headgroup monolayer | NH₄⁺ or a phosphate-like anion frozen at the surface, with Cl⁻ or Na⁺ counter-ions | the experiment's chemistry: the bonded layer H-bonds to headgroups | new species (N, P, C) for every arm: training clusters, the pins of a charged molecule (ESP fit, α tensor), new site-model code; no MB-nrg sampler | about 17 h, plus a second T6-sized data set |
| (c) neutral slab, normal field | EFIELD with the dipole correction: the vacuum field E fixes D = ε₀E, the field of plates carrying σ = ±ε₀E | no new species, no code beyond v0.0.53; any σ; readable on A2a's arms | a uniform field only. σ is limited by the vacuum step E × 15 Å (0.3 V/Å gives 4.5 V and σ = 0.027 C/m²). Orientation needs frames sampled under the field. | 1 run per field |
| **(d) symmetric ion sheets** | (a) on both faces: one frozen ion of the same sign per cell on each face, two counter-ions inside | as (a); no net dipole on average, hence no vacuum step; two interfaces per frame | σ as (a); two counter-ions (1.7 M); each sign a separate system; the total dipole cancels between faces, so dipoles are read through a probe field (§6.4) | about 17 h |
| (e) charged cell with a background; implicit electrolyte | — | — | in a slab the background fills the vacuum; implicit solvent is not the truth | rejected |

### 6.2 Sizes, and where the target's field sits

- **Lateral:** A0's 12.4 Å cell, about 12.5 Å of water and 15 Å of vacuum. A wider cell lowers σ in (a) and (d) but
  costs like a 128-molecule system (about 6×).
- **σ:**
  - one ion per face per cell: σ = 0.104 C/m², D/ε₀ = 1.18 V/Å;
  - (c) at 0.1 and 0.3 V/Å: 0.085 and 0.26 e per cell (σ = 0.009 and 0.027 C/m²).
  - Together they span 0.009-0.104 C/m², with a gap.
- **Debye length:** in (d) the counter-ions are at 1.7 M (λ_D ≈ 0.23 nm), so only the compact layer is represented.
- **The field the target means** (general physics):
  - If the sampled water screened as bulk water does (ε ≈ 78), the Maxwell field inside would be about 4 × 10⁷ V/m
    at 0.3 V/Å and 1.5 × 10⁸ V/m at 0.104 C/m²: the target's 10⁷-10⁸ V/m. A 1.25 nm film's screening is unknown.
  - At clamped nuclei the screening is electronic only (A0's ε⊥,eff 1.56), so the single points put 10⁹-10¹⁰ V/m on
    geometries that the macroscopic field oriented.
  - The orientation comes from sampling; the electronic part from DFT.

### 6.3 Recommendation

- **T9a = (c),** the D-field slab, on frames sampled under the field. It needs no ions, so it can be read on A2a's
  arms and could even move into A2a before A2a registers (B7).
- **T9b = (d),** symmetric ion sheets, both signs:
  - Na⁺ sheets with Cl⁻ counter-ions, like an ammonium monolayer;
  - Cl⁻ sheets with Na⁺ counter-ions, like a phosphate one.
  - (d) is chosen over (a) because it avoids the vacuum step. A dipole of several volts across the vacuum risks
    electron spill and slow SCFs; A0's field run already took 77 steps.
- **(b) goes to Phase C,** as a validation once the target's chemistry is fixed. It needs N and P pins, training and
  a sampler that do not exist.

### 6.4 What is read, and how models are compared without their charges

**Structures** (sampling choices are recorded; DFT labels whatever geometry it is given):

- **T9a:** 6 frames.
  - MB-pol MD of A0-type slabs, started from `test_n64` frames other than T4's 8, under a vacuum field of 0.3 V/Å.
  - Sampling uses a large vacuum and MBX's external field. With most of the cell vacuum, tin-foil 3D Ewald is close
    to the D condition (general physics). Each frame is then cut back to A0's 15 Å gap.
  - DFT at 0.3 and at 0 V/Å on each frame: 12 runs.
- **T9b:** 3 frames per sign.
  - MB-nrg MD with the sheet ions frozen half-immersed at the slab's faces, staggered (top at (0, 0), bottom at
    (½, ½)).
  - The counter-ions are mobile, with a flat-bottom restraint keeping them at least 3.5 Å from both sheet planes, so
    no contact pairs form (B8; sampling only).
  - DFT at 0 and at a probe field of 0.1 V/Å (A0's) on each frame: 12 runs.
  - Diagnostic: on 1 frame per sign, the same waters without the ions at 0 and 0.1 V/Å: 4 runs.

**Readings** (proposed bands; seed means):

| | reading | pass | qualitative failure |
| --- | --- | --- | --- |
| **T9a.1** | Δμ_z = μ_z(0.3) − μ_z(0) on each frame, mean relative error | ≤ 10 % | the wrong sign, or outside 0.5-2× |
| **T9a.2** | μ_z(0) of the field-oriented frames (orientation plus mutual induction), mean relative error | ≤ 10 % | the wrong sign, or outside 0.5-2× |
| **T9a.3** | field-induced torques, from F(0.3) − F(0), about each molecule's centre of mass: rms relative error in 4 layers along z | ≤ 10 % in every layer | no field dependence, or outside 0.5-2× in any layer |
| **T9b.1** | the charged slab's response, Δμ_z = μ_z(0.1) − μ_z(0), mean relative error per sign | ≤ 10 % | the wrong sign, or outside 0.5-2× |
| **T9b.2** | field-induced torques, from F(0.1) − F(0), in bins of distance to the nearer sheet plane (0-3, 3-7 Å; both faces pooled) | ≤ 10 % in every bin | no field dependence, or outside 0.5-2× in any bin |
| **T9b.3** | zero-field rigid-body forces and torques on each water, rms error relative to DFT's rms, in the same bins | ≤ 15 % [the effect-size job sets it] | > 2× in any bin |
| T9b.4 | diagnostic: Δμ_z of the charged slab against its ion-free twin's (the ions' effect on the response: the "linear response fails" signal), DFT's and each arm's; forces on the counter-ions; frame-to-frame energy differences, mean removed | read | — |

**Comparing without any model's charges:**
- **Total dipoles of neutral cells only,** and their changes under a field (T9a.1-2, T9b.1).
- **Forces and rigid-body torques by layer:** the representation-free profile (T9a.3, T9b.2-3). A molecule's
  field-induced torque reads its effective dipole in its own layer, the quantity that sets its orientation, which is
  what SFG sees.
- **Energies only as differences:** between fields at fixed geometry, or between frames of one composition. No
  isolated charged ion in VASP enters a T9 reading.
- **Never compared:**
  - φ(z), and P(z) from a charge density: both carry the interface's quadrupolar term and depend on the
    representation, the reason the plan bans φ(z);
  - site charges, Bader or Wannier charges.
- **The slab dipole uses every atom in its contiguous image along z.** In (d) the total zero-field dipole nearly
  cancels between faces, so it is read only through the probe field (T9b.1).

### 6.5 Effect sizes and predictions

| | signal | noise | from |
| --- | --- | --- | --- |
| T9a.1 | about 1.1 e Å at 0.3 V/Å if linear (A0: 0.375 e Å at 0.1 V/Å) | below 10⁻³ e Å (A2a §7) | measured; the dry run |
| T9a.3, T9b.2 | a water's field-induced torque, about μ E_in: 0.384 e Å × 0.19 V/Å (0.3/1.56) ≈ 0.07 eV per radian | vasp_gam SCF convergence | MB-pol and MB-nrg on the frames |
| T9b.1 | the neutral slab's 0.375 e Å at 0.1 V/Å (A0), changed by the layers' saturation (unknown) | below 10⁻³ e Å | the dry run |
| T9b.3 | the sheet's field between sheet and counter-ion, about 1.18/1.56 V/Å, on a 0.384 e Å dipole ≈ 0.3 eV per radian | the same | MB-nrg against MB-nrg with its long range cut (a proxy for a cutoff model) |

| | ours, cal. | ours | dagger | learned q | MACE | LES | LES patched | LES + dipoles | PolarMACE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T9a.1, T9a.3, T9b.1, T9b.2 | pass (55 %) | pass (50 %) | qual. fail | qual. fail | qual. fail | qual. fail | qual. fail | qual. fail | fail (60 %) |
| T9a.2 | pass (60 %) | pass (55 %) | fail (80 %) | fail (75 %) | qual. fail | fail (70 %) | fail (65 %) | fail (60 %) | fail (60 %) |
| T9b.3 | pass (55 %) | pass (50 %) | fail (60 %) | fail (60 %) | fail (75 %) | fail (75 %) | fail (70 %) | fail (65 %) | fail (65 %) |

**Why:**
- **Arms without a field input cannot answer a field reading:** a failure by construction (A2a's convention).
- **The dagger** has the pins' permanent dipoles without electronic screening, so it overstates μ_z(0) (T9a.2) by
  about ε∞,⊥ (1.56) when the frozen orientational dipole is screened (general physics).
- **MACE** is not zero in T9b's water. Its 2 layers × 6 Å relay the ion's influence through waters up to 12 Å, but
  it learned ions only in clusters of up to 6 waters.
- **Ours** meets fields at the sheets that are far beyond its water probes' (the T6b risk again), and its read-out
  is linear.

### 6.6 The dry run A0i (before registering; no test structure; branches fixed before it runs)

1. **The codes on neutral ion clusters:** NaCl and NaCl(H₂O)₄, training-side geometries.
   - VASP with the hard sets plus Na_pv or Na_sv and Cl or Cl_h at 1000 eV, 20 Å box, IDIPOL = 4, against PySCF's
     def2-QZVPPD.
   - A0's bands: interaction ≤ 0.02 kcal/mol per molecule, dipole ≤ 1 %, α_zz ≤ 2 %. The PAW pair inside them at the
     lower cost is adopted (B11).
   - Na⁺ and Cl⁻ alone in 20 and 25 Å boxes (IDIPOL = 4): how the charged reference depends on the box, needed only
     for B6's cells.
   - About 5 h of VASP.
2. **T9a's field:** A1's training cell 0 (never a test cell, as T5's dry run) as a slab at 0.3 V/Å. It reads:
   - convergence within NELM, and the time;
   - the planar-averaged density in the vacuum (no spill);
   - Δμ_z against 3 × 0.375 e Å (a linearity check).
   - If it fails, T9a runs at 0.2 V/Å. About 17 h.
3. **T9b:** one frame of each sign from the sampler's equilibration, discarded from the test set. It reads:
   - convergence and the time;
   - the gap stays open (VASP's eigenvalues);
   - the dipole-correction dipole within 30 % of MB-nrg's on the same frame (a sanity check on charge transfer
     between the sheets and the counter-ions).
   - If it fails, T9b is dropped and (a) reconsidered. About 35 h.

## 7. Cost and order of work

| item | code | estimate |
| --- | --- | --- |
| ion pins and their checks | PySCF | under 1 h |
| A0i | VASP (PySCF minutes) | about 57 h |
| ion training labels (2,942 structures) | PySCF | about 40-50 h |
| optional bulk NaCl cells, 30 (B6) | VASP | about 80 h |
| T6a | PySCF | about 24 h |
| T6b | PySCF; A100 | about 55 h (the ion-free 16-water twins, 23 h, are the first cut); 4-8 A100-h |
| T9a, 12 runs | VASP | about 200 h |
| T9b, 16 runs | VASP | about 270 h (up to 30 % more if the sheets slow the SCF) |
| training the "+ions" arms (B4) | 3090s; laptop GPU | about 18 GPU-h (4 harness arms × 3 seeds); about 36 h (5 MACE arms × 3); more with top-ups |
| T6d's effect size: MB-nrg, full and cut, 1 ns each | MBX, CPU | measured on 10 ps first |
| T6d: every arm's MD, seed 0, 1.1 ns | `scripts/e4_md.py time` first, 10 ps an arm | our arms' response solve on 1,568 atoms each step is the largest item; unknown until timed |

**Totals:**
- PySCF: about 120-130 h on 12 threads, about 5-6 days at one job at a time (A1's cap);
- VASP: about 530 h of 12 ranks, 610 with B6, more if the slabs converge slowly;
- 4-8 A100-hours;
- T6d's MD, timed before B13 is decided.

For scale: A1 used 677 h of VASP and 33 h of PySCF, and A2a's A3 is estimated at 640-700 h and about 50
node-hours (A2a §9).

**Order:**
1. Vadic's decisions (§8). A runbook addendum makes the training sets of §4 training-side (runbook §5 lists every
   ion structure as a test structure).
2. Code: v0.0.54; the labeller's charges and species; the ion-aware MBX sampler; the MACE patch's declared charge.
3. The ion pins and A0i. They label no test structure and decide the PAW sets and T9's fields.
4. Sampling:
   - the training clusters (MB-nrg);
   - T6b's and T9b's test frames (MB-nrg) and T9a's (MB-pol under field), generated but not labelled.
5. The ion training labels (PySCF), and D3.
6. The effect-size job (NumPy and MBX, on MB-nrg/MB-pol and training labels; T6d's MB-nrg runs, full and cut).
   Bands set, or tests dropped by the 3× rule.
7. **A2b registered.**
8. The "+ions" training of every arm, alongside A3's water work; then T6d's MD, seed 0 (B13).
9. A3b's test labels: T6a and T6b (PySCF, then the A100), T9a and T9b (VASP).
10. The reading.

T9a needs no ions. Its sampling and dry run can start as soon as v0.0.53 is in.

## 8. Decisions for Vadic (B1-B13; A2a's own are D1-D5)

1. **B1. The ion's α pin:** the isolated ion's α at A1's settings, whatever it is (proposed). Expect Cl⁻ nearer 5 Å³
   than 3.5. The alternative is a solvated value, which is not "by construction".
2. **B2. D3 for the ions:** C₆ and C₈ from the far pair at CN = 0, A1's convention (proposed), with the solvated CN's
   values reported beside.
3. **B3. The ion's response in our model:** pinned α times the local field, no learned coefficients, the read-out not
   matched on ion probes, the calibrated arm calibrated on water clusters only (proposed). Or: the ion calibration
   set used for calibration too.
4. **B4. Training:**
   - proposed: a separate "+ions" training of every arm after A2a's, with A2a's T1-T3 re-read on it as an
     exploratory control;
   - or: the ion set added to A2a §4 before A2a registers, one training.
5. **B5. The ion training set:** 2,942 structures (200 per size per ion, 100 NaCl(H₂O)ₙ per n, 40 calibration clusters,
   the 2 ions), about 40-50 h of PySCF (proposed), or half as many. It is reclassified as training-side in a runbook
   addendum.
6. **B6. Bulk NaCl training cells:** 30 cells, about 80 h of VASP. Proposed only if T9b is kept, so that every arm has
   seen a solvated ion in a condensed phase.
7. **B7. The charged slab:**
   - proposed: T9a (the D-field slab at 0.3 V/Å, frames sampled under the field) and T9b (symmetric frozen ion
     sheets, both signs);
   - or T9a only (saves about 300 h);
   - T9a could move into A2a;
   - headgroup monolayers, option (b), deferred to Phase C.
8. **B8. T9b's counter-ions in sampling:** mobile, restrained at least 3.5 Å from both sheet planes (proposed); free; or
   frozen.
9. **B9. T6c.4, NaCl's dissociation:** reported, not banded (proposed). Our model's charge state is an input, a
   limitation stated in the paper.
10. **B10. Charged structures' dipoles:** the ion at the origin, dipoles about it, for labels and every arm
    (proposed). Or the charged clusters left out of the dipole losses. Either way, each MACE arm's dipole code is
    checked to use the positions as given.
11. **B11. The PAW sets for Na and Cl:** Na_pv or Na_sv, and Cl or Cl_h, at 1000 eV, by A0i's check against PySCF
    with A0's bands (proposed).
12. **B12. The budget and the route:** about 125 h of PySCF, about 530 h of VASP (610 with B6) and 4-8
    A100-hours, T6b's 32-water clusters on the A100 (A2a's D4). Whether to run A0i now.
13. **B13. T6d, perfect screening** (added 11 Dec):
    - proposed: registered with A2b and run after the "+ions" training, seed 0, 512 waters and 16 Na⁺Cl⁻, 1 ns an
      arm, once 10 ps an arm has been timed;
    - or the 4096-water box (k_min 0.13 Å⁻¹, 8× the cost);
    - or deferred to Phase C, whose MD every arm needs anyway. T6d is the only A2b test that runs the arms' MD.
