# Electrostatics correct by construction — the programme toward a Nature-level paper

*29 Nov 2026. Vadic's go: the paper aims at a Nature-type journal; the direction is the one of 29 Nov (below). A plan,
not a pre-registration. Phase A's battery is designed here and registered, with its bands, before any of its test
labels exist.*

## 1. The claim we build toward

> An atomistic model whose long-range electrostatics is fixed by symmetry and matched to quantum mechanics is right
> across boundary conditions where learned long range fails. That holds in vacuum, in the bulk, at interfaces and
> under applied fields. It makes possible a first-principles answer to a question about water's electrostatics that
> current machine-learned potentials get qualitatively wrong.

**Why now (the literature of 2025–26):**

- **Local charge models miss electronic screening at interfaces.** They overestimate fields about twice and need a
  fitted correction (Yang … Neugebauer, PRL 136, 118001, 2026).
- **Energy and force errors cannot detect electrostatic failures.** A new benchmark (EPhEct, arXiv 2608.14153) proposes
  tests and leaves the evaluation of existing potentials for future work: "no one-size-fits-all solution" yet.
- **The breakdown of isotropic screening at interfaces is "a central open question"** (Stärk … Loche, arXiv 2601.03656).
- **Precedent for Nature:** an ML potential with a high-level reference answering a question about water
  (Kapil et al., Nature 609, 512, 2022, the phase diagram of nanoconfined water).

## 2. What we have, and what it is worth

| result | where | status |
|---|---|---|
| MACE-LES's far field in vacuum: free net latent charges, a 1/R tail, 1.9–24× off | job 17 | **holds**, independent of the truth: a property of the class |
| our model in vacuum: clusters 0.6–0.8 %, slabs 0.5 % | job 17 | **circular** (MB-pol's pins against MB-pol); job 19 removes it |
| cutoff models carry their training cell; ours follows the cell (Form II) | jobs 15–16 | holds |
| MACE-LES's size drift is LES's k-space cutoff (dl = 2 Å) | job 16.6 | holds; a methods finding, fixable by its users |
| the read-out calibrated on liquid cells: ε_∞ 1.6893 against MB-pol's 1.6885 | job 5 | holds; needs condensed-phase response data |
| the response matched on far probes over-polarises dense environments | jobs 1, 18 | **a weakness:** +16 % in χ, 3 % over-binding at 256 molecules |
| the calibration on small clusters' response | job 18 | **untested:** job 18 matched the model's interaction-only response to MB-pol's whole (a bug, found 30 Nov) |
| pins without response tie MACE-LES on size extrapolation, with steadier seeds | job 18 | circular, two seeds: to be tested |
| a response gives better size extrapolation from small clusters | job 18 | **dead** |

**The lesson carried forward:** the truth's own numbers decide whether a test can discriminate. Before a test is
registered, its effect size is computed from the truth: the share beyond pairs, the far field's size, the response's
share.

## 3. Phases and gates

| phase | what | length | gate | the paper it supports alone |
|---|---|---|---|---|
| **A** | the battery: every arm on electrostatic observables across boundary conditions, one DFT truth | 7–8 weeks | §4.6 | theory and diagnostics: Nature Computational Science, PRX |
| **B** | flexible water; the response calibrated on the liquid; ε_∞, Born charges, IR, the interface checked against DFT and experiment | 2–3 months | B's own registration | the method: Nature Communications, Nature Computational Science |
| **C** | one science question at scale, against experiment | 3–6 months | the target's choice (§6) | Nature, Nature Physics |

**Before A: job 17P** (`e4-job17p-preregistration.md`, registered 29 Nov). PolarMACE on MB-pol, against job 17's far
field and the clusters' polarisability, a few GPU-days. It reads the pivot's question before any DFT is labelled.
- *Read 1 Dec (`e4-job17p-results.md`): **no pivot, Phase A as planned.***
  - *PolarMACE fails the far field (a distance-independent offset, job 17Q) and the polarisability.*
  - *Its response differs 4–43× between seeds trained on the same data, and its dipole is not its energy's field
    derivative.*
  - *It extrapolates compact clusters best of every arm.*
  - *Ours: the far field to 1 %, the polarisability to 5 %, inside MB-pol's form.*

**Label-free consistency, jobs 17Q–17R (1 Dec).** Every PolarMACE, MACE-POLAR-1 included, fails three tests that need
no reference:
- two different neutral molecules keep an interaction at 1000 Å;
- NaCl and LiF dissociate to ions, 25–37 kcal/mol above the neutral atoms that ωB97M-V gives;
- a lone molecule's energy depends on its orientation, with atomic dipoles in vacuum.

They are proposed as Phase A's T0, for every arm. Ours passes by construction.

**The pivot.** If after A a learned-response model (PolarMACE) passes what ours passes, the method's own novelty is
thin. The paper is then the theory (why each class fails where it fails) and the diagnostics. B and C are re-scoped.

## 4. Phase A: the battery

### 4.1 One truth for every test

The battery compares boundary conditions: cluster, bulk, slab, field. So every test uses one functional, available in
both the molecular code (PySCF / gpu4pyscf, clusters) and a periodic one.

- **Proposed: revPBE0-D3.** It is the community's standard for water ML potentials (e.g. Cheng et al., PNAS 2019). It
  is a global hybrid (one density-fitting tensor, half ωB97M-V's memory). Its far-field dispersion is D3's pairwise C₆
  and C₈. Our model pins them from the monomer, up to D3's small dependence on each atom's coordination.
- **The alternative:** ωB97M-V for the clusters (job 19's dry run) and SCAN or revPBE-D3 for the cells. Two truths
  break the cross-boundary comparison.
- **The periodic code:**
  - CP2K (hybrids cheap with ADMM; Berry-phase finite fields; open source);
  - or VASP (LCALCEPS, EFIELD_PEAD).

  A0's dry run decides.

### 4.2 The arms

| arm | long range | what it is told |
|---|---|---|
| **ours** | pins from the DFT monomer (site charges fitted to its electrostatic potential, its α tensor, D3's C₆ at the monomer's coordination); response matched on far probes | the monomer; far probes |
| ours, liquid-calibrated | the same, the response's order-zero columns calibrated on the bulk cells' ε_∞ (job 2's second stage) | + the training cells' clamped-nuclei response |
| the dagger | the pins, no response | the monomer |
| our learned charges | learned, each molecule neutral, no response | — |
| MACE-LES, as deployed | latent charges, LES's defaults | — |
| **MACE-LES, patched** | dl = 1 Å; total charge constrained to zero (or each molecule) | — |
| MACE-LES with dipoles | `baselines/mace/train_dipole.py` | every training structure's dipole |
| **PolarMACE** | learned charges, polarisability, field response | every training structure's dipole |
| MACE | none | — |

*The patched MACE-LES pre-empts the obvious referee fixes. A failure we report must survive them.*

### 4.3 The data (all at the one truth, rigid monomers as in E4)

- **Training, every arm:**
  - job 18's 2020 clusters of 1–6 molecules (energy, forces, dipole);
  - about 300 bulk cells of 64 molecules from MD (energy, forces; dipole by Berry phase where the arm uses it).
- **Matching, ours:** the monomer, the far probes (384 to match, 80 to test), D3's C₆; for the calibrated arm the
  training cells' ε_∞.
- **Test, never trained on:** clusters to 32 (64) molecules; job 17's cluster pairs; liquid–vapour slabs; cells under
  a field.

  Slabs and fields are transfer tests: no arm sees an interface or a field in training.

### 4.4 The tests

Every observable is defined without reference to any model's charges: energies, forces, total dipoles of neutral
systems, polarisabilities, ε_∞. A model's potential profile φ(z) is not compared: its meaning depends on the charge
representation.

| | test | systems | discriminates | pass (provisional) | qualitative failure |
|---|---|---|---|---|---|
| **T1** | far field in vacuum: interaction at 7–30 Å, its decay | job 17's pairs (8, 16 molecules), far probes | net charges (1/R), missing response | rel. error ≤ 10 % at ≥ 12 Å | > 2× off, or the wrong power law |
| **T2** | clusters' polarisability (clamped nuclei) | 16 clusters each of 6, 16, 32 molecules | no response; a wrong local field | ≤ 5 % | no response, or > 25 % off |
| **T3** | the bulk: ε_∞, and energy per molecule against cell size | bulk cells of 64–512 molecules | missing screening; spurious 1/L | ε_∞ ≤ 5 %; ±0.01 kcal/mol per molecule | ε_∞ = 1 or > 25 % off; a 1/L drift |
| **T4** | the interface: a slab's energy against its vacuum gap, and its dipole's response to a normal field (ε⊥ effective) | liquid–vapour slabs of 64–128 molecules, gaps 9–24 Å | net charge across the slab; anisotropic screening | ≤ 10 % | wrong sign or > 2× |
| **T5** | an applied field in the bulk: field-induced energy and torques at 0.05–0.2 V/Å | bulk cells | no field input; wrong response | ≤ 10 % | no field dependence or > 2× |
| **T6** | *conditional:* an ion's far field and its shell's polarisation | Na⁺ or Cl⁻ with 6–32 molecules, pairs at 8–20 Å | charged-system handling; strong cooperative induction | ≤ 10 % | > 2× |
| **T7** | seeds: T1–T3 and T8 on five seeds per arm | — | under-determined learned charges | spread reported | — |
| **T8** | control: size extrapolation in compact clusters, 6 to 32 (64) | job 18's test clusters | (expected near-tie) | read, not banded | — |

**T6 is run only if T1–T5 do not separate ours from PolarMACE.** It needs ions in the harness: a charge and a
polarisability pinned for each ion.

**Effect sizes first:** before registration, each test's signal is computed from the truth alone. The far field's
share of the interaction at each gap. ε_∞ − 1 against the truth's numerical noise. The field-induced torque against
the forces' noise. A test whose signal is below 3× its noise is dropped.

### 4.5 What the harness needs

- **The pins from a DFT monomer:**
  - site charges fitted to its electrostatic potential (O, H, M);
  - site polarisabilities to its α tensor;
  - D3's C₆ by element pair.

  They replace MB-pol's in `pin_rigid_site_model` and `water.mbpol_dispersion_pins`.
- **Slabs under a normal field:** `b["E_ext"]` exists for tin-foil cells. A slab needs the field with the dipole
  correction (Yeh–Berkowitz), the same boundary condition as the DFT.
- **MACE-LES patched:** dl = 1 Å, and a total-charge constraint on the latent charges.
- **Readers:** one per test, NumPy only, as for E4's jobs.
- **Not in Phase A:** flexible monomers (Phase B), ions (only if T6 runs).

### 4.6 How it is read: the gate

- **Go to B** if ours passes T1–T5 and every learned arm, patched included, fails at least two of them qualitatively.
- **Pivot (§3)** if PolarMACE passes the same tests as ours, within the pass bands.
- **Between the two:** T6, then decide.

### 4.7 Cost and schedule

- **A0, week 1:** the periodic dry run, on 64 molecules in the chosen code: one energy and forces, one ε_∞ by finite
  field, one slab with a field. The truth and the code are fixed with it.
- **Open-boundary labels:** about 15 A100-hours (job 19's dry run, ωB97M-V; revPBE0 is cheaper).
- **Periodic labels:** about 300 bulk cells, about 30 slabs, about 20 cells under fields, about 20 ε_∞. Estimated
  100–300 node-hours, measured in A0.
- **Training:**
  - the harness arms: 4 arms × 5 seeds, about 1 GPU-hour each;
  - the MACE arms: 5 arms × 5 seeds, about 2 hours each on a 3090.
- **Weeks:**
  - 1: A0, and the truth decided;
  - 1–3: labels;
  - 2–4: the harness's pins, slabs under a field, the patches;
  - 3: the registration, after the training labels and before any test label;
  - 4–6: training;
  - 7: read, and the gate.

Job 19 becomes Phase A's open-boundary part (T1, T2, T8). Its dry run stands.

## 5. Phase B, outlined

- **Flexible water in the harness:** intramolecular degrees of freedom in E₀; the pins as functions of the monomer's
  geometry (its dipole and polarisability surfaces from DFT).
- **The response calibrated on the liquid's DFT ε_∞:** affordable at DFT, unlike at CCSD(T). This answers job 18's
  weakness.
- **Checked against DFT and experiment:**
  - ε_∞ (experiment about 1.78);
  - Born effective charges and the IR spectrum;
  - the static ε from MD (experiment about 78);
  - the liquid–vapour interface's dielectric profile.
- **The reference beyond DFT where it matters:** CCSD(T) for the monomer's and dimer's properties (the pins), not for
  condensed phases.

## 6. Phase C: the science question, chosen early

The target steers A and B (which interfaces, which fields), so a literature scan comes in week 1–2, and the target is
fixed provisionally before A's registration.

| candidate | why the electrostatics decides it | to check first |
|---|---|---|
| **the dielectric response of nanoconfined water** (ε⊥ about 2, Fumagalli et al., Science 2018) | interfacial screening, the electronic part of the response | which ML and classical studies explain it now, and what is still disputed |
| the dielectric profile of the liquid–vapour interface | the breakdown of isotropic screening (Stärk et al.) | DPLR / Wannier-based studies (e.g. Cai, Zhang, Wu, arXiv 2508.04628) |
| ions at the air–water interface (ion specificity) | polarisation near an unscreened region | what polarisable and ML studies concluded |
| water under strong fields (dissociation, electrofreezing thresholds) | the field response, beyond linear | the ab initio thresholds published |

*Avoided:* electric fields at microdroplet surfaces, which recent work is already settling (Cassone et al., arXiv
2604.14784).

**A collaborator with the experiment or a higher-level reference would make C much stronger.**

## 7. Decisions for Vadic

1. The truth: revPBE0-D3 for everything, or ωB97M-V for clusters and another functional for cells.
2. The periodic code: CP2K or VASP, and whether it is installed on Niflheim.
3. GPU access for labelling: the A100 node the dry run used (sd654), and for how long.
4. T6 (ions): only if needed (proposed), or from the start.
5. Phase C's provisional target after the scan; and whether a collaborator is approached.

## 8. Risks

- **PolarMACE passes the battery.** Then the pivot of §3. It is read in A, before B's cost.
- **Our response over-polarises at interfaces too.** The liquid-calibrated arm is in A for that reason.
- **Rigid monomers** limit A to clamped-nuclei and rigid-body observables. Referees will ask for flexible water, which
  is B.
- **Scale of C:** a Nature result needs large systems and long runs. The harness's speed at 10⁴–10⁵ atoms is
  unmeasured.
- **Our predictions have failed before** (job 18). The effect-size rule (§4.4) and five seeds are the guard.
