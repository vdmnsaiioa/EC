# Electrostatics correct by construction — the programme toward a Nature-level paper

*29 Nov 2026. Vadic's go: the paper aims at a Nature-type journal; the direction is the one of 29 Nov (below). A plan,
not a pre-registration. Phase A's battery is designed here and registered, with its bands, before any of its test
labels exist.*

*21 Dec 2026: Phase B is re-scoped to one paper on what energy and force labels determine in a model's electrostatics,
and when a model transfers across boundary conditions (§3, §5). It merges Vadic's refined goal with his agent's
projection framework. Dropped from B: the IR spectrum and the path-integral stack, comparison to experiment as a claim,
the interface's dielectric profile, the CCSD(T) pins, ε_s as a claim. Paused: classical flexible MD. Phase C is
unchanged.*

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
  - *Corrected 21 Dec 2026, after reading the paper:* this misdescribes it. The paper is "Simultaneous Learning of
    Static and Dynamic Charges" (Stärk, Stooß, Langer, Rumiantsev, Schlaich, Ceriotti, Loche). It studies bulk water
    and clusters of 1–20 molecules, not interfaces. The open question it names is whether static and dynamic (Born)
    charges should be learned together. On interfaces it has one sentence, asserted and not tested: "the assumptions
    of homogeneous and isotropic screening break down in inhomogeneous environments such as interfaces". See
    `paper-pivot-2026-12-21.md` §2–§3 for how it bears on the paper.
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
| **B** | flexible water as the testbed for one paper: what energy and force labels determine in a model's electrostatics, when a model transfers across boundary conditions, and which labels or structure recover the rest; the interface test B3 decides (§5) | 2–3 months | B2a (registered 19 Dec); B3's registration | the identifiability paper: Nature Communications; else Nature Computational Science |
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

## 5. Phase B: the identifiability paper

*Re-scoped 21 Dec 2026. It replaces the outline of 29 Nov, whose items are marked in §5.3. A plan, not a registration.
The literature and the evidence in hand are in `paper-pivot-2026-12-21.md` (project); this section replaces its §4
title and its §5 order.*

**Working title:** "Identifiability and transferability of electrostatics in machine-learned interatomic potentials".

**The claim.** Energies and forces determine a model's long-range electrostatics only through the part of its effect
that the short-range model cannot imitate, and training may not find even that. The paper measures that part. It
separates the failures the part explains (ambiguity) from those only structure fixes (misspecification: a local
response cannot be right in two boundary conditions). It gives an architecture that removes both with a few response
labels, tested at an interface no model trained on.

**Three questions:**

1. *Identifiability:* what do energy and force labels determine in a model's electrostatics?
2. *Transferability:* when does a model right in its training boundary condition stay right in another?
3. *Recoverability:* which labels and which structure recover the rest, and how many labels does it take?

### 5.1 Contribution I: what the labels determine

- **η, the identifying part.** For a long-range change δφ (a charge scale, a polarisability scale, γ), η is the share
  of its effect on the training residuals that no short-range change can absorb:
  η = ‖(I − P_SR) J_LR δφ‖ / ‖J_LR δφ‖, with P_SR the projector onto the span of the short-range model's residual
  Jacobian. J_LRᵀ (I − P_SR) J_LR is the profiled information, a Schur complement.
  - *In hand (MB-pol truth, registered):* jobs 13–14 measured it from the profile's curvature against the walls':
    1.00 % at 12 Å, 1.14 % at 6 Å, 1.65 % at 4.5 Å.
- **Identification is not recovery.** In job 14, η barely moved with reach. Yet at 4.5 Å the learned charges ended at
  one scale from both starts, while at 12 Å runs from the two sides stopped about 0.3 apart. The data's pull was the
  same at every reach; a two-layer short-range model commits to the scale it trains at. Whether training finds a
  weakly identified scale is dynamics, a separate part of the account, and η does not predict it.
- **Representability, not reach.** What the short-range model can represent sets η. Reach against the training cell is
  one factor, a weak one by job 14; capacity and the data are others.
- **Measured on observables.** A parameter-space eigenvector depends on how the parameters are normalised. The
  invariant number is the least rise in training loss that moves an observable A (ε∞, the far field, a Born-charge
  slope) by δA. To second order it is δA² / (2 J_A I⁺ J_Aᵀ) for a loss ½‖r‖², with I the profiled information.
  Beyond that it is measured by retraining with A held at a target, the short-range model converged at each target
  (jobs 10–14's polishes). This works for the MACE models, where the projector is impractical.
- **Response labels.** A label the short-range model cannot touch has η = 1.
  - Ours never feeds the field to the short-range model, so every field-derivative label is fully informative: γ is a
    least-squares fit before training, and one cell and one parameter suffice (`phase-b-flex.md` §12–§13). The
    read-out's Born step uses 15 cells.
  - η = 1 does not make every long-range direction determined: γ₂ was not.
  - Where the charges share a backbone with the energy (MACE-LES with Born-charge labels), η < 1.
- **Two failure modes, two cures.**
  - *Ambiguity:* the data determine a direction weakly, or training does not reach it. Examples: PolarMACE's response
    4–43 × apart between seeds (job 17P); learned charges ending where they started (jobs 9–13). Response labels cure
    it, or a short-range model that does not commit.
  - *Misspecification:* reproducible and wrong. Latent charges carry the bulk's screening (Phase A's T1: MACE-LES,
    patched, reads 0.45–0.49 low, about 1 − 1/ε∞). A local response misses the depolarising field (below). Only
    structure cures it.
  - The literature's fitted screening constants for one liquid (√ε∞ from 1.22 to 1.97) mix the two. The reach and
    training-mix ladders (§5.3, item 4) separate them.
- **Proposition: a local response cannot transfer across boundary conditions.**
  - An interior molecule, farther than the model's reach from any surface, feels the applied field E₀ in tin-foil
    bulk, E₀/ε in a slab under a normal field and 3E₀/(ε+2) in a sphere (ε is ε∞ with the nuclei clamped).
  - A model whose response at each atom is a function of its environment and E₀ gives one answer in all three. So it
    is right in at most one, whatever it was trained on.
  - Transfer needs the long-range coupling among induced dipoles, the depolarising field: ours, SCFNN, PENNe. Whether
    MACE-POLAR-1 and MACELES-uiu carry it is read from their code before their predictions are written.
  - *In hand:* in our DFT labels a slab's atoms feel 0.556 of the bulk's force per unit applied field (1/ε∞ = 0.570;
    `results/phaseb_b3/effect_sizes.json`). De Kam et al.'s short-range model "overestimates the response nearly
    twofold" on a film thicker than its training films (arXiv:2611.21026).
  - *Not exclusive to our class:* fixed-D simulation (Zhang & Sprik, arXiv:1510.00643) needs only a conservative model
    with a field-dependent energy.
- **Cite first:**
  - profile likelihood (Raue et al., Bioinformatics 2009);
  - sloppiness of interatomic potentials (Kurniawan, Transtrum, Tadmor et al., arXiv:2112.10851);
  - Ibrahim's gauge freedom (arXiv:2611.06575), the η = 0 case;
  - Stärk et al. (arXiv:2601.03656), one screening constant failing across bulk and clusters.

### 5.2 Contribution II: an architecture that removes both

- **The energy** U_mono + U_0 + U_perm + [U_ind^full(E) − U_ind^near(0)] + U_disp: the monomer's surfaces; a
  short-range network (E₀) that never sees the field; permanent electrostatics, induction and dispersion from sources
  pinned to the monomer's own properties.
- **A local response with a global coupling:** p = C(E_source + Tp). C is local (the monomer's α(geometry) and the
  read-out); T is the dipole tensor. The depolarising field the proposition asks for is there by construction.
- **The near-field subtraction** is range-separated and taken at zero field, so every electrical derivative comes from
  the full induction. It is a physical choice, not the projector. η of the near-field part against the far's tests it
  (§5.3, item 6).
- **Derivatives calibrated selectively.**
  - The Born step refits only the read-out's output layers to Born charges.
  - The charge flux Δq_H = γ(r_OH − r₀)E∥ enters the Born charges and the zero-field electrostatics. It leaves the
    clamped-nuclei α unchanged.
- **One model in open, periodic and slab boundary conditions** (Ewald; the slab dipole correction, v0.0.53).
- *Evidence:* Phase A's battery and B2a (both registered; v3 passes every field reading on validation); the label
  budget (`paper-pivot-2026-12-21.md`, S4); B3.

### 5.3 The experiments

| | item | serves | cost (estimate) | status |
|---|---|---|---|---|
| 1 | Freeze the flexible model: read ours_v3 seed 0; the energy-weight screen (ew10; its rule is in `phase-b-flex.md` §14) | II; B3 needs a frozen arm | one GPU training | kept; now |
| 2 | MACE-LES's Born-charge slopes against VASP for the arms we have (`compute_bec` on the LCALCEPS cells; the prediction is the pivot note's S2) | I: misspecification | minutes | kept; now |
| 3 | MACELES-uiu at Park's settings (1 × 4.5 Å) and ours (2 × 6 Å), seed 0, after a predictions addendum | I; II's nearest competitor | about 7–13 GPU-h | kept |
| 4 | MACE-LES ladders, seed 0: reach (1 × 4.5 Å, 1 × 6 Å); training mix (cells alone; cells and clusters) | I: ambiguity against misspecification | about 10 GPU-h | kept; the mix ladder is new |
| 5 | η in the harness, linearised and matrix-free (JAX): the charge scale, the α scale, γ; across reach, cell size, far clusters and labels. Checked against jobs 13–14's profiles on MB-pol, then at revPBE0 | I | CPU | new |
| 6 | η of the near-field induction against the far's | II: the subtraction | CPU | new |
| 7 | Observable cost for MACE-LES and MACELES-uiu: the quadratic estimate, then profiles at three targets where it matters | I | about 15–20 GPU-h | new |
| 8 | Label-supervised local arms: MACE-LES with Born-charge labels; Stärk et al.'s uncoupled Born-charge model | the proposition's test; II's competitors | about 5–10 GPU-h | kept (pivot item 11) |
| 9 | Field forces on clusters: finite fields on test clusters (PySCF) | the proposition's third boundary condition, beside T5b (bulk) and B3b (slab) | GPU-hours | kept (pivot item 12) |
| 10 | B3, the interface against DFT (`phaseb-b3-registration.md`, DRAFT): sampling, cut and dry run now; registered with every arm's prediction; then the labels | the decisive frozen test | 3,000–3,800 core-h | kept; re-framed |
| 11 | Our bulk–cluster energy offset as a weak direction set by the loss weights (forces cannot see it; the energy term was 0.05 % of the loss) | I, an example; our own limit | in item 1 | new; a paragraph |
| 12 | The speed bench on slabs | Phase C's cost | 1 GPU, 4 h | only on an idle reserved GPU |

**Dropped from B** (the 29 Nov outline and the pivot note):

- *The IR spectrum and the path-integral stack* (i-PI, TRPMD, CMD): published by others (Park et al.), and not needed
  for the claim.
- *Comparison to experiment as a claim* (ε∞ 1.78, ε_s 78, IR): the reference is DFT throughout; experiment is context.
- *The interface's dielectric profile:* at the molecular scale its meaning depends on the charge representation, as
  φ(z)'s does (§4.4). It is also the Loche group's ground.
- *CCSD(T) for the pins:* one truth, revPBE0-D3, throughout.
- *ε_s as a claim* (the pivot note's item 4; `eps-s-prior-art.md`): not novel, and fixed D is not exclusive to our
  class. The rigid runs in hand (tin-foil 73.3 ± 2.7, fixed D 82.2 ± 6.0) stay exploratory, the SI at most. No new ε_s
  runs.

**Paused:** classical flexible MD (the pivot note's item 7: ε_s and g_OO from the flexible model). It resumes only if
a referee asks for a dynamical observable, or for Phase C.

### 5.4 Order, and when to change course

- **Now, while the GPU reservation lasts (to 26 Dec, per the 13 Dec runbook):**
  - items 1, 3 and 4 on GPU; item 2 on CPU (inference on a few cells);
  - Claude builds 2–4 first (the slope reader, MACELES-uiu's `les.yaml` with its addendum, the ladders' configs),
    then 5–6 (CPU);
  - B3's sampling, cut and dry run beside them.
- **Before B3's labels:** B3 registered, with every arm's prediction, the proposition's for the local arms (item 8)
  included.
- **After:** B3's labels; items 7–9; the theory written (the proposition and the η measurements); the paper.

**Decision points:**

- **Item 5 against jobs 13–14.** If the linearised η misses the profiles' 1.00–1.65 %, the paper's η numbers come from
  profiles (slower; GPU).
- **Items 2–4.** If MACE-LES's Born-charge slope moves with neither reach nor training mix, the revPBE0 exhibit is T1's
  misspecification alone, and the ambiguity half rests on MB-pol's jobs 9–16.
- **B3 and item 9.** If a local-response arm is right in the slab and the clusters as well as in the bulk, the
  proposition fails in practice. Find out why before writing.
- **MACELES-uiu passes T1, T2, T4b and B3,** on seed 0 and then on two more seeds. Then II is one constructive case of
  several. I stands, and the venue drops to Nature Computational Science (the pivot note's §6).
- **B3 fails for ours.** It is reported. The interface claim rests on T4b (rigid, registered) until a fix passes a
  further test.

**Venues, in order:** Nature Communications; Nature Computational Science; PRX Intelligence or JCTC.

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
