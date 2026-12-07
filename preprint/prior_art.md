# Prior art for the label-free preprint (literature check, 7 Dec 2026)

Four searches (the AIMNet family; other QEq-type ML models; MACE-POLAR-1, LES and the 2026 benchmarks; a broad
sweep with reviews), and then direct reading of the three paywalled papers (PDFs in `papersnshi/`, not for
committing).

**Verification.** *Checked*: the quote was read in the source this session (arXiv HTML, journal HTML, PMC, the PDF or
the GitHub API). *Reported*: a search agent read the full text and quoted it, and the quote was not re-read. Only
checked sources are cited in the LaTeX.

## Summary

| Claim of the preprint | Status | Closest prior art |
|---|---|---|
| ML-QEq keeps fractional charges on separated fragments | **known** | Vondrák 2025; Baldwin 2026; Han & Kim 2026; Wei 2026; Peeketi 2026 |
| MACE-POLAR-1 and AIMNet2 do not separate neutral molecules (label-free) | **known numerically** | SO3LR Tauri, Table S8 (8,834 SAPT10k dimers, 10⁴ Å); Geng & Cao 2026, S1 (300 QM9 pairs, 50 Å) |
| AIMNet2's fragment charge does not decay | **observed once** | Farmer & Medina 2026 (within the cutoff, blamed on it) |
| An excess electron split between clusters 1000 Å apart, tens of kcal/mol | **known (charged, QEq)** | Wei 2026 (MPNICE), Sec. 2.3, Table 2 |
| MACE-POLAR-1 M/L not rotation-invariant (fixed-axis displacements) | **known** | ACEsuit/mace#1719 (Sep 2026) |
| LES latent charges not neutral per unit; fragments interact | **known (periodic)** | Ibrahim 2026 (arXiv 2611.06575) |
| Label-free physicality tests in general | **known** | reference-free certification (2610.00585); SO3LR δ∞; Geng & Cao 2026 (`comptest`, charge and spin) |
| One proposition for equal-weight, learned-weight and QEq sharing; separated limit = fragment energies at their shares | **new for neutral structures and attention** | Geng & Cao 2026: whole-system normalisation in MACE-POLAR-1 and AIMNet2-NSE, charged pairs and N copies (N D₊(1/N) → D₊'(0⁺)) |
| Exact confirmation in a foundation model (Fig. 3) | **new** | none found |
| Identical fragments separate exactly; published "correct dissociation" tests all used identical fragments | **new** | Geng & Cao 2026 say it for pooled read-outs only; their own radical test used identical radicals |
| Spin misallocated between different *neutral* radicals (triplet), even where no charge moves | **new** | closest: Geng & Cao 2026 (identical radicals; closed-shell pairs at M = 3); Wei 2026 (charged); UMA App. G remark (untested) |
| MACELES-OFF in open boundaries; methane droplets not extensive | **new** | none found |
| Fine-tuning made MACE-POLAR-1 worse | **new** | Wei 2026: augmentation helps one class, hurts another |

## Prior demonstrations (cite)

**Geng & Cao**, "Charge and spin inconsistencies limit size extrapolation in machine-learned potentials", arXiv
2612.07113v1 (4 Dec 2026; East China University of Science and Technology / SJTU). *Checked* (arXiv HTML, read 7 Dec
2026, after our preprint was drafted and before it was posted). The closest prior work: nine public models
(MACE-OMOL-0, MACE-POLAR-1, AIMNet2-NSE, OrbMol, OrbMol-v2, AceFF-1.0/2.0, DPA4-Plus, UMA), mainly charged splits.
- Abstract: "Using the exact dissociation limit, we identify size-consistency violations across nine public potentials:
  errors reach several electronvolts for pairs and hundreds for 64 fragments relative to each model's own integer-state
  energies"; "adding distant neutral molecules can alter the predicted cost of removing a single electron".
- Label-free: "We evaluate it internally from each model's isolated fragments at 50 Å (beyond every cutoff) using no
  external reference." Package `comptest` "runs the black-box composition tests ( S1 , S2 , copies, spectators and the
  spin tests) for any model wrapped as an ASE calculator".
- Mechanism (charged): "Smooth charge normalization enforces ∑q_k = Q but accumulates infinitesimal fractional
  charges." For N copies sharing +1, ΔE_N = N D₊(1/N) + E_C + r_N, limit D₊'(0⁺); "In MACE-POLAR-1 and AIMNet2-NSE the
  whole-system normalization of each spin channel was ..." (their constrained continuation).
- Neutral: "The neutral test is S1 = E(A⊔B;0) − E(A;0) − E(B;0)"; Supp. Table 1 (300 QM9 pairs, 50 Å), median |S1|
  (meV): MACE-POLAR-1-M 1.87, AIMNet2-NSE 6.43 (MACE-OMOL-0's value lost in the HTML); Supp. Table 2: OrbMol 3.58,
  OrbMol-v2 1.20, AceFF-1.0 0.01, AceFF-2.0 183, DPA4-Plus 0.00, UMA 3.81. Largest distance 200 Å (Supp. Table 16).
- Identical vs unlike, for pooled read-outs only: "additive for identical copies but not for unlike fragments" (OrbMol);
  UMA "additive for fragments of the same composition, not for unlike ones". No such statement for neutral structures
  under normalisation.
- Radicals: identical only (ethane, H2O2 → 2 CH3, 2 OH): "the normalization models give each radical of the triplet one
  unpaired electron"; singlet "errs by up to 4.9 eV across the seven spin-aware models" (inadmissible labels). Spin test
  on closed-shell pairs at Q = 0, M = 3: MACE-POLAR-1-M −0.31 eV, AIMNet2-NSE −0.29 eV (medians).
- Per-fragment constraint: integer partitioning "for disconnected pairs it cuts MACE-POLAR-1 and AIMNet2-NSE median
  errors by > 99% (to 1–2 meV"; on their PaiNN backbone, "zero with integer sectors for 16 fragments".
- Not in it: LES or a 1/R tail, SpookyNet, CELLI, MACE-Field or LO–TO, rotation, AIMNet2 without NSE, models trained
  on water, anything beyond 200 Å, different radicals, registration.
- For Vadic, not for the paper (disclosure): "Eliminating fractional-charge delocalization while preserving
  potential-energy continuity remains open"; hard cutoff-graph sectors give jumps of 1.8 and 13.4 eV.

**SO3LR Tauri.** Kabylda, Brünig, Gallegos, Frank, Moerman, Unke, Chmiela, Müller, Tkatchenko, arXiv 2611.06237
(4 Nov 2026). *Checked.* SI §S3.2, "Size consistency": "disconnected fragments may still be coupled through global
electronic-state conditioning or charge assignment. … Under their own evaluation conventions, all models tested here
are non-additive for at least some combinations of fragment charges." Table S8, mean |δ∞| at 10⁴ Å (kcal/mol):

| model | 0/0 (8,834) | charged/0 (952) | +/+ (7) | +/− (175) | −/− (14) |
|---|---|---|---|---|---|
| SO3LR-T-M | <10⁻⁸ | 1.374 | 0.710 | 1.335 | 0.153 |
| MACE-POLAR-1-M | 0.011 | 1.283 | 0.003 | 5.955 | 0.001 |
| AIMNet2-2025 | 0.041 | 3.368 | 0.054 | 25.613 | 0.021 |
| UMA-S-1.2.1 | 0.024 | 1.506 | 16.785 | 36.086 | 23.495 |

No mechanism, no spin test. SO3LR passes neutral pairs by pinning each fragment to its formal charge. Closing line:
"These findings motivate further development of electronic-state conditioning and charge-assignment schemes that
preserve additivity for non-interacting fragments".

**Wei et al., MPNICE.** Wei, Weber, Stevenson, Goldsmith, Xie, Jacobson, Friesner, JCTC 22, 2515 (2026),
doi 10.1021/acs.jctc.5c01735. *Checked* (PDF). Sec. 2.3: QEq "permits unphysical charge transfer across arbitrary
distances"; singly reduced cluster pairs at 1000 Å; Table 2 (RMSD): size-consistency error 10.6–39.7 kcal/mol,
fractional charge 0.079–0.402 e. Bent–bent pairs (similar electron affinities) are the worst. "Infinite separation
data augmentation" (ISA) with an integer-charge loss: 0.759 / 3.53 kcal/mol, but ISA-I made bent–bent worse
(26.8 → 35.5 kcal/mol). It is a charged case (one excess electron), in a QEq model, in their own model.

**Vondrák, Reuter, Margraf**, npj Comput. Mater. 11, 288 (2025), doi 10.1038/s41524-025-01791-3. *Checked.*
Charged water clusters dissociating: "Deviations are more pronounced in the ML models, with deviations of up to 0.05
elementary charges. … indicating that this is a fundamental property of ML-QEq models and not related to the specific
training setup."

**Baldwin et al.**, arXiv 2603.14700v2. *Checked.* "MACE-QEq fails to predict the right separation"; their
self-consistent models leave 0.007 and 0.004 e on a separated water-cluster fragment. The "not yet clear" sentence
that the introduction quoted sits in the same paper, before these results.

**Vondrák, Baldwin, Csányi, Reuter, Margraf**, JCTC 22, 6874 (2026), doi 10.1021/acs.jctc.6c00553. *Checked* (PDF).
QEq "generally predicts noninteger charges for well-separated fragments, leading to unphysical dissociation limits"
(well known, their refs 29, 30). Own tests: charge delocalisation in oxygen-vacancy supercells. No separated-molecule
test.

**Han & Kim**, JCTC 22, 12272 (2026), doi 10.1021/acs.jctc.6c01621. *Checked* (PMC13811393). Abstract:
"conventional electronegativity equalization schemes suffer from spurious fractional charges between neutral
fragments at large separations." The fix is ACKS2 in an equivariant MLIP; the QEq baseline is NequIP-based.

**Peeketi, Uberuaga, Jones**, "Fragment-Constrained Charge Equilibration …", arXiv 2604.27910. *Checked.* Global QEq
admits "spurious charge transfer between electronically disconnected regions"; "This pathology persists under any
parameterization of χ, η". It cites Vondrák 2025 and Wei 2026 as demonstrations. The remedy is per-fragment QEq.

**Farmer & Medina**, "Neural Constrained Charge Equilibration …", ACS Omega 11, 64687 (2026),
doi 10.1021/acsomega.6c04842. *Checked* (PMC13717655). Anthracene–TCNE: "the AimNet2 model does not exhibit a decaying
fragment charge and rather converges toward a nonzero charge distribution between the two molecules"; Conclusions:
"The AimNet2 model failed to capture the convergence to neutral fragments with increasing distance". Separations
within the 5 Å cutoff; blamed on the cutoff and data.

**ACEsuit/mace#1719** (opened 10 Sep 2026, open). *Checked* (GitHub API). "polar-1-m and polar-1-l predict different
energies and forces for rigidly rotated copies of the same isolated molecule (pbc=False)": SO₂ rotated by 157°
changes the energy by 2.2 meV (M), 1.1 meV (L). Cause: l=1 multipoles from "point charges displaced along fixed
lab-frame buffers" in graph_longrange; "polar-1-s and periodic systems are unaffected". One comment says the same
issue was found independently. *Reported:* an ml-peg rotation benchmark was merged on 28 Sep 2026 (PR #847).

**ACEsuit/mace#1765** (16 Oct 2026, open). *Checked.* MACE-POLAR-1-M, ice phonons: "The charge equilibration fixes
only the total charge of the whole graph, so nothing keeps charge local to a unit cell or molecule."

**Ibrahim**, "Exact periodic electrostatics for latent-charge machine-learning potentials", arXiv 2611.06575
(4 Nov 2026). *Checked.* "The unconstrained model places a net charge on every neutral cell"; "Charge is therefore
conserved globally but not locally. … The total charge of a well-separated fragment is therefore correct only if the
model has learned it fragment by fragment". *Reported:* derives a Q_A Q_B/(εr) interaction for fragments with net
latent charge (§V.2). Periodic water and NaCl only.

**Reference-free certification**, arXiv 2610.00585. *Checked.* Its trimer probe finds the three-body term of UMA and
the eSEN/AllScaIP OMol checkpoints "does not decay as the apex recedes, so a spurious many-body interaction survives".
It does test a kind of separation (atoms, no charge or spin sharing), so the introduction's "but not how fragments
separate" was wrong and has been corrected.

## Published claims of correct behaviour (the paper can explain or rebut these)

- **MACE-POLAR-1**, arXiv 2602.19411, §III.13, Fig. 14. *Checked.* Water clusters split in two: "both
  MACE-POLAR-1-M and MACE-POLAR-1-L correctly maintain near-zero charges on both fragments"; "physically correct charge
  redistribution during dissociation without spurious charge delocalisation between distant fragments." Charges
  only, no energies, near-identical fragments.
- **Miller, Sathyaseelan, Gilley, Isayev, Savoie**, "Electron Alchemy …", JCTC 22, 7264 (2026),
  doi 10.1021/acs.jctc.6c00719. *Checked* (PDF). AIMNet2 and MACE-POLAR "correctly predict repulsion" between Cl⁻ ions
  (Cl₂²⁻); the NQE "is recovering a significant portion of the underlying physics". Scans 0.5–7 Å, singlets (doublets
  for odd charges), no two different radicals separated, no asymptotic residual. **No threat to the spin result.**
- **QET** (Ko, Liu, Mishra, Yu, Qi, Ong), arXiv 2511.07249. *Checked.* "LQeq does not introduce an artificial
  distance-dependent charge transfer between well-separated fragments". Their Eq. (2) normalises over every atom
  (global μ = (Q_tot + Σχ′η⁻¹)/Ση⁻¹), so by Proposition 1 the transfer beyond the cutoff is distance-independent and
  in general nonzero.
- **SpookyNet**, Nat. Commun. 2021. *Checked.* "since electrons are free to distribute unevenly across atoms, even
  when they are separated (e.g., due to differences in their electronegativity), energy contributions should always
  depend on the presence of other atoms in the structure."
- **MACE-Field** (Martin, Ganose, Kapil, Li, Butler), PRX Intell. 1, 013006 (2026), doi 10.1103/b116-xy8k (Crossref);
  arXiv 2508.17870 v3. *Checked* 7 Dec 2026 in the arXiv source (`mace-field.tex`): the enthalpy
  ℱ({R}, E) = E0({R}) − Ω E·P({R}) with Z* = Ω ∂P/∂u and α = ∂P/∂E, Eqs. (5)–(8); Sec. V: "because the field input is
  global and no explicit self-consistent long-range Coulomb term is solved, spatially varying depolarising fields,
  charged defects, and interface electrostatics are outside the present model class. Likewise, bulk phonon effects
  that depend on explicit long-range Coulomb physics, such as LO-TO splitting, are only learned implicitly from the
  training data rather than enforced analytically." The SI gives r_max = 5 Å for its shared architecture; the released
  MH-0 and MH-1 checkpoints have 6 Å (read from the files).
- **AIMNet2-NSE** (Kalita, …, Isayev), Angew. Chem. Int. Ed. 65, e16763 (2026), doi 10.1002/anie.202516763.
  *Reported:* claims correct homolytic dissociation; the homolyses tested (silylated benzopinacol, dibenzoyl peroxide,
  AIBN, styrene) give two identical radicals (AIBN also N₂); scans mostly stop near 3.5 Å. *Checked:* the SI dataset
  holds exactly these five systems plus 2-methylene-1,3-dioxepane.
- *Reported:* AIMNet-NSE (Nat. Commun. 2021) "physically correct dependence of system energy with respect to a total
  molecular charge and spin states"; AIMNet2 (Chem. Sci. 2025) names the dissociation of charged complexes as a
  limiting case and blames locality; 4G-HDNNP, CENT and NequIP-LR present long-range charge transfer as a feature;
  LES papers say the sum of latent charges is "typically very close to zero" for neutral systems (whole system only).

## Other related work (reported, not cited yet)

- UMA (arXiv 2506.23971), App. G: "given a global charge and spin the model thinks both atoms have the same global
  charge and spin, which is not generally valid" (N₂ pulled apart). Global embedding, untested.
- PET-rho (arXiv 2611.34732): global charge/multiplicity embedding misplaces an excess electron between TCNE and
  benzoquinone 10 Å apart (0.62 e against 1.0).
- BpopNN (Xie, Persson, Small, arXiv 2003.01893): Li₈H₇/Li₇H₈ at 1000 Å partly ionised in DFT and in the model.
- MACE-MH-1 (arXiv 2510.25380): slabs 100 Å apart, E₁₂ = E₁ + E₂ test; UMA and ORB fail.
- kQEq (MLST 2022): "the more general delocalization tendencies of QEq will likely be inherited by kQEq".

## Could not check

Behler, Chem. Rev. 2021 (10.1021/acs.chemrev.0c00868); Tu, Knoll, Behler, Rowley, JPCB 2025; FeNNix-Bio1 and the
AIMNet2-Pd paper (ChemRxiv blocked); the graph-longrange issue tracker; the live ml-peg leaderboard.
