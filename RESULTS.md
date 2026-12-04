# Results log

Numbers behind the README's claims, one entry per commit that changes them.  Every entry names the command
that produced it; wrong predictions are recorded as such.

## v0 (harness-v0, Oct 2026) — regressions against the synthetic truths

### Tests (`pytest -q tests/`, 21 tests)

Forces of every rung against four-point finite differences at h = 3e-5 bohr: |ΔF| < 1e-6 |F| + 1e-10 (the
largest observed discrepancy 2.3e-11 on a force of 4e-4; the autodiff value is the converged one — the FD
error falls as h⁴ from 7e-6 at h = 1e-3).  Band-field tensors against finite differences; Casimir–Polder
against London to 0.3 % at K = 8; the Laplacian family against a finite-difference Laplacian; the Coulomb
band (charges + dipoles) and the dispersion band against their closed-form two-body expressions to 1e-12
and against the classical multipole / London limits at 60 bohr; energies invariant and forces covariant
under rigid motions (M_16 with learned dipoles, M_S2, M_A) to 1e-12; interaction energy exactly 0 for a
dimer beyond r_c and for an isolated atom under M_inf; Σq_i = 0 to 1e-12; the published Ar₂ / Ne₂
parameter sets reproduce ε/k_B = 143.123 / 42.153 K at R_ε = 0.37618 / 0.30894 nm.

### Dimer limit, Tang–Toennies Ar₂ (`scripts/dimer_ladder.py --system Ar2 --truth tt`)

Window [5.15, 9.26] Å, 40 nodes, σ = 1e-9 E_h, r_c = 6 Å, 1500 Adam steps, lr 3e-3, energies + forces.

| rung | seeds | window rmse (E_h) | rel. error 10 / 20 / 100 Å | W/\|f*\| 10 / 20 / 100 Å | q 10 / 20 / 100 Å | plateau slope [30, 300] Å |
|---|---|---|---|---|---|---|
| M_inf | 4 | ~1e-6 (cannot fit beyond 6 Å) | 1.000 / 1.000 / 1.000 | 0 / 0 / 0 | – | – (branch 3) |
| M_6 | 4 | ~1e-8 | 0.16 / 0.22 / 0.25 | 1.2e-3 / 1.2e-3 / 1.2e-3 | 6.00 / 6.00 / 6.00 | 0.00 (branch 2) |
| M_A (ℓ = 4 Å, N = 4), + L-BFGS 300 | 2 | 5.2e-8, 2.8e-8 | 0.03 / 1.00 / 1.00 | 0.21 / 8e-4 / float floor | −7.5 / 38.6 / – | – (collapsed) |

M_6: learned C₆ = 80.4 E_h a₀⁶ against 64.3 (Ĉ₆/C₆ = 1.25; the linear L6a prediction on the nodes beyond
r_c is 1.20), relative error 16–25 % = the C₈, C₁₀ truncation of a C₆-only band, spread flat at 1.2e-3 —
the branch-2 plateau at the κ set by training variance.

M_A: the three regimes of `x1-prediction.md` §2.1 — burst beyond R₊ (W/|f*| 0.2–0.7 at 10–12 Å, q = −7.5
at 10 Å), q rising through 6 at ≈ 12 Å (predicted ℓ√(N+3) = 10.6 Å plus 1–3 Å), then growing linearly in
R′²: between 15.0 and 19.6 Å, Δq/ΔR² = (38.6 − 17.6)/(384 − 225) = 0.132 Å⁻² against the predicted
2/ℓ² = 0.125 (6 %); the mean's relative error 1.00 from 20 Å on; the spread at the float64 floor (1e-20)
beyond 29 Å.  Window rmse/σ = 30–50, not the ≈ 1 of criterion (i): with Adam alone (1500 steps) the raw
family left rmse 3e-5 — the window Gram matrix of the raw family has condition number 3.5e10 — and the
column-normalised family with the L-BFGS polish brings it to 3e-8.  Optimisation-limited; recorded.

### X2-B toy (`scripts/x2b_toy_regression.py`)

Truth T3 (`x2-protocol.md` §3; a = 0.5, α₀ = 0.8, ℓ₁ = 2), 24 training clusters × 10 charge patterns
(N = 40, densities 0.15 / 0.22 / 0.30), 8 test clusters (densities 0.18 / 0.26, other seed).  Pinned charges,
all sites one species; E₀ cutoff 2.0 (= 4a); F = 16.  The pass mark is the ceiling of this split — the
exact Taylor class of the truth (one LEC per term and order, OLS on the training set):

| class | order 0 (train / test) | order 1 | order 2 |
|---|---|---|---|
| exact Taylor class (ceiling of this split) | 3.70e-3 / 4.33e-3 | 1.64e-3 / 2.12e-3 | 5.82e-4 / 7.40e-4 |

(The fitted LECs at order 2 are −0.400, −0.327, −0.242, −0.317, −0.230, −0.299, −0.254 against the exact
−0.4, −0.32, −0.256, −0.32, −0.256, −0.32, −0.256: the class is built correctly.  The ceiling depends on the
clusters: `x2b-results.md`'s 2.3e-3 → 1.2e-4 was for N ∈ {40, 60}, 40 clusters.)

Harness, read-out variants (24 training clusters unless stated; 1000–1500 Adam steps + 150–300 L-BFGS):

| read-out | E₀ cutoff | order 0 (train / test) | order 2 (train / test) | verdict |
|---|---|---|---|---|
| node (L ≤ 2 channels), raw derivative tensors | 6.0 | 1.14e-3 / 7.16e-3 | 1.38e-3 / 7.13e-3 | fails: fully connected E₀ overfits the training clusters; no gain 0 → 2 |
| node, tensors in units of ℓ₁, higher orders zero-initialised | 2.0 | 2.25e-3 / 6.67e-3 | 4.41e-3 / 1.15e-2 | fails: order 2 under-optimised, and L ≤ 2 node channels cannot carry the rank-4 environment tensors of the order-2 operators |
| pair (Taylor class on the structure), n_rbf 20 | 2.0 | 1.71e-3 / 4.20e-3 | 1.01e-3 / 8.40e-3 | order 0 at the ceiling (4.33e-3); order 2 overfits (24 clusters) |
| **pair, n_rbf_readout 8, 48 training clusters** (ceiling of that split 4.04e-3 / 4.01e-3 and 6.25e-4 / 7.69e-4) | 2.0 | **2.27e-3 / 3.74e-3** | **1.32e-3 / 2.44e-3** | order 0 below the ceiling; order 2 improves on it (gain 1.5 on test, the exact class gains 5.2) with the training loss still falling under L-BFGS (3.5e-5 → 4.0e-6 in 300 steps, halving every ~150): wired correctly, under-converged at this budget |

The node read-out's failure is informative: the order-2 operators F_a T_{abcd} ∂_c∂_d F_b need
Σ_j w(r_ij) n̂_ij^{⊗4}, an L = 4 environment tensor, which scalar / vector / rank-2 node channels cannot
represent — the body-ordered pair read-out (radial functions times powers of the pair direction, the
Taylor class on the physical structure of `x2-protocol.md` §1.3) is the right implementation of F_s.
With a 900-step polish (`results/x2b_toy_pair_48clusters_order2_lbfgs900`, the memory-bounded L-BFGS): order 2
**train 6.31e-4 (ceiling 6.25e-4), test 1.63e-3 (ceiling 7.69e-4)** — the training error reaches the exact class's,
the test error is 2.1× it with a gain of 2.3 over order 0 (the exact class gains 5.2).  The band-field path is
wired correctly; what remains is a generalisation gap of the learned coefficient functions (7 LECs in the exact
class against ~10⁴ parameters here, 48 training clusters), which more clusters or weight decay would close.
The loss was still falling (9.2e-7 at step 899, halving every ~250 steps).

The node read-out's failure is informative: the order-2 operators F_a T_{abcd} ∂_c∂_d F_b need
Σ_j w(r_ij) n̂_ij^{⊗4}, an L = 4 environment tensor, which scalar / vector / rank-2 node channels cannot
represent — the body-ordered pair read-out (radial functions times powers of the pair direction, the
Taylor class on the physical structure of `x2-protocol.md` §1.3) is the right implementation of F_s.

## v0.0.2 — E1 / E2 on the published Ar₂ and Ne₂ potentials (K = 4)

`scripts/dimer_ladder.py --truth published --seeds 4 --steps 1500 --lbfgs 300`; logs and json in `results/`
(`e1_Ar2_published_K4`, `e1_Ne2_published_K4`, `e2_NeAr_joint_M6_freeK`, `e2_NeAr_joint_M6_oneosc`).  Full
discussion against the pre-registration in the project note `e1-e2-results.md`.

| rung | Ar₂: rel. err 20 / 300 Å, W/\|f*\| 20 Å, q 20 / 300 Å, slope | Ne₂: the same | branch |
|---|---|---|---|
| M_inf | 1.000 / 1.000, 0, –, – | 1.000 / 1.000, 0, –, – | 3 ✓ |
| M_G | 1.5e4 / 1e13, 3.6e3, −4.0 / −1.03, +7.4 | 1.2e4 / 5e12, 3.5e3, −2.7 / −0.92, +7.6 | 1, q → −1 ✓ |
| M_A (4 Å, N = 4) | 0.998 / 1.000, 1.4e-4, 38.7 / float floor | 1.000 / 1.000, 3.9e-4, 43.4 / floor | 3 after the burst ✓; dq/dR′² = 0.131 (Ar₂), 0.129 (Ne₂) vs 2/ℓ² = 0.125 |
| M_6 | 0.241 / 0.265, 6.2e-4, 6.00 / –, +0.00 | 0.153 / 0.163, 5.9e-2, 6.00 / 6.00, +0.00 | 2 ✓; Ĉ₆/C₆ = 1.265, 1.163 (predicted 1.21, 1.10 ± 0.05: +5 % systematic ✗) |
| M_16 | identical to M_6 seed by seed; max\|q_i\| = 0 | – | ≡ M_6 ✓ (Coulomb channel dead on homonuclear dimers) |
| M_16p (q = 0, α from static α₀ + DOSD C₆) | 0.0126 / 0.0068, 0 | 0.0050 / 0.0039, 0 | 2 with zero fibre ✓ |

E2 (joint Ne₂ + Ar₂ fit of M_6; Casimir–Polder C₆ from the learned free-atom α(iω)):
free K = 8: Ne–Ne 7.36 ± 0.37, Ar–Ar 81.70 ± 0.79, **Ne–Ar (unseen) 18.78 ± 3.18** (DOSD 6.383, 64.30, 19.50);
one-oscillator: 7.21 ± 0.14, 81.13 ± 0.10, **21.30 ± 1.00**.  The cross C₆'s seed spread (17 % free, 5 %
one-oscillator) is the measured gauge freedom; α₀ is not identified from dimer energies (Ne 2.66, Ar 5.28
against 2.67, 11.08 with the one-oscillator prior).

**The +5 % C₆ offset, resolved** (`results/c6bias_Ar2_M6_rcut{5.0,7.0}`): trained Ĉ₆/C₆ at r_c = 5.0 / 6.0 / 7.0 Å
= 1.372 / 1.265 / 1.186 (two seeds agree to four digits).  A scan of the training loss with α pinned puts its
minimum at 1.37 / 1.26 / 1.18 — the energies + forces objective — while the energies-only minimum is at
1.31 / 1.21 / 1.15, the numbers the pre-registration quoted.  The forces (∝ R⁻⁷) weight the inner window where
C₈/C₆R² is largest; at r_c = 5.0 Å E₀ sees no pair in the window, so nothing else is involved.  Ne₂: objective
minimum 1.125 (energies only 1.105); seeds at 1.120, 1.133, 1.149 and one unconverged seed at 1.251.
Linear-class predictions must be computed under the training objective, forces included, and seeds need a
convergence criterion before averaging.

## v0.0.3 — the L6b rung M_68 (C₆ + C₈ bands) on Ar₂ and Ne₂ (K = 4)

Pre-registered in the project note `e1-m68-preregistration.md` with the linear-class minimum computed under the
training objective (energies + forces, nodes beyond r_c): Ar₂ Ĉ₆/C₆ = 0.958, Ĉ₈/C₈ = 1.455; Ne₂ 0.984, 1.321.
`results/e1_{Ar2,Ne2}_published_M68_K4`.

| system | window rmse | Ĉ₆/C₆ per seed | Ĉ₈/C₈ per seed | rel. err 20 / 300 Å | W/\|f*\| 20 / 300 Å, slope | q 10 → 300 Å |
|---|---|---|---|---|---|---|
| Ar₂ | 1.2–1.7e-8 | 0.957–0.963 (pred. 0.958 ± 0.03 ✓) | 1.433–1.460 (pred. 1.455 ± 0.10 ✓) | 0.031 / 0.040 (pred. 0.034 / 0.042 ✓) | 2.4e-3 / 2.7e-3, +0.02 | 4.84 → 6.00 |
| Ne₂ | 1.1–2.4e-8 | 1.02, 1.04, 0.954, 0.965 | 0.87, 0.87, 1.56, 1.50 | 0.0035 / 0.0052 (pred. 0.013 / 0.016) | 3.8e-2 / 4.2e-2, +0.01 | 5.07 → 6.00 |

Ar₂: every number inside its tolerance; the C₁₀–C₁₆ truncation loads onto C₈ (+45 %) and pulls C₆ 4 % low, as
computed.  Ne₂: the two parameters on 16 nodes (0.34 octaves) beyond r_c are ill-conditioned — the seeds split
into two groups along the C₆–C₈ valley (the better-converged pair at 0.96 / 1.53, the other at 1.03 / 0.87),
the C₈ prediction fails (1.32 ± 0.10 against 1.53 for the converged pair) while the asymptotic C₆ holds to 3 %;
reported as such.  One wrong prediction on both systems: q was predicted between 6 and 8 at 10–20 Å and is
instead 4.8–5.8, approaching 6 from below — the seeds' δC₆ and δC₈ are anticorrelated (the fibre runs along the
valley), so the spread |δC₆/R⁶ + δC₈/R⁸| is partially cancelled at short R′; the uncorrelated estimate was wrong.
Window rmse 50× below M_6's (the C₈ term absorbs the L6a misfit); the plateau level 2.6e-3 on Ar₂ is 4× M_6's,
the wider two-parameter fibre.

## v0.0.5 → v0.0.6 — E3 rehearsed without data: the synthetic polarisable water truth (`scripts/e3_water.py`, `sseft/water.py`)

Pre-registered in `notes/e3-water-preregistration.md` (§3; §6–§9 are the addenda of the far-field sequence,
each written before the run it predicts); the results note is `notes/e3-rehearsal-results.md`.  Tests: 34
(`pytest -q tests/`; the water truth, the fragment references, the near-source exclusion and the embedded dagger's
identity added).  Two
design changes the molecular case forced, both in the package: fragment references (`E_int = E(all) −
Σ_f E(f)`, the model's own fragment energies at their own geometries; without them a learned monomer energy
left a flat 10⁻³ E_h tail under every rung) and the near-source switch in the band-field input
(`|E_near + E_far|²` carries a term linear in the far field with an environment-dependent coefficient — a
spurious permanent dipole of ~0.5 kcal/mol at 3 Å for a rigid water).

**Dimer, φ = 0, p⋆ = 3, K = 4** (`results/e3_pw_dimer_K4_part{1,2}.log`; window [3.86, 6.95] Å, r_c = 6 Å):

| rung | window rmse | rel. err 20 / 300 Å | W/\|f⋆\| 20 / 300 Å, slope | q 10 → 300 Å | monomer dipole (truth 1.855 D) | pre-registered → verdict |
|---|---|---|---|---|---|---|
| M_∞ | 1.5e-4 | 1.000 / 1.000 | floor | – | – | branch 3 ✓ |
| M_G | 5.6e-6 (2 of 4 seeds excluded) | 415 / 1.1e8 | 1.2e3 / 1.6e8, +4.12 | −6.4 → −1.04 | – | branch 1, q → −1 ✓ |
| M_1† | 7.7–8.5e-6 | 1.53e-3 / 4.98e-7 | 0 | – | pinned | 1.5e-3 at 20 Å falling as R⁻³, spread 0 ✓ |
| M_1 | 8.1–11e-6 (1 excluded) | 3.4e-2 / 3.3e-2 | 1.63e-2 / 1.63e-2, +0.00 | 3.13 → 3.00 | 1.822 ± 0.013 D | branch 2 ✓; 1.857 D ± 3 %: magnitude ✓, sign of the bias ✗ |
| M_1μ | 4.7–7.8e-6 (2 excluded) | 1.7e-2 / 1.3e-2 | 2.9e-2 / 3.0e-2, +0.01 | 3.09 → 3.00 | 1.876 ± 0.019 D, q_O = +0.04 … +0.08 | same tail, split unidentified ✓ |
| M_A (4 Å, N = 4) | 2.2–3.5e-5 (1 excluded) | 1.07 at 15.5 Å, 1.00 beyond | floor beyond 27 Å | burst, q = 3 crossed at ~10 Å, dq/dR′² = 0.133 | – | R_q3 = 9.4 + (1–3) Å ✓, 0.125 ± 20 % ✓, branch 3 after the burst ✓ |

The wrong sign of M_1's dipole bias (measured λ = 0.982, class minimum under the objective 1.0065,
`scratch/lambda_hat.py`) has a verified cause: at every window node an intermolecular atom pair (the donor
H to the acceptor O, at R_OO − 0.96 Å) is inside r_c = 6 Å, so E₀ is silent at no node and absorbs part of
the band's R⁻³ energy on the identifying nodes.  Pre-registered check with r_c = 5 Å (11 nodes with every
pair beyond r_c): μ̂ = 1.867 D, the bias changing sign.  **Result: 1.864, 1.862, 1.858 D (one seed unconverged and
excluded) = 1.861 ± 0.003 D**, +0.3 %, the tail error of the mean 0.67 % at 300 Å (was 3.3 %), q = 3.00, slope +0.00;
M_1μ 1.870 ± 0.020 D (`results/e3_pw_dimer_rcut5.0_K4.log`).  The identifying nodes of a molecular dimer are
those with every intermolecular pair beyond r_c.

**Clusters, K = 2** (`results/e3_pw_clusters_K2*.log`; 36 training clusters n = 3–5, 8 hexamers held out;
the hexamers' non-additive energy has rms 1.287 kcal/mol = 9.1 % of the interaction energy): non-additive
rmse as a share of it — M_1† 88, 93 %; M_S0† 85, 73 % (pre-registered ≤ 30 % ✗); M_S2† 114, 120 % (no gain
over order 0 ✓, in fact a loss).  Small-cluster induction is near-field induction, E₀'s, and the training set
holds nothing that identifies the band-field coefficient (the dimer's far nodes carry ~10⁻⁶ E_h of
induction, below the window rmse).

**Far-field induction test, K = 2** (`results/e3_pw_far*.log`; a probe monomer at 6 / 7 / 8 / 10 Å from a
relaxed trimer, 8 placements per distance; the "induction" — the probe's interaction minus point-charge
electrostatics — is 13.9 % of the interaction at every distance; the reading is the rmse as a share of it):

| run | far-field training configurations | M_1† | M_S0† | M_S2† | M_1μ | M_S0μ |
|---|---|---|---|---|---|---|
| A (§6) | none | 112, 111 % | 80, 89 % (pred. ≤ 20 % ✗) | 238, 299 % (pred. = M_S0† ✗) | – | – |
| B (§7) | 16 from one core | 106, 99 % | 92, 82 % (pred. ≤ 30 % ✗) | 297, 370 % (pred. ≤ 1.5 × M_S0† ✗) | – | – |
| C (§8) | 16 from one core | – | – | – | 120, 79 % (pred. ≤ 30 % ✗) | 117, 65 % (pred. ≤ 15 % ✗) |
| D (§9) | 32 from eight cores | 98, 114 % | – | – | 86, 116 % (pred. ≤ 50 % ✗) | 80, 108 % |
| E (§10) | 32 from eight cores, weight ×10 | – | – | – | 124, 90 % | – |
| F (§11) | 32 from eight cores | M_1†ᵉᵐᵇ (embedded dipoles, no self energy): 140, 162 % (6 / 7 / 8 / 10 Å: 174–202 / 64–65 / 53–56 / 17 %) | – | – | – | M_S0†ᵉᵐᵇ 149, 158 % |
| G (§12) | 32 from eight cores | M_1†ᵉᵐᵇ + self energy: 48, 39 % (49 / 46 / 50 / 17; 39 / 37 / 49 / 17); **M_16†ᵉᵐᵇ: 21, 18 % (25 / 13 / 16 / 5; 20 / 16 / 9 / 5)** | – | – | – | – |

The constant 13.9 % share identifies what this "induction" is: not the probe's R⁻⁶ response to the core's
field but, dominantly, the interaction of the core's *pre-existing* induced dipoles (0.1–0.3 a.u. per oxygen
in a hydrogen-bonded trimer) with the probe's charges, ∝ R⁻³ — an environment-dependent source, v1's learned
μ_i, which a pinned-charge dagger cannot carry by construction and no degree-2 read-out at the probe can
either.  Run C's single training core showed the source map one environment and asked for a second (the
test was at fault; §9); run D corrects the design and the prediction fails again — for a reason the new training-
residual diagnostic shows: the learned-source rungs' residual on the far-field *training* configurations is
134–163 % of their own induction, and weighting those configurations ×10 (run E) leaves it at 113–170 %.  The
far-field signal (0.03–0.08 kcal/mol on a 0.1–0.6 kcal/mol interaction) sits below a floor of ~0.05 kcal/mol that
the learned-source class does not get under here, weighting or not.  The exact decomposition
(`scratch/far_decomposition.py`): piece (2) is 91 / 100 / 93 / 98 % of the induction rms at 6 / 7 / 8 / 10 Å, the
mutual response 40 / 16 / 14 / 5 %.  The embedded dagger (q and atomic dipoles pinned to the truth's
self-consistent induced dipoles of each molecule in its own cluster) reproduces the band's share exactly — beyond
r_c its probe interaction equals electrostatics + piece (2) to 1e-6 kcal/mol with untrained parameters
(`scratch/emb_check.py`) — but needs two more pinned inputs to be a dagger: the polarisation work ½|μ|²/α per atom
(`pin_eself`; without it the band double counts the induction inside the cluster and the 6 Å error is 174–202 %),
and the dispersion band on a pinned α_O(iω) (without it 12.5 % of the induction at 10 Å is missing).  With all three,
M_16†ᵉᵐᵇ's error is the mutual response alone: 5 % at 10 Å (computed 4.6), 9–16 % at 7–8 Å, 20–25 % at 6 Å.

**The embedded dagger on the dimer and the clusters, and the band edge** (`results/e3_pw_dimer_embself_K2.log`,
`results/e3_pw_clusters_embself*_K2.log`): dimer window rmse 9.5e-7 E_h (10× below every other rung), relative
error beyond r_c 8.4e-7 at 8 Å, 5.9e-8 at 20 Å, 9e-10 at 98 Å, spread 0.  Clusters at ℓ₁ = 1.5 Å: non-additive
rmse 80–81 % of the non-additive energy (pre-registered ≤ 25 % ✗) with dimer rmse 0.05 kcal/mol — the
hydrogen-bond partner's field at 1.9 Å is only 64 % long-range at that band edge, so the cluster's induction is
E₀'s and unlearned; **at ℓ₁ = 0.75 Å (pre-registered ≤ 25 %): non-additive rmse 9 and 4 %, hexamer rmse 0.078 /
0.061 kcal/mol (every rung at ℓ₁ = 1.5 Å: 0.50–0.88), dimer rmse 0.02 / 0.01.**  The band edge of a
hydrogen-bonded system sits below the hydrogen bond; the real E3 runs at ℓ₁ = 0.75 Å.

## v0.0.6 → v0.0.7 — E3-R: the band-field response tested explicitly (`scripts/e3_water.py --part ion`, `sseft/linear.py`)

Pre-registered in `notes/e3r-bandfield-response-preregistration.md` (§3: the order-0 ceilings computed from the
truth; §4: predictions; §6–§10: five addenda, each written between the runs); results in `notes/e3r-results.md`.
Design: permanent sources (the isolated monomer's charges and the ion's charge) pinned with the dispersion band
on the pinned α_O, the band edge ℓ₁ = 0.75 Å, the own fragment excluded from the band-field input (new,
`Rung.bf_fragments`, tested open and periodic), and an ion probe in the truth (a non-polarisable unit charge;
`sseft.water.ION`) whose induction signal at 6–12 Å from a trimer is 0.15–1.0 kcal/mol, 10–60× the fit floors.
The order-0 read-out's computed ceiling is the first-order induction E_ind1: 71 % of the hexamers' non-additive
energy, 85–93 % of a water probe's induction, 86–98 % of the ion's.

**Training the read-out took five rules, each bought with a failed run** (the runs are in `results/e3r_ion_l1_0.75_K2_*.log`):
field tensors in units of E_ref = 0.01 a.u. and the output in units of e_scale (without: a_eff/α = 0.21, the
coefficient never reached); output layers starting at zero (without: the fit collapsed on the ion at 2 Å, clusters
at 3.3 kcal/mol); the read-out frozen during Adam (without: Adam's fixed steps wreck the near configurations,
clusters 1.9 kcal/mol); its order-0 sector set by the weighted linear least-squares solve of the objective
(`sseft.linear.solve_readout`, exact against `train.make_chunked_loss`; the full order-2 solve over-fits);
L-BFGS polish of everything (300 steps).

| reading (K = 2) | M_16† (no read-out) | M_16S0† (order 0) | M_16S2† (order 2) | ceiling / floor from the truth |
|---|---|---|---|---|
| hexamers' non-additive rmse, % of 1.287 kcal/mol — joint Adam, read-out unscaled, L-BFGS 150 | 106, 90 % | **36, 15 %** | 22, 19 % | first order 71 %, remainder 30 % |
| same, final schedule (frozen Adam → solve → L-BFGS 300) | 107, 91 % | 44, 51 % | 52, 51 % (order-0 solve; the full order-2 solve: 126, 69 %) | |
| hexamer rmse, kcal/mol (joint Adam / final) | 0.66, 0.59 / 0.65, 0.60 | 0.21, 0.16 / 0.32, 0.27 | 0.15, 0.14 / 0.40, 0.32 | |
| ion at 6 / 7 / 8 / 10 / 12 Å: rmse / induction, final schedule | 93, 87 % (100 % beyond r_c, as computed) | 42, 50 % | – | first order 95 / 95 / 93 / 89 / 86 % |
| same, + 72 configurations with the ion beyond r_c of every atom | – | **32, 34 %** (30 / 34 / 35 / 55 / 43; 34 / 33 / 31 / 40 / 36) | – | |
| response coefficient a_eff/α (monomer + ion at 20 Å) | – | 0.65, 0.61 → **1.05, 1.00** with the identification data | – | 1 |
| water probe at 6 / 7 / 8 / 10 Å: rmse / induction | 101, 101 % | 68, 68 % (floor-limited: the induction is 1–4× the fit floor) | – | first order 85–93 % |

The read-out learns the band-field response: the response coefficient read on an isolated monomer with
nothing else in play is 1.05 and 1.00 of the truth's α once the training set holds configurations in which the
source is beyond r_c of every atom (14 such structures left it at 0.6–0.65, 86 brought it within 5 %); the
ion's induction error falls from 87–95 % to 32–34 %, the hexamers' non-additive error from 90–106 % to 15–51 %
(schedule-dependent). The errors above the computed floors are fit residuals on the far-field configurations
(33–45 % of their induction, 0.03–0.05 kcal/mol, five to ten times below the clusters' residual) that the
uniform objective does not reduce; the water probe's induction is at the floor. The learned-source tier is
unreadable on a charged system (the charge head's uniform neutrality shift spreads the ion's +1 over every atom:
M_1μ at 591 %) and is deferred until the ion's charge is pinned. Wrong predictions: eight, listed in the results
note; the one that mattered was the §3 "floor" of 30 % on the hexamers, beaten by one seed (15 %) because the
coefficients are environment-dependent.

## v0.0.7 → v0.0.8 — YAML configuration of the experiments; the neutrality shift per fragment (`sseft/heads.py`)

No experiment re-run; this entry records what changed in the code and which recorded numbers it leaves untouched.

**Configuration.** Every experiment is selected and configured from a YAML file (`configs/`, `scripts/run_experiment.py`,
`scripts/experiment_config.py`): the experiment, the water cluster data, the water model (architecture) and the training
schedule, each field mapped to the scripts' existing flags, explicit flags overriding YAML. `configs/water.yaml` is the
E3-R cluster run R1 under the final schedule (`M_16p`, `M_16S0p`, `M_16S2p`; ℓ₁ = 0.75 Å, no radial switch; the
pre-registered clusters; K = 2, Adam 1000 with the read-out frozen → order-0 linear solve → L-BFGS 300; batch 12, chunk 6),
i.e. the command of `notes/e3r-results.md` §1. Every rung's result now records the architecture as run under `model`
(sources pinned / learned / off, the neutrality shift, the band-field order, ℓ₁, the switch radius, r_c, F, ℓ_A) next to
the resolved `training` and `dataset` settings; cluster outputs and caches reject a dataset mismatch. One latent flag bug
fixed on the way: the near-source switch radius was `rs_over_l1` × the rung's *default* band edge (1.5 Å) rather than the
band edge in use — immaterial to every recorded run (all E3-R runs have `--rs_over_l1 0`; the rehearsal runs the default
ℓ₁), recorded as `near_source_switch_angstrom` from now on.

**The neutrality shift per fragment.** The charge head shifted the learned charges uniformly over the whole structure
(`Σ_i q_i = Q`), and the fragment references `E(f alone)` were shifted to the *structure's* total charge. On structures
of several fragments that is inconsistent in two ways: a molecule's charges depend on the other molecules' environment-
dependent `dq` (an intermolecular monopole of either sign; for a probe beyond r_c of a trimer the probe acquires
−Δ/4 and the trimer +Δ/4, a 1/R term the truth does not have), and on a charged system every fragment of the reference
is charged — the M_1μ ion result of v0.0.7 (591 % of the induction, `notes/e3r-results.md` §4(7)). Now the shift is taken
fragment by fragment to each fragment's own total charge (`Structure.frag_charges`; the waters 0, the ion +1;
`Rung.frag_neutral`, `--charge_neutrality fragment|structure`): a fragment beyond r_c of everything else carries
exactly its isolated charges, the ion exactly +1, and `E_int = E(all) − Σ_f E(f)` cancels the intramolecular band energy
exactly (tests: `tests/test_fragment_neutrality.py` — per-molecule sums < 1e-12; a monomer + ion at 40 Å: the monomer's
charges equal the isolated monomer's to 1e-12 and E_int equals the inter-fragment Coulomb band to 1e-12, neither of
which holds under the old shift; forces against finite differences; atomic structures unchanged to 1e-14).

**What it touches.** Nothing pinned: every E3-R number (the daggers `M_16†`, `M_16S0†`, `M_16S2†`, `M_16†ᵉᵐᵇ`) and the
atomic ladders (E1, E2, L6b) are bit-for-bit the same models. The learned-source rungs on multi-fragment structures —
`M_1`, `M_1μ` on the water dimer and clusters, `M_1μ` / `M_S0μ` on the far-field tests of v0.0.6, `M_1μ` on the ion — are
now different models; their v0.0.5–v0.0.7 numbers stand as recorded under the old shift (reproducible with
`--charge_neutrality structure`), and the learned-source tier on the ion, deferred in v0.0.7, is runnable.

### Tests (`pytest -q tests/`, 235 tests)

The 34 physics tests of v0.0.7, 196 configuration tests (selection, data, model, training, dispatch — the expensive
parts mocked) and 5 fragment-neutrality tests.

## v0.0.8 → v0.0.9 — E3-Q set up: q-AQUA v1 as the truth (`sseft/qaqua.py`, `external/qaqua/`, `configs/water_qaqua.yaml`)

No experiment run yet; pre-registered in `notes/e3q-preregistration.md` with the numbers computed from the PES
(`scratch/e3q_preregistration.py`).

**The truth.** q-AQUA v1 (Yu et al. 2022) built with gfortran through a C interface that initialises once and re-sizes
q-AQUA's work arrays for any number of waters (`external/qaqua/build.sh`, `qaqua_capi.f90`): the authors' trimer and
prism-hexamer benchmarks reproduced to the printed 1e-8 in every energy and gradient component; two monomers 12 Å
apart interact by exactly their LTP2011 point charges (4e-13); the energy's rounding noise is 2e-11 (dimer) to 8e-11
(hexamer) hartree, so finite differences below 1e-3 bohr are noise-dominated while the gradient integrates to the
energy to within the noise. On rigid monomers at the harness geometry the interaction energy is q-AQUA minus its 1-body
term (`sseft.water.QAquaTruth`); the generators of `sseft.water` take a truth (PW by default, bit-for-bit as before:
`tests/test_water_truths.py` holds values recorded from v0.0.8).

**The experiment.** `configs/water_qaqua.yaml` runs (a) the dimer ladder at φ = 0 (R_e = 2.9346 Å; window
[3.96, 7.13] Å; r_c = 5 Å for 12 identifying nodes; M_∞, M_G, M_A, M_1, M_1μ, M_1†; K = 8) and (c) the clusters (the
E3-R design and schedule at ℓ₁ = 0.75 Å; M_∞, M_1†, M_S0†, M_S2†, M_1μ; K = 4), every cluster model also read on the raw
CCSD(T) 2-/3-/4-body sets of the q-AQUA repository (near-rigid frames inside the training domain: 4940 / 4673 / 267),
the 3-body set by largest O–O distance — beyond the PES's switch at 7–9 Å the CCSD(T) labels are not zero, the PES is.
The harness's configuration gained several water parts in one file (`experiment.part` as a list, per-part overrides
under `parts`, `run_experiment.py --out_dir` running them in sequence after `--validate_only` checks every part), the
water `truth` mapping and the dimer design as a `data` mapping; trained parameters are saved per seed on q-AQUA.

**The predictions that matter** (§4 of the note): M_1† exact on the tail (≤ 1e-8 from the 8 Å row); M_1's learned
dipole biased by the window, not the class — the identifying nodes lie in the CCSD(T) fit, 13–24 % away from the point
charges, and the class minimum with a linear charge response is 1.763 D against 1.851 (registered 1.71–1.82 D), the
alternatives 1.47 D (the response not learned) and 2.10 D (forces ignored) being diagnostic; M_S0† at 25–55 % of the
hexamers' non-additive energy (0.915 kcal/mol; fixed-coefficient floor 20 %); and on the raw CCSD(T) trimers beyond
the PES's switch (7–9 Å: the PES 48 %; beyond 9 Å: 100 %), M_S0† below the PES — a model trained on q-AQUA carrying
many-body physics that q-AQUA drops.

### Tests (`pytest -q tests/`, 279 tests; the 10 q-AQUA tests are skipped without the build)

v0.0.8's 236, the q-AQUA driver and truth (benchmarks, atom order, separated monomers, the gradient by path
integration, the exact many-body decomposition, the pre-registered R_e / dipole coefficient / charges / raw-set count,
the model-side subset expansion vanishing for a pairwise model), the multi-part configuration (merging, refusals,
`--validate_only`, the dispatcher's validate-then-run sequence), and the PW generators against v0.0.8's values.

### Build fix: the q-AQUA library carries its Fortran runtime (no numerical change; 285 tests)

The first HPC run stopped at `ctypes.CDLL`: `libgfortran.so.5: cannot open shared object file`. `libqaqua.so` was
linked against the runtime of the compiler that built it, which the build's shell could see (the compiler's module or
conda env) and the run's could not. `external/qaqua/build.sh` now copies the runtime the library needs (libgfortran,
and libquadmath where the compiler uses it) to `<build>/runtime`, links with that directory in a DT_RPATH
(`$ORIGIN/runtime`: it also serves libgfortran's own libquadmath and is not overridden by `LD_LIBRARY_PATH`), and fails
unless `ldd` resolves every library with `LD_LIBRARY_PATH` unset; `--relink` repairs an earlier build in seconds (no
download, q-AQUA not recompiled). `sseft.qaqua.load_library` preloads the bundled runtime should the RPATH not serve
and otherwise says how to repair the build, and `qaqua.py --check` prints which runtime was loaded. Checked with the
system's libgfortran and libquadmath removed (a runtime needing libquadmath, as GCC ≤ 12's): the benchmarks and the
q-AQUA tests pass on the relinked build. Tests: `tests/test_qaqua_loader.py` (the loader with a fake `ctypes.CDLL`,
the script's syntax) and the build's runtime resolution in `tests/test_qaqua.py`.

## v0.0.9 → v0.0.10 — E3-Q read; E3-QP set up: q-AQUA-pol as the truth, hundreds of training clusters, the probe reading

**E3-Q read** (`notes/e3q-results.md`, the run of 14 Oct): the far-field reading registered as the sharpest held —
beyond 9 Å, where q-AQUA's 3-body term is zero, M_S0† and M_S2† cut the error on the raw CCSD(T) trimers from 100 to
69 % on every seed — but everywhere the truth has many-body energy it lies within E₀'s reach, and M_∞ beat every
long-range rung on the hexamers (54 % against M_S0†'s 70 %); M_1's dipole (1.683 ± 0.058 D against 1.71–1.82) tracked
the window fit across seeds (unconverged at L-BFGS 300). q-AQUA v1 has no polarisation at long range, so it cannot be
the truth of a long-range polarisation test.

**The truth.** q-AQUA-pol (Yu et al., JCTC 2023; github.com/jmbowma/q-AQUA-pol, CC0): TTM3-F everywhere — site
charges on H and an M-site, one Thole-smeared polarisable site per molecule with self-consistent induced dipoles and
no cutoff, an O–O C₆ term — plus CCSD(T) corrections switched off by 7 Å. Built by `external/qaqua/build_pol.sh`
through `qaqua_pol_capi.f90` (v1's names and conventions, plus TTM3-F's pieces and induced dipoles); the authors'
hexamer reproduced (6e-9 kcal/mol, gradients within 5e-9), TTM3-F's electrostatics, induction, C₆ term and induced
dipoles at 12 Å recomputed independently to 2e-13. Against the raw CCSD(T) trimers its error is 22 % at 7–9 Å and
21 % beyond 9 Å (v1: 48 and 100 %). `sseft.qaqua.QAquaPol`, `sseft.water.QAquaPolTruth` (`truth.name: qaqua_pol`);
the pinned charges are the dipole-surface charges (TTM3-F's dipole, not its M-site quadrupole: no dagger is exact on
this tail, and the daggers' errors are computed), the M_16 daggers pin TTM3-F's α and C₆, the embedded daggers are
refused. The build scripts share `external/qaqua/runtime.sh` (the runtime bundling of the v0.0.9 fix).

**The experiment** (`configs/water_qaqua_pol.yaml`, `notes/e3qp-preregistration.md`): the dimer ladder as E3-Q plus
M_16†, L-BFGS 1000; the clusters with 300 training clusters and 160 probe configurations (a relaxed trimer and a
molecule at 8–15 Å; `data.probe_*`, any truth), 24 test hexamers and dimers and 80 test probes, rungs M_∞, M_1†,
M_S0†, M_S2†, M_1μ, M_16†, M_16S0†, Adam 2000 (batch 32) → linear solve → L-BFGS 500. The probe reading — the probe's
interaction and its non-additive part, the long-range many-body induction — is new; the raw CCSD(T) readings are
E3-Q's.

### Tests (`pytest -q tests/`, 306 tests; the 18 q-AQUA and q-AQUA-pol tests are skipped without their builds)

`tests/test_qaqua_pol.py` (the benchmark and TTM3-F's long range, the corrections vanishing beyond 7 Å, the gradient
by path integration, the pre-registered constants, the probe reading on the truth, the held-out counts) and
`tests/test_water_pol_config.py` (the refusals, the probe data's validation and settings, the shipped config, the
pinned oscillator with a truth's α and C₆, the PW probe generator against values recorded at 4a81a84).

## v0.0.10 → v0.0.11 — E3-QP read; E3-QP2 set up: the truth's charges exactly, the response matched on the far field, the mutual response

**E3-QP read** (`notes/e3qp-results.md`, the run of 15 Oct): the read-out carries far-field many-body induction — on
the probes beyond r_c every read-out rung removes 40–50 % of the non-additive energy that M_∞ and the daggers cannot
touch, and beyond 9 Å M_S0† cuts the CCSD(T) trimers' error from 100 to 57 % — but at half strength, learned from the
clusters rather than the far field (worse than a fixed first-order form, training probes = test probes, order 2 ≈
order 0). The daggers reproduced their computed tails; M_1μ's dipole and tail are the best learned-source result so
far (1.90 D; 1–4 % from 10 Å). Found after the run: the M_16 rungs' raw 2-body readings lacked their dispersion band
(a reading error, fixed: every reading applies the rung's pins; `scratch/e3qp_reread_2b.py` re-reads the saved models);
q-AQUA-pol's energy-only routine leaves the switch of its 3-body blend (largest O–O 5.0–5.5 Å) unset — the labels came
from the gradient routine and are unaffected, the PES's reference error in the 3-body 5–7 Å bin was 0.0097 for 0.0084
kcal/mol; and, computed on the truth, the probes' non-additive energy is TTM3-F's induction, first order to 90 %, through
α²T to 99 %.

**The harness.**
- *Site models as pinned sources* (`Rung.msites`; `Structure.pinned` q_site, vsite_w, vsite_q, vsite_frag): charges on
  the atoms and on virtual sites placed linearly from them, in the Coulomb band and the band field (sources other than
  the evaluation points: `bandfields.band_field_tensors_from`); `QAquaPolTruth.site_model` gives TTM3-F's H charges and
  M-site. On q-AQUA-pol the dagger `M_16pm` misses the dimer tail by the induction alone (0.6 % at 7.8 Å, against 14 %).
- *The mutual response* (`Rung.bf_mutual`; `bandfields.band_dipole_tensor`, `mutual_response`): the order-0 read-out
  written as local polarisability tensors C_i, their induced dipoles coupled through the band kernel's dipole tensor
  between fragments — self-consistent (−1) or the series through order k; at order 1 it is the read-out of before to
  rounding.
- *The species read-out* (`Rung.bf_species`, `bandfields.init_readout_species`): coefficients from fixed species
  features with a fixed unit, independent of E₀ and of the seed.
- *Subtraction groups* (`Structure.sub`): the model's energy E(all) − Σ_g E(group g) — a probe's interaction energy —
  and `loss.far_labels: interaction` labels the training probes so.
- *The solve* (`sseft.linear`): every order's columns (`orders="all"`), Gauss–Newton steps (`iterations`), the ridge
  chosen on held-out groups and kept (`ridge_grid`, `groups`), the Jacobian by reverse mode per structure (1 + 3N
  passes instead of one per coefficient; energies only: one); `T.fit` takes structure weights, a subset, the forces'
  weight in the solve, `readout_first` (the solve before Adam) and `lbfgs_freeze_readout`; `readout.stage: far_first`
  matches the read-out on the training probes beyond r_c, energies only.
- *The truth*: q-AQUA-pol's energy is its gradient routine's (`QAquaPol.interaction_energy`); the energy-only routine
  drives the Metropolis relaxation only (`sampling_energy`), so the data sets reproduce; `QAquaPol.induction` re-evaluates
  TTM3-F's induction from its sites, self-consistent or through order k in α (to 1e-15 of the library).
- `model.response_edge_angstrom` (the read-out's own band edge), training probes on cores of several sizes
  (`data.probe_train_core_sizes`), the C rungs' probes read at first and second order of their own response.

**The experiment** (`configs/water_qaqua_pol2.yaml`, `notes/e3qp2-preregistration.md`): the dimer's exact daggers;
the clusters with E3-QP's data plus 384 training probes on 48 cores of 3–5 molecules, rungs M_∞, M_16†, M_16†ᵐ, M_16C0†
(the control: q3), M_16S0†ᵐ, M_16C0†ᵐ, M_16S2†ᵐ, M_16C2†ᵐ. The matched responses are computed before the run: on the
test probes at 10–15 Å they leave 3–11 % of the non-additive energy (M_16C2†ᵐ 4 / 5 / 3 %; E3-QP's read-outs 50–61 %),
on the CCSD(T) trimers beyond 9 Å 17–25 % (the PES 21 %), and the same response on q3 19–24 %.

## v0.0.11 → v0.0.12 — E3-QP2 read; the short range diagnosed; E3-QP3 set up

**E3-QP2 read** (`notes/e3qp2-results.md`, the run of 19–20 Oct): every far-field reading computed before the run came
out on every seed — the exact daggers' dimer tails, the probes at 10–15 Å for every rung (M_16C2†ᵐ 4 / 5 / 3 %; E3-QP's
read-outs 50–61 %), the C rungs' truncations — and on the CCSD(T) trimers beyond 9 Å the read-outs sit at the PES's own
error (17–25 % against 21 %; E3-QP 57–59 %). The self-consistent response pays off through E₀: C beats S on every seed
on the hexamers (M_16C2†ᵐ 15.8 %, the only rung clearly below M_∞'s 22.5) and on the raw 4-body (63 against 110–139 %).
Short of it: the raw 2- and 3-body readings below 5 Å, where every pinned rung trailed M_∞.

**The short range diagnosed** (`scratch/e3qp3_shortrange_diagnostic.py` on the saved models, 21 Oct; §3.4–3.5 of the
results): the raw frames are near-rigid, not rigid (the truth moves 0.090 kcal/mol rms on the 2-body set with the
monomers' distortions); the raw sets were read with the pinned charges at each frame's own geometry while E₀ learned the
truth's charge flux from the internal forces (72 % of the training forces) — a double count, 0.02–0.04 kcal/mol of the
raw 2-body reading; read with the charges the models were trained with, every pinned rung beats M_∞ on the raw dimers at
O–O ≥ 2.7 Å (0.103–0.151 against 0.159 kcal/mol), and 56–82 % of their squared error sits in the 5.6 % of compressed
dimers at 2.3–2.7 Å, where the training clusters hold 28 pairs; E₀ fits its own training clusters to 0.17–0.26 kcal/mol,
the test errors' size, the loss's per-atom energy term two orders of magnitude below its force term.

**The harness.**
- *Contact configurations* (`W.contact_configurations`; `data.contact_dimers`, `contact_trimers`, `contact_oo_angstrom`,
  `contact_seed`, `contact_max_pair_kcal`, `contact_min_atom_distance_angstrom`): rigid dimers and trimers at a
  hydrogen-bond contact or closer under a pair-energy cap, added to the clusters part's training set; without them the
  dataset settings are those of before.
- *The pins as trained* (`truth.heldout.pin_charges: rigid`, `--heldout_pin_charges`; `model_nbody(rigid=True)`,
  `W.pin_site_model(rigid=True)`, `W.rigid_molecule_charges`): the held-out frames read with the rigid monomer's charges;
  `frame` (the default) keeps v0.0.11's reading.
- *Readings by the closest contact* (`QA.smallest_oo`; `heldout_metrics` `by_smallest_oo_angstrom`: below 2.7, 2.7–3.0,
  beyond 3.0 Å).
- *Rungs with their own band edge* (`e3_water.RUNG_BAND_EDGE`): `M_16pm_e1`, `M_16C2pm_e1` at ℓ₁ = 1.0 Å, the read-out at
  the run's band edge.
- `scratch/e3qp3_shortrange_diagnostic.py` reads any clusters run: its rungs, seeds and sets from the command line or
  the run's `clusters.json`, its flags checked against each rung's `model` record.

**The experiment** (`configs/water_qaqua_pol3.yaml`, `notes/e3qp3-preregistration.md`): E3-QP2's data and matching plus
600 contact dimers and 200 contact trimers at O–O 2.3–3.0 Å, the energy weight 100, Adam 4000 and L-BFGS 1000, the pins as
trained in every reading; rungs M_∞, M_16†ᵐ, M_16†ᵐ_e1, M_16C2†ᵐ, M_16C2†ᵐ_e1, 4 seeds; the diagnostic on every model after
the run (`run_e3qp3.sbatch`).

Tests: `tests/test_water_pol3_config.py` (the shipped config, the contact generator and its refusals and validation, the
rungs' own band edge, the readings' pins as trained, the bins by the closest contact); 362 tests, 340 pass and 22 are
skipped without the q-AQUA builds (14 min on one CPU).

## v0.0.12 → v0.0.13 — E3-QP3 read; E3-QP4 set up

**E3-QP3 read** (`notes/e3qp3-results.md`, the run of 22 Oct): the 2-body short range is fixed — the compressed raw
dimers (O–O 2.3–2.7 Å) at 0.11–0.13 kcal/mol for every rung (E3-QP2 0.41–0.95), every pinned rung below M_∞ on the raw
dimers on every seed (0.090–0.098 against 0.113) — and the far field came out exactly as computed. Short of their
registered values: E₀'s own training fit (0.13–0.16 for the pinned rungs; the energy weight traded the forces for the
energies), the hexamers (M_16C2†ᵐ 0.189), the test dimers and the raw 3-body, where the pinned rungs trail M_∞ (0.14–0.15
against 0.10), most at the closest contacts. Computed after the run: the matched read-out's 3-body is TTM3-F's induction
beyond 3 Å but 0.83 of it at the hydrogen-bond contact and 0.68 below 2.7 Å, and the loss's 1 / n_atoms² weighting let
the 800 contact configurations carry 58–77 % of the energy term.

**The harness.**
- *The contact configurations' energy weight* (`training.loss.contact_energy_weight`, `--w_contact_energy`;
  `Structure.energy_weight`, applied by `e3_water.weight_contact_energies`): a weight on their energies alone — the
  energy term is a weighted mean over structures in the loss (`train.make_loss_sums`) and in the read-out's solve
  (`linear.solve_readout`); their forces keep their weight. Refused without contact configurations.
- *A rung with the read-out's own band edge* (`e3_water.RUNG_RESPONSE_EDGE`): `M_16C2pm_r1`, M_16C2pm's read-out at
  1.0 Å, the pinned bands at the run's.
- `scratch/e3qp2_matched_response.py` and `scratch/e3qp3_response_contact.py` take E₀'s width (`--F=`; the species
  read-out's random features share it) and the read-out's band edge (`--edge=`).

**The experiment** (`configs/water_qaqua_pol4a.yaml`, `configs/water_qaqua_pol4b.yaml`, `notes/e3qp4-preregistration.md`):
two jobs on E3-QP3's data, matching and readings, rungs M_∞, M_16†ᵐ, M_16C2†ᵐ, M_16C2†ᵐ_r1, 4 seeds. Job A: E₀'s width
32 (E3-QP3: 16). Job B: job A with the contact configurations' energies at weight 0.125 (equal weight with the relaxed
clusters at equal errors). Computed before training: at width 32 the matched far field is E3-QP3's at the printed digit
(M_16C2†ᵐ_r1: 3 / 3 / 2 % at 10 / 12 / 15 Å), the read-out's near field a little farther from TTM3-F's (the hexamers'
many-body 29 against 21 %), and the 1.0 Å edge brings it closer (15 %).

Tests: `tests/test_water_pol4_config.py` (the two shipped configs and that each job is one change, the rung with the
read-out's own band edge, the contact energy weight's field, validation and application, the weighted energy term in
the loss and the solve, the contacts weighted alone in a cluster run); 371 tests, 349 pass and 22 are skipped without
the q-AQUA builds (14 min on one CPU).

## v0.0.13 → v0.0.14 — E3-QP4 read; E3-QP5 set up

**E3-QP4 read** (`notes/e3qp4-results.md`, both jobs of 22 Oct on one H200 each; 43 of 55 checks as registered).
Job A (E₀'s width 32): every rung's training energies and forces improved together (−10 to −19 %), the test errors less
(−3 to −16 %), the raw 4-body rose — the width a small limit. Job B (the contact configurations' energies at weight
0.125): every pinned rung improved on all but the contacts — the relaxed training clusters −26 to −33 %, their forces −8
to −12 %, the hexamers −7 to −10 %, the raw 3-body −4 to −8 % — and the compressed dimers held; M_∞ traded its 2-body
(+19 %) for its clusters, its hexamers flat. M_16C2†ᵐ of job B is the best model of the series: hexamers 0.160 kcal/mol
(E3-QP2 0.201), their non-additive energy 13.1 % (M_∞ 22.8 %), raw 2-body 0.082 (M_∞ 0.113). The pinned rungs' raw
3-body over M_∞'s did not move with either change (1.33–1.53): M_16†ᵐ's deficit is E₀'s, largest on the near-rigid
trimers' rigid part (1.51×), narrowed there by the C rungs' read-out (1.25 / 1.15×), which adds its own below O–O 2.7 Å.
The read-out at 1.0 Å (M_16C2†ᵐ_r1) is a trade: better on the raw sets on 7–8 of 8 seeds, worse on the hexamers on 6–7
of 8. The far field as computed in both jobs, to the same digits.

**The harness.**
- *E₀'s view of the pinned field* (`Rung.e0_field`, `e0_field_on`, `e0_field_off`, `e0_field_unit`): E₀'s site energies
  read the potential, field and field gradient of the other fragments' site-model charges at every atom
  (`bandfields.local_field_tensors`: the band kernel at ℓ₁, analytic, every source's share weighted by `bandfields.taper`,
  a C² smoothstep that ends inside E₀'s cutoff), through `heads.field_energy`: an MLP of E₀'s invariants, the potential,
  E₀'s vector and tensor channels contracted with the field and its gradient, and the two squares, less the same MLP at
  zero field — the term vanishes where no source is in reach and starts at zero (its output layer), its parameters
  (`params["field"]`) drawn on their own key so that every other parameter is the base rung's. Refused without a site
  model.
- *Rungs* (`e3_water`): `M_16pm_f`, `M_16C2pm_f` (the bases with the field term) and `M_inf_f` (the field term on the
  pinned charges with no bands, `Rung.coulomb_energy` off); the taper at r_c − 1.5 to r_c − 0.5 Å
  (`e3_water.E0_FIELD_TAPER`, set by `configure`); the model record carries the taper, the unit and an absent Coulomb band.
- `scratch/e3qp3_shortrange_diagnostic.py`: `--save_frames` writes every frame's n-body energies (each model's on the
  frame, its rigidified twin and with the pins as trained; the labels, the truth's, the positions and O–O distances; the
  hexamers' energies and 2-body parts) to `<out>_frames.npz`; the run's taper checked against the flags.

**The experiment** (`configs/water_qaqua_pol5.yaml`, `notes/e3qp5-preregistration.md`): E3-QP4's job B with rungs
M_16†ᵐ, M_16†ᵐ_f, M_16C2†ᵐ, M_16C2†ᵐ_f, M_∞_f, 4 seeds; M_∞ is job B's, the bases run again as the controls; the
diagnostic with `--save_frames` after the run (`run_e3qp5.sbatch`). Computed before training
(`scratch/e3qp5_preregistration.py`): every probe at 10–15 Å lies beyond the field term's reach, so the far field there is
the bases'; on the 4673 raw trimers one effective polarisability per species on the input's first-order cross term
leaves 0.114 of the 3-body's 0.623 kcal/mol rms (82 % explained; below O–O 2.7 Å 0.143 of 1.268) — as well as M_16†ᵐ's
E₀ does (0.115) — where TTM3-F's whole 3-body induction explains 54 %; a training step costs 0.9–1.1 times the base's
(`scratch/e3qp5_field_timing.py`).

Tests: `tests/test_e0_field.py` (the rungs that existed against v0.0.13's golden energies and forces; the field rungs
configured and recorded; a field rung at initialisation its base, digit for digit; the term local — a probe beyond r_c
and an isolated molecule as with the base rung, with every parameter switched on; the tapered shares against the band
field by autodiff and cut beyond the taper; the taper C²; forces against central differences; invariance under rotation,
translation and the molecules' order) and `tests/test_water_pol5_config.py` (the shipped config is job B's but for its
rungs; refused without the site model); 382 tests, 360 pass and 22 are skipped without the q-AQUA builds (13 min on
one CPU).

## v0.0.14 → v0.0.15 — E3-QP5 read; E3-QP6 set up

**E3-QP5 read** (`notes/e3qp5-results.md`, two jobs of 23 Oct split by rung, one H200 each, 2.5 and 2.8 h; 18 of 24
checks as registered). (b) holds: given the other molecules' pinned field, M_16†ᵐ_f's raw 3-body on the near-rigid
trimers 0.110 → 0.062 kcal/mol (paired −32 to −48 %), all raw trimers 0.117 → 0.078, below O–O 2.7 Å 0.195 → 0.127 —
level with or below M_∞'s at every contact — at no registered price (raw 2-body −12 %, hexamers −11 %, training clusters
−10 %, raw 4-body 120 → 82 %); M_∞_f's 3-body no better (strict +15 %), its 2-body halved: the pinned rungs' piece. The C
rung gained at contact (raw 3-body −31 %, 2-body −29 %, training clusters −17 %) and lost its hexamers (0.155 → 0.178 on
every seed), its 4-body (57 → 81 %) and the trimers beyond 9 Å (27 → 42 %); M_16C2†ᵐ stays the best model. The far field
as computed. Two faults of the field term, read after the run (`scratch/e3qp5_reach_scan.py`, from the PES and the data
alone): each source tapered by its own distance leaves a molecule straddling the taper part charged (27–38 % of the
atom–molecule pairs, 0.3 e rms) — two polarisabilities on that input predict the extended trimers' 3-body worse than
none, and M_16†ᵐ_f's 3-body there equals their residual to the printed digit; and the pinned field rungs' 2-body just
past the contact data's edge (3.0–3.2 Å +72 / +47 %), which is not the taper's.

**The harness.**
- *Every molecule whole* (`Rung.e0_field_whole`; `bandfields.local_field_tensors(..., frag_src=)`): all of a fragment's
  sources share one weight at a point, the product of their tapers — 1 when every site lies within the taper's start, 0
  when any lies beyond its end — so that a fragment enters with its charges in their proportions (a neutral molecule
  neutral). The rungs' taper r_c − 1 to r_c (`e3_water.E0_FIELD_TAPER_WHOLE`, set by `configure`): no source beyond r_c
  in reach.
- *The field term at degree 2* (`Rung.e0_field_form: "quadratic"`, `heads.init_field_head2`, `heads.field_energy2`):
  −½ e_scale (E·A·E + G:B:G), A = a + Σ b_f v_f v_f + Σ b′_f t_f and G:B:G = c |G|² + Σ d_f (t_f:G)², the coefficients
  an MLP of E₀'s invariants starting at zero — the read-out's order-0 form on the local field, and its square in the
  field gradient; exactly quadratic in the pinned charges. `"mlp"` (the default) is v0.0.14's term, unchanged.
- *Rungs* (`e3_water`): `M_16pm_w`, `M_16C2pm_w` (the field term with every molecule whole), `M_16C2pm_w2` (and at
  degree 2); the model record carries `e0_field_weights` and `e0_field_form` where they differ from v0.0.14's, so that
  E3-QP5's records read as before. `scratch/e3qp3_shortrange_diagnostic.py` checks them against the rung.

**The experiment** (`configs/water_qaqua_pol6.yaml`, `notes/e3qp6-preregistration.md`): E3-QP5 with its field rungs
replaced — M_16†ᵐ, M_16†ᵐ_w, M_16C2†ᵐ, M_16C2†ᵐ_w, M_16C2†ᵐ_w2, 4 seeds; the bases run again as the controls; the
diagnostic with `--save_frames` after the run (`run_e3qp6.sbatch`; two jobs, each base with its field rungs). Computed
before training (`scratch/e3qp6_preregistration.py`, with the harness's own tensors): every probe at 10–15 Å lies beyond
the whole-molecule term's reach, so the far field there is the bases'; on the 4673 raw trimers one polarisability per
species on the cross term leaves 0.078 of the 3-body's 0.623 kcal/mol rms with every molecule whole (E3-QP5's taper
0.114, none 0.066), and nothing worse than predicting no 3-body where the farthest molecule is 7 Å or more away (0.023
against the labels' 0.027 at 7–9 Å; E3-QP5's 0.039); below O–O 3.2 Å every dimer's partner is whole in reach, so the
input at the contact data's edge is E3-QP5's. A training step costs 1.00–1.04 times the base's
(`scratch/e3qp6_field_timing.py`).

Tests: `tests/test_e0_field_whole.py` (E3-QP5's field rungs against v0.0.14's golden energies and forces; the new rungs
configured and recorded, E3-QP5's records unchanged; a new rung at initialisation its base, digit for digit; the tensors
with every molecule whole against each molecule's whole field times the product of its sites' tapers, computed apart, and
every molecule neutral as seen from any atom; the term local — a probe beyond r_c and an isolated molecule as with the
base rung; the degree-2 term exactly quadratic, in the head and in the rung's charges; forces against central
differences with a molecule straddling the taper; invariance) and `tests/test_water_pol6_config.py` (the shipped config
is E3-QP5's but for its rungs; refused without the site model); 394 tests, 372 pass and 22 are skipped without the
q-AQUA builds (21 min on one CPU).

## v0.0.15 → v0.0.16 — E3-QP6 read; E3-QP7 set up

**E3-QP6 read** (`notes/e3qp6-results.md`, one job of 25 Oct on an A100, 7.8 h + 1.6 h; 29 of 38 checks as
registered). (i) holds: with every molecule whole the extended trimers, the trimers beyond 9 Å, the C rung's 8 Å probes
and its hexamers are back at the bases'. The edge fault (ii) went with them (O–O 3.0–3.2 Å −16 / +4 % against E3-QP5's
+72 / +47 %): it was the part charges' too, through what the MLP learned elsewhere; the 2-body at 5–7 Å is the MLP
form's. M_16†ᵐ_w: near-rigid 3-body 0.111 → 0.043 kcal/mol (M_∞ 0.072) at no registered price. M_16C2†ᵐ_w is the best
model so far: raw 3-body −38 %, raw 2-body −39 %, training clusters −26 %, hexamers level, the far field as computed; its
costs the raw 4-body (58 → 75 %) and the 2-body at 5–7 Å. M_16C2†ᵐ_w2 (degree 2) keeps the 4-body (55 %) and loses the
2-body past the contact data (3.0–3.2 Å +87 %, off the training pairs +56 %) and the hexamers (+8 %). Computed after the
run (`scratch/e3qp6_self_term.py`): a function of the summed field ties its self terms (a 2-body) to its cross terms
(the 3-body); at degree 2 one coefficient sets both, and the self term the trimers' two numbers bring has a spread on
the raw dimers 3.6–7.9 times the base's 2-body error at every contact bin.

**The harness.**
- *Every molecule's share apart* (`bandfields.local_field_tensors(..., frag_src=, per_frag=True)`): the potential, field
  and field gradient of each source fragment at every point, with its whole-molecule weight, and where it is in reach;
  the totals then the sums of the parts, so that where one fragment is in reach the total is its part to the last digit.
- *The field term without its 2-body* (`Rung.e0_field_cross`, with `e0_field_whole`; `heads.field_energy(..., parts=)`,
  `heads.field_energy2(..., parts=)`): the term less its value on each source fragment alone, ε_i = h(s_i; x_i) −
  Σ_B h(s_i; x_i(B)) — nothing to any dimer, only what the fragments' fields do together; at degree 2 the cross terms
  −½ Σ_{B≠C} [E_i(B)·A_i·E_i(C) + G_i(B):B_i:G_i(C)], the leading non-additive induction. The rungs without it unchanged
  to the last digit.
- *Rungs* (`e3_water`): `M_16C2pm_wx` (M_16C2pm_w less each molecule's own value) and `M_16C2pm_w2x` (M_16C2pm_w2 with
  the cross terms only); the model record carries `e0_field_cross` where set, so that E3-QP5's and E3-QP6's records
  read as before; `scratch/e3qp3_shortrange_diagnostic.py` checks it against the rung.

**The experiment** (`configs/water_qaqua_pol7.yaml`, `notes/e3qp7-preregistration.md`): E3-QP6 with its rungs replaced —
M_16C2†ᵐ, M_16C2†ᵐ_w, M_16C2†ᵐ_wx, M_16C2†ᵐ_w2x, 4 seeds, paired in one job; the diagnostic with `--save_frames` after
the run (`run_e3qp7.sbatch`). Computed before training (`scratch/e3qp7_preregistration.py`, through the per-molecule
tensors): the trimers' two numbers on the cross term (0.078 of the 3-body's 0.623 kcal/mol rms left, E3-QP6's to the
printed digit) carry 83 % of the test hexamers' non-additive energy's rms (correlation +0.974, 0.166 of 0.997 left) and
81–83 % of the training clusters'; the self terms they bring, which M_16C2†ᵐ_w2's E₀ had to cancel, spread more than the
non-additive energy itself in every set (the clusters 0.72–1.11 against 0.43–0.89 kcal/mol, the hexamers 1.31 against
0.997); on the 4937 raw dimers the cross term is zero to the last digit. A training step costs 1.08–1.10 times the
base's on the CPU (`scratch/e3qp7_field_timing.py`); about 8.3 h on an A100.

Tests: `tests/test_e0_field_cross.py` (E3-QP6's field rungs against v0.0.15's golden energies and forces; the cross
rungs configured and recorded, the records before unchanged; a cross rung at initialisation its base, digit for digit;
the per-molecule tensors against each molecule's whole field times its weight, computed apart; the heads with parts
against the cross terms written out and against the head without parts, and nothing where one fragment is in reach; a
cross rung's dimers — at contact, straddling the taper, beyond it — and monomer M_16C2pm's, energy and every force; the
term local; the degree-2 cross term exactly quadratic in the rung's charges; forces against central differences with a
molecule straddling the taper; invariance) and `tests/test_water_pol7_config.py` (the shipped config is E3-QP6's but for
its rungs; refused without the site model); 408 tests, 386 pass and 22 are skipped without the q-AQUA builds (27 min
on two CPU cores).

## v0.0.16 → v0.0.17 — E3-QP7 read and decomposed; E3-QP8 set up

**E3-QP7 read** (`notes/e3qp7-results.md`, one job of 25–26 Oct on an A100, 8.1 h + 1.4 h; 33 of 39 checks as
registered). The MLP form's self terms carried its whole 2-body gain (M_16C2†ᵐ_wx's raw 2-body 0.084, M_16C2†ᵐ's;
M_16C2†ᵐ_w 0.051) and part of its many-body gain (the hexamers' non-additive part 15.7 against 11.3 %, every seed); its
5–7 Å loss went with them. The degree-2 cross terms are the best contact 3-body of the C rungs (raw 3-body 0.078, below
O–O 2.7 Å 0.142), most of the degree-2 rung's edge loss gone with its self terms, but the hexamers' non-additive part
15.1 % and the raw 4-body 76 % (58 %). M_16C2†ᵐ_w stays the best model, reproduced within 5 %.

**The decomposition** (`scratch/e3qp7_decomposition.py`, `notes/e3qp7-decomposition.md`; one job of 26 Oct, 11.5 min,
all 36 models of E3-QP7 and E3-QP6): every model's n-body energies on the test hexamers' sub-clusters and the raw sets
split into E₀, the pinned bands, the read-out and the field term — the field term into its self and cross terms and into
its value at the isolated molecule's features (fixed coefficients) and the rest. Every check held (the components sum to
the energy and to the diagnostic's, ≤ 1.6e-12 kcal/mol; no 3-body in the bands or the self terms at fixed coefficients,
no 4-body in the degree-2 cross terms there). M_16C2†ᵐ_w2x's 4-body loss is its cross terms' coefficients, not E₀ beside
them (without the field term its 4-body error 0.073 is below the base's 0.076); every field rung's 4-body loss is its
field term's own. The MLP self terms are a 0.27 rms 2-body that E₀ cancels at −0.98; their 5–7 Å loss is their response
to the potential there at fixed coefficients (still 12 % of its contact value at 5–6 Å;
`scratch/e3qp7_field_inputs.py`), the degree-2 self terms 90 times smaller there. Their own many-body in the hexamers is
small. The read-out, the same in every C rung of a seed, carries 0.93 of the hexamers' 0.98 3-body and overshoots the
compressed tetramers' 4-body (0.57 against 0.34).

**The harness.**
- *The self terms at their own reach* (`Rung.e0_field_self_on / _off`, with `e0_field_whole` and the MLP form;
  `bandfields.local_field_tensors(..., self_taper=)`: every fragment's own whole-molecule weight over the shorter reach;
  `heads.field_energy_split`): ε_i = h(s_i; x_i) − Σ_B (reach_iB − w_iB) h(s_i; x_i(B)) — with w = reach
  `field_energy`'s term, with w = 0 its cross terms alone.
- *Cross terms by species* (`Rung.e0_field_cross_species`, `heads.field_cross_species`, parameters `field_x` starting at
  zero): the MLP's cross terms replaced by −½ e_scale Σ_{B≠C} [a_Z E_i(B)·E_i(C) + c_Z G_i(B):G_i(C)] beside its self
  terms — strictly 3-body, no gradient into E₀ through them.
- *Rungs* M_16C2pm_ws (M_16C2pm_w, its self terms over the last 2–1 Å inside r_c: `E0_FIELD_SELF_TAPER`) and M_16C2pm_us
  (those self terms beside the species cross terms); the model record carries `e0_field_self_taper_angstrom` and
  `e0_field_cross_form` where set, so that the earlier records read as before; the short-range diagnostic checks them
  and the decomposition reads the new rungs' channels (`F_self`, `F_cross` in place of v0.0.16's `F_full`, `F_own`).
  E3-QP7's cross rungs and every rung before unchanged to the last digit (golden values from v0.0.16).

**The experiment** (`configs/water_qaqua_pol8.yaml`, `notes/e3qp8-preregistration.md`): E3-QP7 with its rungs replaced —
M_16C2†ᵐ, M_16C2†ᵐ_w, M_16C2†ᵐ_ws, M_16C2†ᵐ_us, 4 seeds, paired in one job; the diagnostic with `--save_frames` and the
decomposition after the run (`run_e3qp8.sbatch`). Computed before training (`scratch/e3qp8_preregistration.py`): the
4–5 Å self reach cuts 98 % of the potential the self terms read on the raw dimers at O–O 5–6 Å and at most 1.6 % below
3.2 Å (12 % at 3.2–4 Å; 10–17 % in the training clusters and the hexamers); four numbers by species on the cross terms
leave 0.0767 of the raw trimers' 0.6225 kcal/mol 3-body (two: 0.0775) and 0.160 of the hexamers' 0.997 non-additive
energy. A training step costs 1.38 (M_16C2†ᵐ_ws) and 1.18 times (M_16C2†ᵐ_us) the base's on the CPU
(`scratch/e3qp8_field_timing.py`); about 9 h on an A100.

Tests: `tests/test_e0_field_split.py` (E3-QP7's cross rungs against v0.0.16's golden energies and forces; the split
rungs configured and recorded, the records before unchanged; refused where undefined; at initialisation the base, digit
for digit, M_16C2pm_ws's parameters M_16C2pm_w's; the split head's limits (w = reach, w = 0, between) and the species
cross terms against the cross sums written out; the self weights against each molecule's taper computed apart; a dimer
beyond the self reach the base's, energy and every force; on a dimer the self terms M_16C2pm_w's times the weight; the
species cross terms nothing on a dimer and no 4-body; no gradient into E₀ through them; local; forces against central
differences; invariance), the decomposition's tests extended to the new rungs, and `tests/test_water_pol8_config.py`
(the shipped config is E3-QP7's but for its rungs; refused without the site model); 436 tests, 414 pass and 22 are
skipped without the q-AQUA builds (40 min on two CPU cores). A smoke run on tiny data (CPU): both new rungs through
training, the diagnostic with the frames, the decomposition (every check at 1e-12 kcal/mol or below, the species cross
terms nothing on the dimers and the 4-body) and the self-term check; pre-registration (c) on a stand-in for E3-QP7's
run, the same with and without its frames file.

## v0.0.17 → v0.0.18 — E3-QP8 read, E3 closed; E4 set up: MB-pol through MBX

**E3-QP8 read** (`notes/e3qp8-results.md`; one job of 26–27 Oct on an A100, 8.1 h of training; 31 of 35 checks as
registered).

- Cross terms by species ended the 4-body loss. M_16C2†ᵐ_us has a raw 4-body of 51.7 %, and the hexamers' 4-body
  0.042 and 5-body 0.0029: the lowest many-body tail so far.
- The self terms within 4–5 Å took most of the 5–7 Å tail, at a price:
  - half the 3.2–5 Å gain;
  - +18 % at 2.7–2.9 Å;
  - +15 % on the training internal forces.

**The split check** (`scratch/e3qp8_split_check.py`, §5 there; 91 s): the E₀–self-term split of the 2-body is a gauge.

- On 2000 rigid dimers in random orientations, M_16C2†ᵐ_us's 2-body error below 5 Å is M_16C2†ᵐ_ws's (−3 to +4 %
  paired).
- Its seeds disagree less (0.93×).
- Twin models' energy differences do not grow with their self terms' (R/S 0.02).

**E3 closed** (`notes/e3-summary.md`). What E3 established:

- The far field is set before training, and it holds. The read-out leaves 3–5 % of the far probes' non-additive
  energy, and 26.7 % on the CCSD(T) trimers beyond 9 Å. Frozen sources leave 100 %.
- Mutual induction is needed for the many-body energy.
- The field term closed the pins' cost at contact.
- The E₀–self-term split is a gauge.

The frozen model is M_16C2†ᵐ_us. Still open:

- the read-out's near field at the closest contacts, registered for E4;
- the self terms' reach;
- the coarse-grained density.

**E4 set up** (`notes/e4-plan.md`): the periodic water box, with MB-pol as the truth and DFT later.

**The truth** (`sseft/mbpol.py`, `external/mbx/build.sh`). MBX v1.4.0 (0e01b75) is called through its C entry points.
It gives, for open clusters and periodic cells:

- interaction energies, with the 1-body polynomial off;
- forces;
- the site model: charges, M-sites, polarisabilities and induced dipoles;
- the field at points;
- a uniform external field on the sites, and the induced dipoles' response to it.

E4's settings, which are the driver's defaults:

- a real-space cutoff of 6.5 Å in every cell, α 0.7 Å⁻¹, a grid of 6 Å⁻¹ and splines of order 8;
- cells narrower than twice the 6.5 Å reach are evaluated on their smallest replica (MBX takes the minimum image) and
  reported per cell.

**Checked** (`python sseft/mbpol.py --check`, `scratch/e4_mbx_checks.py`, on a −O0 build in the container):

- MBX's MB-pol example reproduced to 2e-9 kcal/mol.
- Tin-foil boundary conditions: one molecule in cubic cells gives 0.965 → 0.996 of −(2π/3)|μ|²/L³ at 20–60 Å, with an
  O(L⁻²) remainder.
- The supercell identity holds to 3e-11 kcal/mol where the cutoffs fit the cell.
- MBX's minimum image: the 64-molecule liquid cell misses 1.6e-2 kcal/mol of 2-body. The replica labels agree to 4e-8
  (2×2×2 against 3×3×3).
- PME convergence: MBX's example settings are 3e-3 kcal/mol off, E4's 2e-7.
- The dispersion's real-space cutoff is part of the periodic Hamiltonian. The long-range O–H c₆ product is 17 % below
  the pair C₆, so the 64-molecule cell's dispersion is −354.87 kcal/mol at r_c 6.5 Å and −355.65 at 9 Å.
- The monomer's polarisability is 1.4075 Å³.
- A random 128-molecule packing gives ε_∞ = 1.681 (first order 1.590, Clausius–Mossotti 1.734).

**Tests.** `tests/test_mbpol.py` runs the geometry helpers everywhere. With a build it also tests:

- MBX's example;
- the site model;
- units and forces in a cell against differences;
- a narrow cell through its replica, against the 3×3×3 replica;
- the tin-foil dipole image;
- the external field's linear, symmetric response.

448 tests: 426 pass and 22 are skipped without the q-AQUA builds (49 min on two CPU cores). Without an MBX build, 6
more are skipped.

## v0.0.18 → v0.0.19 — E4's data pipeline: rigid MB-pol MD and the frame sets

**The MBX checks on Niflheim** (`run_e4_mbx_checks.sbatch`, 28 Oct; s001, 8 threads, MBX at −O2, commit d6ebb08):

- Every check of v0.0.18 came out the same, to the printed digit. The 8 MBX tests pass.
- Energy and forces with E4's truth take 0.37, 0.67 and 1.45 s for 128, 256 and 512 molecules, and 1.41 s for 64
  molecules through their replica.
- MBX's example PME settings take 0.09, 0.17 and 0.33 s, 4–5 times less. The dynamics use them.

**Rigid-water MD** (`sseft/rigidmd.py`, NumPy only):

- velocity Verlet with SHAKE/RATTLE, holding the three distances of every molecule (O–H, O–H, H–H), vectorised over
  the molecules;
- the Bussi–Donadio–Parrinello thermostat, which samples the canonical ensemble;
- `heat`, the kinetic energy the thermostat takes out, so that `conserved()` = K + E_pot + heat is constant up to the
  integrator's error;
- molecules whole and unwrapped along the trajectory; the forces and the saved frames see them wrapped, each O in the
  cell;
- 6n − 3 degrees of freedom, with the centre-of-mass velocity removed every 100 steps.

**The data script** (`scripts/e4_data.py`):

- `md`, one trajectory per size and seed.
  - Rigid monomers are packed at random at 0.997 g/cm³.
  - A 1 ps warm-up at 0.5 fs (τ 50 fs), then 2 fs steps at 300 K (τ 100 fs) with MBX's example PME settings.
  - Frames every 0.5 ps after 10 ps, labelled with E4's truth at the end.
  - It prints the temperature, the constraints, the conserved energy's drift, g_OO, the labels against the
    dynamics' energies, and timings.
- `assemble`, the sets, after one line per trajectory (its temperature, the conserved energy's drift, flagged
  above 1e-3 kcal/mol/ps per molecule, and g_OO):
  - training (seeds 0–2), and validation and test (seed 3, halved) for 64, 128 and 256 molecules;
  - test for 512 and 1024 molecules;
  - an npz for the harness, read by `sseft.water.e4_structures` (which pins MB-pol's site model on request);
  - an extxyz for MACE, in eV and eV/Å.
- `sseft.water.MBPolTruth`: the truth with its site model read from MBX.

**Checks in the container** (−O0 build, 2 threads):

- The integrator on a toy potential (`tests/test_rigidmd.py`):
  - its forces are the energy's gradient;
  - the energy holds without the thermostat;
  - the thermostat's temperature is right, and its conserved energy holds;
  - Bussi's factor has the right limits;
  - the initial velocities, the wrapping, and an ideal gas's g(r) = 1.
- A 64-molecule MB-pol trajectory (seed 0, τ 500 fs; 1 + 4 + 5 ps):
  - constraints held to 3e-13;
  - g_OO's first peak is 2.49 at 2.88 Å;
  - the labels lie −0.0027 ± 0.0001 kcal/mol per molecule from the dynamics' energies;
  - the dynamics' forces are 0.004 kcal/mol/Å rms (at most 0.027) from the truth's;
  - 0.39 s per step.
- That trajectory's sampling averaged 320.7 K, with a stretch at 330–380 K around 6–7 ps. **The thermostat's random
  stream caused it, not the dynamics:**
  - NVE from its last frame drifts −0.0011 kcal/mol/ps per molecule over 0.4 ps. Its energy fluctuates by 0.0028
    kcal/mol per molecule at 2 fs and by 0.0008 at 1 fs. Converging the dipoles to 1e-16 changes nothing.
  - The conserved energy, logged every step, stays within ±0.2 kcal/mol (0.003 per molecule) over 3 ps of a fresh NVT
    run and over 7.7 ps of a replay of the trajectory.
  - The replay draws the same thermostat noise. It heated at the same time, with its energy conserved.
  - Seed 0's stream sums its normal deviates to +4.8σ over the 500 steps from 6.1 ps. That is the largest excursion
    in its first 10⁵ steps; seeds 1–5 peak at 3.0–3.8σ. A 64-molecule cell's total energy has a canonical spread of
    about 15 kcal/mol, and the excursion pushed it up by about 50.
- The dynamics stay as they were, with three changes:
  - τ is 100 fs instead of 500 fs. The total energy of a 64-molecule cell then relaxes in about 0.3 ps instead of
    1.5 ps, so an excursion of the noise is shorter-lived and frames 0.5 ps apart are less correlated. Both sample
    the canonical ensemble.
  - The packing and the dynamics draw from two streams of SeedSequence([seed, n_mol]). Before, both were
    default_rng(seed): the packing and the velocities drew the same random numbers, and every size reused seed s's
    stream.
  - The conserved energy is logged, and its drift is reported for every trajectory.
- A second 64-molecule trajectory with these settings (seed 1; 0.5 + 2 + 3 ps):
  - the sampling averages 298.5 ± 16.2 K (300.7 K from 1.5 ps on);
  - the conserved energy drifts −0.0007 kcal/mol/ps per molecule and stays within 0.34 kcal/mol (0.005 per molecule)
    over 5 ps;
  - constraints held to 3e-13;
  - the labels lie −0.0027 ± 0.0001 kcal/mol per molecule from the dynamics' energies;
  - g_OO's first peak is 2.85 at 2.83 Å (6 frames).

**Tests.** `tests/test_rigidmd.py` (7) and `tests/test_e4_data.py` (4; the last runs 16 molecules of MB-pol MD with an
MBX build). 459 tests: 437 pass and 22 are skipped without the q-AQUA builds (70 min on two CPU cores, sharing them
with an MD run). Without an MBX build, 7 more are skipped.

**To run on Niflheim:** `mkdir -p logs logs_error && sbatch run_e4_data.sbatch` (20 CPU tasks, at most about 2.5 h
each), then `python scripts/e4_data.py assemble`.

## v0.0.19 → v0.0.20 — E4's data produced; the model in a cell (`sseft/periodic.py`)

**E4's data, produced** on Niflheim, 30 Oct (3b343b9; `run_e4_data.sbatch`, 19 min for a 64-molecule trajectory on 8
threads). All 20 trajectories are clean, and none is flagged.

- Mean temperatures are 297.1–303.0 K, 299.6 K overall. The spreads are the canonical ones: 21.5, 15.3, 10.8, 7.4
  and 5.2 K for 64–1024 molecules, against 21.7, 15.3, 10.8, 7.7 and 5.4 K.
- The conserved energy drifts at most 5.6e-5 kcal/mol/ps per molecule.
- g_OO's first peak is 2.60–2.67 at 2.83–2.88 Å in the 512- and 1024-molecule cells. The small cells scatter from 2.5
  to 2.9, which is counting noise.
- The sets hold 180/30/30 frames of 64 molecules, 90/15/15 of 128 and 45/7/8 of 256, and 60 of 512 and 52 of 1024 for
  test.
- The energy per molecule is −9.78 to −9.81 kcal/mol at every size, with no trend above ±0.02.
- The 256-molecule validation and test sets (7 and 8 frames) can watch training but are too small to quote.

**The model in a cell** (items 1–4 of e4-plan.md §5). `Rung(periodic=True)` runs every channel of M_16C2pm_us in a
cell.

- *The interaction energy* is the cell's periodic energy less every molecule alone, open (`model._fragment_alone`
  gathers each molecule's atoms and sites and runs the open model). Every pair over every image is in the periodic
  energy, each molecule's own pairs included, so the own pairs at n = 0 cancel and a molecule keeps its interactions
  with its own images, as MBX's labels do.
- *The site model's band*: the charges on the atoms and M-sites, summed by Ewald in reciprocal space (the band kernel
  is smooth, so there is no real-space part).
- *The read-out's band field*: every source and image except the own molecule at n = 0. Its other sources are taken
  out directly and its own atom's analytically.
- *The response*: the periodic dipole tensor through the band kernel at the response edge, the own molecule at n = 0
  left out. It is solved directly (the tensor explicit, O(N_k N²)) or matrix-free by restarted GMRES, differentiated
  implicitly (`lax.custom_linear_solve`). `Rung.bf_solver` picks one.
- *The field term*: every other molecule whole at its image nearest the atom.
- *The dispersion band*: pinned to MB-pol's long-range c₆, rank one on O and H (`water.mbpol_dispersion_pins`, given by
  `e4_structures(..., pins=True)`; C6_OO 237.32 kcal/mol Å⁶). Beyond the truth's 6.5 Å real-space cutoff it is the
  truth's dispersion.
- *A uniform external field* at clamped nuclei (`Structure.E_ext`, `b["E_ext"]`) adds to the read-out's band field.
  `model.induced_dipole` gives −dE/dE_ext, and `model.dielectric_inf` gives ε_∞ = 1 + 4πχ with the tin-foil field.
- *Mechanics*:
  - Every reciprocal sum runs over a half space in fixed chunks of k (a `lax.scan` whose body is rematerialised in the
    backward pass), so memory is O(chunk × sources) at any cell size. The periodic Coulomb and dispersion bands of the
    older rungs now go through the same sums.
  - `ewald_n_max` must reach k_max along every lattice vector (`periodic.n_max_for`); otherwise the sums return NaN.
    The energy is also NaN in cells narrower than 2 r_c, where E₀'s minimum image fails.
  - Molecules are made whole first (`periodic.make_whole`).
  - A batch holding a periodic structure with fragments carries the grouping `frag_atoms`, `atom_frag`, `atom_slot`
    and `frag_sites` (`structure.pad_batch`); every batch carries `E_ext`.

**Checked** (`tests/test_periodic.py`, 13 tests):

- The chunked sums equal ewald.py's and bandfields.py's dense ones to 1e-12 at any chunk size, and a short n_max gives
  NaN.
- −½ μ·Tμ equals the periodic band energy of the dipoles alone, an independent sum, to 1e-11. The explicit tensor is
  the matvec's.
- Clausius–Mossotti: a simple cubic lattice's ε to 1e-10, with one atom per cell or 2×2×2, by both solves.
- The site model's band field matches explicit image sums over a zero-dipole cell.
- E₀'s view of the pinned field in a 20 Å cell equals the open one, part by part, to 1e-12, with molecules split
  across the faces.
- M_16C2pm_us with every channel on, a 4-molecule cluster in 30 and 40 Å cells:
  - E₀ and the field term equal the open ones to 1e-12;
  - the rest gives V(E − E_open) → −(2π/3)|M_perm + M_ind|² within 0.3 % (extrapolated in 1/L²), the open cluster's
    whole dipole in the tin-foil image term.
- The supercell identity holds to 1e-10. A molecule split across a face, or a translation of every atom, changes
  nothing (1e-12). Forces match differences, and GMRES matches the direct solve to 1e-12.
- One molecule in a cell gives its own dipole image energy, within 1 %.
- The external field: −dE/dE_ext is the induced dipole, the dielectric tensor is symmetric, the first-order response
  lies below the self-consistent one, and without a read-out ε_∞ = 1 exactly.
- The c₆ pins give MB-pol's C6.
- A batch of two different cells equals its cells.

**Cost.** On two CPU cores, one 64-molecule E4 frame takes 2.3 s for the energy, 5–7 s with forces and 10–12 s for a
training step (the energy-and-force loss's gradient), with either solve; the two solves agree to 4e-16 in the forces. The GPU's numbers by size come from `scratch/e4_periodic_timing.py` (`run_e4_periodic_timing.sbatch`). E₀ and
the pair read-out are still dense in the atoms. That suits training at 64–256 molecules; the 1024-molecule frames will
need neighbour lists, which come with the readers.

**Tests.** 472 tests: 450 pass and 22 are skipped without the q-AQUA builds (46 min on two CPU cores, file by file).
Without an MBX build, 7 more are skipped.

## v0.0.20 → v0.0.21 — the periodic path on the GPU; E4's training driver; job 1 pre-registered (`scripts/e4_water.py`)

**The periodic path on the GPU** (Niflheim, RTX 3090, 2 Nov; `run_e4_periodic_timing.sbatch` at 64a7c79):

- `tests/test_periodic.py` passes on the GPU, 13 of 13.
- On real frames GMRES gives the direct solve's energies and forces, to 5e-16 in the forces at 64, 128 and 256
  molecules.
- GMRES is the solver from 128 molecules up: its training steps are 2.5× (128) and 5× (256) faster, and it compiles
  3–4× faster.

| molecules | energy | energy + forces | training step | peak memory | (direct: training step) |
|---|---|---|---|---|---|
| 64 | 0.13 s | 0.27 s | 0.54 s | 0.8 GB | 0.64 s |
| 128 | 0.40 s | 0.84 s | 1.6 s | 3.1 GB | 4.0 s |
| 256 | 1.5 s | 3.3 s | 6.3 s | 11 GB | 31 s |
| 512, 1024 | out of memory on the 24 GB card | | | | |

**Where the memory goes** (`scratch/e4_periodic_memory.py`, compiled on CPU and never run). At 512 molecules the energy's
temporary buffers are:

- 8.52 GB with every part on;
- 8.28 GB without the field term;
- 7.52 GB with the bands alone, and the same with E₀ alone.

E₀'s all-pairs arrays (1536 × 1536 × 128 and kin) are 90 % of it, and the chunked Ewald sums cost nothing measurable.
About 90 atoms lie within 6 Å of each atom, so neighbour lists shrink E₀'s arrays 17× at 512 molecules and 34× at 1024.
They come with the readers.

**Training on the cells** (`scripts/e4_water.py`, `configs/e4_water.yaml`; `run_e4_probes.sbatch`, `run_e4_job1.sbatch`):

- `probes` makes MB-pol's far-field probes through MBX, by E3's recipe and seeds: 384 training and 80 test probes, hash
  72b73e3aa6c7b53f, the same on every regeneration. It also makes 40 far trimers for T5.
- `train` matches the read-out of a C rung on the training probes beyond r_c, open, and caches it per rung. It then
  trains the rung on the cells with the read-out held, and reads it:
  - energy per molecule and forces (rigid-body and atomic) on every frame of every size given;
  - the far-field probes and T5;
  - ε_∞ for the C rungs.
  One json and one parameter file per rung and seed: `--task` picks them for an array job.
- `summary` gives the seed means.
- `train.fit(..., readout_init=...)` holds a read-out matched elsewhere through Adam and the polish.
  `force_mode="rigid"` reads each fragment's net force and torque (`train.rigid_force_sums`). That is the Euclidean
  projection of the residual on the rigid-body motions, blind to the flux of MB-pol's geometry-dependent charges in the
  atomic forces.
- `water.pin_rigid_site_model` pins the rigid site model and c₆ on any water structure, the pins `e4_structures` gives
  the cells. `MBPolTruth.molecule_charges` serves the cluster generators.
- `e3_water.RUNGS` gains M_16 (q and α learned). `e4_water` adds M_16C0pm_us, the frozen form at read-out order 0, for
  job 2.

**Job 1, pre-registered** (`notes/e4-x3-preregistration.md`, numbers from `scratch/e4_x3_preregistration.py`). The
model's IR readings are fixed by the matching, so they are computed before training.

- *Far field*, non-additive part of the probes at 8 / 10 / 12 / 15 Å: the C rungs leave 1.9 / 2.5 / 2.6 / 2.0 %
  (on q-AQUA-pol, E3: 4 / 5 / 3 %). The dagger leaves 100 %.
- *T5*, the far trimers' three-body energy (many-body induction only): the C rungs' slope is 1.026, rmse 3.7 % of the
  rms. Every rung without a response gives exactly 0.
- *Form I*: the C rung is within 1–2 % of MB-pol's tail up to 25 Å for a polar hexamer and a non-polar tetramer. The
  dagger gives 0.6–0.8 of it, the induced share.
- *ε_∞*: the C rung gives 1.800 against MB-pol's 1.688 on the same 64-molecule frames, so χ is 16 % too high. **The plan's
  "within a few per cent" fails before training.**
  - The monomer's polarisability is matched to 2.6 %.
  - The excess is the local-field enhancement: 1.30 against MB-pol's 1.17.
  - The response's dipole tensor at the 0.75 Å band edge is nearly bare at a hydrogen bond, where MB-pol's Thole
    damping keeps 12–60 % of it.
  - The far probes cannot fix that. It is the band edge acting on an IR observable, H3's question, read without
    training.
- *Job 2's band-edge sweep, its matched part, computed now* (ℓ₁ = 0.75 and 1.0 Å; read-out orders 0 and 2):
  - ε_∞ is 1.821 / 1.800 at 0.75 Å and 1.833 / **1.390** at 1.0 Å (orders 0 / 2).
  - Its regulator dependence is 30 times larger at order 2 than at order 0: H3's fall-off is inverted.
  - On the hexamer's Form I the dependence falls as H3 asks (2.5–6×), and on the far probes it is flat.
  - The held-out cores choose a ridge of 10⁻³ at 1.0 Å instead of 10⁻¹. The probes do not identify the read-out's
    environment dependence, so in the liquid it is the regularisation that sets ε_∞.
  - The remedy proposed: MB-pol's response on clusters cut from the liquid as matching data, before job 2.
- *Corrections to e4-plan.md*:
  - MACE-LES need not read 100 % on the far probes: a core's internal induction is representable by
    environment-dependent charges. T5 is the clean test.
  - Gate C cannot be read on M_G in a cell: its minimum-image pair function has no image term.

`scripts/e4_far.py` (NumPy only) writes the far-field test structures as extxyz for the baselines and reads any model's
energies of them into the probe reading and T5, so MACE-LES can be read on Theorem 2's T5.

**Tests.** `tests/test_e4_train.py`, 9 tests:

- the rigid-body projection: a rigid field is kept whole, an internal one is invisible, and wrapping changes nothing;
- the rigid loss is blind to an internal force field;
- `readout_init` holds the read-out exactly;
- the pins match `e4_structures`';
- the driver's M_16C2pm_us is E3's frozen form;
- the probe file round-trips;
- `e4_far` reads the truth's own energies at zero error and a harness model's exactly as the driver does;
- the driver runs end to end on fake cells;
- MB-pol's charges and pins, with MBX.

The full suite: 481 tests, 459 pass and 22 are skipped without the q-AQUA builds (63 min on two CPU cores, file by
file). Without an MBX build, 8 more are skipped.

## v0.0.21 → v0.0.22 — E4's job 1 run and read (`notes/e4-job1-results.md`); the report and a bulk reader for any model

**Job 1** ran on Niflheim at e6746b3 as pre-registered: 4 jobs, one per seed, 7 rungs each; all 28 runs finished in
8.2–9.2 h per job (16 h estimated). Read with `scripts/e4_report.py` (`notes/e4-job1-results.md`):

- *The infrared, as computed before training.* ε_∞ 1.8009, T5 3.74 % with slope 1.0260, and the 10–15 Å far probes
  (2.5 / 2.6 / 2.0 % non-additive) on all 8 C-rung runs, agreeing to 2×10⁻⁸; the dagger 100 % and 0; T5 0 on every
  rung without a response. Training did not move them. The pre-registration's 8 Å column was wrongly listed as fixed:
  9 of its 20 test probes reach inside r_c.
- *Rigid-body forces, the same at every size* (unseen frames, 64 / 128 / 256 molecules): M_∞ 0.907 / 0.917 / 0.929,
  the dagger 0.721 / 0.735 / 0.738, the field-term ablation 0.751 / 0.760 / 0.761, the frozen form
  **0.605 / 0.619 / 0.618** kcal/mol/Å. Long range with pinned sources gains 20 % (mostly in the torques), the response without the field term
  nothing, the field term 19 %.
- *Predictions.* 1 fails: the ablation is no better than the dagger (the frozen form passes). 2 holds on the unseen
  frames, energies and forces at every size. 3 fails on M_∞. 4 holds: M_G's error grows from 0.10 to 9.7 and 28
  kcal/mol per molecule (Form III).
- *The cutoff model's energy moves with the cell.* Against the dagger on the same frames, M_∞'s mean error per
  molecule shifts by −0.0089 ± 0.0008 kcal/mol at 128 molecules and −0.0102 ± 0.0016 at 256, on every trajectory;
  the ablation's does not drift, the frozen form's moves +0.004 ± 0.002 at 256 (2 se, the other sign). A model whose long range is all in E₀ carries the training cell's long-range
  energy into larger cells. The truth's own energy per molecule cannot show this: its trajectories scatter 6–12 times
  more.
- *Energies on the pooled frames* rank the rungs as the forces do (the frozen form 0.026 / 0.021 / 0.012 kcal/mol per
  molecule). Single splits at 128 and 256 molecules (7–15 frames of one trajectory) flip.
- *M_1 and M_16 did not train*: both read worse than M_∞, which they contain. M_16 starts far off (its learned α(iω)
  gives a C₆ 4× (O–O) to 49× (H–H) MB-pol's); M_1 starts where M_∞ does and stalls at 2–7× its loss. A training fix
  is proposed.
- *ε_∞* stays the recorded failure (1.80 against 1.69).

**`scripts/e4_report.py`** (NumPy only): job 1's jsons against the pre-registration, with the data sets' frames for the
trajectories and the truth's energies. It prints the fixed readings against §4, the bulk table by size and frame set
(each split and the unseen frames pooled), predictions 1 and 2 paired by seed, prediction 3 with the frame-to-frame
standard error as registered (and, marked as an addition, with the frames' lag-1 correlation in time), the truth's
energy per molecule by size and trajectory with each rung's per-frame error against it, M_G's Form III and the Adam
curves; `--json` keeps every number.

**`scripts/e4_far.py cells`** reads any model's energies and forces of an E4 data set (eV, eV/Å) into the driver's bulk
readings — energy per molecule, the rigid-body forces (`rigid_errors`, NumPy), net forces, torques, atomic forces —
for the MACE baselines.

**Tests.** `tests/test_e4_report.py`, 6 tests, on made-up results with known answers (the fixed readings' agreement,
the pooled frames, the paired counts, prediction 3's shift, the truth by trajectory and an error's slope against it,
the json). `tests/test_e4_train.py`'s end-to-end test now also checks that `e4_far.py cells` reproduces the driver's
readings of a trained model to 1e-9 and that the report reads the driver's json.

## v0.0.22 → v0.0.23 — the response's regulator: the mutual tensor's own edge, scanned before training (`notes/e4-response-regulator.md`)

**Why.** The EFT of large-scale structure (Baumann, Nicolis, Senatore, Zaldarriaga, arXiv:1004.2488) smooths at Λ with
k ≪ Λ ≪ q⋆: the smoothing length above the non-linear scale. Job 1's response edge, 0.75 Å, leaves the induced dipoles'
mutual coupling 97.5–100 % bare at hydrogen-bond distances, where MB-pol's Thole damping (a_DD 0.055) keeps 12–60 %:
its smoothing length is below the coupling's non-linear scale. An erf edge of 2.0 Å does at contact what MB-pol's
damping does (12–39 % at O···H 1.9 Å, 44–73 % at O–O 2.8 Å) and is bare at r_c; it was fixed in advance.

**The scan** (matched as job 1, no training; ε_∞ on the pre-registration's 8 frames, MB-pol 1.6876):

- *The bands' and the response's edges together at 2.0 Å* (job 2's registered form): ε_∞ 1.538 / 1.237 at read-out
  orders 0 / 2, and the far field lost (probes 19–32 % at order 0, T5 slope 1.74). The far probes measure the cores'
  charge-induced dipoles at contact; smoothing the field the read-out reads removes them. MB-pol leaves that field bare
  (a_CD 0.4). The response edge alone (`Rung.bf_l`) does the same.
- *The mutual tensor alone* (`Rung.bf_l_mutual`, new), at 1.5 / 2.0 / 2.5 Å: ε_∞ 1.768 / **1.723** / 1.692 at order 0
  and 1.774 / **1.744** / 1.721 at order 2, the far field unchanged (order 2: probes 1.8–2.9 %, T5 slope 1.03–1.05).
  At the a-priori 2.0 Å the susceptibility is 5–8 % too high instead of 16–20 %, before training and with no liquid
  data.
- ε_∞ still runs with the edge, 1.4× less at order 2 than at order 0 between 1.5 and 2.5 Å (H3 asks ≥ 2): the contact
  mutual coupling is a counterterm the far probes do not see. The paper's other move, calibrating it on the full
  theory where it acts (MB-pol's per-molecule induced dipoles in liquid frames), is proposed for the rest.

**Code.** `Rung.bf_l_mutual` smears the mutual response's dipole tensor (open and periodic) on its own edge, the field
the read-out reads unchanged; 0 is the model as before. `configs/e4_water.yaml` `model.mutual_edge_angstrom` (null: as
job 1) sets it through `scripts/e4_water.py`, and the results' model record carries it. `scratch/e4_x3_preregistration.py`
gains `--sweep_edges`, `--sweep_mode both|response|mutual` and `--sweep_form1`.

**Tests.** `tests/test_mutual_edge.py`, 4 tests: 0 and the response's own edge give the model as before to the bit, open
and in a cell; first order does not see the edge; a cluster with the 2.0 Å edge in 30 and 40 Å cells is its open
energy plus the dipole image term to 3×10⁻³; the edge weakens the coupling at contact; the driver sets it from the
config and records it.

## v0.0.23 → v0.0.24 — job 2 re-registered: the response regulated, and calibrated on MB-pol's liquid (`notes/e4-job2-preregistration.md`)

**Why.** The regulator at 2.0 Å halves ε_∞'s error before training (v0.0.23). What remains is the contact counterterm
that the far probes do not see. The EFT of large-scale structure's second move calibrates such a parameter in the
full theory, where it acts. Here that is MB-pol's induced dipoles and field response in liquid cells, through MBX. Job 2
is re-registered with both moves; §6 of the X3 pre-registration is superseded before it was trained.

**Fixed before training** (local frames, `scratch/e4_job2_preregistration.py`):

- **Arm A** (the 2.0 Å mutual edge, far probes only), order 2: ε_∞ 1.743 against MB-pol's 1.687.
  - The molecules' induced dipoles follow MB-pol's (r 0.998) but are 6 % too large; job 1's model at 0.75 Å is 17 %
    too large. This is the contact over-polarisation, measured molecule by molecule.
  - The molecules' response to a uniform field spreads 1.7 times MB-pol's from molecule to molecule. The read-out's
    polarisability is built from pairs with the neighbours; the isolated monomer's is zero.
- **Arm B** (the same, then calibrated on 10 liquid cells), order 2: ε_∞ 1.688.
  - The molecules' dipoles are 4.6 % off and 3 % small; their response is 2.2 % off, spreading 1.2 times MB-pol's.
  - The far probes are 2.1 / 2.6 / 2.8 % at 10–15 Å and T5's slope is 1.040. The probes' objective rises 1.22-fold.
  - Calibrated, ε_∞ is 1.688–1.690 at every edge from 1.5 to 2.5 Å and both orders: the regulator dependence is gone
    from the long-wavelength readings.
  - Two of the five expectations written before arm B ran fail: the cell sums constrain the molecules' response more
    than expected.
- **Predictions for training**, registered:
  - J1: calibrated, the ablation reaches the dagger;
  - J1a: the regulator alone halves the ablation's cost;
  - J2: the frozen form moves less than 5 %;
  - J3: the calibrated frozen form beats the dagger with the field term;
  - J4: the field term's gain falls as the contact error does.

**Code.**

- `model.induced_response(params, rung, b)`: a structure's induced dipole −∂E/∂E_ext and its response to a uniform field
  −∂²E/∂E_ext², with every read-out order. For a cell, ε_∞ = 1 + 4πR/V.
- `model.molecular_response`: every fragment's induced dipole (the mutual response's) and its response to a uniform
  field.
- `linear.solve_readout(..., extra={"fn", "batches", "targets", "weights"})`: further rows of the read-out's least
  squares, always fitted and linearised with the rest.
  - The ridge stays relative to the energy and force rows, so the solve without them is the one of before.
  - With extra rows, Gauss-Newton steps are halved where the regularised objective rises (at most 5 times).
  - `report.extra_history` records that part's objective.
- `scripts/e4_water.py`:
  - `response --mbx`: MB-pol's liquid response on calibration and held-out frames (`liquid.calibration_frames`,
    `heldout_frames`, `delta`), into `data.response`, with the frames' hash.
  - `training.readout.liquid` (`weight`, `alpha_ref_angstrom3`, `mu_ref_eangstrom`): `match_readout`'s second stage,
    from the far-field read-out, which is cached on its own and reused. The calibrated read-out is cached under a tag of
    the settings and the response file.
  - Every rung with a read-out is read on the held-out liquid frames before and after training (`read_liquid`): ε_∞,
    the cells' dipole, the molecules' dipoles and response, their spread and correlation against MB-pol's.
  - New rung `M_16pm_us`: the dagger with the frozen form's field term.
- `scripts/e4_report.py --job2 A,B --job1 DIR`: job 2's two arms against job 1. It prints the fixed readings by arm, the
  liquid readings, predictions J1–J3 and the readings beside them, the field term's gains (J4), and prediction 3's rule
  on job 2's rungs (J5).
- Configs: `configs/e4_job2a.yaml` (arm A: the mutual edge at 2.0 Å, the frozen form, the ablation, `M_16pm_us`) and
  `configs/e4_job2b.yaml` (arm B: the same with `training.readout.liquid`, the two C rungs). Sbatch:
  `run_e4_response.sbatch`, then `run_e4_job2.sbatch` (4 seeds, 5 runs each).

**Tests.**

- `tests/test_liquid_calibration.py`, 5 tests:
  - the induced response is ε_∞'s, and the molecules' responses sum to the cell's;
  - extra rows move a cell's response to their target, and the solve without them is the old one;
  - on a fake MBX: the liquid response, its file's round trip and its refusal of changed frames, and the calibration
    rows;
  - the driver end to end with the calibration: the second stage's rows recorded and cached under their own name, and
    the liquid readings the same before and after training;
  - job 2's configs are job 1's but for the liquid and the mutual edge.
- `tests/test_e4_report.py` gains the job-2 read on made-up runs.
- `tests/test_e4_train.py` checks `M_16pm_us`: the dagger with the frozen form's field term, every setting of it.

## v0.0.24 → v0.0.25 — E4 job 2 read; the calibration on the order-0 columns alone (`notes/e4-job2-results.md`)

**Job 2 ran** at fc7900d: 20 runs in four jobs of 13.0–14.3 h, about 55 GPU hours. Read from the logs against
`notes/e4-job2-preregistration.md`. Rigid forces in kcal/mol/Å on the unseen frames, seed means at 64 / 128 / 256
molecules:

| | job 1 (0.75 Å) | arm A (2.0 Å) | arm B (calibrated) |
|---|---|---|---|
| frozen form | 0.605 / 0.619 / 0.618 | **0.551 / 0.563 / 0.563** | 0.555 / 0.564 / 0.566 |
| ablation | 0.751 / 0.760 / 0.761 | 0.721 / 0.731 / 0.733 | 0.747 / 0.756 / 0.757 |
| beside them | dagger 0.721 / 0.735 / 0.738 | M_16†ᵐ_us 0.561 / 0.574 / 0.577 | |

- **The regulator** (the 2.0 Å mutual edge, fixed a priori) is E4's largest bulk gain so far.
  - The frozen form gains 9 % on every seed and at every size, and its energies 6–19 %.
  - The ablation gains 4 % and is level with the dagger.
  - J2 failed by this improvement: the field term had not absorbed the contact over-polarisation.
- **The calibration** gets the infrared exactly: ε_∞ 1.6887 against MB-pol's 1.6885, the molecules' response within 2 %.
  - It leaves the frozen form's bulk unchanged (+0.2 to +0.7 %) and costs the ablation 2–5 % on every seed (J1
    fails).
  - Diagnosed without training: it moved 0.8 kcal/mol per molecule of contact energy into the read-out's
    field-gradient orders, which the field term absorbs and E₀ does not.
- **Beside the field term, the regulated response gains about 2 %** over M_16†ᵐ_us (J3, 3 of 4 seeds). M_16†ᵐ_us is
  7 % below job 1's frozen form, so the unregulated response had cost that much.
- **The field term's gain grows** as the contact error falls (19 → 24 → 26 %; 22 % on the dagger). J4 fails.

**Code.** `training.readout.liquid.orders` (`zero` | `all`; unset, the read-out's own): the read-out orders the
calibration stage moves. The workflow note's derivative counting gives k = 0 data the order-0 columns alone. On the
local frames at 2.0 Å, order 2, the order-0 columns alone give:

- ε_∞ 1.6895 and the dipoles' scale 0.991;
- the far probes 2.3 / 2.2 / 2.7 % and T5 1.040;
- the probes' objective ×1.73;
- contact forces moved by 0.33 kcal/mol/Å rms against arm B's 0.47, and nothing into the orders ≥ 1.

`scratch/e4_job2_preregistration.py --liquid_orders`.

**Tests.** `tests/test_liquid_calibration.py`: the driver test now calibrates on the order-0 columns. The far-field
read-out is cached beside the calibrated one, and the two differ in the order-0 columns alone.

## v0.0.25 → v0.0.26 — job 2's arm C registered: the calibration on the order-0 columns alone (`notes/e4-job2c-preregistration.md`)

**Why.** Arm B's calibration moved every read-out order and cost the ablation 2–5 % on every seed. Uniform-field data
identify the order-0 coefficient alone. At the matching level the order-0 columns alone get ε_∞ and the dipoles' scale
right, keep the far field, and move the contact forces by 0.33 kcal/mol/Å rms instead of 0.47.

**Design.** `configs/e4_job2c.yaml` is arm B's config with `liquid.orders: zero`. It trains the two C rungs, 4 seeds,
into `results/e4_job2c` (`run_e4_job2c.sbatch`, about 26 GPU hours), on job 2's liquid response file.

**Predictions** (rigid forces, unseen frames, every size). Two readings of arm B's cost compete: (i) the orders ≥ 1 that
moved, (ii) any change at contact that E₀ cannot absorb, which predicts about +1.8 %.

- C1: arm C's ablation within +1 % of arm A's.
- C2: at or below arm A's on ≥ 3 of 4 seeds (reading (i)).
- C3: J1 again, at or below the dagger.
- C4: the frozen form within ±1 % of arm A's.
- C0: the calibration's fixed readings on Niflheim.

**Code.** `scripts/e4_report.py --job2 A,B,C` reads arm C against the other arms, job 1 and the pre-registration.
Tested on made-up runs (`tests/test_e4_report.py`), with arm C's config tested against arm B's.

## v0.0.26, read 7 Nov — job 2's arm C: the order-0 calibration gains on both rungs (`notes/e4-job2c-results.md`)

**Arm C ran** at e000642 as eight tasks of 2.9–3.4 h, one per run: 25.7 GPU hours. Read from the logs against
`notes/e4-job2c-preregistration.md`. Rigid forces in kcal/mol/Å on the unseen frames, seed means at 64 / 128 / 256
molecules:

| | arm A (2.0 Å) | arm B (every order) | arm C (order 0) |
|---|---|---|---|
| frozen form | 0.551 / 0.563 / 0.563 | 0.555 / 0.564 / 0.566 | **0.545 / 0.554 / 0.557** |
| ablation | 0.721 / 0.731 / 0.733 | 0.747 / 0.756 / 0.757 | **0.710 / 0.720 / 0.723** |
| ε_∞ (MB-pol 1.6885); \|μ\| ÷ MB-pol's | 1.7434; 1.060 | 1.6887; 0.979 | 1.6893; 0.991 |

- **C0 holds.** On every registered reading the calibration on 30 cells reads as the local one did, the same in all
  eight runs before and after training: far probes 2 / 2 / 3 %, T5 1.0405.
- **C1 and C2 hold: reading (i).**
  - The ablation is 1.4–1.6 % below arm A's, on every seed at every size. Reading (ii) predicted +1.8 %.
  - It is 4.5–4.9 % below arm B's. Arm B's cost was what it moved into the orders ≥ 1, as the derivative counting
    says.
- **C3 holds.** The ablation is below the dagger on 3 of 4 seeds, by 1.5–2.1 % in the seed means.
- **C4 fails by an improvement.** The frozen form is 1.2–1.5 % below arm A's, every seed at or below.
  - The dipoles' scale (6 % too large in arm A) was a bulk error that neither E₀ nor the field term had absorbed.
  - The field term's gain is unchanged (23 %), and the training losses fall with it.
- **Arm C's frozen form is E4's model.** It has the infrared exactly, and it is 10 % below job 1's frozen form and 3 %
  below M_16†ᵐ_us.
- **Proposed next:** the finite-k response, MB-pol's induced dipoles under a single-mode field on the same liquid
  cells. It is read on arm C as a prediction of its orders ≥ 1 before it calibrates them.

## v0.0.26 → v0.0.27 — job 3: the finite-k response and the locality test, pre-registered (`notes/e4-job3-preregistration.md`)

**Why.** Arm C's order-0 coefficient is calibrated in the liquid, but its orders ≥ 1 are still the far probes', which
do not identify them. By the workflow note's derivative counting, the response's k-dependence is what identifies them.
Job 3 measures it in MB-pol and reads the read-outs job 2 matched against it, without training. Beside it runs the
locality test: the order-0 coefficient calibrated on the liquid alone, with the far probes read out of state.

**Code.**

- `sseft/modes.py`: the cell's longitudinal plane waves and their derivatives.
- `mbpol.set_site_fields` and `evaluated_sites`: a field set at every site MBX evaluates, including a replica's sites.
- `model.mode_response`: every molecule's induced dipole, and χ_mode = −d²E/da².
- `linear.solve_readout`: extra rows alone, and forward-mode Jacobians for blocks with many rows.
- `liquid_block`'s rows `molecules`.
- `scripts/e4_water.py response_k` (with `--part` and `--merge`) and `kread`; `configs/e4_job3.yaml`.
- `tests/test_finite_k.py`, 8 tests: the modes against differences; the uniform limit; point dipoles at order 0;
  translation; the extra-row solve; the response file on a fake MBX; the per-molecule rows; MBX's per-site field; the
  config.

**Local numbers** (13 cells, job 2's local read-outs; held-out cells). MB-pol's ε_L is 1.772 at k₁ = 0.51 Å⁻¹ and 2.090
at k₂ = 1.01 Å⁻¹, against ε₀ 1.687.

| read-out | χ(k₁) | χ(k₂) | molecules k₁ / k₂ | far probes 10–15 Å |
|---|---|---|---|---|
| A (far probes) | +3.1 % | −5.3 % | 7.8 / 8.2 % | 2.1–2.3 % |
| B (liquid, every order) | +2.8 % | +4.6 % | 3.3 / 4.4 % | 2.1–2.8 % |
| **C (liquid, order 0: E4's model)** | **−1.9 %** | **−11.5 %** | 3.7 / 4.7 % | 2.2–2.7 % |
| C0 (C's order-0 sector) | +2.6 % | +3.5 % | 5.9 / 11.4 % | 6.0–7.7 % |
| L (order 0 on the liquid's molecules alone) | +2.4 % | +3.2 % | 4.9 / 11.1 % | 5.4–6.7 % |

- **Arm C misses MB-pol's response at the cutoff's scale through its far-probe orders ≥ 1.** They take 15 points at
  k₂: of arm C's −11.7 % there, −7.0 points are the dipoles' share and the rest the higher moments' energy. Per
  molecule, the same orders ≥ 1 help.
- **The order-0 coefficient is local at this cutoff.**
  - Calibrated on every liquid molecule alone, it fits the molecules' response to 1.1 % and their dipoles to 1.9 %, on
    held-out cells as well as on the calibration cells (spread 0.99, r 0.97; arm C 1.14, 0.04).
  - It predicts the vacuum cores' far field at 5.4–6.7 %: the order-0 class's own floor, 4.0–7.0 % when matched on the
    probes themselves.
- **The seven written expectations.**
  - Three hold: MB-pol's k-dependence, arm A, and the locality test.
  - Arm C's holds at k₁ and fails at k₂.
  - The orders ≥ 1's direction at k₁ fails.
  - The molecules fail by an improvement, and arm B's margin fails narrowly.

**Registered for Niflheim** (K0–K6): MB-pol's ε_L on the 40 cells; arm C's χ(k₂) between −15 and −8 %; its order-0
sector closer to MB-pol's; arms A and B; the locality test in state (L's held-out molecules within 2–3 %) and out of
state (its far probes within 1.5× of the probe-matched order 0's, T5 0.95–1.10).

- `run_e4_response_k.sbatch`: two CPU tasks.
- `run_e4_job3.sbatch`: one GPU job, about an hour.

**Next, if K1 holds:** arm D, the orders ≥ 1 calibrated on the finite-k response.

## v0.0.27, read 8 Nov — job 3: arm C's orders ≥ 1 miss the finite-k response, and the order-0 coefficient is local (`notes/e4-job3-results.md`)

**Job 3 ran** at a7cf750: MB-pol's finite-k response in two CPU tasks, then the reading on one GPU in 16 minutes. It
was read with `scripts/e4_report.py --job3` against `notes/e4-job3-preregistration.md` §4. Held-out cells; χ against
MB-pol's at k₁ = 0.51 and k₂ = 1.01 Å⁻¹:

| read-out | χ(k₁) | χ(k₂) | molecules k₁ / k₂ | the k² coefficient c₂ (MB-pol 0.275 Å²) |
|---|---|---|---|---|
| A (far probes) | +3.2 % | −4.7 % | 7.8 / 8.4 % | 0.241 |
| B (liquid, every order) | +5.2 % | **+12.6 %** | 4.3 / 8.2 % | 0.510 |
| **C (E4's model)** | **−1.8 %** | **−11.0 %** | 3.8 / 5.5 % | 0.215 |
| C0 (C's order-0 sector) | +2.4 % | +3.3 % | 5.8 / 11.3 % | 0.394 |
| L (order 0 on the liquid alone) | +2.4 % | +3.2 % | 4.8 / 11.1 % | 0.394 |

- **Six of the seven bands hold.**
  - K0: MB-pol's ε_L is 1.7734 and 2.0916 on the 40 cells.
  - K1–K3, the main prediction: arm C's far-probe orders ≥ 1 mispredict the response at k₂, and its order-0 sector does
    not.
  - K5–K6, the locality test. L fits the held-out molecules to 2.0 % (dipoles) and 1.1 % (response), r 0.97. Its far
    probes are 6.7 / 5.4 / 5.2 % at 10 / 12 / 15 Å and T5 1.025, at the order-0 class's floor.
- **K4 fails on arm B.** Its orders ≥ 1 were moved by k = 0 data. From 10 calibration cells to 30 they moved by 8 points
  at k₂, with the same k = 0 fit, while arms A and C reproduce the local reading to 0.7 points. The k = 0 data do not
  identify them.
- **Not registered: the k-dependence order by order.**
  - MB-pol's χ(k) is k² up to k₂: q(k₂)/q(k₁) = 4.001.
  - The read-out's orders ≥ 1 add exactly γk² to the cells' χ: arm C less C0 is 4.0000 times larger at k₂ than at k₁.
  - Every read-out's k⁴ term is the order-0 sector's: −8 % of χ(0⁺) at k₂.
- **The mutual edge sets that k⁴ term** (`scratch/e4_job3_kdep.py`, one local frame).
  - c₄ is −0.005, −0.017, −0.072 and −0.187 Å⁴ at 0.75, 1.5, 2.0 and 2.5 Å.
  - The far probes' orders ≥ 1 shift c₂ by −0.17 to −0.38 Å² at every edge.
  - At 2.0 Å, γ alone can bring χ to ±1.1 % at k₁ and k₂ together. Arm C's γ is three times the γ that does it.
- **Proposed: job 4, arm D at matching level.** Arm C's orders ≥ 1 calibrated on the calibration cells' χ_mode, with the
  probes kept. H3 is read at 1.5 and 2.5 Å beside it. Then training.

## v0.0.27 → v0.0.28 — job 4: arm D, the orders ≥ 1 calibrated on the finite-k response, pre-registered (`notes/e4-job4-preregistration.md`)

**Why.** Job 3 read arm C's orders ≥ 1 as wrong at the cutoff's scale: χ(k₂) is −11.0 %, its order-0 sector's +3.3 %.
In the cells' χ(k) they are one number, γk². Arm D takes the derivative counting's second step: arm C's read-out, then
its orders ≥ 1 alone on the far probes and the calibration cells' finite-k susceptibilities. It is read at matching
level, with H3 at the 1.5 and 2.5 Å mutual edges and a control (Dx: the orders ≥ 1 re-solved on the probes alone).

**Code.**

- `model.mode_chi`.
- `linear.solve_readout(orders="higher")`: the orders ≥ 1 columns alone.
- `scripts/e4_water.py k_stage` and the third stage of `match_readout` and `matched` (`training.readout.finite_k`).
- `train` reads the finite-k response before training.
- `kread` takes `set` overrides per arm, `order_zero_of` as a mapping, and `--out`.
- `scripts/e4_report.py --job4`; `configs/e4_job4.yaml`.
- `tests/test_arm_d.py`, 6 tests: `mode_chi` and its linearity in the orders ≥ 1; the higher-order solve holding order 0;
  the finite-k rows; the third stage; the cache chain; the config. Also `test_job4_report`.

**Local numbers** (13 cells; held-out cells). At 2.0 Å:

| read-out | χ(k₁) | χ(k₂) | χ(k₂)'s frame sd | molecules k₁ / k₂ | far probes 10–15 Å |
|---|---|---|---|---|---|
| C (E4's model) | −1.9 % | −11.5 % | 0.29 | 3.7 / 4.7 % | 2.2–2.7 % |
| C0 (its order-0 sector) | +2.6 % | +3.5 % | 0.27 | 5.9 / 11.4 % | 6.0–7.7 % |
| Dx (the orders ≥ 1 re-solved on the probes) | +1.7 % | +0.7 % | 0.83 | 4.8 / 8.8 % | 2.8–3.0 % |
| **D (and on the finite-k response)** | **+1.4 %** | **−0.5 %** | **0.07** | 4.6 / 7.1 % | 2.6–2.9 % |

- **Arm D reaches the frozen form's ceiling at every edge, to 0.06 points, and pins it cell by cell.** The ceiling is the
  γ-only least-squares point of job 3's §6: +0.5 / −0.2 % at 1.5 Å, +1.4 / −0.5 % at 2.0 Å, +3.3 / −1.0 % at 2.5 Å.
  Held-out cells read as the calibration cells. ε₀ is arm C's by construction.
- **Dx: most of arm C's −11 % came from its sequence.** Its orders ≥ 1 were matched beside arm A's uncalibrated order-0
  sector. Re-solved on the probes beside the calibrated sector, they bring χ(k₂) near MB-pol's on average, but with a
  frame sd twelve to twenty times arm D's. The far probes do not pin them; the finite-k data do.
- **The costs.** The far probes +0.2–0.5 points (the matched objective falls); the cells' dipole at zero field +1 point;
  the molecules at finite k 4.6 / 7.1 % against arm C's 3.7 / 4.7 %.
- **H3 on the finite-k response.**
  - The edge dependence of χ falls 3.3-fold (k₁) and 24-fold (k₂), by construction.
  - Out of sample, the molecules' falls 1.8-fold (k₁) and 2.6-fold (k₂).
  - The 1.5 Å edge reads best on everything finite-k. The edge stays 2.0 Å by the a-priori rule.
- **The seven expectations.** Four hold, including arm D's χ at the predicted point and H3. The molecules fail narrowly at
  k₂, and the probes' objective fails by an improvement. Dx fails: it moved 12 points, not under 3.

**Registered for Niflheim** (D1–D7): arm D's χ at +0.8 to +1.9 % and −1.0 to +0.2 %; held out as calibration; the costs
relative to arm C; Dx not pinned; H3 at both edges.

- `run_e4_job4.sbatch`: three GPU tasks, one per edge.
- `run_e4_job4_train.sbatch`: eight tasks, run only after that read.

## v0.0.28, read 9 Nov — job 4's matching level: arm D at the frozen form's ceiling on Niflheim (`notes/e4-job4-results.md` §1)

**Job 4's matching level ran** at 71831ca: three GPU tasks, one per mutual edge. It was read with `scripts/e4_report.py
--job4` against `notes/e4-job4-preregistration.md` §4. **All seven bands hold.** Held-out cells:

| | Niflheim | registered | local |
|---|---|---|---|
| arm D's χ(k₁); χ(k₂) | **+1.33 %; −0.37 %** | +0.8 to +1.9; −1.0 to +0.2 (point +1.32; −0.39) | +1.40; −0.46 |
| its costs over arm C: the molecules k₁ / k₂; the far probes 10 / 12 / 15 Å; the zero-field dipole | +0.8 / +1.8; +0.2 / +0.3 / +0.2; +0.8 points | ≤ 2.0 / 3.5; ≤ 1.0 each; ≤ 2.0 | +0.9 / +2.3; +0.3 / +0.5 / +0.2; +1.0 |
| Dx's χ(k₂) less arm C's; its frame sd ÷ arm D's | +17.3 points; 8.2 | ≥ 6; ≥ 3 | +12.2; 11.6 |
| D@1.5; D@2.5 | +0.44 / −0.07 %; +3.20 / −0.96 % | as registered | +0.49 / −0.16; +3.30 / −1.05 |
| H3 on the molecules (out of sample), k₁; k₂ | 1.7; 2.7 | 1.2–2.5; 1.8–4.0 | 1.8; 2.6 |

- **Arm D reproduces from 10 to 30 calibration cells to 0.1 point. Dx does not:** +0.7 % locally, +6.3 % on Niflheim.
  The far probes leave the orders ≥ 1 to the rest of the solve; the finite-k data pin them.
- **Training registered before it started** (pre-registration §8, committed 14:40 CET on 9 Nov):
  - T0: every run's read-out readings are the matching job's;
  - T1: the frozen form within ±1.5 % of arm C's;
  - T2: the ablation +0.5 to +4.5 % above arm C's, on at least 3 of 4 seeds.
- **The basis for T2.** Arm D's orders ≥ 1 change the read-out's energy in the liquid by −0.22 kcal/mol per molecule
  and its rigid forces by 0.42 rms against arm C's. Arm B's moved −0.79 and 0.70, which cost the ablation 2–5 %.
- **The report.** `scripts/e4_report.py --job2` takes job 4's arm D as a fourth directory: T1–T2, its field-term gain, and
  the finite-k response before training (`tests/test_e4_report.py::test_job4_training_report`).

## v0.0.28, read 10 Nov — job 4's training: arm D costs the bulk 6–7 %, and arm C stays the model (`notes/e4-job4-results.md` §2)

**Arm D trained** at 71831ca: the frozen form and its ablation, four seeds each, as two GPU tasks. It was read with
`scripts/e4_report.py --job2`, with arm D's directory as a fourth, against `notes/e4-job4-preregistration.md` §8. The
runs are paired by seed with arm C's; rigid-body forces on the unseen frames:

| | 64 | 128 | 256 | registered | |
|---|---|---|---|---|---|
| T1: the frozen form, D against C | **+7.5 %** | **+6.6 %** | **+6.4 %** | within ±1.5 % | fails high |
| T2: the ablation, D against C | **+7.3 %** | **+6.6 %** | **+6.4 %** | +0.5 to +4.5 % | fails above its band |
| the field term's gain, D (C) | 23.2 (23.3) % | 22.9 (22.9) % | 23.0 (23.0) % | not registered | level |

- **T0 holds.** Every run's read-out readings are the matching job's (ε_∞ 1.6893, χ +1.33 / −0.37 %), before and after
  training.
- **Every seed of both rungs is above arm C's**, at every size and split. The energies are worse too (+6 to +15 %),
  with no bias moving with size (J5 holds).
- **The field term takes none of it.** It took arm B's change, whose frozen form held at arm A's.
- **The size of the change at contact does not price it.** Arm D's change (0.42 kcal/mol/Å rms) was smaller than arm
  B's (0.47) and cost the ablation 2–7 times what T2's basis priced. Arm C's (0.33) had gained.
- **The response no longer pays in the bulk.** Both rungs are 2.6–5.7 % above the runs without it; arm C's were 1.5–3.6 %
  below.
- **Arm C stays the model**, by the registered branch for T1 failing high.
- **Not separated.** Arm D's third stage both re-fitted the orders ≥ 1 on the probes beside the calibrated order 0 (what
  Dx does) and added the finite-k rows. Proposed: D′, the finite-k rows with the orders ≥ 1 anchored at arm C's, read at
  matching level first.

## v0.0.28 → v0.0.29 — job 5: arm D′, arm D's third stage anchored at arm C, pre-registered (`notes/e4-job5-preregistration.md`)

**Why.** Arm D's third stage did two things at once: it re-solved the orders ≥ 1 on the far probes, with the ridge
toward zero, and it added the finite-k rows. Its training cost of 6–7 % did not say which of the two it came from.

**Arm D′ (Da)** keeps arm D's rows and ridge, anchored at arm C. The ridge pulls toward arm C's orders ≥ 1, and the
training probes are held at arm C's own predictions (`training.readout.finite_k.anchor`). It is read at matching level
beside arms C, D and Dx from job 4's caches. A new reading is each read-out's change at contact against arm C's
(`kread.contact`).

**The expectations** were committed before any D′ number (`scratch/e4_job5_expectations.md`, 14:06 CET). Six of the
seven hold on the local frames. The seventh, on the far probes, fails by an improvement:

| local (3 held-out cells; 3 test frames at contact) | arm C | arm D | Dx | **D′** |
|---|---|---|---|---|
| χ(k₁); χ(k₂) | −1.90; −11.49 % | +1.40; −0.46 % | +1.74; +0.66 % | **+1.44; −0.32 %** |
| far probes 10 / 12 / 15 Å | 2.27 / 2.21 / 2.73 % | 2.59 / 2.71 / 2.89 % | 2.76 / 2.77 / 2.96 % | 2.23 / 2.05 / 2.63 % |
| the probes' objective, stage 3 ÷ stage 2 | — | 0.53 | 0.50 | 1.016 |
| change at contact against C: energy; rigid forces | — | −0.218; 0.422 | −0.237; 0.485 | **−0.019; 0.216** |
| orders ≥ 1 moved ÷ C's norm | 0 | 1.42 | 1.30 | 0.58 |

- **D′ reaches the same ceiling.** On the calibration cells it reads arm D's +1.36 / −0.41 % to the digit, so holding
  the probes costs the fit nothing.
- **It changes the read-out half as much at contact**, and its energy a tenth as much.
- **Its far test probes improve on arm C's**, where arm D's and Dx's re-fit made them worse.
- **The bands P1–P7** for Niflheim are registered in §4.
  - P1: D′'s χ +0.8 to +2.0 % and −1.0 to +0.3 %.
  - P6: its change at contact at most 0.30 rms, and at most 0.70 of arm D's.
  - P7: arm D reproduces job 4.
- `run_e4_job5.sbatch` is one GPU task. Training waits for the read.

## v0.0.29, read 11 Nov — job 5's matching level: D′ at arm D's ceiling, with half its change at contact (`notes/e4-job5-results.md` §1)

**Job 5's matching level ran** at d6c801f: one GPU task of 27 minutes. It was read with `scripts/e4_report.py --job5`
against `notes/e4-job5-preregistration.md` §4. **All seven bands hold.** Held-out cells, and the 30 test frames of 64
molecules at contact:

| | arm C | arm D | **D′** |
|---|---|---|---|
| χ(k₁); χ(k₂) | −1.84; −10.96 % | +1.33; −0.37 % | **+1.32; −0.38 %** |
| the molecules at k₁; k₂ | 3.8; 5.5 % | 4.6; 7.3 % | 4.3; 6.6 % |
| the cells' dipole at k = 0 | 1.5 % | 2.3 % | 1.6 % |
| the far probes against arm C's, 10 / 12 / 15 Å | — | +0.18 / +0.33 / +0.21 points | +0.02 / −0.15 / −0.08 |
| the probes' objective, stage 3 ÷ stage 2 | — | 0.56 | 1.02 |
| the change at contact against arm C: energy; rigid forces | — | −0.187; 0.325 | **−0.054; 0.156** |
| the orders ≥ 1 moved, ÷ arm C's norm | 0 | 1.35 | 0.62 |

- **D′'s χ is arm D's to 0.01 point.** On the calibration cells both read +1.35 / −0.40 %, so holding the 328 training
  probes costs the fit nothing.
- **It moves the read-out at contact 0.48 as much as arm D does**, its energy 0.29 as much, and its coefficients 0.46.
  Every other reading is closer to arm C's than arm D's is.
- **Arm D reproduces job 4 to the printed digit**, and Dx reproduces its swing (+6.29 % at k₂).
- **The training predictions were registered before training** (pre-registration §8, committed 15:19 CET on 11 Nov):
  - T1′ and T2′: the frozen form and the ablation each +0.5 to +4.0 % above arm C's. This is arm D's cost scaled by
    D′'s 0.48 share of its change at contact: linearly +3.1 to +3.6 %, in quadrature +1.5 to +1.8 %;
  - T3′: both at or below arm D's on at least 3 of 4 seeds;
  - the model rule M′: D′'s frozen form becomes the model if it is within +1.0 % of arm C's at every size.
- **The report.** `scripts/e4_report.py --job2` takes job 5's directory as a fifth (`tests/test_e4_report.py::
  test_job5_training_report`). `matched()` now makes its cache directory when it is new; this was Vadic's fix on
  Niflheim.
- `run_e4_job5_train.sbatch`: two GPU tasks, about 26 GPU hours. It ran on 11 Nov as `run_e4_job5_train_4h.sbatch`:
  the same eight runs as eight tasks, for GPUs with a 4-hour limit.

## v0.0.29, 11 Nov — S0: the polarisation sum rules on MB-pol's trajectories, pre-registered (`notes/e4-s0-preregistration.md`)

**S0 reads the infrared on the truth's own liquid**, with no training and no new MD. The project's note
`path-integral-ir-sector.md` (10 Nov) treats the long-range sector as a Gaussian path integral over the polarisation.
Its nuclear sum rules fix how MB-pol's Born–Oppenheimer polarisation fluctuates at small k:

- **Longitudinal.** L(k) = (4πβ/V)⟨|P_L|²⟩ → 1/ε_∞ − 1/ε_s, about 0.58. It is read from the charge density, with the
  induced dipoles in it.
- **Transverse.** T(k) → ε_s − ε_∞, so T/L ≈ ε_∞ε_s, of order 100.
- **The regression.** Regress MB-pol's P on a candidate polarisation, channel by channel. The ratio of the slopes,
  r = b_T/b_L, is ε_∞(k) for field-blind sources and 1 for a model that carries the electronic response.

| | reading | band |
|---|---|---|
| S0.1 | L(k → 0): the intercept over the nine shells with k ≤ 0.46 Å⁻¹ of the 128–1024 cells | 0.48–0.68 |
| S0.2 | T/L on each of those shells | ≥ 20 |
| S0.3 | r for the dagger's sources (MB-pol's site charges alone), on the first shells of 512 and 1024 | 1.45–1.95 |
| S0.4 | r for arm C's own polarisation, on the first shells of 128 and 256 | 0.90–1.10 |

- **The bands and the reader's choices were committed at 22:31 CET on 11 Nov**, before the reader had run on any
  MB-pol frame. The bands are the path-integral note's of 10 Nov, 16:58 CET. The choices are §3 of the S0 note:
  - every frame of `data/e4`, with train, valid and test together;
  - 300 K, so βe²/Å = 557.0;
  - the (100), (110) and (111) shells;
  - the molecules' dipoles at their centres of mass for T;
  - jackknife errors over blocks of 4 frames (2 ps) within a trajectory.
- **`scripts/e4_sumrules.py`** has three steps:
  - `mbpol`: MBX's site charges and induced dipoles at zero field. Each size's first frame is solved again with the
    dynamics' settings as a check.
  - `model`: a frozen form's induced dipole −∂E/∂E_ext,i at every atom, with its order-0 μ_ind beside it.
  - `read`: NumPy only.
- **`tests/test_sumrules.py`** checks:
  - the unit factor;
  - the two channels' normalisation on independent dipoles;
  - the charge and dipole forms of P_L at small k;
  - the jackknife;
  - both steps end to end, on a fake MBX and on fake cells.
- **The run:** `run_e4_s0_mbpol.sbatch` (five CPU tasks) and `run_e4_s0_model.sbatch` (one GPU task), which do not
  depend on each other, then the read on the login node.

## v0.0.29, read 12 Nov — S0: MB-pol obeys the sum rules, and its own sources regress at r ≈ 2.0, not ε_∞ (`notes/e4-s0-results.md` §1)

**MB-pol's step ran** at f8788ff: five CPU tasks of 1–5 minutes. With the dynamics' settings, the first frames' induced
dipoles are within 0.001–0.002 % of the truth's.

| | band | prediction | Niflheim |
|---|---|---|---|
| S0.1: L(k → 0) | 0.48–0.68 | 0.572–0.582 | **0.610 ± 0.030** ✓ |
| S0.2: T/L, nine shells | ≥ 20 | ≈ ε_∞ε_s | **86–114** ✓ |
| S0.3: r for P_perm, 512 and 1024 | 1.45–1.95 | 1.709, 1.701 | **1.979 ± 0.032, 1.992 ± 0.045** ✗ |
| S0.4: r for arm C, 128 and 256 | 0.90–1.10 | 1 | to come |

- **The sum rules hold.** With ε_s ≈ 60, the intercept gives ε_∞ = 1.60 ± 0.08. The clamped 1.6885 is 1.2σ from it,
  and 2.0 is 4σ from it.
- **S0.3 fails in the longitudinal channel.**
  - b_T is 1.454–1.461 on every shell and size: the liquid's dipole enhancement.
  - b_L ε_∞(k) is 1.24–1.31 at k ≤ 0.36 Å⁻¹ and rises to 1.65 at 0.88.
  - So r falls with k, from 2.0 to 1.74, while ε_∞(k) rises from 1.70 to 1.97.

  The lemma's r = ε_∞ assumes the same enhancement in both channels. MB-pol's own sources do not satisfy that. The
  case the registration would have stopped on, r near 1, did not occur. Two readings are noted, neither tested: the
  long-range energy screening the induced dipoles' local-field residual in the longitudinal channel only, or a
  mean-field longitudinal channel (b_L is within about 1 % of Clausius–Mossotti's 0.728).
- **For the architecture.** Field-blind sources regress at r ≈ 2.0 and a model carrying the response at 1. The test
  separates them more sharply than registered, but r cannot be read on the lemma's scale between 1 and ε_∞.
- **Beside it.**
  - 1/ε_s(k) is near zero at k ≤ 0.25 Å⁻¹ and negative from about 0.3 Å⁻¹ (−0.45 at 0.88): MB-pol overscreens.
  - Arm C at 64 molecules, written before the model step stopped, reads r = 0.99–1.00, with b_L and b_T at 1.00–1.01.
- **The model step stopped at 128 molecules.** It checked the read-out's rung against the whole repr, including the
  reciprocal grid, which follows the cell (22, 27 and 34 at 64, 128 and 256). Fixed, with a test on two cells. It now
  evaluates both dipole sets in one pass and solves as the config does (GMRES). `run_e4_s0_model.sbatch` runs again
  unchanged.

## v0.0.29, read 12 Nov — job 5's training: the finite-k fix is free, and D′'s frozen form is the model (`notes/e4-job5-results.md` §2)

**Job 5 trained** as eight tasks on the 4-hour GPUs, 2:57–3:40 each (`run_e4_job5_train_4h.sbatch`): the frozen form and
its ablation, four seeds each, on D′'s read-out. It was read with `scripts/e4_report.py --job2` against pre-registration
§8 (committed 15:19 CET on 11 Nov). Rigid forces on the unseen frames, paired by seed:

| | registered | 64 / 128 / 256 molecules | |
|---|---|---|---|
| T0′: the read-out's readings before and after training | the matching job's | ε_∞ 1.6893, χ +1.32 / −0.38 % on every run; unchanged in training | holds |
| T1′: the frozen form, D′ against arm C | +0.5 to +4.0 % | **−0.6 / −0.7 / −0.7 %** (3 of 4 seeds at or below) | fails low |
| T2′: the ablation, D′ against arm C | +0.5 to +4.0 % | **−0.6 / −1.0 / −1.1 %** (4 of 4) | fails low |
| T3′: D′ against arm D | at or below on ≥ 3 of 4 seeds | −6.7 to −7.5 % on both rungs, every seed | holds |
| M′: D′'s frozen form within +1.0 % of arm C's | — | −0.6 / −0.7 / −0.7 % | **D′ is the model** |

- **The registered branch for T1′ failing low applies.** Arm D's re-fit on the far probes carried its 6–7 % cost; the
  finite-k fix is free in the bulk. No Dx run was trained, so the re-fit's cost is inferred, not measured.
- **Beside them.**
  - The field term's gain (23 %) and the atomic forces are arm C's.
  - The energies are within ±2 % of arm C's; arm D's were +5.5 to +15 %.
  - The response pays its way again: the frozen form is 3.6–4.3 % below the dagger with the field term, against arm C's
    3.0–3.6 %.
- **Pricing.** T1′ and T2′ scaled arm D's cost by D′'s share of the change at contact (0.48), within one kind of change,
  and got the sign wrong. At matching level, what separated D′ from arm D was the far probes: arm D over-fitted the
  training cores, D′ held them. That is two cases, not a rule.
- **E4's model is D′'s frozen form**: rigid forces 0.541 / 0.551 / 0.552 kcal/mol/Å at 64 / 128 / 256 molecules, energies
  0.024 / 0.019 / 0.010 kcal/mol per molecule, ε_∞ 1.6893, χ +1.32 / −0.38 % at k₁ / k₂, the far probes 2.2–2.7 %.
- **Next, proposed:** the molecules' finite-k rows (D′'s molecules at k₁ / k₂ are 0.5–1.1 points worse than arm C's),
  or the rest of the plan on the new model. S0's model step reads D′'s polarisation beside arm C's.

## v0.0.29, 12 Nov — S0.5 pre-registered: the nuclear EFT's account of S0.3 (`notes/e4-s0-preregistration.md` §6)

**The direction** (Vadic's go of 12 Nov): close S0, then the MD driver and S1/S2 as the main line.

**S0.5** was registered at 14:48 CET, before the reader computed any of it.

- **The account.** The lemma's r = ε_∞ is exact for sources proportional to Π, the short-circuit polarisation. MB-pol's
  permanent sources are only part of Π. The nuclear EFT note's Coulomb term, (2π/ε_∞V)|Π_L|², acts on all of Π_L, so
  in the longitudinal channel alone it anti-correlates the induced dipoles' local-field residual η with the sources.
  At Gaussian level, r = ε_∞ + v_η, where v_η is the transverse regression's residual.
- **The band.** ρ = (r − ε_∞(k))/v_η on S0.3's shells, 0.7–1.4, with prediction 1. Nothing is fitted.
  `scratch/e4_s05_gaussian_check.py` checks the Gaussian algebra by Monte Carlo.
- **S3 amended before it runs.** m's denominator is ε_∞(k) − 1, the lemma's limit for a source proportional to Π. It
  is no longer S0.3's 1.98–1.99.
- **The reader.** `scripts/e4_sumrules.py read` prints ρ and v_η for every candidate on every shell. Beside them, not
  registered, it prints:
  - the proper stiffnesses 1/A_T = 4π/T and 1/A_L = 4πx/(1 − ε_∞(k)x), with x = 1/ε_∞(k) − L;
  - each channel's a + bk² fit over S0.1's shells, and the overscreening zero (−a_L/b_L)^{1/2};
  - 4π/(ε_s − ε_∞) from each cell's dipole;
  - S_nn(k) and S_nZ(k)/k² of the molecules' centres of mass.

  `tests/test_sumrules.py` checks the residual against a direct computation and against the variance of independent
  noise dipoles, the stiffnesses' algebra, S_nZ's sign and normalisation on one molecule, and S0.5's band and the fits.

## v0.0.29, 12 Nov — S1 and S2 pre-registered, the MD driver, and the tie of induction and dispersion (`notes/e4-s1-preregistration.md`, `notes/v2-one-field-proposal.md`)

**S1 and S2 were registered at 15:18 CET, before the driver existed.** The bands are the path-integral note's
§4.2–4.3, copied:

- **S1.1:** |L_D′(k) − L_MB-pol(k)| ≤ 0.02 + 2σ on the 64 cell's (100) shell and the 128 cell's (100) and (110). The
  electronic part of the difference is known before the run: −0.006, −0.004 and −0.005 from D′'s χ.
- **S2.1:** the dagger's own L(k₁) ≥ 0.90 on the 64 cell. A field-blind sector has no electronic screening of its own.

The runs and the reader's choices were fixed with them.

- **The engines:**
  - D′'s frozen form, seeds 0–3, at 64 and 128 molecules;
  - MB-pol, through MBX with the dynamics' settings, the same;
  - job 1's dagger at 64, seeds 0 and 1.
- **The integrator:** `sseft/rigidmd.py`, 2 fs steps, Bussi at 300 K, 10 ps of equilibration and 100 ps of sampling,
  the polarisation every 0.05 ps.
- **The reader:** S0's estimators, with jackknife over 10-ps blocks.

**The driver,** `scripts/e4_md.py`, has three steps:

- `run`: a trained model's or MB-pol's forces. A model's polarisation is S0's −∂E/∂E_ext,i, MB-pol's its zero-field
  induced dipoles. Checkpointed atomically with the thermostat's random state and the constrained distances, so a
  continued run reproduces the uninterrupted one to the bit. It stops on non-finite forces and before the time limit.
- `time`: seconds a step and a saved frame.
- `read`: S1.1, S2.1, and beside them T, T/L, ε_s, 1/A, τ_L of the first shell, and each trajectory's temperature,
  conserved-energy drift and constraint error.

`tests/test_md.py` checks:

- the bitwise continuation, across a centre-of-mass removal;
- the stop on non-finite forces;
- the model engine's forces as its energy's gradient in kcal/mol/Å, and its polarisation;
- the read on files in the driver's format.

`scripts/e4_sumrules.py`'s dipoles became `dipole_fn`, which the driver shares.

**The tie** (Vadic's question of 12 Nov; `notes/v2-one-field-proposal.md`).

- **The statement.** Induction is the electronic path integral's saddle and dispersion its one loop, with one α_i(iξ)
  and one T.
- **What E4 has now: two fields.**
  - The pinned dispersion band's α carries MB-pol's c6, and its static value is not a polarisability.
  - The induction's C_i(0) is matched separately.
  - MB-pol itself is two fields.
- **The proposal.** α_i(iξ) = C_i(0)/(1 + ξ²/ω_Z²) for both channels, with the Tr ln's many-body remainder on the
  induction's mutual tensor.
- **The first reading** (not registered) is in this patch. `sseft/model.py` now exposes the order-0 polarisabilities
  (`aux["C_pol"]`), S0's model step stores tr C_i/3, and the read reports:
  - α(0) per species and per molecule, against the pins';
  - the ω that MB-pol's c6 needs from it;
  - the implied cross term;
  - the implied C₆'s spread over the liquid.

## v0.0.29, read 15 Nov — S0.4 and S0.5 hold, and S0 is closed; the tie holds per molecule, not per site (`notes/e4-s0-results.md` §2–5)

**The model step ran again** and wrote arm C's and D′'s files at 64, 128 and 256 molecules. The read printed every band,
then stopped in the tie reading, before writing the json. The tie reading stacked each cell size's polarisabilities
(192, 384 and 768 atoms per frame). It now pools them atom by atom; a two-size test and an end-to-end test of the tie
were added. Nothing registered moved.

| | band | prediction | Niflheim |
|---|---|---|---|
| S0.4: r for arm C, 128 and 256 | 0.90–1.10 | 1 | **0.995 ± 0.002, 0.994 ± 0.002** ✓ |
| S0.5: ρ = (r − ε_∞(k))/v_η for P_perm, 512 and 1024 | 0.7–1.4 | 1 | **0.910 ± 0.118, 0.945 ± 0.162** ✓ |

- **S0.4.** On MB-pol's own frames the frozen form's polarisation is MB-pol's.
  - r = 0.99–1.00 on every shell of 64–256, for arm C and D′. Their order 0 alone reads the same.
  - The half percent left is longitudinal: b_L 1.004–1.012, b_T 1.000–1.003.
  - It does not follow the two models' clamped χ(k₁) errors, which have opposite signs.
  - The model's transverse residual is 1 % of the sources'.
- **S0.5.** S0.3's excess is the local-field residual that the protected Coulomb term screens in the longitudinal
  channel: r − ε_∞(k) = 0.270 and 0.291 against v_η = 0.297 and 0.308, with nothing fitted.
  - The lemma stands for sources proportional to Π. Sources that are not read ε_∞(k) + v_η.
  - S3's amended normalisation, ε_∞(k) − 1, stands.
- **Beside them, not registered:**
  - **ρ on every shell:** 0.84–0.95 at k ≤ 0.36 Å⁻¹, 0.27–0.64 at 0.32–0.57 Å⁻¹, negative above 0.65.
    - The anisotropy of the proper stiffnesses predicts the dip where the account holds: 0.84–0.93 against
      0.84–0.95. That is a reading added after the numbers.
    - Beyond 0.4 Å⁻¹ the local-field split differs between the channels.
  - **1/A_T** gives a = 0.188 ± 0.010, so ε_s = 68.5 ± 3.6.
    - The cells' dipoles give 0.184 ± 0.011.
    - MB-pol's published value is 68.4 (Reddy et al. 2016, flexible monomers).
  - **1/A_L** is negative on all nine shells.
    - With the common intercept, b_L = −7.2 ± 0.8 Å².
    - So the overscreening pole is at 0.16–0.22 Å⁻¹, a wavelength of 29–39 Å.
  - **S_nn(0)** is 0.057 ± 0.002, so κ_T = (4.1 ± 0.2)×10⁻⁵ bar⁻¹. Experiment is 4.5.
  - **S_nZ/k²** is −0.0087 e Å², constant to 10 % from 0.2 to 0.9 Å⁻¹. That gives λ ≈ −1.8 e Å², mostly the molecules'
    own charge second moment.
- **The tie** (`notes/v2-one-field-proposal.md` §5.1), read on 420 frames.
  - **Per molecule, one field.** ω = 0.577 E_h against 0.65–0.67.
    - The gap is MB-pol's long-range C₆, 5 % below 45.4 au.
    - It is also the liquid's order-0 α (9.98 bohr³), 5 % above MB-pol's gas-phase monomer.
    - The spread at fixed ω is 2.8 %.
  - **Per site, not.**
    - ω_O 0.40 and ω_H 1.34 E_h.
    - The cross term is 0.84 of MB-pol's product rule.
    - The O share of α is 0.76 in the model, 0.69 in MB-pol's Thole values and 0.63 in its c6.
  - So on MB-pol the tie is tested with one ω for every site. The ω per species waits for MB-pol₁.
- **Next:** S1's runs, the timing job first.

## v0.0.29 → v0.0.30 — job 6 registered: the learned charges, started near zero (`notes/e4-job6-preregistration.md`)

**Why.** Comparing E4's model with competing ones raises a fairness question.

- E4's model is given MB-pol's charges and c6, and response labels. MACE-LES learns its charges from energies and forces
  alone.
- The like-for-like comparison is our architecture with learned charges. Job 1's learned-charge rungs did not train
  (`notes/e4-job1-results.md` §4d).
- Job 6 is stage 1: those rungs, fixed, without the response. Stage 2 adds the response.

**What changes, fixed before any run:**

- **`Rung.q_unit`.** The learned charges' unit.
  - M_1u's is 0.05 e: at the same parameters its charges are exactly 0.05 times M_1's, so it starts close to E₀ alone
    and its charges move 20 times more slowly.
  - Not zero: the Coulomb band is bilinear in the charges, so zero charges are a stationary point.
  - M_1uc, at 0.15 e, is the control that the learned scale has converged.
- **`Rung.alpha_ref0`.** The learned polarisabilities' softplus start. M_16u's is −6, so α starts near 2.5×10⁻³ bohr³
  instead of 1.31.
- **`scripts/e4_water.py`.**
  - Every run records its final full-batch training loss (`final_loss`).
  - The summary prints the gate against M_∞, seed by seed (`gate_status`).
  - Learned-source rungs are read for their charges, their molecular dipole and its sign, and their band's C₆ against
    MB-pol's (`learned_sources`).
- **`scripts/e4_sumrules.py model --params`** writes a field-blind rung's learned charges per frame. The read regresses
  MB-pol's polarisation on them, reads job 6's bands with the gates and the control (`--gate_dir`), and prints every
  candidate's molecular dipole.

**A check on synthetic cells before registering** (`scratch/e4_job6_teacher_student.py`). A teacher made of MB-pol's site
charges alone labelled 12 cells of 32 molecules. After 600 Adam steps:

| rung | final loss | against M_∞ (6.95) | learned dipole |
|---|---|---|---|
| job 1's unit, 1 e | 8.47 | +22 %, fails the gate | 1.07 D |
| 0.02 e | 6.49 | −7 % | 0.50 D |
| 0.05 e | 5.53 | −20 % | 0.70 D |

- Job 1's failure reproduces with its unit, and both small units pass. So 0.05 e is registered.
- The charges were still growing towards the teacher's 1.864 D, which is why the control is in the job.

**Registered** (16 Nov, before any run on MB-pol's data):

| | reading | band |
|---|---|---|
| L1.1 | M_1u's final training loss at or below M_∞'s, seed by seed | at least 3 of 4 seeds |
| L1.2 | \|b_T\| for M_1u's learned charges, first shells of 128 and 256 | 1.22–1.40 at both, on at least 3 gated seeds; read only if M_1uc's mean is within 5 % |
| L1.3 | r there | 1.45–2.30, the same seeds |

- L1.2's prediction is the lemma's √ε_∞(k) = 1.32 and 1.31: the scale at which field-blind sources get the
  long-wavelength energetics right.
- MB-pol's own permanent charges read 1.455 there, and a source carrying the whole liquid polarisation would read 1.0.
- The learned dipole it implies is about 2.07 D, the electronic-continuum value.

`run_e4_job6.sbatch` has sixteen tasks: M_∞, M_1u, M_1uc and M_16u, seeds 0–3. The learned-charge tasks then run S0's
model step.

### Tests (`tests/test_job6.py`, 7 tests)

- the near-zero start, exactly the unit times M_1's charges, and the stationary point at zero charges;
- the final loss is the polish's objective, and the two gate readers agree;
- the learned sources' readings on constructed charges and polarisabilities;
- the driver end to end with the gate in the summary;
- the model step's per-frame charges;
- the regression on scaled and sign-flipped learned charges;
- L1.2 and L1.3 with the gate and the convergence control.

## v0.0.30, read 17 Nov — job 6: the learned charges do not converge, and buy nothing resolved (`notes/e4-job6-results.md`)

**The job ran** as sixteen tasks at 585d655: M_∞, M_1u (charges in units of 0.05 e), M_1uc (0.15 e) and M_16u, seeds
0–3.

| | band | Niflheim | |
|---|---|---|---|
| L1.1: the gate | at least 3 of 4 seeds | seeds 1–3 pass (−19 %, −20 %, −0.3 %), seed 0 fails (+20 %) | holds |
| L1.2: \|b_T\|, converged | 1.22–1.40 | M_1u 3.32–7.40 (gated mean 4.90), M_1uc 2.46–3.25 (2.77): 1.77 times apart | not converged |
| L1.3: r | 1.45–2.30 | 1.79–2.05, every seed | holds |

- **The learned charges are small and nearly uniform.**
  - M_1u: 0.37–0.81 D. M_1uc: 0.83–1.10 D.
  - MB-pol's permanent dipole is 1.864 D, and the lemma's scale about 2.07 D.
  - The sign came out flipped on 2 of 4 seeds in each rung.
- **|b_T| times the learned dipole** is 2.68–2.71 D on every seed, as for MB-pol's permanent charges. So L1.2 reads only
  the scale.
- **The scale follows the seed (a factor of 2.2 at one unit) and the unit** (three times the unit gave 1.2–2.8 times the
  charges), not Adam's step budget.
- **Bulk forces:** M_1u is 3–4 % below M_∞ (0.865 against 0.898 kcal/mol/Å at 64 molecules).
  - That is within the seed spreads, 0.8 standard errors.
  - M_1uc's larger charges bought nothing.
  - The dagger, with MB-pol's charges and c6 pinned, was 20 % below M_∞ in job 1, at 4.4 standard errors.
- **M_16u's polarisabilities never left their start** (C₆ = 0), so M_16u is M_1u.
- **So with job 1's training, our architecture does not learn its charges,** and the lemma is not tested.
- **Open:** the optimisation, or 64-molecule cells that barely constrain the scale, since E₀ reaches 12 Å, the whole
  cell.
- **Proposed next, not registered: job 7.**
  - A scan of pinned O/H charges at c = 0.4–1.45 times the permanent dipole, plus MB-pol's site charges without c6.
  - Learned charges started at 0.5, 1 and 1.5 times the monomer's dipole.

## v0.0.31, 19 Nov — job 7 pre-registered: where the data put a field-blind charge scale, and whether learned charges reach it (`notes/e4-job7-preregistration.md`)

**What changes, before any run:**

- **`water.oh_equivalent_charges`:** MB-pol's site model with its M-site's charge on the atoms, O −0.6623 and H
  +0.3312 e. It has the same charge and dipole (1.864 D) at every geometry. `pin_rigid_site_model` pins it as the atoms'
  charges.
- **`Rung.q_scale`:** pinned atom charges times c. The scan M_1q040 … M_1q145 has c = 0.4, 0.7, 1.0, 1.1 (the lemma's)
  and 1.45 (b_T = 1), with no c6 and no response.
- **`Rung.q_ref_start`:** learned charges started exactly at given species charges, with the head's last layer at zero.
  The warm starts M_1w050, M_1w100 and M_1w150 start at 0.5, 1 and 1.5 times the O/H charges, in units of 0.15 e.
- **M_1pm**, MB-pol's site charges without c6, beside the dagger M_16pm.
- **`scripts/e4_job7.py`** reads J7.1–J7.5 from the training jsons; `scripts/e4_sumrules.py read --job7_dir` reads
  J7.6.

**Registered**, on rigid forces over the unseen frames (seed means of seeds 0 and 1; M_∞ is job 6's four seeds):

| | reading | band |
|---|---|---|
| J7.1 | M_1pm against the dagger | within ±7 % at every size |
| J7.2 | the scan's lowest | at c ≥ 1.0 at every size |
| J7.3 | the scan's lowest against M_∞ | at least 10 % below at every size |
| J7.4 | the six warm-started runs' learned dipoles; their final losses | within ±15 % of their mean; at or below M_∞'s largest |
| J7.5 | the warm starts' mean forces against the scan's lowest | at most 7 % above; read when J7.3 holds |
| J7.6 | the warm starts' \|b_T\| on S0's first shells of 128 and 256 | 1.22–1.40 on at least 4 of 6; read when J7.4 holds |

- **Predicted:** all hold. The dagger's gain is its charges', the data put the scale at or above the permanent dipole,
  and warm-started learned charges converge there, screened by √ε_∞ as the lemma says.
- **Not taken:** job 6's registered branch, a longer schedule. Job 6's scale followed the seed and the unit, not the
  step budget.

**The synthetic check** (pre-registration §8) used job 6's teacher, MB-pol's site charges alone, for 600 steps.

- Learned charges in units of 0.15 e, started at 0.5 and 1.5 times the O/H charges, moved to 0.95 and 1.10 of the
  teacher's dipole.
- They trained to a final loss of 1.6–1.8, against M_∞'s 6.95 and job 6's start near zero, 5.53.
- The pinned O/H charges at c = 1 reached 1.09. The learned charges realised 81–85 % of their gain in rigid-force rmse.

```sh
mkdir -p results/e4_job7 logs logs_error && sbatch run_e4_job7.sbatch    # 22 GPU tasks
python scripts/e4_job7.py --out_dir results/e4_job7 --reference_dir results/e4_job6
python scripts/e4_sumrules.py read --gate_dir results/e4_job6 --job7_dir results/e4_job7
python scripts/e4_water.py summary --out_dir results/e4_job7
```

**Tests:** `tests/test_job7.py`, 8 tests:

- the O/H charges' charge and dipole;
- the scan's Coulomb band, c² times c = 1's;
- the warm start, exact for any seed;
- the rungs, the config and the readers agree;
- the driver's records;
- J7.1–J7.5 on constructed jsons;
- J7.6's band and its condition;
- the S0 read printing J7.6.

With job 6's, S0's, the driver's, the MD's and the configs' suites, 114 tests pass and 1 is skipped.

## v0.0.31, read 19 Nov — job 7: the data set a field-blind scale at the lemma's; the c6 band costs a fifth of the forces; warm starts do not converge (`notes/e4-job7-results.md`)

**The job ran** as four tasks of 5–6 runs (22 runs, 8–14 minutes each).

| | band | Niflheim | |
|---|---|---|---|
| J7.1 | M_1pm within ±7 % of the dagger | −22.3 % at every size | fails, low |
| J7.2 | the scan's lowest at c ≥ 1.0 | c = 1.1 at every size | holds |
| J7.3 | the scan's lowest ≥ 10 % below M_∞ | −34 to −35 % | holds |
| J7.4 | the six warm starts within ±15 % | 1.21–2.56 D, −36 to +35 % | fails |
| J7.5 | the warm starts ≤ 7 % above the scan's lowest | +16.8 % | fails |
| J7.6 | read when J7.4 holds | — | not read |

- **The scan:** forces 0.826 / 0.740 / 0.631 / 0.592 / 0.714 kcal/mol/Å at 64 molecules for c = 0.4 / 0.7 / 1.0 / 1.1 /
  1.45, against M_∞'s 0.907. A parabola puts the minimum at c = 1.07–1.10 (forces) and 1.10 (training loss); the
  lemma's scale is 1.10–1.11.
- **The c6 band:** MB-pol's site charges without it (M_1pm) read 0.560 / 0.572 / 0.575, −38 % against M_∞; the dagger,
  with it, −20 % as in job 1. The band, undamped at contact at the 0.75 Å edge, costs 0.16 kcal/mol/Å. E4's model D′
  carries it; M_1pm is within 3.5–4 % of D′.
- **The warm starts** moved 25–45 % of the way toward the scan's minimum from both sides and stopped. Started at the
  monomer's dipole they end at 1.93 D and match the best pinned O/H charges (0.594 against 0.592 at 64).
- **The O/H form** is 5–12 % above MB-pol's site charges: the M-site's quadrupole.
- **Proposed next, not registered:** job 8, the dagger's c6 band at its own edge of 2.0 Å (31 % at contact, 99.4 % at
  6 Å), and D′ without its c6 band and with the damped one.

## v0.0.32, 19 Nov — job 8 pre-registered: the pinned c6 band at contact (`notes/e4-job8-preregistration.md`)

**What changes, before any run:**

- **`Rung.disp_l`:** the dispersion bands' own edge. At 0.75 Å the band is the full C₆/r⁶ at contact (an O···H hydrogen
  bond: −1.40 kcal/mol, 4.1 kcal/mol/Å). At 2.0 Å it keeps 6 % of that and 99.4 % of the tail at 6 Å.
- **The rungs:**
  - the dagger at 1.5, 2.0 and 2.5 Å;
  - the field-term dagger at 2.0 Å and without the band (M_1pm_us);
  - D′ at 2.0 Å and without the band.
- **`training.readout.held_from` and `held_readout`:** D′'s variants hold D′'s read-out from job 5's cache. `rung_key`
  reads cache keys written before the fields added since v0.0.29.
- **`scripts/e4_job8.py`** reads K8.1–K8.5 and the model rule.

**Registered** (rigid forces, unseen frames, four-seed means):

| | reading | band |
|---|---|---|
| K8.1 | the dagger at 2.0 Å against M_1pm | within ±7 % |
| K8.2 | M_1pm_us against M_16pm_us | within ±5 % |
| K8.3 | M_1pm_us against M_1pm | within ±5 % |
| K8.4 | D′ at 2.0 Å against D′ (job 5) | at most +2 % |
| K8.5 | its ε_∞, far probes and T5 against D′'s | ±0.002; ±0.5 points |

- **The model rule:** if K8.4 and K8.5 hold, D′ with its band at 2.0 Å becomes E4's model.
- **K8.2 and K8.3 test whether the field term's gain on the dagger and the band's removal are one cause.** Each took the
  dagger from 0.721 to 0.56. One cause predicts M_1pm_us near 0.56; two that add predict about 0.44.

```sh
mkdir -p results/e4_job8 logs logs_error && sbatch run_e4_job8.sbatch    # 11 GPU tasks, about 30 GPU hours
python scripts/e4_job8.py --out_dir results/e4_job8 --reference_dir results/e4_job5
python scripts/e4_water.py summary --out_dir results/e4_job8
```

**Tests:** `tests/test_job8.py`, 7 tests:

- the band at its own edge, open and in a cell;
- the rungs and configs;
- `rung_key`;
- the held read-out, in the driver and on its own;
- K8.1–K8.5 and the rule.

With the matching stages', job 6's and job 7's, S0's, the driver's, the MD's and the configs' suites, 140 tests
pass and 2 are skipped.

## v0.0.32, read 20 Nov — job 8: the c6 band's cost was its contact; damped at 2.0 Å it takes 12 % off E4's model, which it becomes (`notes/e4-job8-results.md`)

**The job ran** as three tasks on 14-hour allocations (D′'s variants in two, the dagger family's 32 runs in the third),
not eleven.

| | band | Niflheim | |
|---|---|---|---|
| K8.1 | the dagger at 2.0 Å within ±7 % of M_1pm | +5.1 to +5.5 % (0.584 against 0.554) | holds |
| K8.2 | M_1pm_us within ±5 % of M_16pm_us | −14 % (0.481 against 0.561) | fails, low |
| K8.3 | M_1pm_us within ±5 % of M_1pm | −13 % | fails, low |
| K8.4 | D′ at 2.0 Å at most +2 % above D′ | −11.6 / −12.0 / −11.8 % (0.478 / 0.485 / 0.487) | holds |
| K8.5 | ε_∞ ±0.002; far probes and T5 ±0.5 points | 1.6893; 2.23 / 1.98 / 2.66 %, 4.31 %: D′'s | holds |

- **The model rule fires: E4's model is D′ with its c6 band at 2.0 Å** (M_16C2pm_us_d20, `configs/e4_job8d.yaml`, D′'s
  read-out held from `results/e4_job5`). Rigid forces 0.478 / 0.485 / 0.487 kcal/mol/Å, 47 % below M_∞; energies
  0.0215 / 0.0160 / 0.0081 kcal/mol per molecule; seed spread 0.004–0.007 against D′'s 0.024–0.026; the same infrared.
- **The edge curve:** the dagger reads 0.722 / 0.657 / 0.584 / 0.568 at 0.75 / 1.5 / 2.0 / 2.5 Å, against 0.554 without
  the band. The cost follows the band's weight at contact.
- **The field term and the band overlap in part.** M_1pm_us reads 0.481, between one cause (0.56) and two independent
  ones (0.43–0.44). 55 % of the field term's gain in job 2 was repairing the band; its own gain is −13 %. With the field
  term the damped band costs nothing (M_16pm_us_d20 0.483).
- **The response now buys 1–2 % in bulk forces** (against 3.6–4.3 % with the band at 0.75 Å). Its case rests on the
  infrared.
- **D′ without the band** (two seeds) reads 1.3–1.4 % below the damped band, not resolved; the c6 tail is not visible in
  bulk forces or in the far probes, which read the non-additive error.
- **Reproduced:** M_16pm_us matches job 2 to the printed digit; the dagger and M_1pm agree with job 7.
- **Not read:** S1's MD ran the old D′ and dagger (band at 0.75 Å); E3's daggers carry the same band.

## v0.0.33, 21 Nov — job 9 pre-registered: why the learned charges stop short, and the charge head's own learning rate (`notes/e4-job9-preregistration.md`)

**Why:** job 7's learned charges moved 25–45 % of the way to the data's scale and stopped. Where they stopped, the
profile (job 7's scan) is steep. Two hypotheses:

- **H_N, noise:** the pull is there, buried in batch noise, and the schedule's decay froze the charges.
- **H_L, lock-in:** E₀, which reaches the whole training cell, built a basin around the charges it had.

**What changes, before any run:**

- **`train.fit(charge_lr_scale=k)`:** the charge head (its layers and species offsets, `model.charge_labels`) at k times
  the learning rate; the rest of the model's updates the default's, digit for digit.
- **The diagnostics,** which change nothing in the training:
  - `trace_fn`, `scale_gradient` and `snapshot_adam` in `train.fit`;
  - `model.scale_learned_charges` and `model.charge_scale_slope`, the charges' overall scale and the pull on it;
  - `e4_water.charge_tracer` and `charge_diagnostics`, with `training.trace` in the config: the learned dipole through
    Adam, the pull on every batch, and the objective along the scale with the rest held at the end of Adam and of
    training.
- **The rungs:** M_1x050, M_1x150 and M_1x000, job 7's warm starts and a start near zero at ten times the charge head's
  learning rate (`e4_water.CHARGE_LR`). Job 7's M_1w050 and M_1w150 run again beside them, traced.
- **`scripts/e4_job9.py`** reads K9.1–K9.5; `scripts/e4_sumrules.py read --job9_dir` reads K9.6.

**Registered** (the profile: job 7's scan, parabola minimum c* = 1.098, 2.047 D):

| | reading | band |
|---|---|---|
| K9.1 | job 7's warm starts again: R, the slope along the charges' scale with the rest held over the profile's | [0.5, 2] on 3 of 4 (H_N); \|R\| ≤ 0.25 on 3 of 4 is H_L |
| K9.2 | the same: the pull's \|mean\| / sd over Adam's second half | ≤ 0.3 on 3 of 4 |
| K9.3 | the warm starts at ten times: their dipoles | within ±15 % of their mean; the gate |
| K9.4 | their mean against c* | within ±10 % |
| K9.5 | their forces against the scan's lowest | at most +7 % |
| K9.6 | their \|b_T\| on S0's first shells | 1.22–1.40 on 3 of 4 |

**The synthetic check:** at ten times, the warm starts end at 1.01 and 1.03 of the teacher's dipole (job 7's learning
rate: 0.95 and 1.10). The start near zero reaches 0.93, sign flipped. The final losses are not lower, so K9.5 reads the
forces' cost.

```sh
mkdir -p results/e4_job9 logs logs_error && sbatch run_e4_job9.sbatch    # 2 GPU tasks of 5 runs, 3 h each
python scripts/e4_job9.py --out_dir results/e4_job9 --job7_dir results/e4_job7 --job6_dir results/e4_job6
python scripts/e4_sumrules.py read --gate_dir results/e4_job6 --job7_dir results/e4_job7 --job9_dir results/e4_job9
python scripts/e4_water.py summary --out_dir results/e4_job9
```

**Tests:** `tests/test_job9.py`, 6 tests:

- the charges' overall scale and the pull on it, against a central difference;
- the charge head's own learning rate (ten times its first step, the rest's digit for digit), the diagnostics changing
  nothing, and the refusals;
- the rungs and config against job 7's;
- the driver's records;
- K9.1–K9.5 and their branches;
- K9.6, and the S0 read printing it.

With job 6's, job 7's and job 8's, S0's, the driver's, the MD's, the training stages' and the configs' suites, 166
tests pass and 1 is skipped.

## v0.0.33, read 21 Nov — job 9: the charges' scale lies in a valley ten thousand times steeper with E₀ held; a faster charge head climbs its walls (`notes/e4-job9-results.md`)

**The job ran** as the registered two tasks of five runs (20–23 minutes a run, 1.8 h a task).

| | band | Niflheim | |
|---|---|---|---|
| K9.1 | R in [0.5, 2] on 3 of 4 | +11.8, −0.74, −12.1, −9.0 | fails, neither band |
| K9.2 | \|mean\| / sd ≤ 0.3 on 3 of 4 | 0.006–0.021 | holds |
| K9.3 | the four at ten times within ±15 % | 1.31–2.23 D, −26 to +25 % | fails |
| K9.4 | their mean within ±10 % of 2.047 D | 1.78 D, −13 % | not read |
| K9.5 | their forces ≤ +7 % above the scan's lowest | +41 to +44 % | fails |
| K9.6 | \|b_T\| in band on 3 of 4 | 1 of 4 | not read |

- **The valley.** With E₀ held, the objective's curvature along the charges' scale is 0.6–3.0×10⁶, against the profile's
  75–350, a ratio of 7,000–19,000. The charges' Coulomb band contributes 40–100 times the residual, and E₀ cancels it
  only at the scale it was trained with. Every run sits at the valley's bottom (s = 1.000–1.002).
- **So K9.1 read the end state's offset from that bottom** (10⁻⁵–10⁻³), not the profile's pull. Its measure assumed a
  gentle curve.
- **The pull is there on average.** Over Adam's second half the batch mean has the profile's sign in all four runs, at
  0.4–1.3 of its size, each within about one standard error. Per batch it is buried 50–100 times under noise, and the
  noise comes from the same stiffness.
- **The paths crawl; they do not lock.** The charges moved toward the data's scale throughout, at the learning rate's
  pace (16–17 % in the second half, against 19 % of the budget). L-BFGS's 50 full-batch steps moved all four further
  the right way.
- **Ten times the charge head's learning rate climbs the walls.** It ends nearer the scale (1.97 and 2.23 D from 1.5),
  but forces are 12–18 % worse. Both starts near zero fail the gate. The synthetic check could not see this: there E₀
  has nothing to cancel.
- **Reproduced:** job 7's warm starts to the printed digit.
- **Proposed next, not registered:**
  - follow the valley: a long full-batch L-BFGS from the saved end states;
  - make it shallower: the charges' band with its own edge, as `Rung.disp_l` for c6, with its own scan.

## v0.0.34, 21 Nov — job 10 pre-registered: following the valley, job 7's end states polished with L-BFGS (`notes/e4-job10-preregistration.md`)

**Why:** job 9 found the learned charges' scale in a valley 7,000–19,000 times steeper with E₀ held than along the
profile, which Adam crawls. Job 9's 50 full-batch L-BFGS steps moved every run toward the data's scale, covering 2–9 % of
the distance. Two hypotheses:

- **H_O, the optimiser:** the valley leads to c*.
- **H_M, minima of its own:** a full-batch optimiser stalls short of it.

**What changes, before any run:**

- **`train.fit(params_init=...)` and `training.start_from`:** a run starts from a trained run's parameters (job 7's, by
  rung and seed). A start whose json records another model is refused.
- **`train.fit(lbfgs_trace_every=...)`, `polish_lbfgs`'s trace and `training.trace.lbfgs_every`:** the learned charges
  and the objective through the polish. The trace changes nothing.
- **`configs/e4_job10.yaml`:** no Adam, 1000 L-BFGS steps, from `results/e4_job7`. The rungs are M_1w050, M_1w100,
  M_1w150 and the control M_1q110; seeds 0 and 1.
- **`scripts/e4_job10.py`** reads K10.1–K10.4; `scripts/e4_sumrules.py read --job10_dir` reads K10.5.

**Registered** (target c* = 1.098, 2.047 D, job 7's profile):

| | reading | band |
|---|---|---|
| K10.1 | the four off-scale starts: the share of the way to c* covered | ≥ 0.25 on each |
| K10.2 | the six polished warm starts' dipoles | within ±15 % of their mean; the gate |
| K10.3 | their mean against c* | within ±10 % |
| K10.4 | their forces against the polished control's | at most +7 % |
| K10.5 | their \|b_T\| on S0's first shells | 1.22–1.40 on 4 of 6 |

```sh
mkdir -p results/e4_job10 logs logs_error && sbatch run_e4_job10.sbatch    # 2 GPU tasks of 4 runs, 14 h each
python scripts/e4_job10.py --out_dir results/e4_job10 --job7_dir results/e4_job7 --job6_dir results/e4_job6
python scripts/e4_sumrules.py read --gate_dir results/e4_job6 --job7_dir results/e4_job7 --job10_dir results/e4_job10
python scripts/e4_water.py summary --out_dir results/e4_job10
```

**Tests:** `tests/test_job10.py`, 5 tests:

- the start from given parameters and the polish's trace, against the full-batch objective, changing nothing;
- the driver's start from a trained run and its records, and the refusal of another model's start;
- the config against job 7's;
- K10.1–K10.4 and their edges;
- K10.5.

With job 6's to job 9's, S0's, the driver's, the MD's, the training stages' and the configs' suites, 171 tests pass
and 1 is skipped.

## v0.0.34, read 22 Nov — job 10: full-batch L-BFGS moves the learned charges most of the way, from above to c*, from below short; the long polish alone takes 12 % off the forces (`notes/e4-job10-results.md`)

**The job ran** as the registered two tasks of four runs (1.7–2.1 h a run, 7.4–7.6 h a task).

| | band | Niflheim | |
|---|---|---|---|
| K10.1 | each off-scale start ≥ 25 % of its way to 2.047 D | 35, 45 % (from 0.5); 85, 73 % (from 1.5) | holds |
| K10.2 | the six within ±15 % of their mean; the gate | −20.7 to +15.1 % | fails, narrowly |
| K10.3 | their mean within ±10 % of 2.047 D | 1.897 D, −7.3 % | not read |
| K10.4 | their forces ≤ +7 % above the polished control's | +5.7 to +6.6 % | holds |
| K10.5 | \|b_T\| in band on 4 of 6 | 3 of 6 | not read |

- **The optimiser was the larger part of the obstacle.** 1000 full-batch L-BFGS steps moved the off-scale charges 35–85 %
  of the way, against Adam's 25–45 % in 3000 steps.
- **From above they arrived** (3 % and 7 % above c*). **From below they slowed 20–27 % short,** to 4–7 % of the remaining
  distance per 250 steps, while the objective kept falling. The ends still depend on the start.
- **The control:** the long polish takes 12 % off the pinned M_1q110's forces (0.592 → 0.520 at 64) without over-fitting.
  Job 7's training was under-converged for every model.
- **Learned charges near c* (M_1w100) now beat the pinned O/H charges by 5.4–5.7 %:** 0.491 / 0.507 / 0.510, within
  3–5 % of E4's model, which has not had the long polish.
- **The target is a short-polish reading:** where the profile's minimum sits under a long polish is unknown.
- **Proposed next, not registered:**
  - the scan polished the same way, with the low side continued;
  - the long polish for E4's model, first on the field-term dagger;
  - the charges' band with its own edge, if the low side stops.

## v0.0.35, 22 Nov — job 11 pre-registered: the long polish, for the profile, the low side and E4's model (`notes/e4-job11-preregistration.md`)

**Why:** job 10's full-batch L-BFGS took the learned charges to c* from above and 20–27 % short from below, and the long
polish alone took 12 % off the pinned control's forces. Three questions follow:

- **(a1)** Where is the profile's minimum under the long polish?
- **(a2)** Has the low side stopped?
- **(b)** Does the polish take a comparable share off E4's model?

**What changes, before any run:**

- **`train.fit(lbfgs_max_seconds=...)`, `polish_lbfgs(max_seconds=...)` and `training.lbfgs.max_minutes`:** a
  wall-clock budget for the polish, with the steps done recorded.
- **`training.start_from.by_rung`:** one config, several start directories.
- **The objective traced through the polish for any rung** (`training.lbfgs_trace`).
- **`configs/e4_job11.yaml`** (job 7's settings): M_1q070, M_1q100 and M_1q145 from job 7; M_1w050 and M_1w150 from job
  10; M_16pm_us_d20 from job 8. 1000 steps within 300 minutes.
- **`configs/e4_job11d.yaml`** (job 8's D′ settings): M_16C2pm_us_d20 from job 8, within 600 minutes.
- **`scripts/e4_job11.py`** reads K11.1–K11.5 and the model rule.

**Registered:**

| | reading | band |
|---|---|---|
| K11.1 | the polished profile's minimum | within ±0.05 of 1.098 |
| K11.2 | job 10's M_1w050, another 1000 steps | at least +0.06 D each (predicted to fail) |
| K11.3 | the field-term dagger at 2.0 Å, polished, against job 8 | at least 5 % lower |
| K11.4 | D′ at 2.0 Å, polished, against job 8 | at least 3 % lower |
| K11.5 | D′'s infrared | ε_∞ ±0.002; the far probes and T5 ±0.5 points |

**The model rule:** if K11.4 and K11.5 hold, E4's model is D′ at the 2.0 Å band with the long polish.

```sh
mkdir -p results/e4_job11 logs logs_error && sbatch run_e4_job11.sbatch    # 5 GPU tasks, 14 h each
python scripts/e4_job11.py --out_dir results/e4_job11 --job7_dir results/e4_job7 --job8_dir results/e4_job8 \
    --job10_dir results/e4_job10
python scripts/e4_water.py summary --out_dir results/e4_job11
```

**Tests:** `tests/test_job11.py`, 4 tests:

- the polish's budget;
- the driver's start by rung and the objective traced for a pinned rung;
- the two configs against jobs 7, 8 and 8d;
- K11.1–K11.5, the model rule and their edges.

With job 6's to job 10's, S0's, the driver's, the MD's, the training stages' and the configs' suites, 175 tests pass
and 1 is skipped.

## v0.0.35, read 23 Nov — job 11: the profile's minimum under the long polish is c = 1.07; learned charges stop where their start puts them; the polish takes 8 % off the field-term dagger, D′ ran out of budget (`notes/e4-job11-results.md`)

**The job ran** as the registered five tasks. The M_1 polishes took 1.7–2.1 h a run and the field-term dagger's 3.2–3.4
h. D′'s took 10.3 h, stopped by its 600-minute budget after 277 and 290 steps.

| | band | Niflheim | |
|---|---|---|---|
| K11.1 | the polished profile's minimum within ±0.05 of 1.098 | 1.070 (1.995 D) | holds |
| K11.2 | job 10's M_1w050 move up ≥ 0.06 D | +0.105, −0.059 D | fails (predicted) |
| K11.3 | the field-term dagger, polished, ≥ 5 % lower | −7.8 to −8.2 % | holds |
| K11.4 | D′, polished, ≥ 3 % lower | −2.7 / −3.1 / −3.1 % | fails, by 0.3 points at 64 |
| K11.5 | D′'s infrared unchanged | job 8's to the printed digit | holds |

- **The model rule does not fire.** E4's model stays job 8's D′.
- **The profile under the long polish:** its minimum at c = 1.07 (forces: 1.04–1.08). Every point falls 22–29 % in the
  objective and 12–16 % in forces.
- **The learned charges stop where their start puts them.** From 0.5 they end at 1.59–1.61 D (20 % short), from 1.0 at
  1.93–2.01 D, from 1.5 at 2.11–2.18 D (6–9 % above). Neither side moved toward c* in the second 1000 steps, while the
  objective kept falling. With E₀ trained out, bulk forces at one density do not fix their scale.
- **The polish takes 8 % off the field-term dagger** (0.440 / 0.453 / 0.456), without over-fitting.
- **D′ got 28 % of the steps.** Its objective fell at the dagger's pace, so the steps, not convergence, limited it. Its
  infrared is unchanged.
- **D′'s response does not depend on what the polish trains:** a species read-out, held, on pinned sources. Its energy
  and forces could be precomputed per frame, and D′'s polish would then cost the dagger's 12 s a step, not 127 s.
- **Proposed next, not registered:**
  - D′'s polish with the response precomputed, after a test of its independence, with the model rule again;
  - the long polish in the protocol for every compared model;
  - the learned charges' thread closed, or the charges' band with its own edge as the last attempt.

## v0.0.36, 23 Nov — job 12 pre-registered: E4's model polished, its response precomputed (`notes/e4-job12-preregistration.md`)

**Why:** job 11's long polish took 8 % off the field-term dagger, but D′ got 277–290 of its 1000 steps in 600 minutes:
each of its steps carries the mutual response (124–130 s against the dagger's 12 s). D′'s read-out reads the species and
the pinned sources' band field, and it is held, so the response's energy and forces on a frame are constants of the
polish, which trains exactly the dagger's parameters.

**What changes, before any run:**

- **`model.response_constant` and `model.is_response_free`:** a rung whose response depends on its read-out and the
  structure alone, and a rung that is another less its response (`model.RESPONSE_FIELDS`).
- **`training.response_precomputed: {dagger: ...}`** (`scripts/e4_water.py`: `response_constants`, `remainder`): the
  response's energy and forces computed once per training frame as the rung less its dagger; the dagger trained against
  the remainder from the rung's parameters less the read-out; the rung put back together with the held read-out.
  Checked in every run (within 10⁻⁶): the response recomputed with other shared parameters, and the two objectives at
  the start and the end. The json records the checks and the fit's own time (`training.fit_time`).
- **`final_loss`** compiles once per rung, scale and force term.
- **`configs/e4_job12.yaml`** (job 11's D′ settings): seeds 0–3 from job 8, 1000 steps, a 360-minute safety budget, the
  response precomputed against M_16pm_us_d20.
- **`scripts/e4_job12.py`** reads K12.0–K12.3 and the model rule.

**Registered:**

| | reading | band |
|---|---|---|
| K12.0 | exactness: the response under other shared parameters; the two objectives at the start and the end; the start against job 11's step 0 | within 10⁻⁶ |
| K12.1 | the polished D′ against job 8's same seeds | at least 3 % lower at every size |
| K12.2 | its infrared | ε_∞ ±0.002; the far probes and T5 ±0.5 points |
| K12.3 | the polished D′ against job 11's polished field-term dagger, seeds 0 and 1 | at least 1.5 % lower at 128 and 256 |

**The model rule:** if K12.0–K12.2 hold, E4's model is D′ at the 2.0 Å band with the long polish.

```sh
mkdir -p results/e4_job12 logs logs_error && sbatch run_e4_job12.sbatch    # 4 GPU tasks, 8 h each
python scripts/e4_job12.py --out_dir results/e4_job12 --job8_dir results/e4_job8 --job11_dir results/e4_job11
python scripts/e4_water.py summary --out_dir results/e4_job12
```

**Tests:** `tests/test_job12.py`, 5 tests:

- the response is a constant of the rest (10⁻¹⁴), the dagger is D′ less it, and the two objectives agree (10⁻¹²); a
  read-out from E₀'s features fails;
- two L-BFGS steps against the remainder are D′'s own, to 10⁻¹² in the parameters;
- the driver: the check, the objectives, the trace and the held read-out recorded; a wrong dagger refused;
- the config against job 11's D′ config;
- K12.0–K12.3, the model rule and their edges.

With job 6's to job 11's, S0's, the driver's, the MD's, the training stages' and the configs' suites, 180 tests pass
and 1 is skipped.

## v0.0.37, 24 Nov — job 13 pre-registered: why learned charges end where their start puts them (`notes/e4-job13-preregistration.md`)

**Why:** the polished profile's minimum is c*_lb = 1.07 and the learned objective prefers it, yet learned charges end
at 0.86 from 0.5, near 1.0 from 1.0 and 1.13–1.17 from 1.5 (jobs 7, 10, 11). Three explanations:

- **the head:** the charges' environment dependence substitutes for their scale;
- **the valley:** the scale moves only with E₀, along a floor 10⁴ times flatter than its walls;
- **E₀'s memory:** an E₀ trained at the wrong scale keeps it.

**What changes, before any run:**

- **`train.fit(freeze_charge_head=True)`** and `polish_lbfgs(freeze_charge_head=True)` (`train.held_charge_head`): the
  charge head's layers held, its species offsets trained. From a warm start every atom carries its species' charge: for
  water, one free scale.
- **`training.start_from.from_rung`** (`scripts/e4_water.py`): a run from another rung's run of the same seed, the
  record checked against that rung's. Pinned charges are released into learned ones at the same scale (`released`: the
  species offsets at the pins, the head's last layer at zero; the same model at the start).
- **The rungs** M_1r070, M_1r145, M_1zr070, M_1zr145, M_1z050, M_1z150 (`RELEASE_C`, `SPECIES_C`, `SPECIES_ONLY`) and
  M_1t070, M_1t145 (`TRANSPLANT`: M_1q110 under other names).
- **`configs/e4_job13s.yaml`** (job 9's settings: S's first stage) and **`configs/e4_job13.yaml`** (job 11's: every
  polish, from job 11's polished profile and from the first stage).
- **`scripts/e4_job13.py`** reads K13.1–K13.5.

**Registered:**

| | reading | band | prediction |
|---|---|---|---|
| K13.1 | R by species alone, released from job 11's polished M_1q070 and M_1q145: every end | within ±0.05 of c*_lb = 1.070 | fails |
| K13.2 | R with the head: every end | within ±0.05 | fails |
| K13.3 | by species alone nearer c*_lb than with the head | on 3 of the 4 (start, seed) pairs | holds |
| K13.4 | T, the pinned charges at 1.1 on those states, polished: final loss against job 10's M_1q110 | at most 5 % above | holds |
| K13.5 | S, by species alone from job 7's warm starts, job 7's training and job 10's polish: every end | within ±0.05 | fails |

The head predicts K13.1 and K13.5 to hold; the valley, predicted, fails all three ends with K13.4 holding; E₀'s
memory fails K13.4.

```sh
mkdir -p results/e4_job13s results/e4_job13 logs logs_error && sbatch run_e4_job13.sbatch   # 5 GPU tasks, 14 h each
python scripts/e4_job13.py --out_dir results/e4_job13 --stage_dir results/e4_job13s --job9_dir results/e4_job9 \
    --job10_dir results/e4_job10 --job11_dir results/e4_job11
python scripts/e4_water.py summary --out_dir results/e4_job13
```

**Tests:** `tests/test_job13.py`, 5 tests:

- the held head: its layers do not move, its offsets do, every O and H one charge; it needs learned charges;
- a release reproduces the pinned model (energies 10⁻¹⁵, forces 10⁻¹⁷), with the head or without;
- the driver's start from another rung: released or not, recorded, the head held by species; a source recorded as
  another model, or unknown, refused;
- the two configs and the rungs against jobs 9 and 11;
- K13.1–K13.5 and their edges.

With job 6's to job 12's, S0's, the driver's, the MD's, the training stages' and the configs' suites, 185 tests pass
and 1 is skipped.

## v0.0.37, read 25 Nov — job 12: E4's model takes the long polish, 7 % lower; the response's bulk gain is its transfer in size (`notes/e4-job12-results.md`)

**The job ran** as the registered four tasks: 3.6 h a run, the polish 11.8–11.9 s a step against job 11's 124–130 s for
D′.

| | band | Niflheim | |
|---|---|---|---|
| K12.0 | exactness within 10⁻⁶ | every check ≤ 3.7×10⁻¹⁴ | holds |
| K12.1 | at least 3 % below job 8 | 0.444 / 0.449 / 0.451: −7.0 / −7.5 / −7.4 % | holds |
| K12.2 | the infrared unchanged | job 8's to the printed digit | holds |
| K12.3 | at least 1.5 % below the polished field-term dagger at 128, 256 | −1.8 / −1.8 % | holds, narrowly |

- **The model rule fires: E4's model is D′ at the 2.0 Å band with the long polish,** 0.444 / 0.449 / 0.451 kcal/mol/Å.
- **The precomputed polish is D′'s to rounding** and ten times cheaper. Its path agrees with job 11's to 10⁻⁵ at step 50,
  then parts by rounding (about 1 % by step 150).
- **At equal steps the response's bulk gain is gone at the training size** (+0.5 % at 64 molecules) and 1.8 % at 128
  and 256. From 64 to 256 molecules the dagger's error grows 3.6 %, D′'s 1.1 %: what E₀ learns in place of the induction
  holds in the cell it spans and does not carry beyond it.

## v0.0.37, read 25 Nov — job 13: learned charges do not find the data's scale because it moves only with E₀, and E₀ commits (`notes/e4-job13-results.md`)

**The job ran** as the registered five tasks, 5.0–8.9 h each.

| | band | Niflheim | | predicted |
|---|---|---|---|---|
| K13.1 | R by species within ±0.05 of c*_lb = 1.07 | 0.754, 0.745; 1.379, 1.380 | fails | fails |
| K13.2 | R with the head within ±0.05 | 0.767, 0.758; 1.403, 1.382 | fails | fails |
| K13.3 | by species nearer on 3 of 4 pairs | 2 of 4 | fails | holds |
| K13.4 | T within 5 % of the polished control | +30 % from 0.7; +805 to +990 % from 1.45 | fails | holds |
| K13.5 | S within ±0.05 | 0.632, 0.625; 1.347, 1.342 | fails | fails |

- **The registered pattern is E₀'s memory.** Released from the polished profile, the charges move 0.05–0.07 in c in
  1000 steps, with the head or without. Moved to 1.1 for it, E₀ re-fits in about a training's worth from 0.7 and not at
  all from 1.45.
- **The head is not the cause:** through Adam it moves the scale 4–7 times further than the species offsets alone.
- **The valley's walls are the band's alone:** with E₀ held the curvature along the scale is 1.087×10⁶ c⁴ for all
  sixteen states by species, to 0.3 %. At c* it is 10,000 times the profile's: the identifying part is 1.0 % of the
  band's contribution.
- **The scale's mobility falls as E₀ trains:** 0.16–0.20 in c per 1000 steps after job 7's training, 0.05–0.07 after a
  polish, 0–0.06 after two. The learned scale is set by the start and frozen by E₀'s convergence.
- **Proposed next, not registered:** close the thread as a result; the same test on MACE-LES (its latent charges started
  at two scales).

## v0.0.38, 25 Nov — job 14 pre-registered: the charges' scale and E₀'s reach (`notes/e4-job14-preregistration.md`)

**Why:** job 13 found the part of the band that identifies the charges' scale to be 1 % of it, with E₀ reaching 12 Å in
12.4 Å cells. The LES water model, whose learned charges reproduce Born effective charges, has a 4.5 Å cutoff and no
message passing (`learned-charges-literature.md`). Hypothesis: the identifying part is the band beyond E₀'s reach.

**What changes, before any run:**

- **`model.layers`** (`e3_water.configure`, recorded when not 2): E₀'s message-passing layers. The default keeps every
  earlier rung, record and cache key.
- **`configs/e4_job14s_r45.yaml`, `e4_job14_r45.yaml`, `e4_job14s_r6.yaml`, `e4_job14_r6.yaml`:** E₀ of one layer at 4.5
  and 6 Å; job 7's scan and warm starts, job 7's training (job 9's tracing), then the long polish.
- **`scripts/e4_job14.py`** reads K14.1–K14.4.

**Registered:**

| | reading | band | prediction |
|---|---|---|---|
| K14.1 | the profile's curvature c*² L*″ at 4.5 Å against 12 Å's (143) | at least 5 times | holds |
| K14.2 | the same at 6 Å | at least 2 times | holds |
| K14.3 | at 4.5 Å, every polished warm start | within ±0.05 of the reach's c* (inside the scan) | holds |
| K14.4 | the gap between the warm starts' ends, seed by seed | 4.5 Å < 6 Å < 12 Å (0.324, 0.288) | holds |

```sh
mkdir -p results/e4_job14s_r45 results/e4_job14_r45 results/e4_job14s_r6 results/e4_job14_r6 logs logs_error
sbatch run_e4_job14.sbatch                 # 6 GPU tasks, 14 h each
python scripts/e4_job14.py --job9_dir results/e4_job9 --job10_dir results/e4_job10 --job11_dir results/e4_job11
```

**Tests:** `tests/test_job14.py`, 4 tests:

- the layers configured and recorded, the default unchanged;
- the driver at one layer of 4.5 Å, its polish from the first stage, a start at another reach refused;
- the four configs against jobs 9 and 13;
- K14.1–K14.4 and their edges.

With job 6's to job 13's, S0's, the driver's, the MD's, the training stages' and the configs' suites, 189 tests pass and
1 is skipped; E3's model-config suite passes too (209 in all).

## v0.0.39, read 25 Nov — job 14: at short reach learned charges find one scale, though the profile barely sharpens (`notes/e4-job14-results.md`)

**The job ran** as the registered six tasks in 24.9 GPU hours (estimated 57). A polish took 0.3–0.5 h at 4.5 Å and
1.2–1.6 h at 6 Å, against 1.7–2.4 h at 12 Å.

| | band | Niflheim | | predicted |
|---|---|---|---|---|
| K14.1 | the profile's curvature at 4.5 Å at least 5 times 12 Å's | 2.1 times (304 against 143) | fails | holds |
| K14.2 | at 6 Å at least 2 times | 1.2 times | fails | holds |
| K14.3 | at 4.5 Å every warm start within ±0.05 of c* (1.006) | −0.018 to −0.036 | holds | holds |
| K14.4 | the gap 4.5 Å < 6 Å < 12 Å, seed by seed | 0.001 < 0.012 < 0.324; −0.018 < 0.104 < 0.288 | holds | holds |

- **H_R as stated is refuted.** A one-layer E₀ of 4.5 Å still absorbs 98.3 % of the band's dependence on the scale,
  against 99.0 % at 12 Å. The estimate's 19 and 8 times assumed uncorrelated dipoles.
- **Yet the scale moves.** Job 7's training closes 33 % of the starting gap at 12 Å, 58–64 % at 6 Å and 85–93 % at 4.5
  Å. Polished, the four ends at 4.5 Å agree to within 0.018 (0.976 ± 0.007).
- **6 Å against 12 Å changes only the depth:** the profile is 1.2 times sharper; the polished gap falls from 0.29–0.32
  to 0.01–0.10. The freezing at 12 Å was the dynamics of a two-layer E₀, not the identification.
- **K14.3 depends on where c* is put.** L(1.1) < L(1.0) at every reach, and a parabola in c² puts c* at 1.07 at 4.5 Å,
  0.08–0.10 above the ends. Robust: the ends no longer depend on the start, and they sit below the pinned minimum.
- **The start still marks the fit:** at the same scale, runs from 0.5 end 15–43 % higher in loss and 11–20 % worse in
  forces than runs from 1.5.
- **The cost:** forces 9–13 % above 12 Å's at the same c at 6 Å, 21–41 % at 4.5 Å; size transfer a little better.
- **This reconciles LES (4.5 Å, no message passing) with jobs 6–13.** MACE-LES, with message passing, is predicted to
  freeze.
- **`scripts/e4_job14.py` (v0.0.39)** also prints, beside the registered readings: the profile by seed and in c², the
  forces against 12 Å's, and every warm start's path through job 7's training (the pull in blocks of 500 Adam steps)
  and through the polish.
- **The paths:** the data's pull on the scale is the same at every reach (|mean| / sd 0.06–0.11 in Adam's first 500
  steps, at most 0.04 after) and the move keeps its timing; at short reach the scale goes two to three times further
  for it. In the polish, three of the four 4.5 Å runs have stopped at 0.969–0.986, two after overshooting: a minimum
  of the learned charges' own, below the pinned one. At 6 Å the pairs are still closing (0.02–0.04 per 250 steps).
  The objective still falls 5–8 % per 250 steps at every reach.
- **Learned charges at their scale cost the same as pinned ones:** +20–23 % (4.5 Å) and +13–15 % (6 Å) in forces
  against job 10's M_1w100.
- **Proposed next, not registered:** the 4.5 Å profile resolved between 1.0 and 1.45 with species-only warm starts
  (about 7 GPU hours); the 6 Å warm starts continued (about 5); depth against reach (two layers of 3 Å); the short
  model's charges transplanted into the 12 Å model; MACE-LES from two starts.

**Tests:** `tests/test_job14.py` gains a fifth: the profile two ways and by seed, the forces against 12 Å's, the paths
through the first stage and the polish, untraced runs read as untraced.

## v0.0.40, 25 Nov — job 15 pre-registered: the learned charges' scale after job 14, five arms (`notes/e4-job15-preregistration.md`)

**Why:** job 14 found learned charges mobile with one E₀ layer and frozen with two, though the profile barely
sharpened. Five questions follow: where the pinned minimum lies at 4.5 Å; whether depth alone gives one scale; depth
or reach; whether a scale found shallow survives added depth; and whether MACE-LES freezes its scale too.

**What changes, before any run:**

- **`e4_water.grown`, `training.start_from.grow`:** E₀ grown by a block whose radial weights and update's last layer
  start at zero; the grown model is the source model (energies and forces to 0 on CPU), checked against the source's
  objective at the start of every grown run.
- **M_1q090, M_1q095, M_1q105, M_1q120, M_1q130:** job 7's scan resolved between 0.9 and 1.3.
- **Six configs** (`configs/e4_job15*.yaml`): A at 4.5 Å, B continuing job 14's 6 Å warm starts, C at two layers of 3 Å,
  D grown to two layers of 6 Å.
- **MACE-LES (`baselines/mace`):** the latent charges' unit written out (`output_scale: 0.1`) and set to 0.05 and 0.15
  (`les_o050.yaml`, `les_o150.yaml`); the training call moved unchanged into `train.sh`; `eval.py` reads the latent
  charges' molecular dipole and their mean on O and H.
- **`scripts/e4_job15.py`** reads K15.1–K15.10.

**Registered:**

| | arm | reading | band | prediction |
|---|---|---|---|---|
| K15.1 | A | the resolved minimum c*_res against job 14's flexible ends (largest 0.987) | at least 0.03 above | holds |
| K15.2 | A | every species-only end | within ±0.05 of c*_res | fails |
| K15.3 | A | the species-only gap | at most half of job 13's (0.715, 0.717) | holds |
| K15.4 | B | \|the gap\| after 2000 steps at 6 Å | at most 0.05 | holds |
| K15.5 | C | \|the gap\| at two layers of 3 Å | ≤ 0.15 reach; ≥ 0.25 depth; else mixed | reach |
| K15.6 | D | every grown warm start against its start | within ±0.05 | holds |
| K15.7 | D | the grown warm starts' forces against B's | at least 5 % lower | holds |
| K15.8 | D | the grown M_1q110 against job 10's (0.520 / 0.536 / 0.541) | within ±3 % | holds |
| K15.9 | E1 | MACE-LES's latent dipole at units 0.05 and 0.15 against the default's | within ±10 % | fails |
| K15.10 | E2 | released at 0.05 and 0.15 against the continued control | within ±10 % | fails |

```sh
mkdir -p results/e4_job15s_a results/e4_job15_a results/e4_job15_b results/e4_job15s_c results/e4_job15_c \
         results/e4_job15_d results/e4_baselines results/e4_job15_les logs logs_error
sbatch run_e4_job15.sbatch                 # arms A-D: 11 GPU tasks, 14 h each
SMOKE=1 sbatch --array=0 -p sm3090el9_devel -t 00:30:00 run_e4_job15_les.sbatch   # MACE-LES's pipeline first
sbatch run_e4_job15_les.sbatch             # arm E: 6 GPU tasks, 24 h each
python scripts/e4_job15.py
```

**Tests:** `tests/test_job15.py`, 5 tests:

- a grown run is the run it grew from, learned or pinned charges, and the gradient reaches the new block;
- the driver grows a run, records it, checks its start against the source's objective, and refuses a source at another
  cutoff, a one-layer rung and a non-boolean grow;
- the six configs against job 14's, the new scan rungs;
- K15.1–K15.10 and their edges, MACE-LES's evaluation jsons;
- MACE-LES's latent dipoles (neutral per molecule, minimum image, debye).

The MACE-LES pipeline (training, the release from the checkpoints, the evaluation) was run end to end on CPU with
random labels; the unit's change at the release scales the latent charges by exactly 1.5 (2×10⁻¹⁶).

With job 6's to job 14's, S0's, the driver's, the MD's, the training stages' and the configs' suites, run file by file,
219 tests pass and 2 are skipped.

## v0.0.40, read 26 Nov — job 15, arms A–D: reach over the cell freezes the scale; the route keeps it (`notes/e4-job15-results.md`)

**Arms A–D ran** as `run_e4_job15.sbatch`'s eleven tasks, about 46 GPU hours. Arm E (MACE-LES) has not run yet.

| | arm | band | Niflheim | | predicted |
|---|---|---|---|---|---|
| K15.1 | A | c*_res ≥ 0.03 above the flexible ends (0.987) | 1.123: +0.136 | holds | holds |
| K15.2 | A | species-only ends within ±0.05 of c*_res | 0.773, 0.842, 1.053, 1.082 | fails | fails |
| K15.3 | A | species-only gap ≤ half of 12 Å's | 0.280, 0.240 against 0.715, 0.717 | holds | holds |
| K15.4 | B | \|gap\| ≤ 0.05 after 2000 steps at 6 Å | −0.004, +0.040 | holds | holds |
| K15.5 | C | two layers of 3 Å: reach or depth | gaps +0.000, +0.021 | reach | reach |
| K15.6 | D | grown ends within ±0.05 of their start | +0.017, +0.016, −0.002, −0.022 | holds | holds |
| K15.7 | D | grown forces ≥ 5 % below B's | −7.2 to −7.7 % (from 0.5); −3.8 to −4.1 % (from 1.5) | fails | holds |
| K15.8 | D | grown M_1q110 within ±3 % of job 10's | +2.9 / +2.4 / +2.3 % | holds | holds |

- **The pinned minimum at 4.5 Å is a flat bottom at 1.05–1.2** (c*_res 1.123). The flexible learned charges' common end
  (0.97–0.99) lies 0.06–0.15 below it, as at 6 Å (0.91–0.95): with their head, learned charges have a minimum of their
  own.
- **By species alone Adam moves the scale 0.02–0.04 at 4.5 Å as at 12 Å;** the short reach's mobility under Adam passes
  through the charge head. The polish moves them 2–3.5 times further than at 12 Å, still moving.
- **Reach, not depth:** one layer of 4.5 Å, one of 6 Å (B: the pairs meet) and two of 3 Å (C: Adam closes the gap) all
  find one scale; two layers of 6 Å, reaching 12 Å in 12.4 Å cells, do not. C's model is weak (forces twice 12 Å's).
- **The route keeps the scale:** grown to two layers it moves at most 0.022. From 1.5 the grown runs read 0.502 / 0.511
  / 0.513, within 0.6–2.2 % of the best 12 Å learned charges (M_1w100). Growth costs 2–3 % (K15.8).
- **The start marks E₀:** from 0.5 the forces stay 12–17 % worse at the same scale.
- **Next:** arm E (MACE-LES); proposed, the 12 Å model trained on 128-molecule cells.

## v0.0.41, 26 Nov — job 16 pre-registered: the training cells of 128 molecules (`notes/e4-job16-preregistration.md`)

**Why:** E4's L₀ sweep (Form II) is the plan's next step. Job 1 found M_∞ carrying the 64-molecule cell's long-range
energy (−0.009 kcal/mol per molecule at 128 against the dagger). Job 15 found learned charges frozen when E₀ reaches
across the cell. Job 7's E₀ (12 Å) covers 100 % of the 64-molecule cell, 99 % of the 128 and 82 % of the 256.

**What changes, before any run:**

- **`training.readout.held_from.train_size`:** a read-out matched with another training set's cells is held, checked
  against that set's cell and energy scale; only a read-out by species (a fixed unit), as E4's model's is.
- **Seven configs** (`configs/e4_job16*.yaml`): M_inf, the dagger, E4's model and the warm starts at L₀ = 128 (three
  frames a batch and chunk: the same atoms as job 7's), the warm starts at 256 (one frame), M_inf at 64 polished.
- **`scripts/e4_job16.py`** reads K16.1–K16.5.

**Registered:**

| | reading | band | prediction |
|---|---|---|---|
| K16.1 | M_inf less the dagger, its step from 128 down to 64 against the 64-trained step up to 128 | opposite, within 40 %; read when ≥ 0.003 | holds |
| K16.2 | E4's model's bias at L₀ = 128 against 64, every size | ±0.003 kcal/mol per molecule | holds |
| K16.3 | E4's model's forces at L₀ = 128 against 64 | ±5 % | holds |
| K16.4 | the warm starts' gap at L₀ = 128 | ≥ 0.25 frozen; ≤ 0.15 mobile | frozen |
| K16.5 | the same at L₀ = 256 | the same | partial |

```sh
mkdir -p results/e4_job16s_128 results/e4_job16_128 results/e4_job16s_128d results/e4_job16_128d \
         results/e4_job16_64 results/e4_job16s_256 results/e4_job16_256 logs logs_error
sbatch run_e4_job16.sbatch                 # 3 GPU tasks, 7 days each; about 125 GPU hours
python scripts/e4_job16.py
```

**Tests:** `tests/test_job16.py`, 4 tests:

- a read-out held across training sizes, refused without the size or when not by species;
- the driver training D′ on larger cells on a read-out cached with smaller ones;
- the seven configs against jobs 8–12's;
- K16.1–K16.5 and their edges.

With job 6's to job 15's, S0's, the driver's, the MD's, the training stages' and the configs' suites, run file by file,
223 tests pass and 2 are skipped.

## v0.0.41, read 27 Nov — job 15, arm E: MACE-LES finds its scale from scratch; released, it returns only from above; its far field drifts as its charges squared (`notes/e4-job15-results.md` §9–§12)

**Arm E ran** as `run_e4_job15_les.sbatch`'s six tasks, about 47 GPU hours. Seed 0's baseline, trained and evaluated
before v0.0.40, was evaluated again for its latent dipole.

| | arm | band | Niflheim | | predicted |
|---|---|---|---|---|---|
| K15.9 | E1 | from scratch at units 0.05, 0.15: c within ±10 % of the default's | 0.99, 0.98; 1.01, 1.00 | holds | fails |
| K15.10 | E2 | released at 0.05, 0.15: c within ±10 % of the control's | 0.589, 0.611 (0.05); 0.955, 0.963 (0.15) | fails | fails |

- **From scratch MACE-LES finds its scale:** six trainings at three units end at c = 0.592–0.605 (1.10–1.13 D), the
  unit moving it less than the seeds do. Ours followed its unit (job 6). The reach story does not carry to it.
- **Released late, it returns only from above:** halved, a fifth of the way back in 150 epochs (0.18, 0.22), 5–7 %
  worse in forces; raised 1.5 times, all the way (1.09, 1.07) at the control's forces. Adam's step in the charges is
  proportional to the unit, and stage two's learning rate is low.
- **Forces 0.20–0.22 kcal/mol/Å,** half E4's model's.
- **Beside, not registered: its far field.** Its mean energy error per molecule drifts −0.0085 ± 0.0006 from 64 to 256
  molecules (six trainings), against the cutoff model's −0.0101 and the dagger's +0.0008 (job 1). Released runs drift
  0.30 and 0.91 times their controls at c² ratios 0.36 and 0.92: the drift is in LES's own term, quadratic in the
  charges, consistent with 1/L (the step to 256 over that to 128 is 1.8; 1/L gives 1.79). Candidates: the molecules'
  net latent charges (0.02 e rms) and the cell's net charge.
- **Next, proposed:** the drift's attribution without training (LES's energy with the molecules' or the cell's net
  charge removed, by size); MACE-LES trained at L₀ = 128.

**The reader** (`scripts/e4_job15.py`, no version change): MACE-LES's bias by size and the far-field summary; an
evaluation json without the latent dipole is reported, not dropped. `tests/test_job15.py` checks both; its five tests
pass.

## v0.0.42, 27 Nov — job 17 pre-registered: what a field-blind model with free latent charges cannot do (`notes/e4-job17-preregistration.md`)

**Why:** the paper's case against MACE-LES is four statements about its class: no response to a field, no many-body
induction beyond r_c, no dispersion beyond r_c as deployed, and a far field with each molecule's net charge free. In bulk
water screening hides them (job 15: a drift of 0.0085 kcal/mol per molecule). This job reads them where nothing
screens them, on every trained model at once, without training (Vadic's go, 27 Nov).

**What changes, before any run** (nothing in the harness's models or training):

- **`scripts/e4_job17.py`:**
  - `make` cuts from the test frames of 64 molecules two clusters (8 or 16 molecules) pulled apart to 7–30 Å, and
    slabs with vacuum gaps of 9–24 Å. MB-pol labels them through MBX, and `make` checks that its polynomials give
    nothing between the clusters.
  - `harness` evaluates one trained run on them.
  - `read` reads K17.1–K17.9.
- **`baselines/mace/energies.py`:** a MACE-LES model's energies and latent charges on any extxyz, open or periodic.

**Registered:**

| | reading | band | prediction |
|---|---|---|---|
| K17.1 | MACE-LES's cluster interaction against its latent charges' Coulomb sum (Proposition 1) | 10⁻⁶ kcal/mol | holds |
| K17.2 | MACE-LES's T5 | zero within 10⁻⁶ kcal/mol | holds |
| K17.3 | the far probes' non-additive energy MACE-LES leaves, 10–15 Å | ≥ 0.5 | holds |
| K17.4 | E4's model, the clusters from 9 Å, relative rmse | ≤ 0.05 | holds |
| K17.5 | MACE-LES, the same | ≥ 0.30 | holds |
| K17.6 | MACE-LES at 25–30 Å: its error over its error with each molecule's net charge removed | ≥ 1.5 | holds |
| K17.7 | E4's model, the slabs' E(g) − E(24 Å) at 9–16 Å | ≤ 0.10 | holds |
| K17.8 | MACE-LES, the same | ≥ 0.30 | holds |
| K17.9 | our learned charges (neutral, unpinned) against MACE-LES on the clusters | at most MACE-LES's | holds |

```sh
mkdir -p results/e4_job17
sbatch run_e4_job17.sbatch                 # 1 GPU task: make, the harness's runs, MACE-LES, the reader; about 2 h
python scripts/e4_job17.py read
```

Proposition 1 was checked on job 15's smoke MACE-LES model before registering. Its interaction of three molecules
against three equals its latent charges' Coulomb sum to 6 × 10⁻¹⁵ kcal/mol at 7–30 Å, and differs at 5 Å, inside r_c.

**Tests:** `tests/test_job17.py`, 4 tests:

- the clusters and slabs' geometry;
- `make` with a stand-in truth, and its stop when a polynomial reaches between the clusters;
- a harness run's energies on them: E₀ alone exactly nothing beyond r_c, the pinned site model's Coulomb band its
  charges' Coulomb sum to 10⁻⁸;
- K17.1–K17.9 and their edges.

## v0.0.42 → v0.0.43, 27 Nov — job 17's make fixed; job 18 pre-registered: from a few molecules to many (`notes/e4-job18-preregistration.md`)

**Job 17's fix:** MBX's `sites` returns a dict. `make` read it as a tuple and would have stopped at the first slab after
writing the clusters. The test's stand-in truth now returns the same dict.

**Job 18, why:** CCSD(T) is affordable on a few molecules. A model for condensed water at that level must extrapolate
from small clusters. Our model's long range comes from the molecule; MACE-LES must learn everything from the clusters.
MB-pol stands in for CCSD(T) in the pilot, being built the same way (CCSD(T) 2- and 3-body polynomials plus polarisable
many-body electrostatics).

**What changes, before any run:**

- **`scripts/e4_job18.py`:**
  - `make` labels with MB-pol 20 monomers and 400 clusters of each size 2–6 (half compact, half sparse within 9 Å), from
    the 256-molecule training frames. It records the response of 60 of them to a uniform field. It also labels 16
    compact test clusters of each of 6–256 molecules from the test frames of 256, 512 and 1024 molecules.
  - `train` trains a harness rung on the clusters, open. A read-out is matched on the far probes and, with
    `job18.calibration`, calibrated on the 60 clusters' response.
  - `read` reads K18.1–K18.7.
- **`configs/e4_job18.yaml`, `e4_job18p.yaml`.**
- **`baselines/mace/train.sh`** takes TRAIN, VALID and BATCH; **`energies.py`** takes `--tag`.

**Registered** (error per molecule, rms over 16 clusters, seed means):

| | reading | band | prediction |
|---|---|---|---|
| K18.1 | 6 molecules: MACE-LES against ours | at most ours | holds |
| K18.2 | 128 and 256 molecules: ours against MACE-LES | below at both | holds |
| K18.3 | MACE-LES, 256 over 6 molecules | ≥ 2 | holds |
| K18.4 | ours, every size and seed | ≤ 0.15 kcal/mol | holds |
| K18.5 | the dagger over ours at 256 | ≥ 2 | holds |
| K18.6 | the mean error at 256: probes-only read-out against calibrated | larger | holds |
| K18.7 | learned neutral charges against MACE-LES at 128 and 256 | at most | fails |

**Toward CCSD(T)** (pre-registration §9):

- **Accuracy:** tight PNO local CCSD(T) reproduces (H₂O)₂₀'s reference association energies to about 0.25 %, at about a
  week of CPU per cluster (Sylvetsky and Martin).
- **ORCA:** its DLPNO-CCSD(T) is free for academics as a personal install. MRCC's LNO-CCSD(T) is the alternative.
- **The CCSD(T) version:** canonical CCSD(T) on the training clusters, and tight local CCSD(T) on 8 clusters each of 16,
  32 and 64 molecules, hundreds of CPU-days.

```sh
mkdir -p results/e4_job18 results/e4_job18p results/e4_job18_mace
sbatch run_e4_job18.sbatch                 # 3 GPU tasks: make and our model; learned charges, E0, MACE-LES; MACE
python scripts/e4_job18.py read
```

**Tests:** `tests/test_job18.py`, 4 tests:

- the clusters;
- `make` with a stand-in truth: energies, forces and the response, the extxyz files MACE reads, the done marker;
- training on small clusters: E₀ alone and E4's model's rung, its read-out calibrated on the clusters' response
  (cached under the calibration's tag), read on the test clusters, the probes and T5;
- K18.1–K18.7 and their edges.

## v0.0.43 → v0.0.44, 28 Nov — job 16.5 pre-registered: MACE-LES trained on cells of 128 molecules (`notes/e4-job16.5-preregistration.md`)

**Why:** trained at 64 molecules, MACE-LES drifts −0.0085 kcal/mol per molecule to 256 (job 15), with its charges
squared. Job 16's K16.1 found M_inf's drift tied to its training cell: trained at 128, its step reverses. Is MACE-LES's
drift carried as M_inf's, or the plan's law for its class, an error in 1/L of the test cell (Form II ∝ 1/L₀)? Both
reverse the step when L₀ moves; they differ in how much of the drift to 256 a model trained at 128 keeps.

**What changes, before any run:**

- **`scripts/e4_job16_5.py`** (NumPy only) reads K16.5.1–K16.5.5. Each MACE model's energies come from `energies.py
  --tag job16_5`; its latent dipole and forces from `eval.py`'s json; the dagger's errors on the same frames from job
  11's runs (L₀ = 64) and job 16's (128). Bias at L₀ is read on the test split alone (MACE's validation split chooses its
  checkpoints).
- **`baselines/mace/energies.py`:** a frame that does not fit on the GPU goes to the CPU, as in `eval.py`;
  `--max_frames`.
- **`run_e4_job16_5.sbatch`:** one task per seed. It trains MACE-LES at 128 (`train.sh`, N0=128), evaluates it, and
  writes both L₀'s energies on every frame of 64–256 molecules and the test frames of 512 and 1024. `MODEL=MACE` runs the
  control.

**Registered** (kcal/mol per molecule; δ is MACE-LES's bias less the dagger's at the same L₀, s its step from L₀):

| | reading | band | prediction |
|---|---|---|---|
| K16.5.1 | s₁₂₈(64) against s₆₄(128) | opposite, within 40 %; read when \|s₆₄(128)\| ≥ 0.003 | holds |
| K16.5.2 | r = s₁₂₈(256) / s₆₄(256) | ≤ 0.30 carried; 0.35–0.80 1/L; between, persists, reversed | 1/L |
| K16.5.3 | latent dipole, L₀ = 128 against 64 | ±10 % | holds |
| K16.5.4 | forces, L₀ = 128 against 64, test frames of 64–256 | ±5 % | holds |
| K16.5.5 | plain MACE's r (the control, if trained) | carried | holds |

- **The laws:** r is 0.44 for 1/L, 0.33 for 1/N; M_inf read 0.23. Job 15's unpaired steps give 0.45.
- **The risk is noise:** MACE-LES's step to 128 is about half M_inf's, so K16.5.1's band is one to two frame standard
  errors. r carries about ±0.1–0.15.

```sh
mkdir -p results/e4_baselines
sbatch run_e4_job16_5.sbatch               # MACE-LES, 2 GPU tasks
MODEL=MACE sbatch run_e4_job16_5.sbatch    # the control, 2 more
python scripts/e4_job16_5.py --out results/e4_job16_5.json
```

**Tests:** `tests/test_job16_5.py`, 2 tests:

- constructed energies whose error is one function of the cells, in 1/L: the unseen frames, the steps, K16.5.1–K16.5.4,
  the L₀ difference flat to 1024 molecules, and the control read "carried" on M_inf's steps;
- the edges: no error at 128 fails K16.5.1, K16.5.2's classes, a scale and forces that move, a step too small to read, a
  missing model.

## v0.0.44 → v0.0.45, 28 Nov — job 17 read; the far readings take MACE's isolated monomer into account (`notes/e4-job17-results.md`)

**Job 17** ran on Niflheim at 4f842d3 (v0.0.43) in half an hour: ten harness runs and twelve MACE-LES models, no
training.

| | band | read | verdict |
|---|---|---|---|
| K17.1 | MACE-LES's cluster interaction = its latent charges' Coulomb sum, 10⁻⁶ | worst 1.0 × 10⁻⁸ kcal/mol | holds |
| K17.2 | MACE-LES's T5 within 10⁻⁶ of zero | 5.47 kcal/mol | fails as first read: 3 × its isolated monomer |
| K17.3 | default MACE-LES leaves ≥ 0.5 of the probes' non-additive energy | 361–1699 | holds as first read: 5 × its monomer |
| K17.4 | E4's model, clusters, ≤ 0.05 | 0.006–0.007 | holds |
| K17.5 | default MACE-LES, clusters, ≥ 0.30 | 1.86–24.3 | holds |
| K17.6 | its error over its error neutral by molecule, ≥ 1.5 at 25–30 Å | 9.6–34.2 | holds |
| K17.7 | E4's model, slabs, ≤ 0.10 | 0.005 | holds |
| K17.8 | default MACE-LES, slabs, ≥ 0.30 | 0.320–2.54 | holds |
| K17.9 | our learned charges ≤ default MACE-LES | 0.23–0.25 against 3.2–16.8 | holds |

- **Proposition 1 holds on trained MACE-LES,** all twelve models, to 10⁻⁸ kcal/mol.
- **In vacuum MACE-LES's far field is its free net charges.**
  - Its clusters of 8 and 16 molecules carry 0.11–0.40 e, nearly in proportion to their size, and of one sign at the
    surface.
  - Its interaction falls as 1/R (30 Å over 16 Å: 0.59–0.65; 1/R 0.61–0.63, MB-pol 0.22–0.25) and misses MB-pol 1.9–24
    times (the default).
  - Its error goes as the net charge squared. Neutral molecule by molecule it reads 0.71–0.74, about its scale (c ≈
    0.6).
- **E4's model** is within 0.6–0.8 % on the clusters and 0.5 % on the slabs, the same on every seed. The dagger's error
  equals MB-pol's induced share (0.283–0.287) at every gap.
- **K17.2 and K17.3 read MACE-LES's isolated monomer, not its far field.**
  - `e4_far.readings` assumes the truth's convention, the isolated monomer at zero. MACE-LES, trained on the liquid
    alone, puts its monomer 0.07–1.8 kcal/mol from zero.
  - The first read then gives T5 = −3e and a probe's non-additive energy −5e plus its own. The ratio of the two is −5.90
    on eleven models to 0.2 % (+6.00 on the one whose e has the other sign).
  - Every other reading cancels e.

**What changes:**

- **`scripts/e4_far.py`:** `monomers` writes every molecule of the far frames alone (1400 frames); `readings(...,
  monomers_ev=)` subtracts each frame's monomers.
- **`scripts/e4_job17.py read`:** K17.2 and K17.3 are read only with each model's monomer energies
  (`<run>_stagetwo_job17m.npz`). It prints each model's isolated monomer, its net latent charge, and the first read's
  numbers beside.
- **`scripts/e4_job18.py read`:** its MACE models' far readings are corrected the same way when `_job18m.npz` is there.
- **`run_e4_job17m.sbatch`.**

**Registered again, before the monomers are computed:**

- K17.2 (every model's T5, monomers subtracted, within 10⁻⁶) holds.
- K17.3 (the default's share left at 10 / 12 / 15 Å, monomers subtracted, at least 0.5) holds.
- Beside: each model's |e| as the first read implies it (0.962 and 1.340 for the default), within 1 %, spread below
  10⁻³ kcal/mol.

```sh
sbatch run_e4_job17m.sbatch                # about 15 min
python scripts/e4_job17.py read
```

**Tests:** `tests/test_job17.py` (5 tests):

- the constructed MACE-LES with an isolated monomer at 0.7 kcal/mol: the first read's T5 is −2.1 exactly, and the
  completed one zero;
- K17.2–K17.3 not read without the monomers;
- `test_the_far_monomers`: the frames, the file, and the subtraction.

`tests/test_job18.py`: the MACE far readings with and without the monomers.

## v0.0.45, 28 Nov — job 16 read: the cells of 128 molecules (`notes/e4-job16-results.md`)

Job 16's three tasks ran at v0.0.41. Every polish ran its 1000 L-BFGS steps inside its budget.

| | band | read | verdict | predicted |
|---|---|---|---|---|
| K16.1 | s₁₂₈(64) opposite to s₆₄(128), within 40 % | −0.0098, +0.0098 | holds | holds |
| K16.2 | E4's model's bias at 128 within ±0.003 of 64's | −0.0014 / −0.0023 / −0.0014 | holds | holds |
| K16.3 | its forces within ±5 % | +1.7 / −0.3 / +0.4 % | holds | holds |
| K16.4 | the warm starts' gap at 128 | 0.211, 0.247 | partial | frozen |
| K16.5 | the gap at 256 | 0.195, 0.268 | partial | partial |

- **The cutoff model carries its training cell.**
  - M_inf less the dagger trained at 128 differs from trained at 64 by a constant (+0.011 to +0.012) at every size.
  - Its law: r = 0.23 ± 0.32 as job 16.5 registers it, 0.12 ± 0.20 from the frames off both L₀, 0.13 from the 64-molecule
    runs alone. A training-cell effect spent by 128 molecules is favoured over 1/L (0.44) at one to two standard errors.
- **E4's model follows the cell:** its bias varies by at most 0.002 across sizes at either L₀, its forces by 2 %, and
  its ε_∞ reads 1.6889 / 1.6893 against MB-pol's 1.6885.
- **The learned charges' scale.**
  - Halfway through the polish the gap reads 0.31–0.36 in every cell.
  - In the last 250 steps it closes by 0.020–0.029 at 64 and 0.033–0.066 at 128 and 256.
  - Coverage (99 %, 82 %) does not matter. The 64-molecule cell stalls the scale; larger cells let it keep moving, and
    none reaches one scale within the budget.
- **The frames' standard errors** (0.0016–0.0032 a δ) are 2–3 times what job 16.5's K16.5.2 assumed. Added beside to
  `scripts/e4_job16_5.py` before any job 16.5 number (the registered readings unchanged):
  - r's frame error;
  - r from the frames off both L₀;
  - MACE-LES's own law from 256 to 1024 molecules: 1/L moves it by 0.63 of its step from 64 to 256, a carried error
    about none.
- `tests/test_job16_5.py` checks the three.

## v0.0.45 → v0.0.46, 28 Nov — job 16.5 read; job 16.6 pre-registered: MACE-LES's size dependence and LES's k-space cutoff (`notes/e4-job16.5-results.md`, `notes/e4-job16.6-preregistration.md`)

**Job 16.5** ran on Niflheim: MACE-LES trained at 128 molecules in about 6.1 h a seed.

| | band | read | verdict | predicted |
|---|---|---|---|---|
| K16.5.1 | s₁₂₈(64) opposite to s₆₄(128), within 40 % | −0.0065, +0.0045 | holds | holds |
| K16.5.2 | r: carried ≤ 0.30, 1/L 0.35–0.80 | 0.65 ± 0.62 | "1/L" | 1/L |
| K16.5.3 | latent dipole within ±10 % | +6.6, +5.2 % | holds | holds |
| K16.5.4 | forces within ±5 % | +9.2 to +9.7 % | fails | holds |

- **K16.5.2's r carries no weight.** It leans on 15 frames of one trajectory at 128. Beside, from the frames off both
  L₀: 0.20 ± 0.19.
- **K16.5.4 most likely measures the training.** MACE's batch stayed at two frames, so at 128 the runs took half the
  optimizer steps. `BATCH=1` would have matched the atoms per step.
- **MACE-LES's bias falls to 256 molecules and turns back:** +0.0002 / −0.0043 / −0.0077 / −0.0019 / −0.0029 at 64–1024
  (L₀ = 64).
  - Every trajectory at 256 lies 0.004–0.007 below every one at 512.
  - Plain MACE drifts −0.003 and stays there (−0.0037, −0.0039 at 512, 1024).
  - The training size shifts MACE-LES by a constant (+0.0040 to +0.0053).

**Job 16.6, why:**

- LES sums its Gaussian charges (σ = 1 Å) in reciprocal space alone, to |k| = π / Å. What it leaves out, about 0.05
  kcal/mol per molecule, has a part that changes with the cell's k lattice, not smoothly.
- A model trained at L₀ reads b(L) = g(L) + T̄(L₀) − T(L).
- An estimate with a rigid molecule's form factor gives −0.0044 / −0.0077 / −0.0016 / −0.0033 at 128–1024 with one
  fitted scale, against −0.0045 / −0.0079 / −0.0021 / −0.0031 read.

**What changes:**

- `scripts/e4_job16_6.py`: `tails` computes T and LES's energy from every trained model's own latent charges, on every
  frame and on job 17's slabs (torch on the GPU, else NumPy); `read` reads K16.6.1–K16.6.4.
- `run_e4_job16_6.sbatch`.

**Registered** (c = b + T, kcal/mol per molecule):

| | reading | band | prediction |
|---|---|---|---|
| K16.6.1 | c₆₄(1024) − c₆₄(256) | within ±0.0015 of zero (b: +0.0048) | holds |
| K16.6.2 | \|c₆₄(256) − c₆₄(64)\| | at most half of b's (0.0079) | holds |
| K16.6.3 | c₁₂₈ − c₆₄ at 64–1024 | within ±0.0015 of T̄₁₂₈(128) − T̄₆₄(64) | holds |
| K16.6.4 | the slabs' tail change with the gap | at most 10 % of MB-pol's | holds |

```sh
sbatch run_e4_job16_6.sbatch               # about half an hour
python scripts/e4_job16_6.py read
```

**Tests:** `tests/test_job16_6.py`, 4 tests:

- the sum by hand;
- a replica's invariance, a translation's, and the tail as the difference of two dl;
- against les 0.2.0's own Ewald, numpy and torch (skipped without les);
- K16.6.1–K16.6.4 on constructed models, and their edges.

## v0.0.46, 28 Nov — job 16.6 read: MACE-LES's size dependence is LES's k-space cutoff (`notes/e4-job16.6-results.md`)

Job 16.6 ran on Niflheim in a minute, without training: the tail of LES's reciprocal sum beyond |k| = π / Å, from each
of job 16.5's four MACE-LES models' own latent charges, on every frame of 64–1024 molecules and on job 17's slabs.

| | band | read | verdict | predicted |
|---|---|---|---|---|
| K16.6.1 | c₆₄(1024) − c₆₄(256) within ±0.0015 | +0.0011 (b: +0.0048) | holds | holds |
| K16.6.2 | c₆₄'s drift to 256 at most half of b's | −0.0001 against −0.0079 | holds | holds |
| K16.6.3 | c₁₂₈ − c₆₄ within ±0.0015 of the trained tails' difference (+0.0114) | +0.0110 to +0.0124 | holds | holds |
| K16.6.4 | the slabs' tail change at most 10 % of MB-pol's | 4.5–5.5 % | holds | holds |

- **The tail is 0.053–0.069 kcal/mol per molecule.** Up to 0.008 of it follows each cell's k lattice: +0.0050 / +0.0078
  / +0.0020 / +0.0041 at 128 / 256 / 512 / 1024 against 64. It goes as the charges squared (1.12–1.14 between the two
  L₀'s models, whose dipoles differ 1.05–1.07).
- **With the tail added back, MACE-LES's bias is flat** within ±0.0007 (L₀ = 64) and ±0.0010 (L₀ = 128), from 64 to
  1024 molecules.
- **Revised:**
  - job 15 §10 (the drift is the cutoff, not the free charges);
  - job 16.5's K16.5.1–K16.5.2 (they read the tail);
  - the plan's Form II row: MACE-LES follows the cell, as E4's model does. Form II separates the cutoff models.
- **Job 17's K17.8 stands** with the tail added (seed 1: 0.320 → 0.358 at 9 Å). Its clusters are open frames, summed
  directly by LES, without a cutoff.
- **LES's default dl = 2 Å is coarse for water at σ = 1 Å.** dl = 1 Å takes the tail to about 10⁻⁹.

## v0.0.46 → v0.0.47, 28 Nov — job 18's harness runs read in batches that fit, and resumable

**Job 18's first run.** Every harness run trained, then failed reading the test clusters: out of the GPU's memory.
- Our model (both read-outs), the dagger, our learned charges and E₀ alone, both seeds.
- E₀'s all-pairs arrays grow as the square of a cluster's atoms. The batches at 128 and 256 molecules were eight and
  four clusters (3072 atoms).
- One batch took nearly two hours to compile before failing.
- The parameters were saved only after the readings, so the training is lost.

MACE and MACE-LES ran and were read (`notes/e4-job18-preregistration.md` §12):
- MACE-LES's error per molecule, seed means: 0.018 at 6 molecules, 0.094 / 0.141 at 128 / 256. Seed 0 reads 0.16 /
  0.25 there, seed 1 0.026 / 0.033.
- K18.3 holds (7.96).

**What changes:**

- **`scripts/e4_job18.py train`:**
  - saves `<stem>.params.pkl` and `<stem>.fit.json` as soon as a run is trained, and reads a run whose parameters are
    there without training;
  - `predict_by_size` puts the test clusters in batches of at most `--pairs` (600,000) atom pairs, one cluster of 256
    molecules, and halves a batch that still runs out of memory, down to one.
- **`run_e4_job18.sbatch`:** eight tasks: our model by seed (0, 1); its probes-only read-out by seed (2, 3); the dagger
  (4); learned charges and E₀ alone (5); MACE-LES (6); MACE (7).
- Nothing registered changes.

**Tests:** `tests/test_job18.py`, 5 tests:

- a run read again from its saved parameters with training disabled, its test energies the same to 10⁻¹⁰;
- the batches by pairs, the halving and its floor.

## v0.0.47, 28 Nov — job 17 completed: K17.2 and K17.3 with MACE-LES's isolated monomers (`notes/e4-job17-results.md` §2)

`run_e4_job17m.sbatch` ran at c541c38 in 14 minutes: the 1400 far molecules alone, every MACE model's energies of them
(job 17's twelve, job 18's four), then job 17's read. **All nine of job 17's readings hold as predicted.**

- **K17.2 holds:** every MACE-LES model's T5, its monomers subtracted, is zero to 10⁻⁹. The first read's 5.47 kcal/mol
  was three times its isolated monomer, to 10⁻⁹.
- **K17.3 holds:** the default MACE-LES leaves 0.76 / 0.92 / 1.16 and 0.73 / 0.95 / 1.06 of the far probes'
  non-additive energy at 10 / 12 / 15 Å. Its error exceeds the truth by 15 Å: a 1/R monopole term against the truth's
  faster fall.
- **The isolated monomers match the first read's implication** to 0.1 %: −0.9621 and −1.3401 kcal/mol for the default,
  +0.0716 for the one model predicted with the other sign. They spread by 10⁻¹¹ over the 1400 rigid molecules.
- **An isolated MACE-LES water carries 0.018–0.034 e of net latent charge.**

## v0.0.47 → v0.0.48, 28 Nov — job 19, stage 0: the fair comparison's dry run (`notes/e4-job19-plan.md`)

**Why.** Jobs 17 and 18 pin MB-pol's site charges and C₆ and read against MB-pol, whose long range lies inside our
model's form. Job 19's truth is ωB97M-V/def2-TZVPPD (density fitted, VV10 included) on gas-phase clusters. Our model's
pins and response come from the monomer, far probes and small clusters at that level. Five arms train on the same
energies and forces: MACE-LES, MACE-LES with a dipole loss, PolarMACE, our model, our learned charges.

**What is added:**

- **`scripts/e4_job19.py dryrun`:** one of each calculation the job needs, on the real structures, with PySCF (CPU) or
  gpu4pyscf (GPU):
  - the monomer: energy, gradient with and without the grids' response, dipole, finite-field polarisability;
  - two monomers 10 Å apart;
  - a 6-molecule training cluster: energy, gradient, polarisability;
  - job 18's first test cluster of 16, 32 and 64 molecules, and job 17's 16 + 16 pair at 12 Å: energies.

  - VV10's grid (level 1, `--nlc_level`) checked against level 3 on a hydrogen-bonded pair.

  The calculations run smallest first, each written as started before it runs. Each records its wall time, the
  process's peak memory (and the GPU pool's), its grids' points, one VV10 evaluation's time (CPU), the estimated size of
  the density-fitting tensors, and a failure without stopping the rest, in `results/e4_job19/dryrun_<backend>.json`.
- **`baselines/mace/train_dipole.py`:** MACE-LES with its latent charges' dipole as an output and
  `--loss=energy_forces_dipole`, through mace-torch's own training loop.
- **`run_e4_job19_dry_{cpu,gpu,mace}.sbatch`** (not in the repository).

**Checked here** (def2-SVP, toy clusters):

- PySCF 2.15's ωB97M-V includes VV10 (0.043 hartree in a monomer).
- The gradient matches finite differences to 5 × 10⁻⁶ hartree/bohr, the grids' response.
- **VV10 dominates the CPU's SCF** (87 s an evaluation for 18 atoms on two threads, against 3 s for the rest).
  - Its grid at level 1 takes a tenth of the time of PySCF's default, level 3.
  - It changes two molecules' interaction by 10⁻⁶ kcal/mol at 10 Å and 1.2 × 10⁻⁴ at 3.45 Å.
- **PySCF's density-fitting tensors** are 162 GB at 32 molecules and 1.3 TB at 64 (dense, two for the range
  separation). The CPU run stops at 32.
- PolarMACE (graph_longrange 0.4.4) and MACE-LES with dipoles train on open clusters, stage two included.

**Tests:** `tests/test_job19.py`, 4 tests:

- the structures from job 18's and job 17's files, VV10's check pair, and their order;
- the density-fitting estimate;
- the monomer's calculation in def2-SVP.

Nothing is registered.

## 29 Nov — job 18 read (`notes/e4-job18-results.md`): from six molecules, MACE-LES extrapolates at least as well

v0.0.47's eight tasks read every run from its saved parameters, none failing (the log prints sseft 0.0.49).

- **K18.2, the headline, fails, and K18.4–K18.6 with it.** Ours, its read-out calibrated on the 60 clusters' response,
  errs 3.45 / 4.49 kcal/mol per molecule at 128 / 256 molecules, over-binding by 60 %; MACE-LES 0.094 / 0.141.
- **The calibration broke the far field before any test cluster.**
  - The far probes' non-additive energy left went from 2 % to 30–38 %, and the far trimers' slope from 1.04 to −0.26.
  - The calibration clusters' induced dipole is still 21 % off.
  - The training clusters' energy error doubled.
- **The probes-only read-out over-binds by 3 %** (0.19 / 0.23).
- **The dagger (pins, no response) ties MACE-LES:** 0.092 / 0.148 against 0.094 / 0.141, its seeds 0.13 and 0.17 at 256
  against MACE-LES's 0.25 and 0.03.
- **Every model with a response over-binds; every one without under-binds.** MB-pol's share beyond pairs is 5–8 %, and
  its induction is 38 % at every size: E₀ from clusters of up to six molecules carries nearly all of it.
- **K18.1 and K18.3 hold, K18.7 fails, as predicted.**
- **Job 19's plan is revised:** the dagger is an arm, and our model's read-out is matched on the far probes alone.

## 29 Nov — job 17P pre-registered: does a learned response do what ours does where nothing screens? (`notes/e4-job17p-preregistration.md`)

**Why.** The programme's largest unknown (`notes/programme-plan.md` §3, §8) is whether a model that learns its response
passes what ours passes. Jobs 17 and 18 measured only models without one. Job 17P asks it on MB-pol before any DFT is
labelled. It is circular for ours (MB-pol's pins) but not for PolarMACE, which learns everything from the same data.

**The arms:**

- **New:** PolarMACE with mace-torch's defaults; PolarMACE with atomic dipoles, l = 1 field features and two recursion
  steps; MACE-LES with the dipole loss. Each trained on job 18's clusters, the 384 training probes and their cores (MB-pol's
  energy, forces and dipole), two seeds.
- **Already trained:** job 18's runs of ours (the probes alone), the calibrated read-out, the dagger, learned charges,
  E₀ alone, MACE-LES, MACE.

**Registered:**

| | reading | band | predicted |
|---|---|---|---|
| K17P.1 | ours, job 17's pairs, every gap from 9 Å | at most 0.05 | holds |
| K17P.2 | MACE-LES with dipoles, the pairs | at least 0.15 | holds |
| K17P.3 | the better PolarMACE, the pairs | at most 0.05 | fails (low confidence) |
| K17P.4 | the better PolarMACE, the clusters' polarisability | at most 0.10 | fails |
| K17P.5 | ours, the clusters' polarisability | at most 0.10 | holds |
| K17P.6 | the better PolarMACE, each cluster's net charge at 30 Å | at most 0.01 e | fails |

**The gate:** K17P.3 and K17P.4 both holding makes the programme's pivot likely; otherwise Phase A as planned.

**What is added:**

- `scripts/e4_job17p.py` (`make`, `harness`, `read`);
- `baselines/mace/response.py`;
- `baselines/mace/train.sh`: PolarMACE and MACE-LES with dipoles;
- `baselines/mace/eval.py`: PolarMACE's charges;
- `run_e4_job17p.sbatch` (not in the repository).

Nothing in `sseft` changes.

**Tests:** `tests/test_job17p.py`, 3 tests:

- `make` on job 18's stand-in truth: the dipoles, the probes and cores, the response set and its response;
- `harness` on two job 18 runs trained a few steps: E4's model's rung and E₀ alone;
- the readings on synthetic models, both ways through the gate.

## v0.0.48 → v0.0.49, 30 Nov — job 17P: the harness's whole response, by finite differences (task 0 stalled); job 18's calibration was a bug

**The first run.** `run_e4_job17p.sbatch` ran as two tasks. Task 0's `make` and its first pairs-and-slabs read
completed. Its first response read (`scripts/e4_job17p.py harness`) stalled: XLA asked for 7.9–9 GiB blocks and then
compiled very slowly. That read took `sseft.model.induced_response`, a forward-mode Jacobian of a gradient through the
whole model, on clusters of up to 64 molecules. It had been tested only on clusters of up to six.

**What changes:**

- **`harness`** takes the response as the central difference of the induced dipole at ±10⁻⁴ e/Å² (MB-pol's step). Each
  dipole is one gradient, a force evaluation's cost.
  - Measured on the CPU with configs/e4_job18p.yaml's model (two threads): 16 molecules, 6 s to compile and 0.7 s for six
    more gradients, where the Jacobian took 85 s. 64 molecules: 10 s and 30 s, 5.4 GB at most.
  - A structure that still fails is recorded as NaN; its group is then not read, and the rest go on.
- **`load_run`:** a job 18 run's parameters and rung, shared by `harness` and the tests.
- **The whole response (v0.0.49).** The new test found that `induced_response` on an open structure is the interaction's
  response only. `energy_single` subtracts each molecule alone in the same field, so a lone molecule's response is exactly
  zero.
  - `sseft.model.whole_energy` and `whole_induced_dipole` give the open structure's energy with nothing subtracted, and
    its whole response.
  - `harness` uses them. It is the same quantity as MB-pol's, so nothing registered changes.
- **Job 18's calibration matched that interaction-only response to MB-pol's whole (a bug).** Its calibrated arm's failure
  is withdrawn as a finding; the correction is in `notes/e4-job18-results.md`. Liquid cells (jobs 2 and 5) were right: in
  a cell the molecules alone are taken at zero field.

**Tests:** `tests/test_job17p.py`'s harness test checks three things:
- the finite differences against the whole energy's exact second derivative, on three structures;
- that a lone molecule responds;
- that the whole response is `induced_response`'s plus every molecule's alone.

## 1 Dec — job 17Q pre-registered: separability (`notes/e4-job17q-preregistration.md`)

**Why.** Job 17P's partial read (task 1) found its PolarMACE with atomic dipoles (seed 1) keeps about 0.2 kcal/mol of
interaction between two clusters at every gap from 7 to 30 Å. Its relative error, 0.44 to 9.1, is that constant over a
decaying truth.
- Its polarisability is half MB-pol's for the monomer and 2–6 times too large per molecule in clusters, growing with size.
- It extrapolates the compact clusters best of any model (0.035 kcal/mol per molecule at 256).
- MACE-LES with dipoles leaves 7–11 % of the far field. K17P.2 fails: dipole labels teach the latent charges each
  cluster's own induced polarisation.

Job 17Q asks whether the plateau is the architecture, on MACE-POLAR-1, with a test that needs no reference.

**Registered:**
- K17Q.1: job 17P's PolarMACE is not separable; predicted to fail, a plateau near its 30 Å interaction.
- K17Q.2: the plateau is electrostatic, with a constant charge moved between the clusters; predicted to hold.
- K17Q.3: MACE-POLAR-1 M is separable; predicted to fail, about 60 %.
- K17Q.4: MACE-LES with dipoles is separable; predicted to hold.

"Separable": the interaction's rms at 1000 Å at most 10⁻³ kcal/mol.

**What is added:**
- `baselines/mace/separability.py`, any MACE model or a MACE-POLAR-1 name. It reports the interaction by gap to
  1000 Å, PolarMACE's parts and each cluster's net charge.
- `run_e4_job17q.sbatch` (not in the repository).

**Checked here:** on an untrained toy PolarMACE the interaction is constant to 1000 Å. It is all electrostatic, with a
constant 0.28 e on each cluster. A toy MACE-LES's decays as 1/R.

## 1 Dec — job 17Q read (`notes/e4-job17q-results.md`): every PolarMACE keeps an interaction that does not vanish

`run_e4_job17q.sbatch` ran on the MACE-POLAR-1 foundation models and the job 17P models trained by then, in five
minutes. All four registered readings read as predicted.

- **K17Q.1 fails:** job 17P's PolarMACE with atomic dipoles (seed 1) keeps 0.249 kcal/mol at 1000 Å, 1.23 times its
  value at 30 Å and 11 times MB-pol's interaction there.
- **K17Q.2 holds:** the local part is zero beyond 6 Å; the rest is long-range, with 0.009 / 0.033 e moved between the
  8- / 16-molecule clusters, growing slowly with the distance.
- **K17Q.3 fails:** MACE-POLAR-1 M keeps 0.0045 kcal/mol at 1000 Å, a fifth of MB-pol's interaction at 30 Å. L keeps
  0.010 and S 0.056.
  - M and L move only about 0.001 e, a nearly neutral molecule learned from their data. Their electron-energy term partly
    cancels the electrostatic one.
- **K17Q.4 holds:** MACE-LES with dipoles falls as R⁻³ to 10⁻⁵ kcal/mol.
- **Beside:**
  - The plateau grows with the fragments, ×1.8–5.1 from 8 + 8 to 16 + 16 molecules.
  - Job 18's MACE-LES (no dipoles) falls as 1/R from its free net charges (0.03–0.07 e).
  - MACE is exactly zero beyond its 6 Å graph.

**Reading:** size consistency fails in the PolarMACE family, the published foundation models included: the classic
failure of charge equilibration. It is small for water–water with the foundation models. Chemically different fragments
and ion pairs come next.

## 1 Dec — job 17R pre-registered: separability across chemistry (`notes/e4-job17r-preregistration.md`)

**Why.** Job 17Q tested only water against water. PolarMACE's charge equilibration over disconnected fragments predicts
more:
- two identical molecules exchange nothing;
- two different ones exchange a charge set by their chemistry;
- an ion pair pulled apart keeps fractional charges, where the truth is two neutral atoms.

The reference must itself separate, ion pairs included, or the model would only be learning it.

**Found while building it.** PolarMACE with atomic dipoles is not rotation-invariant for open structures.
- graph_longrange's real-space path builds each dipole from charges displaced along the fixed x, y and z axes (0.02 Å
  for the energy, 0.1 Å for the field features).
- A toy with atomic dipoles spreads one water molecule's energy over 6 × 10⁻³ kcal/mol across eight orientations, all of
  it electrostatic. A toy with charges only is invariant to 10⁻¹⁵.
- Job 17P's PolarMACE with atomic dipoles is affected.

**Registered (on MACE-POLAR-1 M; S and L beside):**
- K17R.0: each molecule's energy the same in 8 orientations (10⁻⁶ kcal/mol). Predicted to hold if M's multipoles and
  field features are l = 0; if l = 1, to fail with a spread of at least 10⁻⁴.
- K17R.1: the identical-molecule controls (H2O, benzene, CH4 pairs) separable to 10⁻⁴ at 1000 Å. Predicted to hold.
- K17R.2: the eight different pairs separable, their pooled rms at 1000 Å at most 10⁻³. Predicted to fail, about 65 %.
- K17R.3: NaCl and LiF dissociate to neutral atoms, less than 0.1 e on the metal at 1000 Å. Predicted to fail,
  about 60 %.
- K17R.4: the reference (ωB97M-V/def2-TZVPPD) separable: three of the pairs at 100 Å, the ion pairs' lower singlet at
  50 Å. Predicted to hold.

**What is added:**
- `scripts/e4_job17r.py`:
  - the structures (G2 geometries written out; job 17's clusters);
  - the reference (`dft`), resumable, with an SCF restart for the stretched ion pairs;
  - the reader (`read`).
- `baselines/mace/separability_chem.py`: the models' run, with the rotation test.
- `tests/test_job17r.py`: the structures and both branches of every reading.
- `run_e4_job17r.sbatch` (not in the repository). It also runs job 17Q on job 17P's PolarMACE models not yet read.

**Checked here:**
- On the toy with atomic dipoles, two identical water molecules separate (10⁻⁷ kcal/mol at 1000 Å), while a water
  cluster and one molecule keep 0.8–1.7 kcal/mol.
- The reference's NH3–HF (def2-TZVPPD) falls to 1.1 × 10⁻⁵ kcal/mol at 100 Å, a dipole–dipole tail, with no charge
  moved. It took 21 s a calculation on two threads.

## 1 Dec — job 17P read (`notes/e4-job17p-results.md`): PolarMACE does not match ours; Phase A as planned

`run_e4_job17p.sbatch` trained six new models (PolarMACE with and without atomic dipoles, MACE-LES with a dipole loss;
two seeds each) and read every arm on job 17's far field, the response set and job 18's test clusters. Five of the six
registered readings read as predicted.

- **K17P.1 and K17P.5 hold:** ours reads 0.9–1.1 % on the pairs from 9 Å and the polarisability to 4.4–5.3 % in every
  group, slightly high throughout.
- **K17P.2 fails:** MACE-LES with dipoles leaves 8–11 % of the far field, not the predicted ≥ 15 %. Dipole labels teach
  its latent charges each cluster's own induced polarisation.
- **K17P.3, K17P.4 and K17P.6 fail:** the better PolarMACE (atomic dipoles) reads 0.44 at 9 Å rising to 5.5 at 30 Å.
  Its polarisability is off by 0.68 (monomer) to 2.8 (64 molecules). Its clusters carry 0.014 e.
- **Beside:**
  - **PolarMACE's response is not fixed by its data.** Its two seeds give the monomer 0.18 and 0.73 Å³ (truth 1.41),
    and the 64-molecule clusters 0.18 and 7.8 per molecule.
  - **Its dipole is not its energy's field derivative.** The polarisabilities from its energy and from its dipole
    differ by 1.25–2.6×.
  - **It extrapolates compact clusters best of every arm:** 0.035–0.089 kcal/mol per molecule at 256. With charges only,
    PolarMACE drifts to 2.7–3.2.
  - **Job 18's calibrated arm reads a negative monomer polarisability (−0.40 Å³),** confirming the 30 Nov bug.
  - **The dagger misses exactly MB-pol's induced share** (0.28).
- **Fixed:** the harness's permanent dipole left out the M-sites' charges, so our pinned-charge arms read dipoles 49–278
  times off, depending on the origin. `permanent_dipole` now counts them. The test checks the structure is neutral and
  its dipole origin-independent. The polarisabilities were unaffected. `run_e4_job17p_dipoles.sbatch` reads the six runs
  again.

**Reading:** learned long-range models are excellent where the environment screens and wrong, not even reproducible,
where it does not. Ours is right on both, inside MB-pol's form; job 19 removes that circularity.

## 1 Dec — job 17R read (`notes/e4-job17r-results.md`): MACE-POLAR-1 dissociates salts to ions

`run_e4_job17r.sbatch` read MACE-POLAR-1 S, M and L, and job 17P's PolarMACE with atomic dipoles, in minutes. The
reference, ωB97M-V/def2-TZVPPD, took 65 min on 8 cores. All five registered readings read as predicted.

- **K17R.0 fails:** a lone molecule's energy depends on its orientation in M, by up to 6.7 × 10⁻³ kcal/mol (NH3); L by
  up to 8.3 × 10⁻³. S is invariant to 10⁻⁷. In M the spread is half electrostatic, half electron, not all electrostatic
  as predicted.
- **K17R.1 holds:** identical molecules separate (≤ 4 × 10⁻⁷ at 1000 Å).
- **K17R.2 fails:** the eight different pairs keep 0.0073 kcal/mol pooled at 1000 Å in M (S 0.043, L 0.0043).
  - In S the charge moved is the same in every orientation: it is set by the two molecules alone.
  - At 30 Å the plateau already outweighs the reference's interaction, e.g. NH3–HF −0.0034 against +0.00047.
- **K17R.3 fails, harder than predicted:** NaCl and LiF keep +0.94 and +0.86 e on the metal at 1000 Å (M), nearly
  whole ions.
  - M's NaCl lies +32 kcal/mol above the neutral atoms, on the ionic curve; it is wrong by +4 at 10 Å and +19 at 20 Å.
  - The triplet is off by about −10 at every distance.
- **K17R.4 holds:** the reference separates.
  - The pairs fall to 10⁻⁶–10⁻⁵ at 100 Å.
  - NaCl and LiF cross from ions to neutral atoms between 7 and 10 Å, as IP − EA puts it.
- **Beside:** job 17Q on job 17P's PolarMACE with atomic dipoles, seed 0: 0.039 at 1000 Å, 1.10 × its 30 Å value.
  K17Q.1 fails and K17Q.2 holds for both seeds. Its lone water is rotation-variant by 0.010–0.014.

**Reading:** global charge equilibration makes MACE-POLAR-1 size-inconsistent for any two different fragments. It
breaks the dissociation of ionic molecules by tens of kcal/mol, at every model size. These are label-free tests of the
architecture, proposed as Phase A's T0.

**Added:** `e4_job17r.py dft --check`, more singlet starts for the ion pairs at 10, 20 and 50 Å. At LiF 10 Å the ionic
start ended unconverged 3.2 kcal/mol below the atoms. `run_e4_job17r_check.sbatch` tests that the reference's limit is
its lowest state.

## 1 Dec — job 19, stage 1: the training and matching labels (`notes/e4-job19-plan.md` §6)

**The 64-molecule clusters are dropped.** Job 19's GPU dry run (29 Nov) was stopped inside the 64-molecule cluster: its
density-fitting tensors are about 1.3 TB. Size extrapolation reads 6, 16 and 32 molecules.

**Added: `scripts/e4_job19.py label --set train|match`.** It computes ωB97M-V/def2-TZVPPD labels for what no test
reads, before the registration.
- **train:** job 18's 2020 clusters, with energy, forces and dipole.
- **match:**
  - the monomer, with its potential, polarisability and VV10's atomic dispersion;
  - two monomers at 6–20 Å;
  - the 60 calibration clusters' polarisability;
  - the far probes' training split and its cores.
- Labels are written in chunks and resumable.

**Checked here (def2-SVP, CPU):**
- Two monomers' interaction at 20 Å is the dipole–dipole term to 3 %.
- VV10's C₆ by frequency quadrature equals the double integral to 10⁻¹².
- Grid level 1 turns a lone molecule's energy by 0.01 kcal/mol; the real run reports it at level 3.
- `tests/test_job19_label.py`: the structures, the chunks and their resumption, and VV10's C₆.

`run_e4_job19_label.sbatch` runs the two sets on two A100s. If the A100 queue is long,
`run_e4_job19_label_cpu.sbatch` runs three whole 96-core nodes, each with four 24-thread processes (`--shard i/n`,
every n-th chunk), about 3–3.6 h.

## 1 Dec — job 17R's reference checked near the crossing; job 17Q's remaining models

**The reference near the ionic–covalent crossing** (`e4_job17r.py dft --check`, not registered;
`notes/e4-job17r-results.md` §4). Two more singlet starts were run at 10, 20 and 50 Å: the ions, and halfway between
atoms and ions.
- **K17R.4 stands:** at 50 Å nothing lies below the neutral atoms.
- **Nearer, ωB97M-V has lower states with a fraction of an electron moved:** NaCl at 10 Å (q +0.50, 4.1 kcal/mol below
  the atoms) and LiF at 20 Å (q +0.07, 0.18 below). This is the functional's delocalisation error, shrinking with
  distance.
- So MACE-POLAR-1's ionic dissociation is read where the reference is clean: +19 kcal/mol at 20 Å, +27 at 50 Å (M's
  NaCl). At 10 Å the reference is uncertain by about 4 kcal/mol, so the models' errors there are not read as theirs.

**Job 17Q on job 17P's remaining PolarMACE models** (`notes/e4-job17q-results.md` §5).
- **K17Q.1 fails for both seeds as registered:** the model with atomic dipoles keeps 0.039 (s0) and 0.249 (s1) kcal/mol
  at 1000 Å.
- **K17Q.2 holds for both.**
- **Beside:** with charges only, PolarMACE keeps 0.71 (s0) and 0.071 (s1), the largest plateau of every model read. It
  is rotation-invariant, to 10⁻¹³, as predicted.

## 1 Dec — job 19's labelling cut to a minimal allocation

Vadic's instruction: minimal allocations from here on, since his scheduling priority is very low. Nothing the job reads
changes.
- **Forces without the grids' response.** At grid level 3 it moves the forces by about 5 × 10⁻⁶ hartree/bohr, forty
  times below a learned model's force error. It is measured once a set, for the record; `--grid_response` restores it.
- **The 60 calibration clusters' polarisability is deferred** (`label --set calibration`). It is needed only if job 19
  registers the arm calibrated on it; their energies and dipoles are in the training set.
- **A set's folder resumes only the list and chunk size it was made for** (`manifest.json`).
- **The labels run on CPUs** (`run_e4_job19_label_cpu24.sbatch`): twelve 24-core nodes, one shard each, about 28
  node-hours (690 core-hours), against about 35–40 with the grids' response and the polarisabilities.

## 2 Dec — job 19, stage 1 read: the labels, and our model's pins from ωB97M-V (`notes/e4-job19-plan.md` §7)

- **2020 training clusters and 446 matching structures labelled, none failed.**
- **ωB97M-V and MB-pol agree on the training clusters' interaction to 0.02–0.03 kcal/mol per molecule rms** (about
  2 %). The two truths differ in the form of the long range, not its size.
- **The monomer:**
  - dipole 1.864 D;
  - polarisability 1.451 Å³, less anisotropic than MB-pol's (1.41–1.50 against 1.31–1.50);
  - VV10's C₆ 42.8 au (MB-pol 43.1).
- **Our model's pins, from the monomer alone:**
  - MB-pol's site form with the dipole exact and the M-site placed by the potential: q_H +0.5577 e, γ 0.4061 (MB-pol
    +0.5777, 0.4267), the potential within 6.3 %;
  - dispersion from VV10's atomic polarisabilities: C₆ O–O 14.7, O–H 5.2, H–H 1.9 au.
- **The polarisability stays a reading:** the read-out is matched on the far probes.
- **v0.0.50:** the harness takes a dispersion table from a data file (`dispersion=`); `e4_job19.py assemble` writes
  the training files. Tests: `tests/test_job19_assemble.py` (the fit recovers a known site model; the files read back
  with the table's pins, C₆ to 0.2 %).

## 2 Dec — job 19 pre-registered (`notes/e4-job19-preregistration.md`)

- **The fair comparison's readings, before any test label or training:**
  - T0 for every arm: separability at 1000 Å (≤ 10⁻³ kcal/mol) and rotation (≤ 10⁻⁶);
  - T1, job 17's pairs from 9 Å: ours ≤ 0.10 (predicted to hold, about 60 %), the dagger ≥ 0.15, ours below the best
    learned arm (about 75 %);
  - T2, the polarisability of the monomer and the test clusters of 6, 16 and 32: ours ≤ 0.10 (about 65 %), the better
    PolarMACE predicted to fail;
  - the arm calibrated on small clusters' whole polarisability, on both (about 55 %).
- **Arms:** five of ours (two seeds), five of the MACE family and MACE-POLAR-1 M as released and fine-tuned (three
  seeds).
- **v0.0.50, more:**
  - `e4_job19.py label`: the test sets by memory tier and the calibration clusters, polarisabilities by one-sided finite
    fields from the field-free density;
  - `e4_job18.py`: the calibration on the model's whole response (job 18's bug fixed), undefined dipoles weighted zero,
    `job18.test_sizes`;
  - `e4_job17.py harness --pins --slabs none`;
  - `baselines/mace/finetune_data.py`, `finetune.sh` (MACE-POLAR-1's fine-tuning); `train.sh` takes `DEVICE`.
- **Tests:** the calibration's rows are the whole response (the interaction's plus each molecule's alone); the harness
  with other pins; the test sets; the one-sided polarisability.

## 3 Dec — job 19's test labels, and the readings' tools (`notes/e4-job19-plan.md` §9)

- **Every test and calibration label is in,** on 24-core CPU nodes, none failed: about 100 node-hours (the 32-molecule
  tier 56 of them).
- **The calibration clusters' polarisability per molecule moves the other way from MB-pol's:** ωB97M-V +0.3 to +0.7 %
  over its monomer at 3–6 molecules, MB-pol −1.2 to −1.6 %.
- **Settled before any test value was read** (pre-registration §3): MACE-POLAR-1 M fine-tuned 60 epochs; the MACE
  family on 3090s (a CPU epoch is ~20 times a 3090's).
- **v0.0.50:** `e4_job19.py assemble-test` and `read`; `baselines/mace/job19_read.py`; `run_e4_job19_read.sbatch`.
  Test: `tests/test_job19_read.py` (the files from made-up labels; the readings of a model exact on the pairs and 2 %
  off on the polarisability, and of one 30 % off).

## 4 Dec — job 19: T0 built, and the test clusters by term (`notes/e4-job19-plan.md` §10)

- **K19.0 can be read:** `e4_job19.py t0` (ours) and `job19_read.py --t0` (MACE): job 17's pairs at 1000 Å and the
  monomer in 8 orientations; `read` reports K19.0a and K19.0b for every arm.
- **The over-binding that grows with size, located:** `e4_job19.py decompose` splits our runs' test-cluster
  interactions by term (E₀, Coulomb, dispersion, the response and its mutual part).
- Niflheim's local fixes committed (the `*.fit.json` skip, the harness's autotuner switch), and job 18's label.
- Tests: `tests/test_job19_t0.py` (the terms add up to energy_single's interaction; a mutual part; a lone molecule
  invariant; two clusters 1000 Å apart below 10⁻⁵ kcal/mol), `tests/test_job19_read.py` (the readings of T0 and the
  terms).

## 4 Dec — job 19's over-binding: two checks (exploratory)

- **The response molecule by molecule** (`e4_job19.py diagnose`): each test molecule's first-order response with every
  source, with only those within 6 Å (E₀'s field term's reach) and 12 Å (E₀'s own), and alone; and its coordination.
  It tells the near field's excess (coordination) from what the far field adds.
- **The training clusters by term:** the range of the response E₀ learned to cancel, and the share it cancels there
  against the dagger's E₀.
- `read-diag` prints both; `run_e4_job19_diag.sbatch` (CPU, three runs, minutes each). Tests:
  `tests/test_job19_t0.py` (the split's limits: every source is all, none is alone; it adds up to `decompose`'s
  first-order response).

## 4 Dec — job 20 pre-registered: the range-separated response (v0.0.51; `notes/e4-job20-preregistration.md`)

- **Why:** job 19's over-binding that grows with size is E₀ failing to extrapolate its cancellation of the response's
  near-field energy. In the training clusters E₀ cancels it to 100 %; at 32 molecules 98 % of the response comes from
  neighbours within 6 Å, and the share cancelled falls to 82 %.
- **v0.0.51:** `sseft.model.Rung.bf_near_on / bf_near_off`: the energy less the read-out's response to the near sources
  alone, every molecule weighted whole over the taper as E₀'s field term weights it (`bandfields.fragment_weights`), the
  mutual coupling tapered the same way (`model._near_response`, aux `E_bf_near`). No external field enters it, so the
  dipoles and the polarisability are unchanged; it vanishes beyond the taper, so two clusters farther apart interact as
  before. Rung `M_16C2pm_us_d20_rs` at 5–6 Å.
- **Arms:** rs and rs_calibrated, job 19's two read-outs held (`job18.readout_from`, `e4_job18.held_matched`), seeds 0
  and 1. `E4.matched` and the held read-out accept caches keyed before the new fields (`LATER_FIELDS`).
- **Registered:** K20.0 T0; K20.1 the training fit ≤ 0.022; K20.2 the leftover over the dagger at 32 at most half the
  held arm's; K20.3 rs's T8 at 32 at most half ours'; K20.4 rs's T8b (job 17's single clusters of 16) at most 0.6 ×
  ours'; K20.5 T1 and T2 the held arm's to 10⁻⁶; K20.6 the better RS arm's T8 at 32 ≤ 0.15.
- `scripts/e4_job20.py read`; `run_e4_job20_train.sbatch`, `run_e4_job20_read.sbatch`. Tests: `tests/test_job20.py`
  (the near term's limits, the dipole and polarisability unchanged, two clusters 7 Å apart unchanged; the held read-out;
  the readings on toy files).
