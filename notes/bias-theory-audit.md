# The bias theory, audited: where it can be improved

*23 Dec 2026, Claude's, for Vadic ("see if there are places where our theory can be improved"). Exploratory throughout:
written after the stacked computation's readings (`bias-stacked-registration.md` §6) and before any result of option 2
(`bias-continuation-registration.md`; none is on GitHub at 80d0734). No registered band, construction or gate changes.
§4's expectations were written and committed before its computation ran. Code: `scripts/bias_anchors.py`,
`tests/test_bias_anchors.py`; the numbers of §3 are read from `results/bias_stacked/*.json`.*

## 1. The theory as it stands, and what has been tested

A student is a short-range network E₀(θ) plus a band of O/H charges at c times MB-pol's dipole. Its objective is a sum
of squares, L = |r(θ, c)|². With b = ∂r/∂c and J = ∂r/∂θ at a trained network:

- R(λ) = λ bᵀ(JJᵀ + λ)⁻¹ b is the part of b the network cannot absorb, and η = √(R/|b|²);
- the profile's curvature is 2R and its minimum is c_pred = c − eᵀr/R, with e = λ(JJᵀ + λ)⁻¹ b.

**Tested so far:**

| test | registered reading | result |
|---|---|---|
| check (a) | the bulk scale is the long-wavelength one, s_Born/√ε∞ = 0.835 | fails: measured minima 1.006–1.13 |
| stacked, P0 | the fixed-network curvature is job 13's | holds, six of six |
| stacked, P1 | profile curvature within 2× | fails five of six (2–3.5× too flat) |
| stacked, P2 | c_pred within 0.05 of c* | fails five of six (0.05–0.13 low) |
| stacked, P3 | far part below c*, near part above | holds five of six; the near side unstable at kmax 800 |
| task 6, P4 | E4's model: c_pred = 1.00 ± 0.02 | near (0.959) |

## 2. Seven places it can be improved

### 2.1 η is normalised by a constant the network absorbs for free

- **What is wrong.** 99.50 % of |b|² sits in the 180 energy residuals (`b2_parts`). Nearly all of that should be one
  number: the band's mean energy, which moves as c² in every frame alike (§4 measures the split on its own frames).
  E₀ absorbs a constant energy with its offset; the labels are never shifted (`sseft.train.energy_scale`). So the
  "walls" (job 13's 1.087 × 10⁶ c⁴) and every η quoted so far are measured against a direction that carries no
  information about the charges.
- **The fix.** Project the constant-energy direction (the gauge) out of b before normalising. Call the result η′.
- **Evidence in hand** (§3.1). With the forces' part of |b|² as the denominator (2,701 of 542,785 at c = 1):

  | reach | η (as quoted) | η′ at the jobs' budget | η′, linear computation, λ → 0 at kmax 400 |
  |---|---|---|---|
  | 12 Å | 1.00 % | 14 % | 5.5–5.7 % |
  | 6 Å | 1.14 % | 16 % | 7.6–7.7 % |
  | 4.5 Å | 1.65 % | 23 % (29 % on job 15's resolved profile) | 15 % |

- **What it changes.** "The network absorbs all but 1 % of the band's dependence on the scale" becomes "all but
  14–29 % at the jobs' budget". Job 14 §2's "absorbs 98.3 %, mostly near-field" is mostly the constant. The
  cancellation the agent pointed to (99.99 % in curvature) is 92–98 % at the jobs' budget once the gauge is out.
- **Operationally:** a 10 % error in c costs 0.6–1.5 in the objective after E₀ re-fits (2.9 on job 15's
  construction), against 21–35 in all and a seed scatter of 0.4–0.75. These data pin the scale to about ±0.1 at this
  budget. That statement survives.

### 2.2 The natural variable is s = c², in which the residual is exactly linear

- **What is wrong.** The band's energy goes as c², so r = ρ(θ) + s e with s = c² and e the band at c = 1 (checked to
  10⁻¹⁴ in every run). The theory was written in c, where the profile of even a linear network is a quartic, and a
  Newton step in c depends on where it starts.
- **The fix.** State everything in s. For any account F of what the network absorbs (a projector, a ridge, a training
  filter), the preferred coupling is s*(F) = −⟨e, Fρ⟩/⟨e, Fe⟩, exactly, with no expansion in the electrostatic
  parameter. The only approximation left is the network's linearisation.
- **Evidence in hand** (§3.2). The effect on c_pred is small: at 4.5 Å, 0.940 and 0.955 become 0.938 and 0.944; the
  two references move closer, from 0.015 apart to 0.006.

### 2.3 The training budget is missing: identifiability is a spectrum, not a number

- **What is wrong.** The theory describes a network at its optimum. The measured profiles come from 3000 Adam and
  1050 L-BFGS steps with the objective still falling 5–8 % per 250 steps. λ was treated as a nuisance, chosen by a
  convergence rule.
- **The fix.** Make the budget a variable. In linearised training the residual after time t is φ_t(JJᵀ) applied to
  the starting residual: stiff directions are fitted first, soft ones later. The profile at budget t is then exactly
  quadratic in s, with minimum s*_t = −⟨e, φ_t² ρ₀⟩/⟨e, φ_t² e⟩ and curvature 2⟨e, φ_t² e⟩. A ridge at λ ≈ 1/t is the
  same filter to leading order. R(λ) and c_pred(λ) are then the theory's output, read at the student's budget.
- **Evidence in hand** (§3.3):
  - Both failures have the sign a finite budget gives: the measured curvature is larger than the λ → 0 one (P1), and
    the measured minimum is higher (P2).
  - The unabsorbed part keeps falling with Krylov depth k: η_k ∝ k^−0.39 at 12 Å, k^−0.22 at 6 Å, k^−0.12 at 4.5 Å.
  - The jobs' measured η is reached at about the same depth at every reach: k ≈ 59 and 40 (12 Å), 47 and 31 (6 Å),
    42 and 20 (4.5 Å). One budget, k ≈ 40 ± 20, puts the linear curvature within 30 % of the measured one at all
    three reaches, where λ → 0 was 2–3.5 times too flat. This is one number fitted to three after the fact.
  - It does not close the gap in the minimum. The two-reference scale (§2.4) at that budget is 0.97–0.985 at 4.5 Å
    and 1.00–1.04 at 6 Å, against measured 1.006–1.12 and 1.054–1.12. At 4.5 Å the linear slope at c = 1.0 is
    positive at every λ, while the measured profile falls by 1.1–1.9 from 1.0 to 1.1. The budget is part of the
    answer, not all of it.
  - Job 14's own summary was "the obstacle is the dynamics, not the identification". The theory had no place for it.
- **What it changes.** "η ≈ 1 %" (or η′ ≈ 15–25 %) is a property of data, architecture *and budget*. Quote it with
  the budget, and quote the spectrum R(λ) beside it.

### 2.4 A validity check from two references

- **What is wrong.** The linearisation was assumed, and P2 was read against it whether or not it applied.
- **The fix.** With networks trained at two scales s₀ and s₁, X(λ) = ⟨e, F_λ r⟩ must change by β(λ)(s₁ − s₀) with
  0 < β ≤ ⟨e, F_λ e⟩. The ratio B = β/⟨e, F_λ e⟩ says how much of the window the two networks share: B near 1 where
  the window is still untrained, B near 0 where training has already fitted it. B outside (0, 1.2] means the two
  networks are not linearisations of one model. The fixed point of c₀ ↦ c_pred, c_fix, is the scale the pair agrees
  on.
- **Evidence in hand** (§3.2):
  - 4.5 Å: B = 0.90–0.94 for λ ≤ 10⁻¹¹; c_fix = 0.929–0.931. Self-consistent.
  - 6 Å: B = 0.70–0.88; c_fix = 0.90–0.91. Self-consistent.
  - 12 Å (two layers): B = −0.08 to +0.06. The two networks do not see each other: each says "0.075 lower than
    where I am" (0.927 from 1.0, 1.022 from 1.1). The linear theory does not apply there. That matches jobs 9–13: the
    two-layer E₀ commits to its scale.
- **What it changes.** P2's only "holds" (r12_q110, 1.031 against 1.070) was reference-tracking, not prediction. The
  theory's domain is the one-layer students; the check says so before any profile is measured.

### 2.5 The physics is resolved by wavevector; the far-field piece is right

- **What is wrong.** Check (a) asked one number, the long-wavelength scale, to be the learned scale. The stacked
  computation's split then showed the learned scale is whatever the *unabsorbed* part of the band prefers.
- **What the results in hand show** (§3.4):
  - The band at edge L is a low-pass filter in k, exp(−k²L²/4). At 12 Å the part beyond 4.8 Å is mostly the cell's
    first two shells of wavevectors (k = 0.51 and 0.72 Å⁻¹). Its preferred scale, alone, is 0.81–0.88 at every
    λ ≤ 10⁻⁷ from both references. Check (a)'s number is 0.835. **The far-field theory is right about the far
    field.**
  - At 6 Å and 4.5 Å the unabsorbed part is the far part almost entirely: R_far = 15–22 against R_near = 0.2–0.7 at
    6 Å, 60–84 against 0.1–0.2 at 4.5 Å. The whole prediction there (0.94–0.95) is the far part's own preference
    (0.91–0.95), for a "far" that reaches to shorter wavelengths (edges 2.4 and 1.8 Å).
  - So the preferred scale rises with wavevector: about 0.85 at k ≈ 0.5 Å⁻¹, 0.91–0.94 for k up to about 1.2 Å⁻¹,
    0.94–0.95 up to about 1.6 Å⁻¹.
- **The fix.** Replace "the scale" by a response function. Write the truth's electrostatics, band by band in k, as
  s(k) times the student's band. Then
  - s(k → 0) = (s_Born)²/ε∞ (check (a)): screening and the dressed dipole;
  - s(k) rises with k and passes 1: at short range induction strengthens the pair interaction (the liquid's mean
    dipole is 1.48 μ₀);
  - the learned coupling is the average of s(k) over the window the network has not absorbed, weighted by the
    unabsorbed power. More reach, capacity or training narrows the window toward k → 0 and pulls the scale down.
- **What it would explain.** The order of everything measured: the far field (0.84) < the linear computation at
  λ → 0 and the learned charges' ends (0.91–0.99) < the pinned profiles at the jobs' budget (1.05–1.12). And job 14's
  trend: c* falls as the reach grows.
- **What tests it without a network:** §4.

### 2.6 Method: stationarity, convergence, error bars

- **Stationarity.** The envelope theorem is exact at an optimum: dL*/dc = 2bᵀr. Our six envelope slopes run from −27
  to +150 and change sign between neighbouring references, so none of the networks is near enough to its optimum
  for the exact statement to hold. L-BFGS with memory 10 will not get there. The bidiagonalisation we already have
  is the inner solver of a Gauss–Newton (Levenberg–Marquardt) polish: a few such steps would give networks at which
  envelope and projected slopes agree. That agreement is the acceptance test.
- **Convergence in k.** R at λ → 0 was still falling at kmax 400 and 800. Deflating the gauge first (start the
  bidiagonalisation from b less its constant) removes the dominant component the first steps spend themselves on.
- **Error bars.** c_pred was compared with c* to ±0.05 with no sampling error on either. Saving the per-frame terms
  of eᵀr and eᵀb costs nothing and gives a bootstrap over frames. The measured c* has its own spread: 1.006 to 1.123
  at 4.5 Å by construction alone.
- **The measured profile is not a parabola.** Job 15's nine pins fall gently to 1.2 and rise steeply after. Any
  "minimum ± 0.05" depends on the construction; the stacked registration inherited that.

### 2.7 E4's model: what P4 could show

- Scaling every site charge of D′ also scales its induced response and E₀'s field input. That is a different
  direction from the O/H students' c, and its optimum is 1.00 only if E₀ is otherwise perfect.
- P4 read 0.959. By §2.3–2.5 a pull below the reference at λ → 0 is what every network shows, so P4 cannot separate
  "the architecture removes the bias" from "the computation's common offset". A two-reference check (§2.4) on D′
  trained at 0.95 and 1.05 would; nothing else in hand does.

## 3. The numbers behind §2 (from the six runs, the kmax-800 pair and task 6)

### 3.1 The parts of |b|² and η′

|b|² = 542,785 at c = 1 in every run (the data are the same): energies 540,084 (99.50 %), net forces 585, torques 2,116.
η′ = √(R / 2,701 c²) leaves the energies' fluctuation out of the denominator, so it is slightly high.

| network | η′ at λ → 0 | at 10⁻¹¹ σ²max | at 10⁻⁹ | at 10⁻⁷ |
|---|---|---|---|---|
| r12_q100 / q110 | 0.057 / 0.055 | 0.085 / 0.073 | 0.160 / 0.125 | 0.291 / 0.222 |
| r6_q100 / q110 | 0.077 / 0.076 | 0.097 / 0.087 | 0.149 / 0.117 | 0.259 / 0.194 |
| r45_q100 / q110 | 0.151 / 0.150 | 0.165 / 0.162 | 0.205 / 0.190 | 0.295 / 0.244 |
| D′ (task 6) | 0.082 | 0.160 | 0.268 | 0.492 |

Measured at the jobs' budget (R = c*²L*″/2c*²): 0.142 (12 Å), 0.161 (6 Å), 0.234 (4.5 Å, job 14's construction),
0.292 (4.5 Å, job 15's).

### 3.2 Two references per reach

c_pred from the networks trained at 1.0 and 1.1, in c and in s = c² (the Newton step taken in s, then the root); B as
in §2.4; c_fix the pair's fixed point.

| reach | λ/σ²max | c_pred (c) | c_pred (s) | B | c_fix |
|---|---|---|---|---|---|
| 12 Å | 0 | 0.927, 1.022 | 0.924, 1.019 | 0.06 | none |
| 12 Å | 10⁻¹¹ | 0.938, 1.031 | 0.936, 1.029 | −0.06, −0.08 | none |
| 12 Å | 10⁻⁷ | 0.996, 1.078 | 0.996, 1.078 | 0.09, 0.16 | 0.957 |
| 6 Å | 0 | 0.919, 0.940 | 0.915, 0.926 | 0.85, 0.88 | 0.900 |
| 6 Å | 10⁻¹¹ | 0.939, 0.950 | 0.937, 0.938 | 0.70, 0.86 | 0.909 |
| 6 Å | 10⁻⁹ | 1.001, 0.992 | 1.001, 0.986 | 0.71, 1.16 | 1.002 |
| 6 Å | 10⁻⁷ | 1.009, 1.055 | 1.009, 1.054 | 0.35, 0.62 | 1.026 |
| 6 Å | 10⁻⁵ | 1.002, 1.089 | 1.002, 1.089 | 0.06, 0.17 | 1.036 |
| 4.5 Å | 0 | 0.936, 0.952 | 0.934, 0.941 | 0.93, 0.94 | 0.929 |
| 4.5 Å | 10⁻¹¹ | 0.940, 0.955 | 0.938, 0.944 | 0.90, 0.93 | 0.931 |
| 4.5 Å | 10⁻⁹ | 0.963, 0.976 | 0.962, 0.968 | 0.76, 0.88 | 0.950 |
| 4.5 Å | 10⁻⁷ | 0.993, 1.024 | 0.993, 1.021 | 0.48, 0.70 | 0.985 |
| 4.5 Å | 10⁻⁵ | 0.997, 1.087 | 0.997, 1.087 | 0.11, 0.11 | 0.972 |

- At 6 Å and 4.5 Å the pair's agreed scale rises with λ: 0.90 → 1.04 and 0.93 → 0.985. Less absorbed, higher scale.
- For comparison only (these runs have a charge head, a different model): job 14's learned charges at 4.5 Å ended at
  0.969–0.987, and job 15 B's at 6 Å at 0.912–0.952.

### 3.3 Convergence with Krylov depth (λ = 0)

| network | η_k from k = 25 to the last | slope of η in k |
|---|---|---|
| r12_q100 / q110 | 0.0146 → 0.0040, 0.0119 → 0.0039 | −0.39, −0.37 |
| r6_q100 / q110 | 0.0148 → 0.0054, 0.0123 → 0.0054 | −0.24, −0.19 |
| r45_q100 / q110 (kmax 800) | 0.0190 → 0.0099, 0.0160 → 0.0099 | −0.10, −0.10 |
| D′ | — | −0.43 |

### 3.4 The split, far part alone

| reach (edge) | far part's share of |b|² | η of the far part | far alone, λ ≤ 10⁻¹¹ | R_far against R_near at 10⁻¹¹ |
|---|---|---|---|---|
| 12 Å (4.8 Å) | 0.06 % | 0.07–0.09 | 0.82–0.87 | 2.8–2.9 against 7.8–9.8 |
| 6 Å (2.4 Å) | 3.8 % | 0.027–0.033 | 0.91–0.94 | 22–23 against 0.7 |
| 4.5 Å (1.8 Å) | 17.6 % | 0.025–0.027 | 0.935–0.952 | 71–84 against 0.2 |

The near part alone swings from −0.25 to 1.22 at 4.5 Å and 6 Å: it is almost wholly absorbed (R_near below 1), so its
preferred scale is a ratio of two small numbers. That is why P3's near side did not survive kmax 800, and it is not
evidence against the picture of §2.5.

## 4. A check without a network

### 4.1 What is computed (`scripts/bias_anchors.py`)

- **Frames:** 48 TIP4P-Ew frames of 64 molecules (OpenMM, seed 903, 2 ps apart after 40 ps), the cell of E4's
  training cells. A deviation from E4's MB-pol frames, as in check (a).
- **The truth's side, t:** MB-pol's electrostatics alone (permanent plus induced), from MBX with its polynomials and
  dispersion switched off; energies and analytic forces. This is the student whose E₀ has learned the truth's
  short-range part exactly: an idealisation.
- **The student's side, e:** the O/H band at c = 1, and the same band at edges 4.8, 2.4, 1.8 and 1.2 Å.
- **The metric:** the jobs' loss (per-atom energies at weight 100, each molecule's net force and torque at weight 1),
  the gauge projected out.
- **Readings:** one scale for the whole band; one scale per wavevector band, fitted jointly; two scales split at one
  edge; and the same after absorbing every intermolecular pair potential inside r_c = 3, 4.5 and 6 Å (a local
  two-body model). Errors by a bootstrap over frames.

### 4.2 Expected (written before the computation ran)

| | reading | expected | if not |
|---|---|---|---|
| **A1** | the lowest band's scale (beyond 4.8 Å), fitted jointly | 0.835 ± 0.055: within [0.78, 0.89] | the far-field theory is wrong at the cell's longest wavelength, whatever the networks' Jacobians showed |
| **A2** | the scales by band, from low to high wavevector | increasing; the highest band at or above 1.05 | the preferred scale is not ordered by wavevector, and §2.5 falls |
| **A3** | one scale for the whole band | at or above 1.05 | the measured minima (1.05–1.12) lie above "nothing absorbed": absorption would have to raise the scale, against §2.5 |
| **A4** | two scales split at 2.4 Å and at 1.8 Å: the far one | within [0.86, 0.99] and [0.88, 1.00] (the stacked computation's joint far values ± 0.05) | the far field without a network is not what the networks' Jacobians see |
| **A5** | pair models of range 3, 4.5, 6 Å: the one scale left | falls as r_c grows; at 6 Å within [0.78, 0.95] | absorbing locally does not move the scale toward the far field |
| **A6** | pair models: η′ | at least 0.15 at 4.5 Å and 0.076 at 6 Å (the networks' at λ → 0), and smaller at 6 Å than at 4.5 Å | the networks absorb less than a two-body model can: under-trained or under-resolved |

A1–A3 are the picture's core. A4–A6 tie it to the networks.

### 4.3 Read (48 frames, seed 903; `results/bias_anchors/anchors_s903.json`)

**The gauge, measured:** 99.53 % of |e|² is the constant. The gauge apart, the band's derivative is 14.8 % energies'
fluctuation, 20.8 % net forces and 64.4 % torques. So §2.1's η′, which left the energies' fluctuation out of the
denominator, is about 8 % too high if E4's frames split as these do: 13–27 % at the jobs' budget, not 14–29 %.

| | expected | read | verdict |
|---|---|---|---|
| **A1** the lowest band's scale | [0.78, 0.89] | 1.21 ± 0.15 (after pairs inside 4.5 and 6 Å are absorbed: 0.97 ± 0.17 and 1.11 ± 0.17) | **fails** |
| **A2** the scales by band | increasing; the highest at or above 1.05 | 1.21 ± 0.15, 0.94 ± 0.05, 1.19 ± 0.02, 1.92 ± 0.01 | **fails**: the lowest is not below the second; the upper three are in order |
| **A3** one scale for the whole band | at or above 1.05 | 1.488 ± 0.006 (forces alone 1.459) | **holds** |
| **A4** the far scale of a two-way split at 2.4 and 1.8 Å | [0.86, 0.99] and [0.88, 1.00] | 0.17 ± 0.22 and 0.78 ± 0.02 | **fails** |
| **A5** pair models of range 3, 4.5, 6 Å: the scale left | falling; at 6 Å within [0.78, 0.95] | 1.055 ± 0.010, 1.117 ± 0.017, 1.079 ± 0.031 | **fails** |
| **A6** pair models: η′ | at least 0.15 and 0.076; smaller at 6 Å | 0.343 ± 0.006, 0.157 ± 0.003, 0.086 ± 0.003 | **holds** |

Two of six hold. The pair basis is converged: Gaussians every 0.15 Å give the same η′ and scales to 0.002.

**What failed.** §2.5's picture, in its numbers:

- The far field does not show 0.835 without a network in this cell (A1). At the cell's longest wavelengths
  MB-pol's electrostatics ask about 1.0–1.2 of the band, weakly determined.
- Absorbing locally does not carry the scale toward the far-field value (A5). It stops near 1.1.
- The two-way splits are unusable without absorption (A4): the near part's one scale is dragged to 1.5–1.6 by the
  contact region, and the far coefficient compensates.
- §2.5's "the far-field theory is right about the far field" stands only for what the 12 Å networks leave
  unabsorbed (0.81–0.88). It is not confirmed by the truth's electrostatics alone.

**What the read shows instead** (noticed after the read; none of it was expected in §4.2):

- **Nothing absorbed, the scale is the liquid's mean dipole.** 1.488 ± 0.006, against MB-pol's mean molecular dipole
  in the liquid over the monomer's, 1.478 (check (a) §4). Fixed charges that must carry all of MB-pol's
  electrostatics take the dressed dipole.
- **A pair model's η′ is nearly the trained networks'.** Like for like (the networks' η′ of §3.1 times 0.923):

  | range | pair model, no network | linear computation at the trained network, λ → 0 | measured at the jobs' budget |
  |---|---|---|---|
  | 4.5 Å | 0.157 ± 0.003 | 0.139 | 0.22 (0.27 on job 15's profile) |
  | 6 Å | 0.086 ± 0.003 | 0.071 | 0.15 |

  The network at its linearised optimum absorbs 11–17 % more than a two-body model of the same range can. At the
  jobs' budget it had absorbed less than the two-body model.
- **The scale a pair model leaves is where the measured minima are.**

  | range | pair model, no network | measured pinned minimum | linear computation, λ → 0 |
  |---|---|---|---|
  | 4.5 Å | 1.117 ± 0.017 | 1.123 (job 15, nine pins); 1.006 (job 14, four pins); 1.03–1.11 by other curves | 0.940, 0.955 |
  | 6 Å | 1.079 ± 0.031 | 1.054 (1.12 as a parabola in c²) | 0.939, 0.950 |

  I expected 0.78–0.95 here (A5), so this agreement was not sought. It is still after the fact, on TIP4P-Ew frames,
  and on two reaches.
- **The number has a name.** The electronic-continuum correction (Leontyev and Stuchebrukhov) scales the liquid's
  dipole by 1/√ε∞: 1.478/√1.681 = 1.14 for MB-pol. Check (a) scaled the Born charge instead (1.086/√1.681 = 0.835).
  The Born charge is the right dipole for the response to moving a molecule at k → 0. The dressed dipole is the
  right one for the forces between polarised molecules beyond a cutoff, which is what a short-range model leaves to
  the band.

### 4.4 Follow-ups (expectations written before they ran)

| | computation | expected | if not |
|---|---|---|---|
| **A7** | the same on a second set of 48 frames (seed 904) | after pair absorption, each scale within 0.05 of seed 903's and each η′ within 0.015; the whole band's scale within 0.03 | the bootstrap understates the error and §4.3's agreement is weaker than it looks |
| **A8** | ranges from 3 to 6 Å every 0.5 Å (seed 903) | η′ falls at every step; the scale stays within [1.02, 1.15], with no drift toward 0.84 | the three ranges of §4.3 misled |
| **A9** | the whole of MB-pol as the truth (its polynomials and dispersion included), so that the pair model is all the short-range model there is | the scale left differs from the electrostatics-only one by more than 0.10 at two of the three ranges at least | the scale is robust to short-range misfit, and the stacked computation's common offset (0.94–0.96 from every network) needs another explanation than the unfitted short-range part of its residual |

### 4.5 Read of the follow-ups

| | expected | read | verdict |
|---|---|---|---|
| **A7** a second seed | scales within 0.05, η′ within 0.015, the whole band within 0.03 | scales 1.054, 1.121, 1.093 against 1.055, 1.117, 1.079; η′ 0.332, 0.155, 0.083 against 0.343, 0.157, 0.086; the whole band 1.492 against 1.488 | **holds** |
| **A8** ranges every 0.5 Å | η′ falling; the scale within [1.02, 1.15] | η′ 0.343, 0.264, 0.200, 0.157, 0.129, 0.104, 0.086; scales 1.055, 1.071, 1.122, 1.117, 1.115, 1.105, 1.079 | **holds** |
| **A9** the whole of MB-pol as the truth | the scale moves by more than 0.10 at two ranges of three | 1.078, 1.044, 1.109, 1.103, 1.098, 1.087, 1.058: within 0.027 of the electrostatics-only scales at all seven ranges | **fails** |

- **The second seed reproduces every number,** the bands included (1.25, 0.93, 1.22, 1.89 against 1.21, 0.94, 1.19,
  1.92). The lowest band is about 1.2 ± 0.1 over both seeds: not 0.835.
- **A9's failure is informative.** With nothing absorbed, the whole of MB-pol asks 0.80 of the band, because its
  short-range repulsion is correlated with the band. Once pair potentials are absorbed, the scale is 1.04–1.11
  whatever the truth's many-body short-range terms do: they are not correlated with the band's far field.
  - So the scale needs no decomposition of the truth: labels, the band and a pair basis are enough. That holds for
    DFT labels as it does for MB-pol's.
  - And the stacked computation's common offset (0.94–0.96 from every network) is not explained by unfitted
    short-range terms at the level of a pair model. I had offered that explanation; it is withdrawn.

### 4.6 One more (expectation written before it ran)

Does a many-body short-range model lower the scale toward the networks' 0.94–0.95? The pair model is extended with a
local three-body basis (`three_body_columns`): around each atom, every product of two neighbour sums, radial and
angular (l = 1), Gaussians every 0.5 Å inside r_c. Still linear, still without a network.

| | expected | if not |
|---|---|---|
| **A10** | at 4.5 and 6 Å, η′ falls by at least 5 % of the pair model's value, and the scale stays within [1.03, 1.15] (both truths) | a scale below 1.0 would mean more absorption does lower it, and the networks' 0.94–0.95 may be where a fully trained network ends; then the pair model describes only under-trained students |

Chance absorption by K columns in N rows removes about K/2N of any vector's amplitude (1–2 % here); A10's 5 % is
beyond that.

### 4.7 Read of A10

*(to be filled)*

## 5. What this changes, and what it does not

*(to be filled after §4.7)*
