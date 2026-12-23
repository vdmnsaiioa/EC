# The bias theory, audited: where it can be improved

*23 Dec 2026, Claude's, for Vadic ("see if there are places where our theory can be improved"). Exploratory throughout:
written after the stacked computation's readings (`bias-stacked-registration.md` §6) and before any result of option 2
(`bias-continuation-registration.md`; none is on GitHub at 80d0734). No registered band, construction or gate changes.
§4's expectations were committed before their computations ran: A1–A6 at 15:28 CET, A7–A9 at 15:44, A10 at 16:03
(the commits' author dates). Code: `scripts/bias_anchors.py`, `tests/test_bias_anchors.py`, `run_bias_anchors.sh`;
the numbers of §3 are read from `results/bias_stacked/*.json`, those of §4 from `results/bias_anchors/*.json`.*

## 0. In short

*Read since (§7, 24 Dec): on E4's own frames the ladder keeps its order at 4.5 Å but sits about 0.1 lower. Its pair rung
is at 1.01, so point 2's electronic-continuum reading (1.14) and point 3's match with the measured minima do not carry
over.*

**Three changes to the theory matter most.**

1. **η was measured against a constant the network absorbs for free** (§2.1). With that constant out, the network
   leaves 13–27 % of the band's dependence on the scale unabsorbed at the jobs' budget, not 1–2 %. Call it η′.
2. **The bulk has not one preferred scale but a ladder of them** (§4). The rung is set by how much of the many-body
   electrostatics the short-range model has absorbed. Without any network (labels, the band, and a linear local
   basis inside 4.5 Å):

   | the short-range model absorbs | η′ | the scale left for the band | it is |
   |---|---|---|---|
   | nothing | 1 | 1.49 | the liquid's mean dipole over the monomer's (1.478) |
   | pair potentials | 0.16 | 1.12 | the electronic-continuum value, 1.478/√ε∞ = 1.14 |
   | and three-body terms, radial | 0.10 | 0.93–0.97 | |
   | and three-body terms with angles | 0.09 | 0.79–0.86 | at check (a)'s far-field value, 0.835 |

3. **The training budget decides the rung** (§2.3, §5.1). The jobs' pinned minima (1.05–1.12) sit at the pair rung.
   The stacked computation's 0.94–0.95 sits between the pair and three-body rungs, in η′ as in scale.

**The ledger.** I wrote ten expectations before computing (A1–A10). Four held and six failed. The ladder is what the
computations showed, not what I predicted: it is after the fact, on TIP4P-Ew frames, and needs a test of its own
before it carries a claim (§5.5).

**Nothing registered changes.** The failures of check (a), P1 and P2 stand, and so does option 2's stop rule (§5.4).

## 1. The theory as it stands, and what has been tested

A student is a short-range network E₀(θ) plus a band of O/H charges at c times MB-pol's dipole. Its objective is a
sum of squares, L = |r(θ, c)|². With b = ∂r/∂c and J = ∂r/∂θ at a trained network:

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

*(Added after §4: the gauge is 99.53 % of |e|² on §4's frames, and the energies' fluctuation is 15–17 % of the rest,
so the η′ below are about 8 % too high. §0 and §4.3 carry the corrected values.)*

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

*(Added after §4: this section's numbers did not survive. Without a network the far field does not show 0.835 in
this cell, and absorbing by range does not lower the scale. What lowers it is the body order of what is absorbed
(§4.7). The section is left as written.)*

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

  The network at its linearised optimum leaves 11–17 % less than a two-body model of the same range. At the jobs'
  budget it had left more than the two-body model.
- **The scale a pair model leaves is where the measured minima are.**

  | range | pair model, no network | measured pinned minimum | linear computation, λ → 0 |
  |---|---|---|---|
  | 4.5 Å | 1.117 ± 0.017 | 1.123 (job 15, nine pins); 1.006 (job 14, four pins); 1.03–1.11 by other curves | 0.940, 0.955 |
  | 6 Å | 1.079 ± 0.031 | 1.054 (1.12 as a parabola in c²) | 0.939, 0.950 |

  I expected 0.78–0.95 here (A5), so this agreement was not sought. It is still after the fact, on TIP4P-Ew frames,
  and on two reaches.
- **The number has a name.** The electronic-continuum correction (Leontyev and Stuchebrukhov, Phys. Chem. Chem.
  Phys. 13 (2011); arXiv:1505.04576: "q_i^eff = q_i / sqrt(eps_el)", and for water a liquid dipole of about 3 D over
  √1.78 gives the 2.3 D of TIP3P and SPC/E) scales the liquid's dipole by 1/√ε∞: 1.478/√1.681 = 1.14 for MB-pol.
  Check (a) scaled the Born charge instead (1.086/√1.681 = 0.835).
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
  - So the scale needs no decomposition of the truth: labels, the band and a pair basis are enough. The same
    computation can be run on DFT labels.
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

### 4.7 Read of A10 (both seeds; `anchors_s90{3,4}_three_body.json`)

| absorbed inside r_c | 4.5 Å: η′ | scale, seeds 903 / 904 | the whole of MB-pol as the truth (903) | 6 Å: η′ | scale, seeds 903 / 904 | the whole of MB-pol (903) |
|---|---|---|---|---|---|---|
| pair potentials | 0.157 / 0.155 | 1.117 / 1.121 | 1.103 | 0.086 / 0.083 | 1.079 / 1.093 | 1.058 |
| and three-body, radial | 0.097 / 0.095 | 0.968 / 0.934 | 0.989 | 0.029 / 0.028 | 0.940 / 0.973 | 0.881 |
| and three-body with angles | 0.092 / 0.089 | 0.846 / 0.791 | 0.857 | 0.026 / 0.025 | 0.905 / 0.951 | 0.904 |
| control: the three-body columns with their frames permuted (904) | 0.152 | 1.116 | | 0.080 | 1.087 | |

(bootstrap errors: 0.014–0.039 on the scales at 4.5 Å, 0.03–0.10 at 6 Å, where little of the band is left)

**A10 fails.** I expected the scale to stay within [1.03, 1.15]. It falls below 1.0 at both ranges, on both seeds and
both truths.

- **The control holds.** The same number of columns, with their frames permuted, leaves the pair model's numbers
  where they were. The fall is what the three-body terms know about each frame, not their number.
- **The basis is converged in its radial part:** Gaussians every 0.4 Å give 0.974 and 0.861 at 4.5 Å, against 0.968
  and 0.846 every 0.5 Å. Terms beyond l = 1 and four-body terms were not tried.
- **Why three-body terms matter.** A term centred on atom i couples two of its neighbours, which can be up to 2 r_c
  apart. So an atom-centred many-body model reaches past its pair cutoff: 9 Å of a 12.4 Å cell at r_c = 4.5 Å, the
  whole cell at 6 Å. That is why η′ falls to 0.03 at 6 Å.
- **This basis is the leading many-body term of our own E₀.** One PaiNN-style block sums scalar, vector and rank-2
  messages over neighbours and passes them through a nonlinear read-out. Its second-order expansion contains these
  products, and an l = 2 product this basis lacks.
- **The lever is body order, not range.** Pair potentials give 1.06–1.12 at every range from 3 to 6 Å (A8), while η′
  falls fourfold. Three-body terms move the scale by 0.1–0.3 at one range.

## 5. What this changes, and what it does not

### 5.1 The picture now

Everything measured so far, placed by how much the short-range model had absorbed (4.5 Å unless said; η′ like for
like, the networks' values of §3.1 times 0.92):

| | η′ | scale | source |
|---|---|---|---|
| nothing absorbed | 1 | 1.49 | §4.3 |
| the jobs' pinned profiles, at their budget | 0.15–0.27 by construction | 1.05–1.2 (flat bottom; 1.123 on job 15's construction) | jobs 14–15 |
| a pair model | 0.16 | 1.12 | §4.3, §4.5 |
| job 14's learned charges (with a charge head: another model) | — | 0.97–0.99 | job 14 |
| the trained network at its linearised optimum | 0.14 | 0.94–0.95 | the stacked computation, λ → 0 |
| pairs and three-body, radial | 0.10 | 0.93–0.97 | §4.7 |
| pairs and three-body with angles | 0.09 | 0.79–0.86 | §4.7 |
| the 12 Å networks' far part alone | — | 0.81–0.88 | the stacked computation's split |
| check (a): Born charge over √ε∞ | — | 0.835 | `bias-check-a.md` |

- **One ordering fits all of it:** the more the short-range model has absorbed, the lower the scale the band is left
  with.
- **The two classical numbers are two of its rungs.** The electronic-continuum value (the dressed dipole, screened
  once) is the pair rung. The Born-charge value (the response to moving a molecule) is among the low rungs.
- **Where the low rungs end is open.** In a 12.4 Å cell a many-body model of 4.5 Å already reaches most of the cell,
  so there is little left to identify, and the scale of what is left need not settle at 0.835. Job 15's MACE-LES
  (two layers of 6 Å, higher body order, atomic forces) ended at 0.59–0.61: lower still, in the ladder's direction,
  and not explained here.

### 5.2 The registered failures, re-read (they stand)

- **Check (a)** asked the bottom of the ladder to be the students' scale. The students were near the pair rung.
  The right anchor for a short-range model that absorbs pair terms is the dressed dipole over √ε∞, 1.14. That lies
  0.01 above check (a)'s registered pass band [1.006, 1.13]: it would have read "near".
- **P1 and P2.** The stacked computation describes the network at its linearised optimum: more absorbed than the
  jobs' networks were (η′ 0.14 against 0.15–0.27), and lower on the ladder (0.94–0.95 against 1.05–1.2). Both of its
  numbers lie between the pair rung and the three-body rung. So it may have been right about a converged network and
  wrong only as a prediction of profiles measured at the jobs' budget. That is H_stop of the continuation's
  registration, which arms C and F test.
- **A caution.** This is the fourth account of the same six numbers, after the far field, the near/far compromise and
  the budget filter. It is the first that was computed blind, against what I expected, and replicated. It is still
  an account made after the numbers.

### 5.3 For the mechanism paper

- **Replace η by η′,** and quote it with the budget: 13–27 % at the jobs' budget, 5–14 % at the linearised optimum,
  and falling slowly with training (η ∝ k^−0.1 to k^−0.4).
- **A bound that needs no network.** A pair model's η′ is 0.157 at 4.5 Å and 0.086 at 6 Å; the trained networks
  leave 11–17 % less (0.139, 0.071). It takes minutes on one core.
- **The ladder as the central result.** "The same data teach different electrostatic scales to models that absorb
  different amounts of the many-body electrostatics." It ties the electronic-continuum correction and the Born-charge
  relation of the LES papers to one mechanism.
  - Both ends are known. Kim and Cheng (arXiv:2512.18029) define the Born charge from the latent charges with a
    factor √ε∞; Stärk et al. (Phys. Chem. Chem. Phys. 2026, d6cp00911e) fit that factor, g = 1.974 for bulk and
    clusters together, and find one global factor breaks down in clusters.
  - In those two papers and in Cheng's LES paper (arXiv:2408.15165) I found no mention of the electronic-continuum
    correction, and no statement that the learned charge depends on what the short-range model absorbs. The pages
    were read in part; a full prior-art search for this has not been done.
- **What the ladder says about that factor.** With MB-pol's rotational Born charge at 1.086 (check (a)), the ratio g
  of Born charge to learned charge is 1.086/c:

  | rung | c | g |
  |---|---|---|
  | nothing absorbed | 1.49 | 0.73 |
  | pairs (the jobs' pinned minima are here) | 1.12 | 0.97 |
  | three-body, radial (the stacked computation's networks are here) | 0.93–0.97 | 1.12–1.17 |
  | three-body with angles | 0.79–0.86 | 1.26–1.37 |
  | g = √ε∞ exactly | 0.835 | 1.30 |

  So "Born charge = √ε∞ × learned charge" holds on one rung only. A model at the pair rung has g ≈ 1: its charges
  are already the Born charges. That is a prediction for the headline plan's E4 (MACE-LES's Born-charge slope).
- **Our architecture in this language:** with the response in the band, the band is the truth's electrostatics,
  and every rung reads 1. The ladder collapses. That is a statement about the model class, true by construction; it
  does not need D′'s P4.
- **Retire** "√ε∞ as the bulk's special case" (headline plan §2, G1) in favour of the two anchors.

### 5.4 For the predictive line

- **The stop rule stands as registered.** If none of B2, BF and B3 holds, the prediction of a trained scale from one
  trained network's Jacobian is dropped, with no new λ rule, construction, reference, reach, seed, gate or
  continuation.
- **What I now expect of option 2** (a forecast; the registered predictions of 23 Dec are unchanged):
  - BF is more likely to hold than I registered. The stacked computation's 0.94–0.955 is where the ladder puts a
    converged network, and job 15's species-only scales moved 0.02–0.06 per 250 steps.
  - B1 and B2 will likely fail on rate: the from-scratch profile moves down, but not by 0.03 in 2000 steps.
- **The surrogate is a different predictor, not a rescue of that one.** It uses no trained network. For students
  whose short-range model is linear in its parameters (pair potentials, cluster expansions) it is exact, and the
  scale and η′ follow from the labels in minutes. For deep networks it gives the rungs; the budget picks one.
  Whether to build a predictive claim on it is a new decision, with a new registration, and it is Vadic's.

### 5.5 What would test the ladder

| | test | cost | what it decides |
|---|---|---|---|
| 1 | option 2 as registered, read beside §6's directions | running | whether training moves the students down the ladder |
| 2 | **A11:** the surrogate on E4's own training frames with E4's labels (`run_bias_anchors.sh`; no MBX needed). Expected, written now: at 4.5 Å the pair rung within 1.05–1.15 with η′ within 0.14–0.18; the radial rung within 0.90–1.02; the rung with angles within 0.76–0.90; at 6 Å the pair rung within 1.01–1.11 | under an hour on 8 cores on Niflheim | removes the TIP4P-Ew deviation; the rungs on the students' own data |
| 3 | the rungs for E1's synthetic truths before any training: at λ = 0 every rung must read 1.00, and the ladder must open with λ | CPU, once E1's labeller exists | a dose-response prediction, registered before the students are trained |
| 4 | body order in a mainstream model: MACE-LES at correlation order 1 against 3 on the same data | a few GPU days | the ladder's central statement on an architecture that is not ours |
| 5 | l = 2 and four-body terms; a 256-molecule cell | CPU hours | where the low rungs end, and the cell's part in it |

### 5.6 What is not explained

- **The two-layer students.** Their two references do not see each other (§2.4). The surrogate has no two-layer rung.
- **D′'s 0.959** (§2.7).
- **MACE-LES's 0.59–0.61** (§5.1).
- **The lowest band's 1.2 ± 0.1** without a network (§4.3), against 0.81–0.88 through the 12 Å networks.
- **The pinned profile's shape** at 4.5 Å: flat to 1.2, steep beyond. A linear model's profile is a parabola in c².

## 6. Stated before option 2's results (not gates; nothing registered changes)

*Written 23 Dec, about 17:15 CET; GitHub's head was 80d0734, with no result of option 2.*

If the students move down the ladder as they train:

| arm | direction | fails if |
|---|---|---|
| C | the six-pin minimum does not rise, and the curvature does not grow | c*_C(3000) > c*_C(1000) + 0.01, or L″_C(3000) > L″_C(1000) |
| F | both released scales end below their starts, and closer to each other | either ends above its start, or their gap exceeds 0.10 |
| W | the warm-started minimum lies below the from-scratch one | c*_W(3000) ≥ c*_C(3000) |
| L | the linearised optimum does not move with 2000 more steps | the Gauss–Newton c_pred at 3000 steps differs from its 1000-step value by more than 0.03 at either reference |

If two or more of the four fail, the students are not on the ladder, whatever the surrogate shows.

## 7. Read afterwards: the surrogate on E4's frames, and option 2 (recorded 24 Dec)

*Exploratory. §§0–6 stand as written, apart from the dated pointer in §0.*

**A11, the surrogate on E4's own training cells** (180 cells of 64 molecules, MB-pol labels; job 11572939, GitHub
080649c; `results/bias_anchors/anchors_e4_train.*`), against §5.5's expectations:

| | expected | read | |
|---|---|---|---|
| 4.5 Å, pairs | 1.05–1.15, η′ 0.14–0.18 | 1.006 ± 0.010, η′ 0.182 | outside, both |
| 4.5 Å, and three-body, radial | 0.90–1.02 | 0.914 ± 0.011 | inside |
| 4.5 Å, and three-body with angles | 0.76–0.90 | 0.821 ± 0.010 | inside |
| 4.5 Å, control with shuffled three-body columns | — | 1.008 | as the pairs |
| 6 Å, pairs | 1.01–1.11 | 0.909 ± 0.017 | outside |
| 6 Å, radial; with angles | — | 0.799 ± 0.050; 0.880 ± 0.037 | not in order |
| nothing absorbed | — | 0.874 ± 0.005 | 1.49 on TIP4P-Ew frames |

- **What survives:** at 4.5 Å, absorbing more many-body structure lowers the scale left for the charges, and the
  shuffled control shows that it is the structure and not the number of columns.
- **What does not:**
  - The top of the ladder. Before anything is absorbed the scale is already 0.87, not the dipole ratio 1.49.
  - The identification of the pair rung with 1.478/√ε∞ = 1.14. It was a coincidence of the TIP4P-Ew frames.
  - The match between the pair rung and the measured minima. The rung is 1.01; the minima on the same data are 1.12 at
    1000 steps and 1.14 at 3000.
- So the ladder describes a linear local basis. It does not explain where the trained networks' minima sit.

**§6's directions, against option 2** (`bias-continuation-registration.md` §7):

| arm | read | |
|---|---|---|
| C | c*_C rose by 0.024 (limit 0.01); the curvature fell | fails |
| F | 1.00 → 0.984 and 1.10 → 0.995, 0.011 apart | holds |
| W | 1.010 against 1.142 | holds |
| L | GN moved by 0.002 and 0.000 | holds |

One of four fails. §6's bar for dropping the picture was two. With A11, I would not put the ladder in a paper as an
explanation of the jobs' minima.

## Sources

- I. Leontyev and A. Stuchebrukhov, "Accounting for electronic polarization in non-polarizable force fields":
  https://arxiv.org/pdf/1505.04576
- D. Kim and B. Cheng, "Long-range electrostatics for machine learning interatomic potentials is easier than we
  thought": https://arxiv.org/html/2512.18029v1
- P. Stärk et al., "Simultaneous learning of static and dynamic charges", Phys. Chem. Chem. Phys. (2026):
  https://pubs.rsc.org/en/content/articlepdf/2026/cp/d6cp00911e
- B. Cheng, "Latent Ewald summation for machine learning of long-range interactions":
  https://arxiv.org/html/2408.15165v1
