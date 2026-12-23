# The bias theory's linear computation on jobs 10–14's students — registration

*Registered 22 Dec 2026 by Claude for Vadic, before `scripts/bias_stacked.py` has run on any trained network. It follows
check (a) (`notes/bias-check-a.md`), which failed: the long-wavelength form of the theory gives a bulk scale of 0.84,
and training found 1.0–1.13. As registered there, the bulk scale must now come from the linear computation with the
trained network's own Jacobian. The reader (`bias_stacked.py read`) applies §3's bands; nothing in §§2–3 changes after
a result exists.*

## 1. What is computed

The students are jobs 7–14's: E₀ (a short-range network, parameters θ) around O/H charges pinned at c times MB-pol's
dipole, trained on MB-pol's 64-molecule cells (energies and each molecule's net force and torque). Their training
objective is a sum of squares, L = |r(θ, c)|². At a trained θ the script computes:

- **b = ∂r/∂c** at fixed θ, and the walls, ∂²L/∂c² at fixed θ;
- **the profiled curvature κ = 2R**, with R = λ bᵀ(JJᵀ + λ)⁻¹b and J = ∂r/∂θ. R is the part of b the network cannot
  absorb: the stacked projection, with every environment of the training set sharing one network. It comes from a
  Golub–Kahan bidiagonalisation with full reorthogonalisation; λ is on a grid relative to σ_max(J)².
- **The Newton step c_pred = c − eᵀr / R,** with e = λ(JJᵀ + λ)⁻¹b. This is the linearised profile's minimum, from one
  trained network.
- **The split.** The band's kernel erf(r/l₁)/r is split at L_s into a far part erf(r/L_s)/r (the same band at edge L_s)
  and a near part. A second bidiagonalisation from b_far gives the 2 × 2 profile in (c_near, c_far): each part's
  preferred scale when both may move.

**The primary λ** is the smallest on the grid whose R moved by less than 1 % over the last 100 iterations. If none
did by kmax = 400, the task is rerun once at kmax = 800 before anything is read.

## 2. The runs

Seed 0 (the screening rule), `run_bias_stacked.sh`, one GPU task each:

| tag | reach | config | rung (reference c) | L_s |
| --- | --- | --- | --- | --- |
| r12_q110 | 12 Å (two layers of 6 Å) | e4_job10 | M_1q110 (1.10) | 4.8 Å |
| r12_q100 | 12 Å | e4_job11 | M_1q100 (1.00) | 4.8 Å |
| r6_q110 | 6 Å (one layer) | e4_job14_r6 | M_1q110 | 2.4 Å |
| r6_q100 | 6 Å | e4_job14_r6 | M_1q100 | 2.4 Å |
| r45_q110 | 4.5 Å (one layer) | e4_job14_r45 | M_1q110 | 1.8 Å |
| r45_q100 | 4.5 Å | e4_job14_r45 | M_1q100 | 1.8 Å |

L_s = reach / 2.5, so the far kernel's short remainder has decayed by the reach.

## 3. Predictions and bands

The measured profiles (jobs 11 and 14, registered constructions):

| reach | c* | c*² L*″ |
| --- | --- | --- |
| 12 Å | 1.070 | 142.8 |
| 6 Å | 1.054 | 173.8 |
| 4.5 Å | 1.006 | 304.0 |

- **P0, consistency (not the theory).** |r|² reproduces the run's training objective to 1e-8 (the script stops
  otherwise). The walls in s-units, c² ∂²L/∂c², are within 2 % of job 13's 1.087 × 10⁶ c⁴. If P0 fails, nothing
  else is read: the computation is not the jobs' objective.
- **P1, the linear profile's curvature.** At the primary λ, κ lies within a factor 2 of the measured L*″ =
  (c*² L*″) / c*², at every reach and reference.
- **P2, the Newton step.** At the primary λ, c_pred lies within ±0.05 of the reach's c*, from both references.
- **P3, the compromise between distances** (check (a)'s exploratory hypothesis, now tested). In the joint 2 × 2
  profile at the primary λ:
  - **P3a:** the far part prefers a scale below the reach's c*, and the near part one above it, at every reach and
    reference.
  - **P3b:** the far part's preferred scale lies in [0.74, 0.94], check (a)'s long-wavelength 0.84 ± 0.10.

**What each outcome means:**

- **P1 and P2 hold:** one trained network and the linear theory reproduce a profile that took a scan of retrained
  networks. The stacked computation can then make E1's predictions.
- **P1 holds and P2 fails:** the curvature is right and the slope is not. Either θ is not at its optimum (the
  envelope's and the projected slopes then differ; both are recorded) or the profile is not quadratic over the step.
- **P3a holds:** the bulk scale is a compromise between a near field that wants larger charges and a far field that
  wants screened ones. P3b says whether the far part is the long-wavelength theory's.
- **P3a fails:** the compromise hypothesis is wrong, and the bulk scale's origin is elsewhere.

## 4. Cost

From jobs 10–14's polishing times, an iteration (a JVP and a VJP over the 180 training cells) costs about 3 s at 4.5 Å,
10 s at 6 Å and 14 s at 12 Å on an RTX 3090. Two bidiagonalisations of at most 400 iterations: about 0.5, 2 and 3.5 h
a task, so 10–12 GPU-hours for the six. A CPU would take 20–50 times as long, so this is GPU work.

## 5. Addendum 1 (22 Dec 2026, before any run): our architecture, E4's own model

- **The run** (`run_bias_stacked.sh` task 6, tag dprime_r12):
  - `configs/e4_job11d.yaml`, M_16C2pm_us_d20 (D'): MB-pol's site model pinned (O, H, H, M), the read-out's response
    held from job 5, E₀ with its field term, the c₆ band at 2.0 Å;
  - `results/e4_job11/M_16C2pm_us_d20_seed0.params.pkl`, job 11's polish on job 7's settings: the same objective,
    training cells and reach (12 Å) as r12's O/H students. No split.
- **The scale:** every pinned site charge times c, with c₀ = 1 (MB-pol's own). It moves everything that reads those
  charges: the band, the response (the read-out reads their field), and E₀'s field term.
- **J is taken on the dagger** M_16pm_us_d20, the same model less its read-out. D''s response is a constant of every
  trained parameter (`model.response_constant`). The script checks the full model's JVP against the dagger's along one
  direction (to 1e-6) and stops otherwise. The read-out is held in training, so it is not in θ.
- **P4, the architecture's bias.** At the primary λ, c_pred within 1.00 ± 0.02: pass. Within ± 0.05: near. Otherwise:
  fail.
  - In the bias formula's terms: with the omitted physics included, d ≈ 0, so δc ≈ 0. Energies and forces should then
    prefer the monomer's own charges, where the O/H students at the same reach prefer 1.07.
  - A fail means our architecture also absorbs missing physics into its charge scale, and the claim that it is
    unbiased by construction does not hold.
- **Read beside, no band:** η against r12's students'.
- **Cost:** J on the dagger at about r12's cost an iteration; the full model only for r, b and one JVP. About 2–3
  GPU-hours.

## 6. The reading (23 Dec 2026)

`bias_stacked.py read` on the six registered tasks (commit ab17440; `results/bias_stacked/reading.txt`). The primary λ is
10⁻¹¹ σ_max² in all six: λ = 0 had not converged by k = 400. P0 holds in all six: the walls are 0.9987–0.9988 of job
13's law, and the objective is reproduced exactly.

| tag | η | P1: κ against the measured | P2: c_pred (c*) | P3: far, near |
| --- | --- | --- | --- | --- |
| r12_q100 | 0.0060 | 0.31, fails | 0.938 (1.070), fails | 0.835, 0.986: a fails, b holds |
| r12_q110 | 0.0051 | 0.28, fails | 1.031 (1.070), holds | 0.776, 1.174: a holds, b holds |
| r6_q100 | 0.0068 | 0.32, fails | 0.939 (1.054), fails | 0.908, 1.336: a holds, b holds |
| r6_q110 | 0.0061 | 0.32, fails | 0.950 (1.054), fails | 0.931, 1.264: a holds, b holds |
| r45_q100 | 0.0116 | 0.49, fails | 0.940 (1.006), fails | 0.934, 1.270: a holds, b holds |
| r45_q110 | 0.0115 | 0.57, holds | 0.955 (1.006), fails | 0.947, 1.508: a holds, b fails |

**What it says:**

- **P1 and P2 fail, five of six each.** The linear profile from one trained network is 2–3.5 times flatter than the
  measured one. Its minimum lies at 0.94–0.95 from five of the six references, 0.05–0.13 below the measured c*, and it
  moves with the reference (12 Å: 0.938 from 1.0, 1.031 from 1.1). The stacked linear computation does not predict the
  trained scale. By the stop rule proposed on 22 Dec (in conversation, not registered: P2 failing at two of the three
  reaches), the predictive headline is dead.
- **P3 holds five of six on each part.** The far part prefers 0.78–0.95 (check (a)'s long-wavelength 0.84), the near
  part 0.99–1.51. The compromise between distances is supported, but it is read through the same linear machinery
  that fails P1 and P2, so it is suggestive only.
- **η** at the primary λ is 0.5–1.2 %, the order of jobs 13–14's profiles (1.00–1.65 %).

**Exploratory, after the reading (not registered):**

- **The trained networks are not at their optimum in θ.** The envelope slopes 2bᵀr scatter from −27 to +150 and
  change sign between neighbouring references; the projected slopes are all positive (2.4 to 25). The small-λ linear
  profile describes a network trained to convergence around each reference. Jobs 11 and 14's profiles came from 1000
  L-BFGS steps with the objective still falling (job 14 §7). The likeliest reading: the learned scale depends on where
  training stops, which a theory of the data alone cannot predict.
- **At larger λ** (10⁻⁷ σ_max², standing in for less training) the curvature exceeds the measured one and c_pred moves
  to 0.99–1.08. Choosing λ now to match would be a forking path; it is not a reading.
- **Addendum 1's task 6 (E4's model) was proposed for holding,** since its P4 is read through the same machinery,
  whose c_pred sits 0.05–0.13 below the students' measured c*. It had already been submitted with the array and ran.

**Task 6, read 23 Dec (caa46b3):** c_pred 0.959 at the primary λ (10⁻¹² σ_max²; envelope 0.810), η 0.0086. **P4: near**
(0.041 below 1.00; pass needed 0.02). Read beside the six: every Gauss–Newton step in this computation lands at
0.94–0.96, for E4's model with MB-pol's own charges as for the O/H students at every reach (one exception, r12_q110 at
1.031). The measured minima differ (1.0 expected for D', 1.05–1.12 for the students). The computation's c_pred does
not follow the model's optimum. P4's "near" is the same offset, not support.

**Exploratory, the 4.5 Å pair at kmax 800 (caa46b3, `exploratory_kmax800/`; not registered):** the primary λ moves
from 10⁻¹¹ to 10⁻¹³ σ_max². c_pred barely moves (0.937, 0.953). The curvature keeps falling (P1's ratio 0.38, 0.46
from 0.49, 0.57): at kmax 400 the small-λ curvature and η were not converged, so they are upper bounds. The far part is
stable (0.924, 0.942); the near part is not (2.15, 1.96; near alone 0.86 and −0.25). P3's support for a near/far
compromise does not survive the longer run on its near side. The registered kmax-400 readings stand.
