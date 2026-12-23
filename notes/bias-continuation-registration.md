# The bias theory's continuation: option 2, with its hard stop — registration

*Registered 23 Dec 2026, before any run; read the same evening (§7). Vadic chose option 2 on 23 Dec, after the stacked computation's reading
(`bias-stacked-registration.md` §6). Code: `scripts/bias_stacked.py` (`run --full_hessian`, `read_cont`),
`scripts/e4_water.py` v0.0.57 (arm F's two rungs), `configs/bias_cont_{c,w,f}{1,2}.yaml`, `run_bias_cont.sh`. Seed 0,
E₀ of one layer of 4.5 Å, the O/H students of jobs 14–15.*

## 0. Why, and what changed since the stacked registration

**The stacked reading.** At 4.5 Å, 6 Å and 12 Å the Gauss–Newton (GN) computation from one trained network missed the
measured profile:

- its minimum c_pred lay 0.05–0.13 below c* in five of six cases (P2);
- its curvature was 2–3.5 times too flat (P1).

By the stop rule proposed on 22 Dec, the predictive headline is dead unless this test revives it. Whatever the
outcome, this is the last attempt (§4).

**A correction to the stacked registration's 4.5 Å reference.** That registration took c* = 1.006 at 4.5 Å, job 14's
registered construction. Job 15 A had already resolved the same profile with five more pins: a flat bottom from 1.05
to 1.2, c*_res = 1.123 on its registered construction (1.029 and 1.082 on parabolas through all nine pins).

- Against 1.123 the 4.5 Å predictions (0.940, 0.955) miss by 0.17–0.18, so P2's verdicts there do not change.
- P1 at r45_q110 would read 0.30 against job 15's curvature (L″ = 732 / 1.123² = 580) instead of 0.57: a fail where
  it held.
- The registered verdicts stand as read. This is a note.

**A critique (Vadic's agent, 23 Dec), checked here:**

1. **The ratio is systematic.** GN's η sits at 0.51–0.68 of the measured η at every reach. The ordering by reach is
   right, and every c_pred lies below its c*. These are P1 and P2 restated: η² is the curvature's ratio to the walls.
   The constant ratio was noticed after the reading.
2. **GN drops a term that may matter.** The exact Hessian of L/2 is JᵀJ + S, with S = Σ rᵢ ∇²rᵢ. GN keeps JᵀJ alone.
   The profile's curvature is about η² ≈ 10⁻⁴ of the walls, so it survives a near-total cancellation, and a small
   dropped term could move it a lot.
   - For these students r is exactly quadratic in c (checked to 10⁻¹⁴).
   - The band's term does not depend on θ (E₀ is blind to it), so ∂²r/∂θ∂c = 0.
   - So the only term GN drops is S, in the θθ block.
   - `--full_hessian` computes the exact second-order profile: a Lanczos run on JᵀJ + S, applied by forward-over-reverse
     differentiation, started at p = ∂(Jᵀr)/∂c. It reports p against Jᵀb as a check.
   - Tests: against dense algebra on a toy residual with S ≠ 0 and with S = 0; and that an indefinite Hessian is flagged.
3. **The networks are not stationary.** The envelope and projected slopes disagree, though they agree at a stationary
   point (my exploratory note in §6 says the same).

**The influence-function literature has seen this.** Bae, Ng, Lo, Ghassemi and Grosse, "If influence functions are the
answer, then what is the question?" (arXiv:2209.05364, NeurIPS 2022):

- They split the gap between influence estimates and retraining in neural networks into five terms: a warm-start gap,
  a proximity gap, a non-convergence gap, linearisation error and solver error.
- The first three dominate.
- Influence estimates are instead "often a good approximation" to their proximal Bregman response function (PBRF): the
  response from the trained parameters, with a proximity term whose weight is the damping.

Our computation is an influence calculation for c, and its λ is their damping. Hence arms W and F below:

- arm W, the warm-started profile, the object the local theory describes;
- arm F, the scale released from the trained network.

They sit beside arm C, the from-scratch profile, the object the stacked registration compared with.

**Noticed after the stacked reading (motivation only, not evidence).** At 4.5 Å and 6 Å the GN c_pred from both
references agree within 0.016: 0.940 and 0.955, then 0.939 and 0.950. They lie near where learned charges ended at
those reaches:

- 4.5 Å: job 14's flexible ends, 0.969–0.987;
- 6 Å: job 15 B's after 2000 steps, 0.912–0.952.

Those runs carry a charge head, a different model. Arm F tests the pinned model with one free scale, prospectively.

**Added 23 Dec afternoon, still before any run of this registration (bands and gates unchanged):** task 6 read
c_pred 0.959 for E4's model D' (P4 near), and the 4.5 Å pair at kmax 800 kept c_pred at 0.937 and 0.953 while the
curvature fell further (`bias-stacked-registration.md` §6). The Gauss–Newton step lands at 0.94–0.96 on every network
computed so far, whatever that network's measured or expected optimum. Arm F asks whether that is where a released
scale actually goes.

## 1. Three hypotheses

| | the stacked computation missed because | predicts |
|---|---|---|
| **H_stop** | training stopped early: the measured minimum is high because the runs are not converged | c*_C falls with more training (B1); GN at the continued networks predicts it (B2) |
| **H_GN** | GN drops S, which sets the profile | the full Hessian predicts c*_C where GN does not (B3) |
| **H_local** | the computation is local: it describes the warm-started response, not training from scratch | the released scale (BF) and the warm-started profile (B4) follow GN; the from-scratch profile does not |

## 2. The runs (`run_bias_cont.sh`, one RTX 3090 each)

| tasks | arm | what | from |
|---|---|---|---|
| 0–5 | **C** | the from-scratch profile's six pins, c = 0.90, 0.95, 1.00, 1.05, 1.10, 1.20 (M_1q{c}), polished 2 × 1000 more L-BFGS steps (3000 in all) | job 14's 1.00 and 1.10, job 15 A's four (1000 steps each) |
| 6–9 | **W** | job 14's M_1q100 with its pinned charges moved to c = 0.90, 0.95, 1.05, 1.10 (E₀ from the same state, job 13's T), polished 2 × 1000 steps; the centre is arm C's 1.00 | job 14's M_1q100 |
| 10–11 | **F** | learned charges by species alone (one free scale, the charge head held; M_1zr100, M_1zr110) released at 1.00 and 1.10, polished 2 × 1000 steps | job 14's M_1q100 and M_1q110 (job 13's release R: the same model at the start) |
| 12–13 | **L** | GN and full Hessian (`bias_stacked.py run --full_hessian`, kmax 400) on job 14's M_1q100 and M_1q110 | the stacked computation's networks |
| 14–15 | **L** | the same on arm C's 3000-step M_1q100 and M_1q110 | tasks 2 and 4 |

Every polish uses `configs/e4_job14_r45.yaml`'s settings: full batch, memory 10, 300-minute budget, the objective
(and, for arm F, the learned dipole) traced every 25 steps. Tasks 12–13 repeat the stacked GN computation. Their GN
c_pred must reproduce 0.9399 and 0.9548 (a check, not a reading).

## 3. The readings (`python scripts/bias_stacked.py read_cont`)

**Constructions, fixed now:**

- **c*_C(k):** the minimum of the least-squares parabola in c through arm C's six pins' training objectives at k
  steps in all (k = 1000, 2000, 3000). L″_C(k) is its curvature.
  - The pins at 1.3 and 1.45 are left out. They are the steep high side (job 15 §2), outside a quadratic's reach.
  - The 1000-step points are job 14's and job 15 A's runs as they stand (seed 0).
- **c*_W(k):** the same through arm W's four pins and arm C's 1.00, at k = 2000 and 3000.
- **A parabola that is not convex has no minimum.** Every reading against it fails.
- **A released scale:** the learned dipole on the test cells of 64 molecules over 1.864 D (jobs 7–15).
- **GN readings** are taken at the primary λ of the stacked registration's rule.
- **Full-Hessian readings** are taken at the same λ. They count only if both hold:
  - the Lanczos tridiagonal plus λ is positive definite, and the profile's curvature there is positive (a minimum);
  - the curvature there moved by at most 1 % over the last four log points.

  Otherwise that reading fails.

**Gates and readings.** Bands are ±0.05 throughout, as P2's.

| | reading | band | role |
|---|---|---|---|
| **B1** | c*_C(3000) − c*_C(1000) | ≤ −0.03 | H_stop's first half |
| **B2** | GN c_pred at arm C's 3000-step 1.00 and 1.10, against c*_C(3000) | both within ±0.05 | **gate** |
| **BF** | arm F's scales at 3000 steps, against the stacked computation's c_pred at their sources (0.9399 from 1.00, 0.9548 from 1.10, as registered on 22 Dec) | both within ±0.05 | **gate** |
| **B3** | full-Hessian c_pred at arm C's 3000-step 1.00 and 1.10, against c*_C(3000) | both within ±0.05, both usable | **gate** (reduced form) |
| **B4** | GN c_pred at job 14's 1.00 (task 12), against c*_W(3000) | ±0.05 | H_local, the profile |
| **B5** | the full Hessian's, the same | ±0.05, usable | H_local with S |
| **BF_full** | the full Hessian's c_pred at arm F's sources (tasks 12–13), against arm F's scales | both within ±0.05, usable | beside BF |

**Reported with the readings, not read as verdicts:**

- the curvatures against L″_C(3000), against P1's band of 2× (GN's κ and the full Hessian's);
- the 2000-step profiles and scales;
- each run's objective fall over its last 250 steps;
- |c_pred − c_pred_envelope| at 1000 and 3000 steps;
- the smallest Ritz value of the full Hessian over σ_max², and |Sx|/|Gx| along a random x.

## 4. The decision, fixed now: the hard stop

Read in this order. The first gate that holds decides.

1. **B2 holds:** the predictive headline continues. GN predicts the trained profile's minimum, as planned on 21 Dec.
2. **Else BF holds:** the predictive headline continues. GN predicts where a released scale goes from a trained
   network. That is the learned charges' scale, the case that matters for models with learned charges (LES,
   MACE-LES). It is not the minimum over pinned scales.
3. **Else B3 holds:** the predictive headline continues in a reduced form. The exact second-order response of one
   trained network predicts the profile's minimum; the omitted-variable (GN) picture is qualitative only.
4. **Else:** option 1, the mechanism paper. **The predictive line stops here.**
   - Nothing further is tried to rescue it: no new λ rule, construction, reference, reach, seed, gate or continuation.
   - B1, B4, B5 and BF_full go into the mechanism paper as the reason.

A task that fails for a technical reason (a crash, a missing file, a node failure) may be rerun unchanged. That is not
a rescue.

There are three gates, not one, and this is said plainly here. Each needs both references within ±0.05. They were
listed before any run.

## 5. Predicted (mine, 23 Dec, before any run)

| | predicted | why |
|---|---|---|
| B1 | fails | the 1000-step bottom is flat from 1.05 to 1.2; 2000 more steps will not move it 0.03 down |
| B2 | fails | c*_C sits near 1.1–1.15; GN's c_pred near 0.95 |
| BF | fails | from 1.00 the scale may reach 0.94–0.99; from 1.10 it must travel at least 0.1 in 2000 steps, and job 14's late moves were 0.02–0.04 per 250 steps |
| B3 | fails | in Bae et al.'s decomposition the warm-start, proximity and non-convergence gaps dominate; the full Hessian addresses none of them |
| B4 | holds | the warm-started profile is what the local computation describes |
| B5 | fails | at the 1000-step network the full Hessian is likely indefinite at the primary λ (not a minimum) |

So I expect decision 4, option 1. If it comes, the mechanism paper's account of why the predictive line failed is
B4 against B2: local, not global.

## 6. Cost and commands

**Cost.** About 10–30 GPU hours in all; about 3–4 hours wall-clock if the GPUs are free.

- 24 polishes of 1000 steps:
  - 20 pinned, at 0.3–1.3 h each (jobs 14 and 15's spread across nodes);
  - 4 learned, at about 1–1.3 h each.
- Four linear tasks of about 0.5–1 h each.

**Commands on Niflheim**, after `git pull --ff-only`. Ask Vadic before each sbatch.

```bash
sbatch run_bias_cont.sh                                                # tasks 0-13
sbatch --array=14,15 --dependency=afterok:<JOBID>_2:<JOBID>_4 run_bias_cont.sh
python scripts/bias_stacked.py read_cont                               # after all sixteen
```

## 7. Read, 23 Dec 2026 (GitHub 7be79df; `results/bias_cont/reading.txt`)

*Recorded here 24 Dec by the planning session. §§1–6 are unchanged.*

All sixteen tasks finished, seed 0. Tasks 12–13 reproduce the stacked computation's c_pred (0.9399, 0.9548).

| | reading | holds | I had predicted |
|---|---|---|---|
| B1 | c*_C 1.118 at 1000 steps, 1.142 at 3000: up 0.024 | no | fails |
| B2 | GN 0.937 and 0.955 against 1.142 | no | fails |
| **BF** | **released scales 0.984 and 0.995 against 0.940 and 0.955** | **yes** | fails |
| B3, B5, BF_full | the full Hessian is not positive definite at the primary λ, in all four linear tasks: unusable | no | fails |
| B4 | GN 0.940 against c*_W 1.010 | no | holds |

**The registered decision is number 2: the predictive headline continues.** GN predicts where a released scale goes.

**How much that carries (exploratory).**

- **BF is a weak pass.** Its misses are 0.045 and 0.040 in a band of 0.05. Guessing 1.00 for both would have missed by
  0.016 and 0.005.
- What GN has right is the direction. From 1.00 and from 1.10 the scale moves down, and the two end 0.011 apart.
- B4 fails, so the local computation does not describe the warm-started pinned profile either. My account of the
  failures, "local, not global", is not supported.
- The profiles are still falling (2–4 % of the objective over the last 250 steps), and the parabolas' residuals
  (rms 0.2–0.4) are as large as the differences between neighbouring pins. Neither c*_C nor c*_W is a converged number.
- It is one seed at one reach. Another seed and a second reach would be needed before BF carries a claim.
