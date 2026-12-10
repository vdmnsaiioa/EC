# Phase A, A2a: new decisions for A3's training (proposed 10 Dec 2026)

*From the Niflheim session, at Vadic's request, for the planning session. **Proposals, not yet decided.** They concern
the A2 draft's §4 (training) and must be settled before the registration. Vadic will write the decisions into the
repo, with the timing estimates, once the CPU timing below is read.*

## 1. Seeds: 3 instead of 5

Vadic: "3 could be enough". Job 19's readings (`results/e4_job19_results/read/readings.json`), per seed:

| arm | T1 at 12 A | T1 at 30 A | T2 (test 16) |
| --- | --- | --- | --- |
| ours, ours calibrated, the dagger | identical to 3 decimals | identical | identical |
| learned charges | 0.256, 0.278 | 0.256, 0.278 | no response |
| MACE-LES | 0.257-0.276 | 0.281-0.334 | no response |
| MACE-LES with dipoles | 0.090-0.129 | 0.080-0.165 (band 0.10) | no response |
| polarmace1 | 0.19-0.50 | 0.86-2.23 | 0.13-0.55 |
| polarmace | 0.19-2.50 | 1.7-20.7 | 0.21-1.16 |

- **Our harness arms:** the long range is pinned and matched before training and held through it, so a seed changes
  only the short-range fit; more seeds add nothing to T1 or T2.
- **The learned arms:** the spread is either small next to the band or so large that no seed count moves the verdict.
  T7's point (programme-plan: "under-determined learned charges") shows with 3 seeds.
- **The one reading near a band:** MACE-LES with dipoles, T1 at 30 A, seed mean 0.116 against 0.10. The standard
  error of the mean is 0.025 with 3 seeds and 0.020 with 5: neither settles it.
- **T3b:** job 16's MACE-LES seeds differed by 0.0034 kcal/mol per molecule at 128 molecules, against a band of 0.01.
- **Cost:** 45 runs become 27.
- **Option that keeps some of the guard** (programme-plan l. 227, "five seeds are the guard"): register 3 seeds plus a
  fixed top-up, seeds 3 and 4 for any arm whose seed mean on a banded test lands within 2 standard errors of the band
  edge. On job 19's numbers, probably MACE-LES with dipoles only.
- **Text to change if adopted:** this draft's §1, §4 ("Seeds 0-4") and §6 T7; programme-plan.md T7 (l. 130), the
  cost lines 168-169 and l. 227; the A1 runbook's §0 table (A3's row).

## 2. L-BFGS: a step count, not a wall-clock cap

- **Job 20's cap never bound:** all four runs did their 500 L-BFGS steps (`lbfgs_steps_done` 500 in
  `results/e4_job20_results/ours/`), in about 80 min a run all told, against `max_minutes: 180`. "500 steps, no
  clock" is job 20 as it ran, and it trains to the same result on any hardware. §4's "job 20's protocol" should say
  which.
- **The cells make each step dear.** Job 2c (`M_16C2pm_us` on E4's 180 cells of 64 molecules, RTX 3090,
  `logs/e4_job2c_11150787_task0.out`): Adam 1.3 s a step at batch 6 cells; 50 L-BFGS steps in about 6,600 s, about
  130 s a step. At that rate 500 steps take about 18 h a run.
- **L-BFGS gained little there:** job 2c's 50 steps lowered the loss by 1 % after Adam (24.36 to 24.11).
- **Proposal:** fix the count, or a stopping rule (stop when the loss falls by less than X over 10 steps, at most
  500), from a check on training data only, before the registration.

## 3. Training hardware

- **With a step count, our arms need not be on 3090s.** The only reason they were (README, job 19; CLAUDE.md) is the
  wall-clock cap, which binds on slower hardware. The MACE family stops after a fixed number of epochs, so its
  hardware only ever changed the wall time. Both can then train on CPUs; CLAUDE.md's line changes with the decision.
- **Vadic's laptop** (hp, RTX 4070 Laptop, 8 GB): it cannot hold batch 16 of 64-molecule cells in float64.
  polar-1-m_ft already did not fit with job 19's clusters and ran on CPUs (24 cores, 10 h).
- **Niflheim's GPUs (10 Dec, 19:30):**
  - the 3090s are 61 of 70 busy, with about 780 tasks queued; devel's 9 are full;
  - rolling 8 h maintenance windows reach s003, s004 and s006 on 13-15 Dec;
  - Vadic's reservation on s004 (10 GPUs, to 26 Dec) is full with ELECTRA, which keeps priority.
- **The 3090 estimate, the 180-min cap kept** (job 19's and job 2c's times, scaled for A1's 180 cells):

  | arms | per run | runs at 5 seeds | GPU-h |
  | --- | --- | --- | --- |
  | ours, ours calibrated | 5-7 h | 10 | 50-70 |
  | the dagger, learned charges | 4-6 h | 10 | 40-60 |
  | MACE | 3-4 h | 5 | 15-20 |
  | MACE-LES as deployed, patched, with dipoles | 4-6 h | 15 | 60-90 |
  | PolarMACE | 6-9 h | 5 | 30-45 |
  | **total** | | **45** | **190-290** |

  At 3 seeds, about 115-175 GPU-h. Without the cap, our arms grow to about 18 h a run (§2).
- **Two things to measure before registering:**
  - whether batch 16 of 64-molecule cells fits a 3090's 24 GB in float64 (3,072 atoms and about 280k edges at 6 A a
    batch; job 15 trained MACE-LES on the same cells at batch 2);
  - what v0.0.52's periodic near-response term costs in training.

## The CPU timing (submitted 10 Dec, exploratory)

`~/a3_cpu_timing/` on Niflheim, outside the repo:
- **Scripts and inputs:** `run_a3_cpu_timing.sh`, `task.sh`, `ours_cpu.yaml`, `train.extxyz` and `valid.extxyz`.
- **Data:** A1's clusters plus E4's MB-pol `train_n64` cells, the same size as A1's. The cells' dipoles are set to
  zero: timing only. No label is made and no test structure is touched.
- **Jobs**, xeon24el9_512 (E5-2650 v4), 8 cores a task, start estimated 11 Dec about 12:30:
  - 11462185: ours (job 2c's rung, 100 Adam and 4 L-BFGS steps), MACE, MACE-LES;
  - 11462186: MACE-LES with dipoles, PolarMACE with polarmace1's options.
  - The MACE arms run 2 epochs each at batch 16, in float64.
- **It reads:** seconds per Adam and L-BFGS step, seconds per epoch, and each task's MaxRSS. The MaxRSS also tells
  whether batch 16 of cells fits on a 3090.
- **Also needed for A3:** `data/e4/a1_train.extxyz` holds the clusters only. A1's cells are not yet in MACE's extxyz,
  which A3's MACE arms need.
