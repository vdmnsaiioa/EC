# E4, job 17P: a learned response where nothing screens — results

*Read 1 Dec 2026 against `e4-job17p-preregistration.md`, registered 29 Nov before any run.*
- *`run_e4_job17p.sbatch` on RTX 3090s, two tasks:*
  - *task 1: polarmace1 seed 1, lesdip seeds 0 and 1;*
  - *task 0, resubmitted after its first run stalled: everything else.*
- *Training took 1.8–3.2 h a model: polarmace1 10322 and 11588 s, polarmace 6597 and 6606 s, lesdip 7553 and 7574 s.*
- *Both seeds of every arm. MB-pol is the truth.*
- *The pairs' reading is the relative rmse of the interaction over job 17's 24 pairs. MB-pol's induced share there is
  0.28 at every gap.*

## 1. The registered readings

| | reading | band | read (seed mean) | verdict | predicted |
|---|---|---|---|---|---|
| **K17P.1** | ours, the pairs, 9–30 Å, both seeds | ≤ 0.05 | 0.009–0.011 | **holds** | holds |
| **K17P.2** | MACE-LES with dipoles, the pairs, 9–30 Å | ≥ 0.15 | 0.082–0.107 | **fails** | holds |
| **K17P.3** | the better PolarMACE (polarmace1), the pairs, 9–30 Å | ≤ 0.05 | 0.44 at 9 Å, rising to 5.5 at 30 Å | **fails** | fails (low confidence) |
| **K17P.4** | its polarisability, every group | ≤ 0.10 | 0.68 (monomer) to 2.81 (64 molecules) | **fails** | fails |
| **K17P.5** | ours, the polarisability, every group | ≤ 0.10 | 0.044–0.053 | **holds** | holds |
| **K17P.6** | the better PolarMACE's net charge on each cluster at 30 Å | ≤ 0.01 e | 0.0142 e | **fails** | fails |

Five of six read as predicted. K17P.2 was wrong: MACE-LES with dipoles does better than predicted (§3).

**The gate:** PolarMACE does not match ours on the far field or the response. **Phase A as planned.**

## 2. Every arm

| arm | pairs at 7 / 16 / 30 Å | tail (MB-pol 0.242) | α per molecule (Å³): monomer / 64 molecules (truth 1.407 / 1.361) | net charge on a cluster (e) | job 18's test clusters at 256, rms per molecule (kcal/mol) |
|---|---|---|---|---|---|
| **ours**, seeds 0 and 1 | 0.012 / 0.010 / 0.009 | 0.242 | 1.471 / 1.433 | 0 | 0.227 (job 18p) |
| calibrated (job 18's) | 0.294 / 0.292 / 0.293 | 0.243 | **−0.396** / 2.899 | 0 | |
| dagger (no response) | 0.287 / 0.284 / 0.287 | 0.241 | 0 | 0 | 0.148 |
| learned charges | 0.28–0.30 / 0.26–0.28 / 0.26–0.28 | 0.241 | 0 | | |
| cutoff (M_inf) | 1.000 | 1.25–1.26 | 0 | | |
| **polarmace1**, seed 0 | 0.193 / 0.536 / 1.879 | 0.473 | 0.182 / 0.184 | 0.007 | **0.089** |
| **polarmace1**, seed 1 | 0.437 / 1.995 / 9.081 | 1.224 | 0.731 / 7.837 | 0.021 | **0.035** |
| polarmace, seed 0 | 0.923 / 5.126 / 24.68 | 1.161 | 0.085 / 6.209 | 0.033 | 2.712 |
| polarmace, seed 1 | 0.309 / 0.641 / 2.394 | 0.568 | 0.004 / 1.112 | 0.019 | 3.230 |
| lesdip, seed 0 | 0.143 / 0.088 / 0.105 | 0.242 | 0 | 0.0045 | 1.041 |
| lesdip, seed 1 | 0.143 / 0.075 / 0.080 | 0.239 | 0 | 0.0043 | 0.144 |
| MACE-LES (job 18's) | 0.39–0.41 / 0.54–0.61 / 1.19–1.34 | 0.35–0.37 | 0 | 0.054–0.057 | 0.141 |
| MACE (job 18's) | 1.000 | 0.99–1.03 | 0 | | |

**PolarMACE's polarisability, two ways.** The table gives α from its dipole, −dμ/dF. α from its energy, −d²E/dF², is
not the same:

| model | from the energy over from the dipole: monomer | 64 molecules |
|---|---|---|
| polarmace1, seed 0 | 1.45 | 1.81 |
| polarmace1, seed 1 | 2.55 | 1.71 |
| polarmace, seed 0 | 2.1 | 1.25 |
| polarmace, seed 1 | about 0.3 (both near zero) | 0.91 |

**The dipoles at zero field** fit well for every learned arm, with relative rms errors of:
- polarmace1: 0.2–9 %;
- polarmace: 0.3–13 %;
- lesdip: 0.2–32 %;
- our learned charges: 0.4–20 %.

Our pinned-charge arms read 49–278, a harness bug (§4).

## 3. What it means

- **Ours** (all of it inside MB-pol's own form, so circular until job 19):
  - The far field is right to 1 %, and the tail exactly.
  - The polarisability is right to 4.5–5.3 % in every group, always slightly high. This is job 18's over-binding of
    the large clusters, seen directly.
  - The two seeds are identical to the digits printed.
- **Two checks of the harness:**
  - **The dagger,** without a response, misses exactly MB-pol's induced share: 0.284–0.287 against 0.283–0.287.
  - **Job 18's calibrated arm** confirms the calibration bug found on 30 Nov. Matched to the whole response while
    giving only the interaction's, it reads a **negative** monomer polarisability (−0.40 Å³), 2.1 times the truth at
    64 molecules. Job 18's K18.2 verdict on that arm measures the bug, not the method.
- **PolarMACE's response is not fixed by its data.**
  - The two seeds of polarmace1, the same data and settings, disagree on the monomer's α by 4× (0.18 against 0.73 Å³)
    and on the 64-molecule clusters' by 43×.
  - With charges only, the monomer reads 0.004–0.085.
  - The dipoles at zero field fit to a few per cent, but that leaves their response to a field free. Neither seed is
    right anywhere, except where a growing α happens to cross the truth.
- **Its dipole is not its energy's field derivative.** The two polarisabilities differ by 1.25–2.6×. A conservative
  model has them equal.
- **Its far field:**
  - Every PolarMACE keeps a distance-independent interaction (job 17Q). Its relative error grows with the gap, to
    1.9–25 at 30 Å.
  - Its tail ratio is 0.47–1.22, against MB-pol's 0.242.
- **Yet polarmace1 extrapolates compact clusters best of every arm:** 0.035–0.089 kcal/mol per molecule at 256
  molecules, against our 0.23, the dagger's 0.148 and MACE-LES's 0.141.
  - With charges only, PolarMACE under-binds more with every size, to 2.7–3.2 kcal/mol per molecule at 256. This is
    charge equilibration's size failure, in the energy itself.
- **Taken together, the programme's thesis in one job:**
  - learned long-range models can be excellent where the environment screens (compact clusters, total energies);
  - they are wrong, and not even reproducible, where it does not: the far field, the response to a field.
- **MACE-LES with dipoles (K17P.2 fails):**
  - It leaves only 7–11 % of the far field, a third of the induced share. Dipole labels teach its latent charges each
    cluster's own induced polarisation at zero field.
  - It has no response (α = 0), and it separates (job 17Q).
  - Its size extrapolation depends on the seed: 1.04 against 0.144 at 256.
- **MACE-LES without dipoles** carries 0.054–0.057 e on each cluster: a 1/R tail (0.35–0.37), as job 17 found.

## 4. Caveats

- **Two seeds.** The readings are seed means. PolarMACE's spread between seeds is itself the finding.
- **PolarMACE never sees a field in training.** Ours is matched on probes, a far molecule's field on a core.
  - The fair upgrade is a PolarMACE trained with polarisability labels as well; MB-pol's clusters have them.
  - Its settings were not tuned.
  - MACE-POLAR-1 (100 million structures), zero-shot and fine-tuned, belongs in job 19, at its own functional.
- **The truth lies in our model's form.** Job 19's DFT truth does not.
- **Our pinned-charge arms' dipoles were misread.** The harness left the M-sites' charges out of the permanent dipole.
  Each molecule then carried +1.2 e, and its dipole depended on the origin.
  - Their polarisabilities are unaffected: the induced dipole and the response never used it.
  - Fixed (`permanent_dipole`, tested to be neutral and origin-independent); the six runs are read again in minutes.
- **PolarMACE with atomic dipoles is not rotation-invariant for open structures,** found while building job 17R.
  - graph_longrange's real-space dipoles are made of charges displaced along fixed axes.
  - Both polarmace1 seeds are affected, and MACE-POLAR-1 too (its atoms carry dipoles). Job 17R reads by how much.

## 5. Next

1. Our arms' dipoles read again (`run_e4_job17p_dipoles.sbatch`, about 15 minutes).
2. Job 17R (registered): separability across chemistry, the ion pairs, and rotation invariance.
3. Job 19, stage 1. A PolarMACE arm trained with polarisability labels is worth adding, beside MACE-POLAR-1 zero-shot
   and fine-tuned, so that "it never saw a field" is not the reply.
