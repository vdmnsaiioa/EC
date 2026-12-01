# E4, job 17Q: separability — results (first read)

*Read 1 Dec 2026 against `e4-job17q-preregistration.md`, registered the same day before any run.
`run_e4_job17q.sbatch` ran on s001 (RTX 3090) at 0a6f9b1, from 01:15 to 01:20 CET: 15 s to 2 min a model.*

- *Read on the MACE-POLAR-1 foundation models and on the job 17P models trained by then: PolarMACE with atomic dipoles
  seed 1, MACE-LES with dipoles seeds 0 and 1, plus job 18's MACE-LES and MACE.*
- *The other three PolarMACE models of job 17P are added in §5 (read 1 Dec, with job 17R's runs).*
- *rms over the 12 pairs of each size; "pooled" over both sizes (24 pairs). kcal/mol. MB-pol's pooled rms at 30 Å is
  0.0230.*

## 1. The registered readings

| | band | read | verdict | predicted |
|---|---|---|---|---|
| **K17Q.1** | job 17P's PolarMACE (atomic dipoles) separable: rms at 1000 Å ≤ 10⁻³ | 0.249 (seed 1), 1.23 × its own at 30 Å | **fails** | fails, a plateau within ±30 % of its 30 Å value |
| **K17Q.2** | the plateau electrostatic | local part 0 at every gap; electrostatic part all of it; net charge on A at 1000 Å +15 % on its 30 Å value | **holds** | holds |
| **K17Q.3** | MACE-POLAR-1 M separable | 0.0045 | **fails** | fails (about 60 %) |
| **K17Q.4** | MACE-LES with dipoles separable | 1 × 10⁻⁵, both seeds | **holds** | holds |

All four read as predicted. K17Q.1 reads one seed of one configuration so far.

## 2. Every model at 1000 Å

| model | rms at 1000 Å, 8+8 / 16+16 | pooled | over MB-pol's at 30 Å | net charge on A at 1000 Å (e), 8 / 16 |
|---|---|---|---|---|
| job 17P's PolarMACE, atomic dipoles, s1 | 0.068 / 0.345 | 0.249 | 10.8 | 0.009 / 0.033 |
| MACE-POLAR-1 S | 0.019 / 0.077 | 0.056 | 2.4 | 0.003 / 0.009 |
| MACE-POLAR-1 L | 0.0050 / 0.0139 | 0.0104 | 0.45 | 0.0008 / 0.0013 |
| MACE-POLAR-1 M | 0.0032 / 0.0056 | 0.0045 | 0.20 | 0.0008 / 0.0009 |
| job 18's MACE-LES, s0 / s1 | 0.0002 / 0.0014–0.0015 | 0.0010–0.0011 | 0.05 | 0.03 / 0.07 |
| MACE-LES with dipoles, s0 / s1 | < 2 × 10⁻⁵ | 1 × 10⁻⁵ | 0 | 0.003 / 0.006 |
| MACE, s0 / s1 | 0 | 0 | 0 | — |
| *MB-pol (R⁻³ from 30 Å)* | | *about 10⁻⁶* | | |

- **Every PolarMACE keeps an interaction that does not vanish: the three foundation models and ours.** The local part is
  exactly zero beyond 6 Å (the two clusters are disconnected graphs). The rest is the long-range part, with a constant
  charge moved from one cluster to the other.
- **The charge moved grows as the clusters separate** in ours and in MACE-POLAR-1 S (16 + 16: 0.029 → 0.033 e, 0.0077
  → 0.0088 e from 30 to 1000 Å), as in charge equilibration: the Coulomb cost of the transfer falls with the distance.
- **MACE-POLAR-1 M and L keep each molecule nearly neutral** (about 0.001 e on a cluster, 25 times less than ours).
  That shrinks the plateau but does not remove it. In both, the electron-energy term partly cancels the electrostatic
  one (M, 16 + 16: 0.016 and 0.014, together 0.0056).
- **The plateau grows with the fragments:** from 8 + 8 to 16 + 16 molecules by 1.8 (M), 2.8 (L), 4.1 (S) and 5.1 (ours).
- **MACE-LES has no charge equilibration, and separates.**
  - Trained with dipoles, its interaction falls as R⁻³ to 10⁻⁵.
  - Without them (job 18's), its clusters carry 0.03–0.07 e and its interaction falls as 1/R. It is still 0.001 at
    1000 Å, at the band, and 60 % above MB-pol's at 30 Å (16 + 16).
- **MACE is exactly zero beyond its graph:** separable, and blind to the whole far field.

## 3. What it means

- **Size consistency is a property the PolarMACE family lacks, the published foundation models included.** Two neutral
  clusters still interact through charge moved between them at any distance. It is the classic failure of charge
  equilibration, in a learned model. Ours is separable by construction: neutral molecules, no transfer between them.
- **For water, the foundation models' violation is small in absolute terms** (M: 0.005 kcal/mol, a fifth of the true
  interaction at 30 Å). The models trained on fewer data are much worse (S, and ours from scratch). Water–water is the
  mildest case: the same molecule on both sides, so nothing drives a transfer but the environment.
- **It grows with the fragments' size and should grow with their chemical difference.** Fragments of different
  electronegativity, or an ion pair pulled apart, are where charge equilibration is known to fail most: fractional
  charges at infinite separation. That is the test that decides whether this matters for observables.
- **MACE-LES's failure is different:** no equilibration, so it separates. But its free net charges give a 1/R tail
  unless dipoles are trained (job 17, and here).

## 4. Next

1. *Done (§5):* the other three PolarMACE models.
2. **Separability across chemistry (proposed):** MACE-POLAR-1 on pairs of chemically different neutral molecules and
   on an ion pair (NaCl) pulled apart in vacuum, out to 1000 Å. No labels needed. One ωB97M-V dissociation curve (PySCF)
   checks the reference's own limit.

## 5. Job 17P's other PolarMACE models (read 1 Dec, with job 17R's runs)

| model | rms at 1000 Å, 8+8 / 16+16 | pooled | over its own at 30 Å | net charge on A at 1000 Å (e), 8 / 16 |
|---|---|---|---|---|
| PolarMACE, atomic dipoles, s0 | 0.017 / 0.053 | 0.039 | 1.10 | 0.003 / 0.011 |
| PolarMACE, atomic dipoles, s1 (§2) | 0.068 / 0.345 | 0.249 | 1.23 | 0.009 / 0.033 |
| PolarMACE, charges only, s0 | 0.189 / 0.983 | **0.708** | 1.25 | 0.019 / 0.050 |
| PolarMACE, charges only, s1 | 0.019 / 0.099 | 0.071 | 1.43 | 0.010 / 0.030 |

- **K17Q.1, now on both seeds as registered ("every seed there is"): fails for both.**
- **K17Q.2 holds for both seeds:**
  - the local part is zero beyond 6 Å;
  - the electrostatic part is all of the interaction;
  - the charge moved at 1000 Å is within 7 % of its value at 30 Å for seed 0 (within 15 % for seed 1).
- **PolarMACE with charges only (beside) is not separable either.**
  - Seed 0 keeps 0.71 kcal/mol at 1000 Å, the largest of every model read: 31 times MB-pol's interaction at 30 Å.
  - The two seeds differ tenfold, as their polarisabilities did (`e4-job17p-results.md`).
