# E4, job 17P: does a learned response do what ours does where nothing screens? — pre-registration

*29 Nov 2026, registered at this commit's time, before any run of job 17P and before any of its numbers. Vadic's go of 29
Nov: settle the programme's largest unknown (`programme-plan.md` §3, §8: whether PolarMACE passes what ours passes)
cheaply, on MB-pol, before any DFT is labelled. Read against `e4-job17-results.md` (the far field where nothing screens)
and `e4-job18-results.md` (the same models trained on clusters).*

## 1. Why

- **Jobs 17 and 18 measured only models without a learned response:** MACE-LES, MACE, our learned charges, the dagger.
  Against them our model's advantage where nothing screens is structural: without a response they miss MB-pol's
  induced share of the far field, 0.28 at every gap.
- **PolarMACE (mace-torch[polar]) learns a response:** charges and atomic multipoles that answer the field of every
  other charge, and an external one. If it learns MB-pol's far field and response from the data ours uses, our model's
  own claim narrows to the theory (`programme-plan.md` §3, the pivot).
- **Circular for ours, not for PolarMACE.** Our pins are MB-pol's and its long range lies in our form. PolarMACE learns
  everything from MB-pol's energies, forces and dipoles, as it would from a DFT or CCSD(T) reference.

## 2. What changes (scripts only; nothing in `sseft`)

- **`scripts/e4_job17p.py`:**
  - `make` (CPU, MBX): the training sets with MB-pol's dipoles, the response set and MB-pol's response;
  - `harness` (GPU): a job 18 run's dipoles and response on the response set;
  - `read` (NumPy): K17P.1–K17P.6.
- **`baselines/mace/response.py`:** a MACE model's dipole and polarisability on open frames. PolarMACE's by autograd
  (`compute_polarizability`); zero by construction for a model no field enters.
- **`baselines/mace/train.sh`:** `MODEL=PolarMACE` (`POLAR`: its options) and `MODEL=MACELES_DIPOLE`
  (`train_dipole.py`); `DIPOLE`, `SWA_DIPOLE`: the dipole loss's weights.
- **`baselines/mace/eval.py`:** `predict` returns PolarMACE's charges where MACE-LES's latent charges would be.
- **`tests/test_job17p.py`.**

## 3. The data

- **Training, the new arms:**
  - job 18's 1818 clusters of 1–6 molecules;
  - the 384 training probes of `data/e4/probes_mbpol.npz` (a core of 3–5 molecules and one molecule 8–15 Å away);
  - the probes' 48 cores.

  Each has MB-pol's energy, forces and dipole: its sites' charges and induced dipoles, e Å. Validation: job 18's 202
  clusters with their dipoles.
- **Why the probes:** our read-out is matched on those probes' energies. The learned arms get them too, with forces and
  dipoles, so every arm sees at least what ours is matched on.
- **Read on, never trained on:**
  - job 17's cluster pairs: 8 and 16 molecules, 12 pairs of each, gaps 7–30 Å;
  - job 17's slabs;
  - the far probes' test split and the far trimers (T5);
  - **the response set:** an isolated monomer; job 17's single clusters (A and B of every pair, 48); job 18's test
    clusters of 6, 16, 32 and 64 molecules (64). For each, MB-pol's dipole and its response to a uniform field (clamped
    nuclei, central differences of 10⁻⁴ e/Å², as job 18's calibration).

## 4. The arms

| arm | what it is | trained |
|---|---|---|
| **ours** | E4's model, read-out matched on the probes alone (job 18p) | already, seeds 0, 1 |
| calibrated, dagger, learned, cutoff | job 18's runs | already |
| MACE-LES, MACE | job 18's (no dipoles, no probes) | already |
| **lesdip** | MACE-LES with the dipole loss (`train_dipole.py`) | here, seeds 0, 1 |
| **polarmace** | PolarMACE, mace-torch 0.3.18's defaults: charges only, field features to l = 0, one recursion step | here, seeds 0, 1 |
| **polarmace1** | PolarMACE with atomic dipoles (multipoles to l = 1), field features to l = 1 at widths 1 and 2 Å, two recursion steps | here, seeds 0, 1 |

- **polarmace1 is meant as the capable version.** The MACE-POLAR-1 foundation models carry atomic dipoles too (their
  density coefficients have four components an atom). Their other settings are not documented; these are not tuned
  further.
- **Common to the new arms:** job 18's MACE-LES settings.
  - r_max 6 Å, 2 layers, 64 channels, max_L 1, correlation 3;
  - energy weight 10, forces 1000;
  - 300 epochs, stage two from 200, batches of 16, EMA, float64;
  - plus a dipole weight of 1000 (stage two 100). A 2 % error of a 4-molecule cluster's dipole then costs about what
    the forces do at their usual error.

## 5. Registered

**Definitions:**

- **The pairs' reading** is the relative rmse of the interaction E(AB) − E(A) − E(B) over the 24 pairs, both sizes
  pooled, at each gap. "From 9 Å" is the gaps 9, 12, 16, 20, 25 and 30 Å. Seed means unless stated.
- **The better PolarMACE** is whichever of polarmace and polarmace1 has the lower seed-mean reading, averaged over the
  gaps from 9 Å. It is the PolarMACE read in K17P.3, K17P.4 and K17P.6.
- **The polarisability's reading** is the relative rms error of the isotropic polarisability (the trace over 3) over each
  group of the response set:
  - the monomer;
  - job 17's clusters of 8 and of 16 molecules;
  - job 18's test clusters of 6, 16, 32 and 64.

| | reading | band | prediction |
|---|---|---|---|
| **K17P.1** | ours, the pairs, every gap from 9 Å, both seeds | at most 0.05 | holds |
| **K17P.2** | MACE-LES with dipoles, the pairs, every gap from 9 Å | at least 0.15 | holds |
| **K17P.3** | the better PolarMACE, the pairs, every gap from 9 Å | at most 0.05 | **fails** (low confidence) |
| **K17P.4** | the better PolarMACE, the polarisability, every group | at most 0.10 | fails |
| **K17P.5** | ours, the polarisability, every group | at most 0.10 | holds |
| **K17P.6** | the better PolarMACE: each cluster's net charge in AB at 30 Å, rms over pairs and sizes | at most 0.01 e | fails |

**Why these bands and predictions:**

- **K17P.1:**
  - Ours matched the far probes to 2 % (job 18p: 2.4, 2.1 and 2.1 % of their non-additive energy left).
  - Job 12's liquid-trained runs read 0.6–0.8 % on these pairs.
  - Trained on clusters, the read-out over-polarises dense environments by a few per cent (job 18). That enters each
    cluster's own induced dipoles.
- **K17P.2:**
  - MB-pol's induced share of the pairs' far interaction is 0.28 at every gap (job 17). A model without a response
    misses it; our learned charges read 0.22–0.27.
  - The dipole loss fixes the latent charges' scale and penalises charge moving between molecules. So MACE-LES with
    dipoles should read near our learned charges.
  - 0.15 is about half the induced share.
- **K17P.3, the question:** predicted to fail, with low confidence (about 55–60 %).
  - **For PolarMACE:** the clusters' dipoles and the probes constrain the far field's two leading parts, the permanent
    and the induced dipoles.
  - **Against it:**
    - beyond its 12 Å receptive field it has no dispersion, and MB-pol's is part of the far interaction at 9–16 Å;
    - its multipoles beyond the dipole are never trained;
    - one or two recursion steps of mutual response;
    - its charges are equilibrated over the whole structure (K17P.6).
- **K17P.4:** predicted to fail.
  - With charges alone, a planar molecule's out-of-plane polarisability is zero. If polarmace is the better
    PolarMACE, the monomer reads at most about two thirds of MB-pol's, and K17P.4 fails surely.
  - With atomic dipoles the response to a uniform field is still never trained. Only the internal fields of the
    clusters and the probes constrain it. Charge flow between molecules, unconstrained, can grow with size: the
    fluctuating-charge models' classic failure.
- **K17P.5:** predicted to hold.
  - Job 18p over-binds the 64-molecule clusters by 0.15 kcal/mol per molecule, 2.4 % of the interaction and about 6 %
    of MB-pol's induction. That suggests a response a few per cent too strong.
  - Job 1's liquid, +16 % in χ, is the denser limit. The 64-molecule clusters are the least certain part.
- **K17P.6:** predicted to fail.
  - PolarMACE fixes the total charge by spreading the whole structure's excess over all its atoms (Fukui weights).
  - Two clusters 30 Å apart, beyond its receptive field, keep whatever their own sources sum to, less a share of the
    total. Unless it learned each molecule's sources to sum to zero, the two clusters carry opposite charges: a 1/R
    tail, MACE-LES's failure in another form.
  - 0.01 e on each of two 16-molecule clusters about 40 Å apart between centres is about 0.0008 kcal/mol, 4 % of
    MB-pol's rms interaction at 30 Å (0.023): about K17P.3's band. 0.03 e would be a third of it.

**Effect sizes, from the truth, before registration (`programme-plan.md` §4.4):**

- the induced share is 0.28 against K17P.2's band of 0.15 and K17P.3's of 0.05;
- the monomer's polarisability is 1.4075 Å³ (eigenvalues 1.313, 1.414, 1.496), and an out-of-plane deficit is at least
  0.29 of it against K17P.4's 0.10;
- MB-pol's labels are exact to 10⁻⁹ and its response's finite differences to about 10⁻⁸ relative.

## 6. The gate

- **K17P.3 and K17P.4 both hold:** PolarMACE recovers MB-pol's far field and response from the same data. The
  programme's pivot (§3) becomes likely. Phase A is re-scoped before any DFT is labelled, with its PolarMACE arm
  deciding.
- **Either fails:** Phase A as planned. Which fails, and how, names what Phase A must keep: K17P.6, the tail, the
  polarisability's growth with size.

## 7. Read beside, not registered

- **Every arm's pairs at every gap (7–30 Å),** and the tail: the rms at 30 Å over at 16 Å. MB-pol's is about 0.22–0.25
  (R⁻³); 1/R gives about 0.6.
- **The net charges** of every model with charges.
- **The slabs.** Every model here was trained on clusters, so slabs are out of distribution for all.
- **The far probes' non-additive energy left, and T5.** PolarMACE's T5 is not zero by construction.
- **The polarisability per molecule by group,** and its growth with size.
- **PolarMACE's polarisability two ways:** from its energy (−d²E/df²) against from its dipole. They are equal only if
  its dipole is its energy's field derivative.
- **The dipoles' relative rms error by group,** for every model with charges.
- **Job 18's size extrapolation:** job 18's reader prints the new arms beside its own.

## 8. Not tested here

- **A truth our model's form does not contain** (Phase A, job 19).
- **MACE-POLAR-1 fine-tuned.** It is trained on ωB97M-V, job 19's functional, so it belongs there, zero-shot and
  fine-tuned.
- **The liquid's ε_∞ for PolarMACE.** Its dipole is defined for open frames only.

## 9. The run and its cost

`run_e4_job17p.sbatch`, eight tasks on RTX 3090s:

- **0:** `make` (MBX on the node's CPUs, about 10–30 minutes). Then each of job 18's ten harness runs on job 17's pairs
  and slabs (`scripts/e4_job17.py harness`) and on the response set (`scripts/e4_job17p.py harness`).
- **1–6,** after `make`: polarmace seeds 0 and 1; polarmace1 seeds 0 and 1; lesdip seeds 0 and 1. Each is trained,
  then read:
  - its energies on job 17's files, job 18's test and far files and the far monomers;
  - its response.
- **7,** after `make`: job 18's MACE-LES and MACE, their energies on job 17's files and their response.

Estimated 2–8 hours a task, polarmace1 the longest. A step whose output exists is skipped, so a task that stops is
finished by submitting it again.
