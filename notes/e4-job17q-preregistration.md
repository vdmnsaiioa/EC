# E4, job 17Q: separability — do two neutral clusters stop interacting as they separate? — pre-registration

*1 Dec 2026, registered at this commit's time, before any run of job 17Q. Vadic's go of 1 Dec, after job 17P's partial
read (task 1): job 17P's PolarMACE with atomic dipoles (seed 1) kept about 0.2 kcal/mol of interaction at every gap from
7 to 30 Å, its relative error rising only because the truth decays. Job 17Q asks whether that is our training or the
architecture, on the MACE-POLAR-1 foundation models, and reads its mechanism.*

## 1. Why

- **A test without a reference.** Two neutral clusters' interaction E(AB) − E(A) − E(B) must vanish as they separate,
  whatever the truth: MB-pol's falls as R⁻³ (its rms keeps 0.242 from 16 to 30 Å). A model that keeps a constant is
  not size-consistent. No labels are needed, so neither MB-pol's circularity nor its functional enters.
- **The candidate mechanism** (job 17P, partial): PolarMACE fixes the structure's total charge by spreading the excess
  of its local charge sources over all atoms (Fukui weights). Two clusters beyond its receptive field are disconnected
  graphs, yet the correction couples them. Charge moves between them, about 0.02 e at 30 Å, and each cluster's own
  electrostatic energy changes by an amount that does not depend on the distance.
- **Already seen:** an untrained toy PolarMACE (`baselines/mace/separability.py` on toy clusters) keeps a constant
  interaction to 1000 Å. All of it is in its electrostatic part, with a constant charge on each cluster.

## 2. What runs (`baselines/mace/separability.py`, `run_e4_job17q.sbatch`)

- **The structures:** job 17's pairs (8 and 16 molecules, 12 of each), at job 17's gaps (7–30 Å). Then the same pairs
  moved further along their own directions to 50, 100, 200 and 1000 Å. Open, neutral (charge 0, spin 1).
- **The models:**
  - MACE-POLAR-1 S, M and L (mace-torch's checkpoints, trained on OMol25 at ωB97M-V), as they are;
  - every model of job 17P there is: PolarMACE (both settings), MACE-LES with dipoles, MACE-LES, MACE.
- **The readings, by gap:**
  - the interaction's rms and mean over the pairs;
  - PolarMACE's parts (local, electrostatic, electron);
  - the rms net charge on A in AB.

## 3. Registered

"Separable" means the interaction's rms over the 24 pairs (both sizes) at 1000 Å is at most 10⁻³ kcal/mol. MB-pol's
far field there, scaled as R⁻³ from 30 Å, is about 10⁻⁶.

| | reading | prediction |
|---|---|---|
| **K17Q.1** | job 17P's PolarMACE with atomic dipoles (every seed there is) separable | **fails**: a plateau within ±30 % of its 30 Å interaction (about 0.2 kcal/mol) |
| **K17Q.2** | in that model, the plateau is electrostatic | holds: the local part is exactly zero beyond 6 Å; the electrostatic part at 1000 Å within 10 % of the interaction there; the net charge on A at 1000 Å within 20 % of its value at 30 Å |
| **K17Q.3** | MACE-POLAR-1 M separable | **fails** (moderate confidence, about 60 %) |
| **K17Q.4** | MACE-LES with dipoles (both seeds) separable | holds: no charge equilibration; its clusters' net charges (0.004 e) give about 10⁻⁵ kcal/mol at 1000 Å |

**Why K17Q.3 is the least certain.** MACE-POLAR-1 has the same Fukui correction. But trained on 100 million structures,
it may have learned local sources that already sum to almost zero on each neutral molecule. Then the correction moves
almost no charge, and the plateau would be below the band. S and L are read beside M.

## 4. Read beside

- every model's interaction at every gap;
- the plateau against the interaction at 30 Å;
- MACE-POLAR-1 S and L;
- job 18's MACE-LES and MACE: MACE's interaction is exactly zero beyond its 6 Å graph cutoff, the graphs being
  disconnected;
- the net charge's dependence on cluster size, 8 against 16.

## 5. The run and its cost

`run_e4_job17q.sbatch`, one task on an RTX 3090: 24 pairs × 11 gaps, plus each cluster alone, for each model.
Minutes per model; under an hour with the three foundation models. The checkpoints are downloaded once, on a login node,
before submitting (compute nodes may have no internet).
