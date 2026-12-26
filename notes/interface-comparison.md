# Our electrostatics against learned charges at an interface — the comparison and our arm, fixed before any number

*26 Dec 2026, written before any latent-charge model was read on a slab and before our arm (§2) was calibrated. The
direction is Vadic's (25 Dec): calibrate on clusters and a few bulk cells, then ask how well that carries to an
air–water interface. Code: `baselines/mace/slab_read.py`, `scripts/interface_read.py`, `scripts/ours_c.py`,
`scripts/lean_response.py`, `run_slab_read.sh`, `run_ours_prep.sh`, `run_ours.sh`.*

## 1. The question

No model here has seen a slab or a field. **Does our electrostatics predict how a water slab responds to a field along
its normal better than the learned-charge models trained on the same clusters and cells?**

## 2. Our arm

- **Charges and polarisability** of every molecule: its own DFT surfaces at its geometry.
- **Induced dipoles** solved self-consistently, coupled through a tensor smeared at 1.225 Å. The 2.0 Å used until 24
  Dec was MB-pol's and never checked for DFT.
- **C**, how an atom's polarisability changes with its neighbours: 66 numbers, fitted. It is part of the architecture.
  Leaving it out is an ablation.
- **The hydrogen-bond charge flux:** two numbers, fitted, fed by neighbours within 2.5–3.5 Å (5–6 Å before).
- **Calibrated on training labels only:** the compact clusters that have a polarisability (about 70, of 3–6 and 16
  molecules; dipoles and polarisabilities) and six of the 20 bulk cells with Born charges and ε∞. For the transfer
  test also on the clusters alone and on the cells alone.
- **MACE** is trained on the same files as the other arms, less these electrostatics.

The width, the flux's reach, the fit's weights and its ridge were chosen on structures seen before (B2a's clusters and
cells; the slabs were in view). For the fits and the reading they are fixed here.

## 3. The reading

- **Truth:** ∂M_z/∂x of every atom, from VASP's forces at 0 and 0.1 V/Å on Phase A's rigid slabs of 64 molecules.
- **Slabs:** those that pass DFT's own check (`claude/slab-dipole-convergence.md` in the project): 2, 3, 5 and 6 now;
  0, 1, 4 and 7 only after their rerun passes it.
- **Ours** gets the field in the vacuum and nothing else.
- **A latent-charge model** is read twice:
  - *recipe:* its authors' force, √ε_e Z E, with the right field inside the slab (E₀/ε∞) handed to it;
  - *best scale:* its Born charges times the single number that fits the DFT answer best. No recipe with one scalar
    can do better.
- Error: rms over DFT's rms, over all atoms. Beside it: the free and the hydrogen-bonded O–H, and our induced dipole.

## 4. The rule

On all atoms, ours (calibrated on clusters and bulk) against the best arm among uiu, neutral uiu and uiu with its
published backbone, trained on clusters and bulk or on bulk alone (seed means):

| outcome | condition | my odds |
|---|---|---|
| **win** | at most 0.8 of the best arm by its recipe, and at most 0.9 of the best arm at its best scale | 50 % |
| **tie** | neither of the others | 40 % |
| **loss** | at least 1.25 of the best arm by its recipe | 10 % |

What follows:

- **Win:** the final slab test (B3: fresh, equilibrated slabs, both field directions) goes ahead with these arms.
- **Tie:** a flat interface in a normal field does not separate us. Droplets come next, where no formula hands a model
  the field inside.
- **Loss:** we stop claiming transfer to interfaces.

## 5. Predicted

| | all atoms | free O–H |
|---|---|---|
| ours | 0.055–0.08 (80 %) | 0.07–0.11 (65 %) |
| uiu, recipe | 0.08–0.13 | 0.12–0.25 |
| neutral uiu, recipe | 0.09–0.15 | 0.12–0.25 |
| the best arm at its best scale | 0.075–0.11 | — |

Our arm on B2a's structures:

- **Its response:** T1 at most 0.05 (80 %), T2 within 2 % (80 %), T5b 0.08–0.10 (75 %).
- **With MACE, trained on clusters and bulk:** the cells' forces within 10 % of uiu's (60 %). The 32-molecule
  clusters' mean energy error is closer to zero than uiu's +0.05 kcal/mol per molecule (65 %).

## 6. What this cannot say

- **It is validation, not a test.** The slabs were seen while our arm was designed.
- **Four slabs of rigid water,** one field direction, no dynamics.
- **Ours was given response labels,** about 70 clusters and six cells. The learned-charge arms were given ε∞ alone. A
  win over them as published is not yet a win over the same models trained on those labels. That control comes next.

## 7. The control: neutral uiu given our response labels

*Added 26 Dec 2026 on Vadic's yes, before it was trained and before any latent-charge model was read on a slab. §§1–6
are unchanged. Code: `scripts/ours_c.py response` and `drops`, `baselines/mace/train_resp.py`,
`baselines/mace/resp_read.py`, `run_resp.sh`, `scripts/interface_read.py control`.*

**Why.** Ours was calibrated on the polarisabilities and dipoles of about 70 clusters and the Born charges of six cells.
The learned-charge arms had none of it. If ours wins, the labels may have done it.

**What.** Neutral uiu with the same backbone, files and schedule, and one more term in its loss: the same labels,
weighted among themselves as in our calibration. Its latent charges are asked to be physical ones in vacuum and in the
bulk (ε_e = 1), so it needs no ε∞ when it is read.

**The term's weight** is 10 or 100 (forces 1000), seed 0 each. The one with the lower loss on the held-out labels (five
cells, the validation clusters) goes on to seeds 1 and 2, unless its validation forces are more than 10 % worse than the
other's.

**What it cannot get from labels.** Its induced dipoles answer a field in one step, each molecule by itself. DFT needs
1.80 Å³ a molecule in the bulk's own field but 1.46 in a cluster of 32 in vacuum, and 1.44 in a large drop. The
molecules inside a drop and in the bulk have the same neighbours. A model that solves the dipoles together gets both
from one polarisability. A one-step model has to be told which case it is in.

**Read:**

- B2a's tests as before, with T3a for this arm (its own ε∞, from its latent polarisabilities). Its Born charges are the
  exact derivative of its dipole, which is what it is trained on.
- The slabs, twice:
  - with the field inside handed to it: E₀ over its own ε∞;
  - with the field in the vacuum alone, as ours: the slab by itself in vacuum, screened by its own one step.
- Drops of 32 to 512 molecules cut from the liquid (no DFT beyond 32): the polarisability a molecule.
- For every neutral arm, Born charges in the bulk by the exact derivative as well. The published formula takes the
  polarisation from phases, exp(2πi z/L), and in a 12 Å cell it loses part of what a moved atom does to its neighbours'
  charges. If that formula is what fails neutral uiu on T5, the earlier reading was unfair to it, and I will say so.

**The rule,** on the control's seed mean:

| outcome | condition | what follows | my odds |
|---|---|---|---|
| **physics** | it fails T2 or T5b, or its slab error with the field inside handed to it is above 1.25 of ours | our electrostatics is better with the same labels | 30 % |
| **shape only** | it passes both, and that slab error is 0.8–1.25 of ours | what ours adds is the field inside, for any shape, untold. The claim narrows to that, and needs DFT on drops | 50 % |
| **labels** | it passes both, and that slab error is below 0.8 of ours | at flat interfaces the labels are what matters, and we say so. Only drops are left | 20 % |

**Predicted for the control:**

- T1 passes (85 %). T2 passes at 6 and 16 molecules (80 %) and is 1–8 % too large at 32 (65 %). T3a passes (85 %). T5b
  is 0.06–0.09 (70 %).
- Slabs: 0.06–0.10 with the field inside handed to it (70 %). With the field in the vacuum alone, 0.3–0.6 (75 %): one
  step of screening leaves 0.27–0.42 of a moved charge's dipole, where DFT leaves 1/(1 + χ) = 0.58.
- The cells' forces are within 10 % of neutral uiu's (80 %).
- Drops of 512: its polarisability a molecule is 5–25 % above a lone molecule's (70 %). Ours is 0–4 % below (90 %; it is
  2 % below at 256 with a calibration on structures already seen).
