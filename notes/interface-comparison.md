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
