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

## 8. Read, 26 Dec: a tie

`scripts/interface_read.py slabs`, on slabs 2, 3, 5 and 6 (3a0253b). Three seeds an arm.

| error on ∂M_z/∂x, all atoms | by its recipe | one number fitted to the answer |
|---|---|---|
| ours, calibrated on clusters and bulk | **0.064** (nothing given) | — |
| ours, calibrated on 72 clusters alone | 0.076 (nothing given) | — |
| the rule's five arms | 0.114–0.148 | 0.059–0.097 |
| uiu and neutral uiu trained on clusters alone (not in the rule) | 0.118, 0.133 | 0.054, 0.052 |

Ours over the best arm: 0.56 by the recipe, 1.09 at the best scale. **Tie.** The learned charges have the right pattern.
What they lack is one number.

**Beside it, not registered.** MACE on the labels less our electrostatics, trained on clusters (one seed), has larger
force errors in the liquid than the learned charges: 0.60 kcal/mol/Å against 0.44 (uiu) and 0.47 (neutral uiu). On its
own validation set it is no better than plain MACE is on its own.

## 9. Why the learned polarisability is half the real one, and what that predicts for the control

*27 Dec 2026. Found on arms already read, so exploratory. The predictions were written before any result of the
control (§7) or of our arm on clusters and bulk. §§1–7 are unchanged.*

**What the models get right.** A slab with a dipole has a field inside, with nothing applied. The energy of that field
in each model's own electrostatics, over DFT's: 0.97–1.04 in all 15 models trained on clusters or on clusters and bulk.
None of them saw a slab. Their forces on the slabs have the right field inside to within 4 % on average.

**What they get wrong.** Their susceptibility is 0.29–0.36, DFT's 0.72. Their clusters' polarisabilities are 28–57 % too
low.

**Why both.** The induced dipoles answer once and do not see each other. One step screens a far field by 1 − χ. The
liquid screens it by 1/(1 + χ). With the real χ one step would leave 0.28 of the energy where DFT leaves 0.58.
Training on energies and forces can only match the energy, so it settles on a χ that is about half.

**It is not the labels.** A one-step model can have the right polarisability or the right screening, not both.

**Predicted for the control,** which is asked for the real polarisability in one step. The error of the field inside the
slabs at zero applied field is in units of 4πM/(At), where DFT's field is 1.72. Plain MACE has −1.09, neutral uiu +0.03.

- Its field inside is too weak by more than 0.15 (80 %), most likely by 0.3–0.8 (65 %).
- The error of its torques on the slabs at zero field is at least 0.20 kcal/mol (75 %). Neutral uiu's is 0.155.
- If neither happens, its polarisability has stayed at least 15 % low: T2 or T3a fails (70 %, given neither).

**Predicted for our arm on clusters and bulk,** at zero field on the slabs: field inside right to ±0.06 (85 %),
torques no more than 1.15 times as wrong as in the bulk (75 %).

**How the field inside is read.** The torque errors on the slabs are projected on DFT's response to a field. A periodic
box adds a field of its own. It is taken out with the one-step model's exact energy in the box, not with the usual
dipole term, which is wrong for these models by up to 0.2 kcal/mol/Å. With it, forces at 9, 15 and 24 Å of vacuum
agree to 0.05–0.07 kcal/mol/Å.

## 10. Read, 27 Dec: the control at seed 0

*Files of 895776d. One seed at each weight; seeds 1 and 2 at weight 100 are training, so the rule's outcome is not
final.*

| | neutral uiu (3 seeds) | the same with our labels, weight 10 / 100 | ours (3 seeds) |
|---|---|---|---|
| clusters' polarisability | 45–56 % too low | +0–4 % / +0–3 % | within 0.3 % |
| the liquid's ε∞ − 1 | 54–61 % too low | −0.6 % / −0.2 % | +0.1 % |
| T5b, atomic forces under a field in the liquid | 0.108–0.119 | 0.046 / 0.044 | 0.088 |
| T1, worst gap | 0.026 | 0.067 / 0.079 | 0.028 |
| slabs, response to a field, field inside handed to it | 0.145 | 0.104 / 0.105 | 0.064, nothing handed |
| slabs, response with the field in the vacuum alone | 0.13 | 0.42 / 0.45 | 0.064 |
| **slabs at zero field: error of the field inside** (DFT's is 1.72) | +0.03 | **−0.62 / −0.72** | −0.02 |
| **slabs at zero field: torque error,** kcal/mol (in the bulk) | 0.155 (0.152) | **0.73 (0.17) / 0.83 (0.18)** | 0.206 (0.213) |
| forces in the liquid, kcal/mol/Å | 0.266 | 0.294 / 0.311 | 0.394 |

**By §7's rule: "physics", on one seed.** The control passes T1, T2, T3a, T5a and T5b, the first learned model
here to do so. Its slab error with the field inside handed to it is 1.6 times ours.

**§9's predictions, written before these files, all came true:**

- The control's field inside is too weak by more than 0.15 (80 %), by 0.3–0.8 (65 %): it is 0.62 and 0.72.
- Its torque error on the slabs is at least 0.20 (75 %): 0.73 and 0.83.
- Our arm's field inside is right to ±0.06 (85 %): −0.02. Its torques are no more than 1.15 times as wrong as in the
  bulk (75 %): 0.97 times.

**§7's predictions.** Right: T1, T2 at 6 and 16 molecules, 1–8 % too large at 32 (3.1 % and 3.8 %), T3a, the slabs
with the field in the vacuum alone, the drops (12 % above lone molecules at 512; ours 2 % below). Wrong: T5b is better
than I said (0.06–0.09). The slabs with the field inside handed to it are slightly worse (0.06–0.10). The liquid's
forces are 11 % and 17 % above neutral uiu's, not within 10 %.

**What it says.** The labels mend everything a bulk or cluster test can see, and break the surface. One step of
induction can have the right polarisability or the right screening, not both.

**Against our own arm.**

- With the same labels, learned charges get the liquid's response to a field twice as well as our fixed ones.
- MACE on the labels less our electrostatics has larger force errors in the liquid than plain MACE: 0.394 against 0.280.
  Of the squared error, 72 % is common to all three seeds (plain MACE 48 %), so averaging seeds will not mend it. §11
  finds part of the cause.
- §5 predicted its forces within 10 % of uiu's (60 %). They are 56 % above.
- The transfer test's rule (`transfer-registration.md` §5), on the corrected files and three seeds an arm, gives
  "electrostatics only". Trained on bulk and read on clusters, ours wins the forces (0.80 of the better uiu arm) and
  loses the energies (1.28). Trained on clusters and read in the liquid, it loses both (3.6 and 1.36).

**What this does not show.** The slabs were cut from the liquid and not relaxed. Their dipoles are 1–5 e Å; at 300 K a
slab of this size has about 0.5. The field inside, and so the control's error at zero field, is several times smaller
in a relaxed slab. Under an applied field it is not.

**Found afterwards, not registered: the energy of making the surface** (`interface_read.py zero`, with the other
readings at zero field). A slab's energy less that of the bulk cell it was cut from, error against DFT, over eight slabs.
DFT's own is 194–340 mJ/m² (cut, not relaxed).

| trained on clusters and bulk | error, mJ/m², by seed |
|---|---|
| ours | +3.0, +0.4, +1.1 |
| uiu | −9.9, −8.6, −12.2 |
| neutral uiu | −14.3, −15.2, −16.0 |
| uiu, published backbone | −13.4, −13.0, −12.5 |
| neutral uiu with our labels, weight 10 / 100 | −31.5 / −33.8 |
| MACE-LES | +4.6 (one seed) |
| plain MACE | −30.1, −29.3 |

The sign is the same on every slab for every uiu model. DFT's energies carry the finite-size exchange correction (−0.18
kcal/mol a molecule on this difference, or −26 mJ/m²), as the training labels do. A 5 % error in it would move every
row by 1.3 mJ/m².

*Corrected 30 Dec:* the uiu models' errors here are mostly LES's coarse sum (§15). They say nothing about their physics.

**So on slabs, after training on clusters and bulk:** ours is ahead on the response to a field and on the surface's
energy (the second falls with the correction above). Neutral uiu is ahead on ordinary forces (net 0.24 against 0.29
kcal/mol/Å, torque 0.155 against 0.206 kcal/mol).

## 11. Why our forces are worse, and the hand-over moved

*27 Dec 2026, evening. The diagnosis is exploratory, on files already read. The arm `oursd`, its predictions and its rule
were written before it was trained. Vadic's yes, 27 Dec. Code: `scripts/handover.py`; `scripts/ours_c.py`'s ARMS;
`scripts/interface_read.py zero`.*

**The aim.** What counts is the tests outside the training data, and whether our architecture beats the others there
(Vadic, 27 Dec). A uiu with self-consistent dipoles is not built for now: it would say why we win, not whether. On the
slabs we lead on the response to a field and on the surface's energy, and trail on plain forces (§10).

**The flaw.** MACE learns the labels less our electrostatics. What the induction answers to near molecules is left to
MACE, up to a hand-over at 5–6 Å (job 20's, made for our own short-range network). MACE reaches 6 Å, and its weight for
a neighbour fades: 0.77 at 3 Å, 0.24 at 4.5, 0.10 at 5, 0.02 at 5.5. So the hand-over puts a force (0.3 kcal/mol/Å,
rms) into the labels where MACE hardly sees.

**The evidence** (`results/fs/read/handover_oursc.txt`). If MACE learns another taper than ours, its error is a sum of
the forces that small changes of the taper make. There are 14 such numbers. They are fitted to the seeds' common error
on four fifths of the 30 cells and read on the rest. On the slabs they are the liquid's, unchanged. Errors before and
after taking them off:

| | liquid, common error, kcal/mol/Å | slabs, net force | slabs, torque, kcal/mol |
|---|---|---|---|
| ours | 0.355 → 0.310 | 0.292 → 0.250 | 0.206 → 0.184 |
| uiu | 0.219 → 0.218 | 0.221 → 0.222 | 0.176 → 0.176 |
| neutral uiu | 0.234 → 0.234 | 0.240 → 0.241 | 0.155 → 0.155 |
| plain MACE | 0.231 → 0.231 | 0.739 → 0.738 | 1.136 → 1.136 |

- MACE follows the taper up to 4.8 Å and misses it from 5.1 Å on.
- **Two thirds of the gap to uiu in the liquid is still open,** in squares: each seed's error falls from 0.394 to 0.354,
  and uiu's is 0.253. The electrostatics' own numbers (charges, polarisabilities, flux, C) are not the cause. Letting
  them vary too leaves 0.307.

**The arm `oursd`:** the hand-over at 3–4.5 Å. All else is `oursc`'s: calibration, files, backbone, schedule. What MACE
has to learn stays the same size (5.65 against 5.68 kcal/mol/Å, rms on ten cells). Taking all of the induction off
instead would make it 9.6. The response to a field, the polarisability and χ are `oursc`'s by construction.

**Predicted for seed 0:**

- liquid, atomic forces: 0.30–0.36 (70 %), below 0.30 (15 %);
- slabs, net force 0.23–0.26 (65 %), torque 0.16–0.19 (65 %);
- slabs' net force within 10 % of uiu's (45 %);
- surface energy within 5 mJ/m² (75 %), field inside right to ±0.06 (85 %).

**The rule,** on seed 0. `oursd` takes `oursc`'s place in the final test if all four hold: atomic forces at most 0.365 in
the liquid and 0.31 on the 32-molecule clusters (`oursc` 0.394 and 0.299), net force at most 0.27 on the slabs, surface
energy within 5 mJ/m². My odds: 60 %. Seeds 1 and 2 are then trained. If it fails, `oursc` stays, and no third hand-over
is tried before the final test. That test is B3 (`notes/phaseb-b3-registration.md`), whose rule has replaced §4's.

```bash
# 1. the labels (a CPU node, about 40 min); it puts the training into the GPU queue, then writes the reading files
OURS_ARM=oursd OURS_SEEDS=0 sbatch --array=0 --time=04:00:00 run_ours_prep.sh
# 2. if no worker of run_gpu_queue.sh is running by then: one GPU for the training (about 6 h)
QUEUE_IDLE_HOURS=1 sbatch --array=0 --time=10:00:00 run_gpu_queue.sh
# 3. once both have finished, the login node, env ec
python scripts/interface_read.py b2a && python scripts/interface_read.py zero && python scripts/handover.py --arm oursd
```

## 12. Read, 28 and 29 Dec: the new hand-over, the control's three seeds, fresh slabs and films

*GitHub f0e9b4a, 41e76b4, ec0cc71, f1ed693 and a0a64e1. The slabs and films were labelled and read without a registration
(Vadic, 28 Dec): `notes/phaseb-b3-registration.md` §12.*

**`oursd` passes §11's rule at seed 0:**

| | `oursc`, 3 seeds | `oursd`, seed 0 | the rule | predicted |
|---|---|---|---|---|
| liquid, atomic forces, kcal/mol/Å | 0.394 | 0.359 | ≤ 0.365 | 0.30–0.36, right |
| clusters of 32, atomic forces | 0.299 | 0.306 | ≤ 0.31 | |
| slabs, net force | 0.292 | 0.244 | ≤ 0.27 | 0.23–0.26, right |
| slabs, torque, kcal/mol | 0.206 | 0.193 | | 0.16–0.19, just wrong |
| surface energy, mJ/m² | +1.5 | +1.7 | within 5 | right |

The taper's 14 numbers now take 0.359 to 0.351 only, so the hand-over is no longer a cause.

**On Phase A's slabs `oursd` loses to nobody** (`b3_read.py rehearse --ours oursd`: the four slabs that pass DFT's check,
used as validation, one seed). Ours over the rival:

| | response across | surface energy | net force | torque |
|---|---|---|---|---|
| uiu | 0.47 | 0.24 | 1.11 | 1.04 |
| neutral uiu | 0.44 | 0.15 | 1.05 | 1.24 |

By the yardstick of B3's note (§6) that is better on two and level on two, the last only just. Against each of the
others it is better on three or four and worse on none.

**The control at three seeds: "physics" by §7's rule.** It passes T1, T2, T3a, T5a and T5b, and its slab error with the
field in the vacuum alone is 0.46 against our 0.064. On fresh slabs and films its polarisability is 28–50 % too large
across. Along films of one and two layers it is nearly right (−4 and −8 %). DFT has a film 1.8 times as polarisable along
as across, ours 1.8, the control 1.2–1.4 and the recipes without labels 1.0–1.2. So our labels alone do not carry the
polarisability to a new shape. On the readings of B3's rule, which hand the control the field inside, ours and the
control are even (two each).

**The eight fresh slabs and twelve films, in one line:** against uiu ours has the right polarisability in every direction
without being told the field inside (within 1 %) and 3–5 times smaller errors in the energy of making a surface, and its
plain forces are 1.4–1.5 times as wrong. That is no win. (*30 Dec:* the second of these is LES's coarse sum, §15. uiu's own polarisability errors depend on how it is scaled:
B3's note §12, corrected 29 Dec.) These structures differ from Phase A's slabs in two ways. Their molecules are flexible, and they are hardly polar.

## 13. Why our plain forces lag: what it is not

*28 Dec 2026, on files already read, so exploratory. B2a's 30 liquid cells, atomic forces, kcal/mol/Å.*

| what was tried | `oursd`'s error, 0.359, becomes |
|---|---|
| our charges' error (77 small local dipoles) in the field of molecules beyond 5–6 Å | 0.358 |
| any pair force between atoms, 1.25–9 Å (42 numbers) | 0.359 |
| the size of our Coulomb and induction beyond 5–6 Å | 0.358 |
| the hand-over's taper (14 numbers) | 0.351 |
| C's 66 numbers | 0.356 |
| the taper of the charge flux (7 numbers) | 0.358 |

- Each set of numbers was fitted on four fifths of the cells and read on the rest (the third on all of them).
- **The excess is everywhere.** Whatever the distant field, the coordination, the O–H length or the angle, our error is
  1.3–1.6 times uiu's, in the net force, the torque and inside the molecule alike. In open clusters the excess in
  squares is the same as in the liquid at the same coordination, from four neighbours up.
- **So no single number is wrong.** MACE fits DFT less our electrostatics worse than it fits DFT: 10.7 against 9.4 meV/Å
  on the training set, 14.5 against 10.4 on the validation set.
- **The gap is wider for flexible water.** Our net force and torque are 1.14 and 1.32 times as wrong as uiu's in A3's
  rigid cells, 1.35 and 1.55 times in the flexible ones. A likely reason: our charges change with the molecule's shape,
  through the lone molecule's surfaces and the flux, and these changes sit in the strong fields of the neighbours. MACE
  has to undo that.
- **The less freedom the electrostatics has, the worse the forces in the liquid:** MACE-LES 0.250, uiu 0.253, neutral
  uiu 0.265, the control 0.294 (weight 10) and 0.311 (weight 100), ours 0.359. Plain MACE has 0.280.

**What follows.** What we win on comes from solving the dipoles together, and what we lose on goes with charges that are
fixed before MACE is trained. The two do not exclude each other: MACE-LES's energies and forces with our response, all
already trained, beat every rival on the fresh slabs and films (`notes/phaseb-b3-registration.md` §12, with its
cautions). One model that does both needs learned charges inside our dipoles. That is the combined model set aside on 27
Dec. It was proposed again on this evidence. Vadic said yes on 28 Dec, as an ablation: §14.

**A last cheap try with fixed charges: the arm `ourse`** (`scripts/ours_c.py`, COULOMB_A). *Not to be run for now: §14
comes first.* It is `oursd` with less for
MACE to undo. Of the Coulomb energy between the permanent charges it keeps erf(r / √2 Å) / r, the width of MACE-LES's and
uiu's own sums, where ours had 0.75 Å. The rest goes to MACE. The net force on a molecule in MACE's labels falls from
10.7 to about 7 kcal/mol/Å (DFT's own is 7.5), and the atoms' stays at 5–6. The response to a field, the polarisability
and χ are unchanged by construction.

- **Against it:** a small MACE trained for 20 minutes on 24 cells learned such a label (width 1.5 Å) no better than
  `oursd`'s (1.05 and 1.04 kcal/mol/Å). That is far from the accuracy in question, so it decides little.
- **Predicted for seed 0:** liquid 0.30–0.35 (60 %), below 0.30 (10 %). Net force and torque within 25 % of uiu's on both
  the slabs and the films: 30 %.
- **It takes `oursd`'s place** if the liquid is at most 0.33, the clusters of 32 at most 0.31, Phase A's slabs' net force
  at most 0.25 and their surface energy within 5 mJ/m². Seeds 1 and 2 then go to the arm that stays.

```bash
# 1. labels on a CPU node (about 40 min), which puts the training into the GPU queue, then the reading files (an hour)
OURS_ARM=ourse OURS_SEEDS=0 sbatch --array=0 --time=04:00:00 run_ours_prep.sh
# 2. if no worker of run_gpu_queue.sh is running by then: one GPU for about 6 h
QUEUE_IDLE_HOURS=1 sbatch --array=0 --time=10:00:00 run_gpu_queue.sh
# 3. when both have finished, the login node, env ec
python scripts/interface_read.py b2a && python scripts/interface_read.py zero && python scripts/b3_read.py now --ours ourse
```

## 14. Is it solving the dipoles together? The ablation `uiunsc`

*28 Dec 2026, evening. Vadic's yes, 28 Dec: "let's do 3 and 4 in one experiment". Written before the training. It stands
beside our arm, not in its place. Code: `baselines/mace/les_sc.py`, `run_fs.sh uiunsc`, `scripts/sc_read.py`.*

**Why.** Ours is the only model under 5 mJ/m² on all three kinds of surface, and its polarisability is right. It differs
from neutral uiu in three things at once: its dipoles are solved together, its electrostatics is calibrated on response
labels, and that electrostatics is fixed before MACE is trained. No run separates the three.

**The arm** is neutral uiu with one change. uiu takes every induced dipole as α_i E_i, with E_i the field of the
permanent charges and dipoles alone. Here u_i = α_i (E_i + Σ_j T_ij u_j) is solved exactly, with LES's own smeared
dipole field and over the same pairs. The read-outs, files, backbone, schedule and seed are `uiun`'s. It sees energies
and forces only, none of our response labels.

**A guard comes with it.** One step has an answer for any α. The coupled equations are safe only while every atom's α
stays between about −0.8 and 3.8 Å³, and early in a training the read-out goes far outside, to −5 Å³ in a small trial,
in the one-step arm too. So only the safe part of α is coupled, between −0.71 and 3.01 Å³. What is left of it answers
in one step, as in uiu. For an atom of water nothing is left (about 0.02 Å³ at most). The guard would be a second
change only if the trained one-step arms had atoms that it touches. Step 2 below checks that.

**How it is read.** Like ours: its latent quantities are physical ones and nothing is handed to it. Slabs and films are
read by themselves in vacuum, the box's own dipole field taken off inside the coupled equations.

**Checked** (`tests/test_les_sc.py`): the energy is LES's own energy of all dipoles plus what inducing them costs; to
first order in α it is the one-step energy; forces, and their derivatives by the parameters, agree with differences; a
slab's numbers do not depend on its box; ∂M_z/∂x is the forces' answer to a field.

**A trial on the CPU** (16 channels instead of 64; 56 clusters and 6 cells of B2a's test structures, energies and forces;
one run each, thrown away). Both train steadily. From the 28th epoch on the force errors are 4–12 % apart, the one-step
arm ahead. What each had learned of the polarisability, over DFT's:

| | clusters of 6 / 16 / 32 | liquid, χ |
|---|---|---|
| one step, epochs 31 and 40 | −52 / −53 / −54 %, −47 / −49 / −50 % | −66 %, −62 % |
| together, epochs 32, 40 and 45 | −45 / −48 / −49 %, −32 / −34 / −36 %, −28 / −31 / −32 % | −56 %, −44 %, −41 % |

Together's was still rising when it was stopped, at force errors nine times those of a real training. The guard touched
0.2 % of its atoms by then. A first guard, which could fold back, gave −9 to −17 % in the same trial by pulling α towards
its own middle. That number means nothing, and that guard is gone.

**How much polarisability to expect.** Trained on energies and forces, a model learns how much of a far field the liquid
lets through, not the polarisability itself (§9). DFT leaves 0.57. Our one-step arms leave 0.66–0.70, and uiu's three
released bulk models, with one, two and three calls of the same step, 0.68, 0.67 and 0.64
(`claude/uiu-self-consistency-check.md` in the project). If the coupled arm settles at 0.64–0.68 too, its χ is 0.47–0.56:
25–37 % too low, not 58 %.

**Predicted for seed 0:**

| | one step, 3 seeds | "yes" needs | my odds of "yes" |
|---|---|---|---|
| surface energy, rms error on the fresh slabs / films, mJ/m² | 17.3 / 10.9 | ≤ 6 / ≤ 4 | 40 %, at least partly 60 % |
| polarisability, error on clusters / liquid / fresh slabs / films | −50 / −58 / −30 / −28 % | all within 15 % | 15 %, at least partly 35 % |
| forces, liquid / net on the fresh slabs / on the films, kcal/mol/Å | 0.266 / 0.266 / 0.258 | at most 1.1 times | 75 % |

The polarisabilities are the atoms' own answers, for both arms. uiu's authors' scaling (times ε_e, 1.33) is not used here:
the arms see clusters in vacuum too, where no ε_e belongs.

"Partly" (the first two rows) is at most half the one-step error everywhere. `scripts/sc_read.py` applies this rule. The
one-step arm's three seeds lie within 17.1–17.5 and 10.6–11.1 mJ/m², so one seed can answer the first question.
(Baselines of 29 Dec, on all eight fresh slabs. The thresholds and odds are those of 28 Dec, before any training.)

*Added 29 Dec, still before the training.* The one-layer films show how strongly a model's dipoles couple, whatever their
size: polarisability along over across is 1.81 for DFT, 1.09 for one step, 1.36 for the control. For a flat layer it is
about (1 + 2x)/(1 − x), with x = 0.2 at DFT's polarisability and less for one 25–37 % too low. So I expect 1.35–1.55 for
seed 0 (65 %; `scripts/b3_side.py`).

*And the sharper test, the same afternoon, before the training.* On four films every one-step model's error across is 21
to 48 points above its error along, in every seed, with or without our labels. Coupled dipoles that are too weak are too
weak in both directions: 0 to 14 points apart, down to 60 % of a molecule's right polarisability. So for `uiunsc` I expect
at most 15 points on one and on two layers, whatever its polarisability (85 %). If it has more, its dipoles do not see
each other as DFT's do, and the answers below say nothing about the idea.

**What follows from each answer:**

| surface energy | polarisability | then |
|---|---|---|
| yes | yes | Solving together is what carries over to surfaces, and energies and forces alone teach the polarisability. Neither needs our labels. If the forces survive too, this arm is level with ours where ours wins and ahead where ours trails, and Vadic decides which of the two the paper is about. |
| no | yes | It gives the polarisability but not the surface energy. Ours has that from something else, and the paper must not credit the dipoles with it. |
| yes | no | Solving together is what the surfaces need. Energies and forces do not teach the polarisability, so that still takes labels. The next arm is this one with a few of ours (`train_resp.py` takes it as it is). |
| no | no | Solving the dipoles together is not why we win. The calibration on response labels is what is left. |

If the forces do not survive, our larger plain forces are not the fixed charges' fault alone. "Partly" counts as no for
what the paper may say. Seeds 1 and 2 follow if either of the first two answers is yes or partly.

```bash
# 1. the training goes into the GPU queue (Niflheim, ~/EC)
mkdir -p queue/new queue/todo
echo "bash run_fs.sh uiunsc 0 both" > queue/new/05_fs_both_uiunsc_s0.sh
mv queue/new/05_fs_both_uiunsc_s0.sh queue/todo/
#    if no worker of run_gpu_queue.sh is running: one GPU, about 11 h
QUEUE_IDLE_HOURS=1 sbatch --array=0 --time=16:00:00 run_gpu_queue.sh
# 2. meanwhile, login node, env mace-polar, minutes: the one-step arms' own alphas
python baselines/mace/les_sc.py results/fs/runs/fs_both_uiun_s?/fs_both_uiun_s?_stagetwo.model
# 3. when it has finished, env ec
python scripts/sc_read.py && python scripts/b3_read.py now --ours oursd && python scripts/b3_side.py
python scripts/interface_read.py b2a
```

**Read, 30 Dec: "no" and "yes", and the first is not the dipoles' fault (§15).** One seed (14ac713; `sc_read.py`):

| | one step, 3 seeds | together, seed 0 | ours, `oursd` |
|---|---|---|---|
| **polarisability:** clusters of 6 / 16 / 32 | −52 / −50 / −50 % | **−2.9 / −3.3 / −3.2 %** | −0.2 / −0.3 / 0 % |
| the liquid, χ | −58 % | **−3.0 %** | +0.1 % |
| films along / across | −59 / −28 % | **−3.8 / −1.1 %** | +0.3 / +0.9 % |
| slabs, fresh / Phase A's | −30 / −31 % | **−2.0 / −1.6 %** | +0.3 / +0.7 % |
| **forces in a field,** told nothing: liquid | 0.112 | **0.054** | 0.088 |
| fresh slabs / films across | 0.126 / 0.106 | **0.051 / 0.053** | 0.079 / 0.082 |
| free O–H on the fresh slabs | 0.104 | **0.069** | 0.071 |
| **surface energy,** fresh slabs / films, mJ/m² | 17.3 / 10.9 | 20.6 / 13.1 | **3.4 / 1.8** |
| **plain forces:** liquid / net on the slabs / on the films | 0.266 / 0.266 / 0.258 | 0.277 / 0.301 / 0.268 | 0.359 / 0.359 / 0.314 |

- **Energies and forces alone teach the right polarisability once the dipoles are solved together.** No response label, no
  ε∞ and no field went into this model. The same network with one step ends at half of it. I gave this 15 %.
- **It holds on every shape,** seen or not, and in both directions of a film: 2 to 3 points apart, where one step is 24 to
  34 apart.
- **It holds structure by structure.** Over 40 clusters it is 0.969 of DFT's with a spread of 0.009, and the part of the
  polarisability that depends on direction has slope 0.86 (one step 0.33, the control with our labels 0.83, ours 0.90).
- **Its forces in a field are better than ours and uiu's everywhere.** Only the control is level or ahead (0.045 in the
  liquid, 0.051–0.060 on the films), and that has our labels and is handed the field inside.
- **Plain forces:** 4 % worse than one step in the liquid and on the films, 13 % in the net force on the slabs. That is just
  over the 10 % allowed, so "no" by the rule.

*My predictions of 28 and 29 Dec.* Right: at most 15 points between a film's two directions (85 %). Wrong: polarisability
("yes" 15 %), a one-layer film's ratio of 1.35–1.55 (65 %; it is 1.76, DFT 1.81), surface energy ("yes" 40 %), forces ("yes"
75 %). I expected the polarisability to stay 25–37 % too low because one-step models leave 0.66–0.70 of a far field where
DFT leaves 0.57. The coupled model leaves 0.58. So those 0.66–0.70 were the one step's compromise, not what the data teach.

*Is it new?* A quick look on 30 Dec at eight papers of 2025 and 2026 found nobody who trains on energies and forces alone
with dipoles solved together and then checks the polarisability against DFT, at home and on new shapes. Closest:

- MACE-POLAR-1 (arXiv:2602.19411): energies and forces alone, two updates and no more. Its small molecules' polarisabilities
  are off by 1.8 Å³.
- Baldwin et al. (arXiv:2603.14700): solved to the end, but trained on DFT's multipoles and dipoles, as far as section
  VI.A. The results after that could not be read here. **They have to be read before anything is claimed.**

## 15. LES's coarse sum made every learned-charge model's surfaces too cheap

*30 Dec 2026. Found on files already read. The predictions at the end are written before the new arms are trained. Code:
`scripts/les_sum.py`; `run_fs.sh uiunf` and `uiunscf`.*

**What is wrong.** LES sums an open cluster pair by pair and a periodic cell in reciprocal space, up to 2π/dl. At its
default, dl = 2 Å, the second leaves a tail out, but all of every charge's and dipole's own energy is taken off. The same 16
molecules with the same charges and dipoles, in a 50 Å box less in the open, in meV a molecule:

| dl | MACE-LES | uiu | neutral uiu | together |
|---|---|---|---|---|
| 2 Å (LES's default, every learned-charge arm so far) | −4.5 | −12.0 | −16.4 | −18.6 |
| 1.5 Å | −0.08 | −0.15 | −0.22 | −0.26 |
| 1.25 Å | −0.003 | −0.005 | −0.007 | −0.009 |

**What it does.** We train on clusters and cells together. MACE has to make up for the difference, and all it can see is where
a molecule sits: inside a liquid it adds the tail back, at a cluster's surface it does not. A slab is summed as a cell. So
its surface molecules come out too low and the surface too cheap, and the inside of a large cluster too high.

**The evidence.** Over 13 runs of five arms the error in the slabs' surface energy follows the tail of the run's own charges:
correlation 0.98, 1.07 mJ/m² per meV, which leaves 1.4 of 14.8 mJ/m². The films: 0.97. The clusters of 32, with the other
sign: −0.94. 1.07 mJ/m² per meV is what a third of a slab's molecules would give.

**What falls.**

- **Our lead over uiu in the energy of a surface** (3.4 against 13.3 mJ/m² on the fresh slabs) says how we trained uiu, not
  how good its physics is. The same goes for neutral uiu, the published backbone, the control and `uiunsc`. MACE-LES has a
  small tail and was level with us all along.
- §7 of `claude/our-force-error-diagnosis.md` looked for the cause in the one-step dipoles. That was wrong.
- **It was avoidable.** Jobs 16.5 and 16.6 found in November that dl = 2 Å is too coarse for water, and Phase A's patched arm
  has 1 Å. On 24 Dec I left the uiu arms at the published 2 Å to change one thing at a time, and did not see what that does
  when clusters and cells are trained together.
- uiu's own authors train on periodic cells alone, where the tail is the same everywhere. Their results are not touched.

**The arms that settle it:** `uiunscf` (together) and `uiunf` (one step), with dl = 1.25 Å and nothing else changed.

**Predicted for seed 0:**

| | `uiunscf` | `uiunf` |
|---|---|---|
| surface energy at most 6 mJ/m² on the fresh slabs and 4 on the films | 75 % | 70 % |
| polarisability | every error within 6 % (65 %), within 15 % (85 %) | the liquid still 45–60 % too low (90 %) |
| clusters of 32, mean energy error within 1.5 meV a molecule | 75 % | 75 % |
| forces at most 1.1 times `uiunf`'s, as in §14 | 55 % | |

**If `uiunscf` passes the first two rows** it is level with ours or ahead on every reading of B3, with energies and forces as
its only labels. My proposal then: it becomes the paper's model, seeds 1 and 2 of both follow, and ours is the reference
with fixed physics. Vadic decides.

```bash
# one GPU, about 12 h each, the coupled one first (the finer sum takes 0.1 GB more a cell); on Niflheim, ~/EC
mkdir -p queue/new queue/todo
echo "bash run_fs.sh uiunscf 0 both" > queue/new/06_uiunscf_s0.sh && mv queue/new/06_uiunscf_s0.sh queue/todo/
echo "bash run_fs.sh uiunf 0 both" > queue/new/07_uiunf_s0.sh && mv queue/new/07_uiunf_s0.sh queue/todo/
#    if no worker of run_gpu_queue.sh is running:
QUEUE_IDLE_HOURS=1 sbatch --array=0 --time=32:00:00 run_gpu_queue.sh
# after the first: python scripts/sc_read.py --one uiun --sc uiunscf ; after both: --one uiunf --sc uiunscf
python scripts/les_sum.py && python scripts/b3_read.py now --ours oursd && python scripts/b3_side.py
```

**Read, 1 Jan: everything above came true** (a7fe133; `together_uiunf_uiunscf.txt`, `now_oursd.txt`, `les_sum.txt`). One seed
of each:

| | one step, `uiunf` | together, `uiunscf` | ours, `oursd` |
|---|---|---|---|
| **plain forces,** kcal/mol/Å: liquid / clusters of 32 | 0.255 / 0.256 | 0.256 / 0.269 | 0.359 / 0.306 |
| net force, liquid / fresh slabs / films | 0.235 / 0.230 / 0.239 | 0.237 / 0.227 / 0.235 | 0.367 / 0.359 / 0.314 |
| **surface energy,** mJ/m²: fresh slabs / films / Phase A's | 5.0 / 2.3 / 4.9 | 3.1 / 2.7 / 1.3 | 3.4 / 1.8 / 2.4 |
| clusters of 32, mean energy error, meV a molecule | +0.27 | +0.63 | +0.56 |
| **polarisability:** clusters / liquid | −50 to −52 / −57 % | **+2 / +4 %** | 0 / 0 % |
| fresh slabs / films across | −29 / −28 % | **+2 / +3 %** | 0 / +1 % |
| the same by uiu's authors' scaling: liquid / slabs / films | −43 / −6 / −4 % | | |
| **forces in a field:** liquid / slabs / films | 0.124 / 0.129 / 0.110 | **0.059 / 0.047 / 0.050** | 0.088 / 0.079 / 0.082 |
| free O–H on the fresh slabs | 0.146 | 0.094 | **0.071** |

- **The coarse sum was the whole reason for the cheap surfaces.** With the finer one the one-step model goes from 17.3 to 5.0
  mJ/m², the coupled one from 20.2 to 3.1. So a good surface energy says nothing for coupled dipoles, nor for ours.
- **Nothing that is usually reported tells the two models apart:** the same forces, torques and surface energies, on polar
  slabs too. One has the polarisability off by about half, the other by 2 to 4 %. Only a field shows it.
- **Against ours** the coupled model is better on 7 of B3's 9 readings and worse on one, the films' surface energy (2.7
  against 1.8). Ours stays ahead on the free O–H bonds. Its pull between far clusters is as good as ours (1.4–1.6 % against
  1.5–2.8 %).
- **How much one seed says.** The coarse-sum arm now has three: −3, −11 and −7 % in clusters. So "within 15 %" stands for that
  arm, and for `uiunscf` the last few per cent are open. Seeds 1 and 2 are needed before a number goes into a paper.
- My eight odds above (55 to 90 %) all came in.

**What decides which model leads** is still not run: `uiunscf` trained on the liquid alone (`run_fs.sh uiunscf 0 bulk`). It is
also the open box of the table at the end of `hfo2-films.md` §14: does the learned model need an edge in water?

```bash
# Niflheim, ~/EC; one GPU, about 10 h for the first and 12 h for each of the others
mkdir -p queue/todo
q () { echo "bash run_fs.sh uiunscf $1 $2" > queue/t && mv queue/t queue/todo/$3.sh; }
q 0 bulk 10_uiunscf_bulk_s0; q 1 both 11_uiunscf_both_s1; q 2 both 12_uiunscf_both_s2
#    if no worker of run_gpu_queue.sh is running:
QUEUE_IDLE_HOURS=1 sbatch --array=0 --time=40:00:00 run_gpu_queue.sh
# after each: python scripts/interface_read.py b2a ; after the seeds: python scripts/sc_read.py --one uiunf --sc uiunscf
```

**Read, 2 Jan: three seeds of both, and the liquid alone** (69f676f). Means of three seeds:

| | one step, `uiunf` | together, `uiunscf` | together, trained on the liquid alone | ours, liquid alone |
|---|---|---|---|---|
| plain forces, liquid, kcal/mol/Å | 0.251 | 0.246 | 0.235 | 0.372 |
| net force on the fresh slabs / films | 0.215 / 0.231 | 0.209 / 0.238 | | |
| surface energy, fresh slabs / films, mJ/m² | 3.5 / 1.9 | 2.4 / 2.1 | | |
| polarisability of clusters | −48 % | +1 % (−2 to +4) | −1 % (−10 to +7) | −1 % |
| of the liquid, χ | −55 % | +4 % (−1 to +10) | −1 % (−10 to +7) | 0 % |
| slabs and films, along / across | −43 / −1 %, by its authors' scaling | +2 / +2 % | **−2 / −1 %** | −2 / 0 % |
| their atoms in a field, along / across | 0.113 / 0.106 | 0.063 / 0.046 | **0.067 / 0.060** | 0.092 / 0.079 |
| pull between clusters 12–30 Å apart, error | 2–3 % | 2 % | 4 % | 2–3 % |
| forces on clusters of 6 / 16 / 32 | | | 0.26 / 0.31 / 0.31 | 0.25 / 0.33 / 0.36 |

- **The headline pair stands with three seeds each:** the same forces, torques and surface energies, and half the
  polarisability in one of them.
- **In water the coupled model needs no edge.** Trained on the liquid alone it is right on slabs, films and clusters. Its
  one-step twin is not (along −60 %, across −30 %, atoms across 0.180).
- **It leads in water.** §13 of `our-force-error-diagnosis.md` (project) said ours would if the coupled model were more than twice as
  wrong on the pull between far clusters and 1.1 times on their forces. It is 1.5 to 2.2 times on the first and level or ahead on
  the second. Four of my five guesses for it came in.
- What it has learned, and what not, is the same as in HfO₂: `hfo2-films.md` §15.
