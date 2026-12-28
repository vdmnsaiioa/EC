# Phase B, B3: water surfaces and confined water, outside the training data

*Drafted 20 Dec 2026, rewritten 28 Dec, Claude's, for Vadic. **Not registered.** On 28 Dec Vadic dropped the
registration ("i dont care about registration anymore ... just run the comparison"). The twelve films and slabs 0–4 were
labelled and read the same day (§12). So this is a test on structures nobody trained on, and not a blind one. Slabs 5–7
and the field along the surface are not read yet. The rule of §6 is a yardstick of our own.
`scripts/phaseb_interface.py` writes B3's VASP inputs with `B3_LABEL_BLIND=1` and parses them with `B3_UNREGISTERED=1`.*

## 1. The question

**Does our architecture beat learned electrostatics on shapes of water that no model was trained on?** (Vadic, 27 Dec.)

- Every arm was trained on the same clusters of 2–16 molecules and the same cells of the liquid. None has seen a
  surface, a film or an applied field.
- The shapes are fresh water surfaces and films of confined water, one, two and three layers.
- All predictions were to be committed before the first DFT label is read. They were not (§12).

## 2. The structures

- **Slabs** of 64 flexible waters in the flexible cells' square (12.42 Å) with 15 Å of vacuum.
- **Films of confined water** (added 27 Dec): one, two and three layers in the same square, 16, 32 and 48 molecules.
  - Two smooth walls hold a film flat while it is sampled, 6.7, 9.5 and 12.5 Å apart. They act on the O atoms alone,
    with the 10-4 potential of a sheet of carbon as dense as graphene (Werder et al., J. Phys. Chem. B 107, 1345, 2003).
  - The walls are gone from the labels and from every model. The films test confined water's own response. They do not
    test the walls', and they do not give the dielectric constant an experiment measures.
  - The numbers of molecules leave little sideways pressure in classical runs of the same model: −1.4 ± 0.4, −0.1 ± 0.5
    and +1.2 ± 0.3 kbar.
  - A film's box has 3.1 Å for each layer and 15 Å of vacuum.
- **Sampling** (`run_b3_sample.sh`): ring-polymer MD of q-TIP4P/F with `flex_data.py`'s settings (32 beads, 300 K, 0.5
  fs). 20 ps for the interfaces to form, then a frame every 5 ps for 40 ps. Seeds 200 and 201, B3's own.
- **The cut** (`phaseb_interface.py cut`, seed 20261220, plus the number of layers for a film): one bead a frame, drawn;
  every O wrapped into the square, molecules whole; the O centre in the box's middle.
- **A frame is kept** if every molecule is inside the monomer surfaces' range, no O is more than 3.5 Å from every
  other O, and every atom is at least 3 Å from the faces along z.
- **The units:** the first 4 kept frames of each seed for the slabs (8), the first 2 for each film (4 each, 12).
  In-plane labels for the first 2 slabs (units 0, 1, 4, 5) and the first film (0, 2) of each seed.

## 3. The labels

- **VASP at A1's settings** (`notes/e4-a2-registration.md` §2): revPBE0, O_h and H_h at 1000 eV, PRECFOCK Normal, Gamma,
  EDIFF 1e-6. ALGO All for the hybrid stages. Normal stops with a slab's dipole unconverged (26 Dec, `run_t4_all.sh`).
- **normal** (LDIPOL, IDIPOL = 3): revPBE as a seed, then revPBE0 at zero field (f0) and at +0.1 and −0.1 V/Å in the
  vacuum (fp, fm), both from f0's wavefunctions. Energies, forces and the dipole of each.
- **inplane** (LCALCEPS, no dipole correction): the cell's ε∞ and every atom's Born charges, read for a field along x
  and y alone. Along the surface the slab is uniform and the field continuous, so the periodic box's response is the
  slab's.
- **Added after:** D3(0)'s two-body term (`phaseb_interface.py d3`), and to the energies the finite-size exchange, 27.3
  eV Å³ (1/V − 1/8000) a molecule, as in the training labels.
- **The sign.** At EFIELD > 0 VASP pushes O along +z and H along −z, and prints a dipole that counts electrons as
  positive. ∂M_z/∂x is minus the force difference over the field.
- **DFT's own check** (`b3_read.py check`), before any model is read. From the energies at +E, 0 and −E:
  M₀ = −[E(+) − E(−)]/2E and α = −[E(+) + E(−) − 2E(0)]/E². They have to agree with the printed dipoles within 0.002 e Å
  and 0.5 %, and the forces with the sign above. A unit that fails is converged further, and not read until it passes.

## 4. The arms

Three seeds each, trained on clusters and the liquid (`fs_both_*`, `notes/interface-comparison.md`).

| arm | what it is | what it is told about a field |
|---|---|---|
| **ours**, `oursd` or `oursc` (§11 there) | DFT charges of the molecule, a fitted polarisability, dipoles solved together, MACE on the rest | the field in the vacuum |
| uiu | MACE with learned charges, dipoles and one step of induced dipoles (Park et al. 2026) | ε∞, and the field inside |
| neutral uiu | the same with neutral molecules | the same |
| uiu, published backbone | 1 layer, 4.5 Å, 128 channels | the same |
| MACE-LES | MACE with learned charges | the same |
| MACE | no long range | it has no answer |
| *the control* | neutral uiu trained on our response labels too | the field inside |

- **The rivals' recipe** is their authors': the force √ε_e Z E, with ε_e = ε∞/(1 + χ) from the model's own χ in the
  liquid. Across a surface E is the vacuum's over ε∞, along it the applied one. ε∞ is DFT's of the training cells
  (1.752). This hands them the right field for a flat shape. Ours has to find it.
- **Ours saw response labels** (about 70 clusters and six cells), the rivals did not. The control says what the labels
  alone would do for a rival. It is reported in the same table and does not count in the rule, because nobody has
  published such a model.
- Every model's slab or film is read by itself in vacuum: the periodic box's own field is taken out
  (`interface_read.alone`).

## 5. The readings

Errors against DFT, over the units that pass its check (`scripts/b3_read.py read`). "Films" is the mean of the three
thicknesses. So there are ten readings, five on slabs and five on films.

| reading | what | error |
|---|---|---|
| across | every atom's force per unit field across the surface, ∂M_z/∂x | rms over DFT's rms |
| along | the same for a field along the surface | rms over DFT's rms |
| surface | the energy of making the two surfaces out of the liquid (B2a's 30 test cells) | rms over units, mJ/m² |
| net | every molecule's net force at zero field | rms, kcal/mol/Å |
| torque | its torque about the centre of mass | rms, kcal/mol |

**Read beside, not in the rule:**

- a rival's answer to a field with one number fitted to DFT's ("best scale"). No recipe with one scalar can do better;
- the unit's polarisability across the surface;
- the control with the field in the vacuum alone.

## 6. The rule

The rivals are taken one by one. On a reading, ours over the rival (means of the seeds) is

- **better** at 0.8 or less, **worse** at 1.25 or more, **level** between;
- level too if the ratio crosses 1 in more than 5 % of 4,000 draws of the units with replacement.

| outcome | condition | what we say |
|---|---|---|
| **clear win** | against every rival better on at least two readings and worse on none | ours beats learned electrostatics on new shapes, at no cost |
| **win on balance** | against every rival better on more readings than worse | it beats them, and we name what it costs |
| **no win** | anything else | we do not claim it |

- The whole table is published whatever the outcome.
- **If a rival at its best scale comes level with ours across,** we say that one fitted number closes that gap.
- **If the control is not beaten on balance,** we say that the labels do it, and not the architecture.

## 7. Predictions

*Claude's, 28 Dec, for `oursd`, written before any label was read. §12 compares.*

What they rest on: the rehearsal (§8), and the flexible liquid, where the same models have been read. There the error
for a field handed to everyone is 0.088 (ours), 0.079 (uiu), 0.112 (neutral uiu), 0.095 (published backbone) and 0.147
(MACE-LES). Handing over 1/ε∞ is 5 % too strong for a slab of this size, on top of the 5–9 % by which the uiu recipes
overshoot.

| | ours | uiu | neutral uiu |
|---|---|---|---|
| across, slabs | 0.08–0.10 (70 %) | 0.10–0.14 (70 %) | 0.13–0.18 (70 %) |
| across, films | 0.08–0.12 (65 %) | 0.10–0.18 (65 %) | 0.12–0.22 (65 %) |
| along, slabs and films | 0.08–0.10 (70 %) | 0.07–0.10 (70 %) | 0.09–0.13 (70 %) |
| surface, slabs, mJ/m² | 1–5 (65 %) | 4–12 (65 %) | 6–16 (65 %) |

- **Net force and torque:** within 25 % of uiu's, on slabs and on films (60 %).
- **Our polarisability across:** within 3 % of DFT's on slabs and films (75 %).
- **The outcome:** clear win 30 %, win on balance 45 %, no win 25 %. With `oursc` in its place: 10, 45 and 45 %.
- **The closest rival is uiu.** Our lead across is likely to be 1.2–1.5 times, not the factor 2 of the rehearsal: our
  charges are fixed, and flexible molecules cost us more than them.

## 8. The rehearsal

The scorer on Phase A's eight slabs of rigid water, all read before (`b3_read.py rehearse --ours oursc`). It gives the
earlier readers' numbers to 1e-9. Four slabs pass DFT's check. There is no field along them, and there are no films.

| | across | surface, mJ/m² | net | torque |
|---|---|---|---|---|
| ours (`oursc`) | 0.064 | 1.8 | 0.305 | 0.215 |
| uiu | 0.135 | 9.7 | 0.234 | 0.192 |
| neutral uiu | 0.145 | 15.5 | 0.247 | 0.162 |
| uiu, published backbone | 0.148 | 13.3 | 0.384 | 0.319 |
| MACE-LES (one seed) | 0.241 | 10.0 | 0.314 | 0.457 |
| MACE | 1 | 52.6 | 0.935 | 1.442 |
| the control, weight 100 (one seed) | 0.105 | 45.7 | 0.356 | 1.048 |

Of these four readings ours is better than uiu on two and worse on one, and the same against neutral uiu. It is worse on
none of the others'. With `oursd` (28 Dec, seed 0: net 0.259, torque 0.200) it is better on two and worse on none against
both (`notes/interface-comparison.md` §12).

## 9. Cost and order

1. **Sampling, the cuts and D3:** one job of 8 cores, a few hours (`run_b3_sample.sh`).
2. **Every arm's predictions:** one job of 12 cores, a few hours, no GPU (`run_b3_predict.sh`), once our arm is chosen
   and trained. They are committed.
3. ~~The registration.~~ Dropped, 28 Dec.
4. **DFT** (`run_b3_vasp.sh`; `B3_FILM=1`, `2`, `3` for the films), on xeon24el9_512:
   - slabs, normal: 8 × (1.7 + 5 + 2 × about 12–17 h) on 12 cores, about 3,000–3,800 core-hours, from A0's slab (gga 1.7
     h, f0 4.95 h, f1 16.9 h, peak 122 GiB). Three passes: gga + f0, then fp and fm at once. About 2 days if the queue
     allows;
   - measured: 17–19 h a slab and 1.0, 3.5 and 8.9 h a film, all four stages, about half of what was estimated. The
     estimates were 18, 82 and 212 core-hours a film;
   - in-plane: 4 slabs and 6 films. From the liquid cells (9.8–16 h on 12 cores, 68 GB) by the electrons squared and the
     box: about 1, 6 and 15 h a film, 25–35 h a slab.
5. **`b3_read.py check`, then `b3_read.py read`.**

**The dry runs** (exempt from the guard; made from flexible training cell 0): `B3_DRY=1 sbatch --array=0
run_b3_vasp.sh`, then `B3_ONLY=fp`, then `B3_SET=inplane`; with `B3_FILM` a film's.

## 10. Before the slabs' labels are read

1. Our arm chosen (`oursd`, by `notes/interface-comparison.md` §11, unless something better replaces it), and its three
   seeds trained.
2. The structures sampled and cut.
3. Every arm's predictions committed (`results/fs/b3/`, `results/fs/lr/*/b3.npz`).
4. One dry run read, for the cost and the chain.
5. Vadic's go.

## 11. What this cannot say

- **Slabs of 64 molecules are mostly surface,** and the films wholly. A thicker slab costs about the square of its
  electrons.
- **One functional, one kind of matter,** clamped nuclei. A second material is a separate test.
- **Flat shapes in a uniform field are the easy case for the rivals:** the field inside can be written down and handed
  to them. A shape without such a formula would be harder on them.
- **The sampler is a classical water model.** It decides which geometries are drawn, not their labels.
- **Phase A's slabs were in view** when our arm was designed, and the readings were chosen on them.

## 12. Read, 28 Dec: five fresh slabs and the twelve films

*Labels and first tables by the Niflheim session (41e76b4, ec0cc71), all converged. DFT's own check: at most 0.0001 e Å on
every unit. Scores: `python scripts/b3_read.py now --ours oursd` (`results/phaseb_b3/now_oursd.txt`). Not registered, not
blind. Nothing along the surface yet.*

Ours is `oursd`, one seed. The rivals have three. Films: the mean of the three thicknesses.

| | slabs: ours | uiu | neutral uiu | MACE-LES | films: ours | uiu | neutral uiu | MACE-LES |
|---|---|---|---|---|---|---|---|---|
| across, by the rivals' recipe | **0.080** | 0.093 | 0.099 | 0.186 | 0.082 | **0.071** | 0.090 | 0.164 |
| across, as the model gives it | **0.080** | 0.145 | 0.127 | 0.477 | **0.082** | 0.108 | 0.106 | 0.412 |
| surface, mJ/m² | **3.9** | 13.2 | 17.1 | 4.0 | **1.8** | 8.5 | 10.9 | 3.9 |
| net force, kcal/mol/Å | 0.362 | 0.258 | 0.271 | **0.246** | 0.314 | **0.231** | 0.258 | 0.272 |
| torque, kcal/mol | 0.272 | **0.180** | 0.187 | 0.223 | 0.245 | **0.171** | 0.178 | 0.187 |
| *polarisability across* | **+0.2 %** | −32 % | −30 % | −100 % | **+0.8 %** | −31 % | −28 % | −100 % |

- **By §6's rule: no win.** Against uiu ours is better on two readings of eight and worse on four, against neutral uiu
  two and three. Against the published backbone it is six and none, against plain MACE four and none, against MACE-LES
  three and two.
- **What we win against uiu:** the polarisability, to 1 % on every shape, and the energy of making a surface. MACE-LES is
  level with us on the second on the slabs.
- **What we lose:** plain forces. Net force and torque are 1.4–1.5 times uiu's.
- **The response to a field is level** if uiu is told the field inside. Told nothing, it is 1.3 (films) and 1.8 times
  (slabs) as wrong as ours. With one number fitted to DFT uiu and neutral uiu are at 0.04–0.06 and ours stays at 0.08:
  their charges have the better pattern, ours the right size.
- **The control** (our labels, one step) gets the polarisability 28–50 % too large, and the more so the thicker the water.
- **Polarisability across a molecule, over a lone one:** DFT 0.70, 0.68, 0.68 for one to three layers and 0.72 for the
  slabs.
- **At zero field the long range matters less here than on Phase A's slabs:** plain MACE's net forces are as good as
  ours. Those slabs were cut from the liquid and had dipoles of 1–5 e Å.

**Our response and good forces do not exclude each other.** Take the energies and zero-field forces of MACE-LES, already
trained, and the response of our electrostatics (`b3_read.py now --ours oursd --zero maceles`). That is one energy
function, E(x) − M(x)·E − E·α(x)·E/2. On these seventeen structures it is better than every rival on two readings or more
and worse on none, a clear win by §6. Three cautions. It was tried after the results were known. Its wins over uiu are
MACE-LES's surface energies. And on Phase A's polar slabs MACE-LES's torques are twice as wrong as ours. So it is no
answer, but it shows what one model would have to do.

**§7's predictions.** Right: ours across, our polarisability and our surface energy on the slabs. Wrong: by their recipe
uiu and neutral uiu are better than I said, on the films (0.071 and 0.090, not 0.10–0.18 and 0.12–0.22) and on the slabs
(0.093 and 0.099, not 0.10–0.14 and 0.13–0.18). Their surface energies are worse than I said (13 and 17 mJ/m², not 4–12
and 6–16). And our net force and torque are not within 25 % of uiu's.

**A correction.** The first tables gave 0.74–0.81 across for `both uiu45` and `bulk uiu`. Seed 0 of each has all its latent
charges with the other sign, which leaves the energy as it is, and it was averaged in as it stood.
`film_read.charge_sign` now reads every model with O negative: 0.09–0.13 and 0.09–0.16.
