# Fig. 3 of the label-free preprint: what is needed

6 Dec 2026. Vadic decided to make Fig. 3 before posting (target arXiv ~7 Dec). This file is the brief for the session
that makes it. The figure, the run and the caption are exploratory: say so in the caption and in the text.

## What the figure shows

Fig. 3 checks Proposition 1 (`theory.tex`, `prop:sharing`, Eqs. `eq:prop1` and `eq:share`) against MACE-POLAR-1 S, M, L.

- **(a) The first sharing step against the outcome.** For each different-molecule pair at 1000 Å (job 17R's 8 hetero
  pairs × 4 orientations = 32 frames) and each model: x = the charge that the *first* sharing step moves onto A,
  `Q_A^(1) = F_B q0_A - F_A q0_B` (Eq. `eq:share`), y = the final net charge on A that the model outputs. The identical
  pairs (job 17R's `CONTROLS`: H2O+H2O, C6H6+C6H6, CH4+CH4) sit at (0, 0) and are the control. Colours S/M/L as in every
  figure (`COLOR` in `make_figures.py`). Linear axes, or symlog if the range demands it; a dotted diagonal.
- **Inset in (a), or a supplement panel if the inset is crowded: shares in the pair against alone.** Each atom's
  charge and spin in the pair minus the same atom in the molecule alone (`Δq_i`, `Δs_i`), the literal x_F of
  Eq. `eq:prop1`. This also shows §4.2's point: the model spreads a fragment's charge over its atoms differently in the
  pair from when that molecule is charged alone, which is why M and L fail the net-charge check.
- **(b) S's charging check.** From `results/preprint/charging.json` (exists; `baselines/mace/preprint_charging.py`):
  per hetero frame, the measured plateau (`measured`) against the sum of the two fragments' charging energies
  (`predicted`), S in full colour. M and L faded or absent: decide by legibility. The numbers in §4.2 (correlation
  0.88, 45 % of the rms; M, L −0.36, −0.47) come from this file's `summary`: the panel must agree with them.

Do **not** plot one step's own output against Eq. `eq:share` for that step: the formula holds for every step by
construction, so all points would sit on the diagonal and test nothing. The first step against the *final* charge is
the test: after step 0 the field acts and two more steps re-share with new weights.

## How MACE-POLAR-1 shares charge (mace-torch 0.3.18, `mace/modules/extensions.py`, `PolarMACE.forward`)

Read in the `mace-polar` env (`~/anaconda3/envs/mace-polar`); line numbers as installed on 6 Dec.

- `spin_charge_density` is `[n_atoms, 8]` (`charges_irreps` `1x0e+1x1o+1x0e+1x1o`), viewed as `[n_atoms, 2, 4]`:
  channel 0 = alpha, 1 = beta; component 0 is each channel's charge (l = 0), 1–3 its dipole.
- **Before step 0** (l. 1080–1111): `spin_charge_density = Σ_layers lr_source_maps[i](node_feats).squeeze(-2)`.
  S has 1 layer map, M 2, L 3. This sum is `q0` (per atom, per channel).
- **Step 0** (l. 1154–1183): raw weights `f = fukui_source_map(fukui_input)`, `[n_atoms, 2]`, normalised over the whole
  structure; then `q_i += f_i (X_c - Σ_j q_j)` per channel, with `X_alpha = (Q + (2S+1) - 1)/2`,
  `X_beta = (Q - (2S+1) + 1)/2`. For a neutral singlet both targets are 0.
- **Steps 1 and 2** (`num_recursion_steps = 2` in S, M and L; l. 1195–1281): the field features are computed,
  `out = field_dependent_charges_maps[i](...)`; `out[:, :-2]` (viewed `[n, 2, 4]`) is *added* to the density, then
  `out[:, -2:]` are the new raw weights, normalised and shared exactly as in step 0.
- Outputs: `charges`, `spins` (per atom), `fukui_functions` (the *last* step's normalised weights),
  `spin_charge_density`. `preprint_common.raw_energy` sums `charges` over its components; use the same reading for the
  final per-atom charge, and check its sign convention against `total_charge`.

## Capturing the quantities (forward hooks, no edits to mace)

- `lr_source_maps[i]`: forward hook, sum the outputs → q0 per atom and channel (l = 0 component).
- `fukui_source_map`: forward hook → step 0's raw weights. Normalise per structure yourself.
- `field_dependent_charges_maps[i]`: forward hook → step i's added density (`[:, :-2]`) and raw weights (`[:, -2:]`).
- Rebuild the three steps from these in NumPy and **validate**: the rebuilt final l = 0 charge per atom must equal the
  model's output to ≤ 1e-10 e on every frame (and the rebuilt last weights must equal `fukui_functions`). If it doesn't,
  the bookkeeping is wrong; do not plot.
- A check worth reporting (Proposition 1's locality assumption): at 1000 Å the raw step-0 quantities of A's atoms (q0_i
  and the unnormalised f_i) are the same in the pair as in A alone, to round-off. Then `Q_A^(1)` follows from the two
  molecules alone, `Q_A^(1) = (f_B q0_A - f_A q0_B)/(f_A + f_B)` per channel with raw sums, and one sentence in §4.2 can
  say that the first step's transfer is fixed before the molecules see each other.
- For a neutral singlet, add the alpha and beta channels for the charge (Q_A = Σ_c Q_A,c); spin = alpha − beta. Both
  channels have their own weights (`f[:, 0]`, `f[:, 1]`).

## Files and conventions

- **Run script:** `baselines/mace/preprint_fukui.py`, in the style of `preprint_charging.py` (same loader
  `preprint_common.load(model, device, documented=True)`, i.e. `mace_polar(..., default_dtype="float64",
  pbc_handling="auto")`; frames from `e4_job17r.pair_system(a, b)` at the gap nearest 1000 Å, molecules alone from
  `e4_job17r.geometry`). Output `results/preprint/fukui.json`: per model, per frame: Q_A^(1) by channel, the final
  Q_A, per-atom q0, f (raw and normalised), the final charges and spins in the pair and alone, the validation's
  worst error, plus the environment (`preprint_common.environment()`) and checkpoint hashes.
- **Compute:** CPU only, double precision. The comparable rotation check (8 molecules × 8 orientations × 6 settings ×
  3 models) took about 10 minutes on one login-node core; this run is smaller. If it would exceed ~15 minutes, put it in
  an sbatch script on a CPU partition with minimal resources and ask Vadic before submitting (CLAUDE.md).
- **Figure:** a `fig3(out)` in `preprint/make_figures.py` reading `fukui.json` and `charging.json` only (nothing
  computed there but means), saving `fig3_prop1.pdf` (+ png preview) into the Overleaf clone's `figures/`. Update the
  module docstring (inputs, outputs; drop "needs runs that do not exist yet"). Same rcParams and palette; width as
  Fig. 2.
- **LaTeX** (Overleaf clone `~/6b141f5f4e11bd4b79d9ff74`; `git pull --ff-only` before every edit; push allowed, never
  force; see the memory notes):
  - `results.tex`, figure `fig:prop1`: replace `\figplaceholder{...}` with the `\includegraphics`, and write the
    caption (replace `\todo{Caption.}`): what each panel plots, the diagonal, the controls, the frames, "exploratory".
  - `theory.tex` §4.2 (`sec:theory:check`): replace the `\todo{Fig.~3: ...}` with one or two sentences on what (a)
    shows, with numbers from `fukui.json` (e.g. the correlation of Q_A^(1) with the final Q_A per model, and whether the
    controls are zero to round-off). Keep the existing §4.2 numbers unless the new run contradicts them; if it does,
    stop and show Vadic.
  - Compile (`pdflatex` into a scratch directory) before pushing.
- **EC repo:** commit only when Vadic asks (CLAUDE.md). Note that `preprint/` and several `results/preprint/`
  subfolders are not tracked yet.

## Done when

- `fukui.json` exists, every frame validates to ≤ 1e-10 e, and the identical pairs give Q_A^(1) = 0 to round-off.
- `fig3_prop1.pdf` is in Overleaf's `figures/`, the placeholder and both TODOs (`results.tex` caption,
  `theory.tex:87`) are gone, the paper compiles, and the push is done.
- A short report to Vadic: what (a) shows for S, M, L, in numbers, and anything that disagrees with §4.2.
