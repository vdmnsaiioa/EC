# E4 baselines: MACE and MACE-LES

The external baselines of `notes/e4-plan.md` §7:
- **MACE**: short range only (r_c 6 Å, 2 layers). It sits on the same rung as M_∞.
- **MACE-LES**: MACE plus Latent Ewald Summation, i.e. learned per-atom charges summed by Ewald. This is Theorem 2's
  class: no sum rule, no field response.

Both use the same hyper-parameters and train on the same E4 splits (`scripts/e4_data.py assemble`'s extxyz). The only
difference between them is `--model`.

## Environment

A separate conda env, `mace-les`. It's kept apart from `ec` because it uses PyTorch rather than JAX. Built on the login
node on 31 Oct 2026:

```bash
conda create -n mace-les python=3.11 pip
conda activate mace-les
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install "git+https://github.com/ACEsuit/mace.git@7215fadd3b591444ab2c07634e84419685a48e87" \
            "git+https://github.com/ChengUCB/les.git@35b971a650cf30adb84fef7138761e81aa47b3a2"
```

The versions are mace-torch 0.3.18 and les 0.2.0. MACE-LES is `--model MACELES` in upstream MACE, which imports `les`.
Set `PYTHONNOUSERSITE=1` (the scripts do this) so that packages in `~/.local` don't leak into the env.

## Running

```bash
python scripts/e4_data.py assemble                                   # once: data/e4/{train,valid,test}_n*.extxyz
MODEL=MACELES N0=64 SEED=0 sbatch baselines/mace/train.sbatch        # one model, one L0, one seed
MODEL=MACE    N0=64 SEED=0 sbatch baselines/mace/train.sbatch
python baselines/mace/eval.py results/e4_baselines/<run>/<run>_stagetwo.model  # also run by train.sbatch
```

- `N0` is 64, 128 or 256 (the training size, i.e. L₀). The plan trains every rung with 4 seeds.
- **MACE-POLAR-1 fine-tuned (v0.0.50, E4 job 19)**, in the mace-polar env: `finetune_data.py <polar-1-s|m|l> <files>`
  writes the training files on the foundation's energy scale (each frame's interaction plus n times its own rigid
  monomer), then `finetune.sh` fine-tunes every weight from it (`--foundation_model`, its elements and E0s kept).
  `train.sh` and `finetune.sh` take `DEVICE=cpu`.
- `SMOKE=1` runs 2 epochs and evaluates 2 frames per set. Use it to check the pipeline on `sm3090el9_devel`.
- The training call and its hyper-parameters are `train.sh` (v0.0.40), which `train.sbatch` and job 15's
  `run_e4_job15_les.sbatch` both use.
- Output goes to `results/e4_baselines/<model>_n<N0>_s<SEED>/`. The final model is `<run>_stagetwo.model` (after SWA/stage two); `<run>.model` is only stage one's best checkpoint. `eval.py` writes `<run>_eval.json` with the following
  for every valid/test set (64 to 1024 molecules):
  - the per-molecule energy error: signed mean, MAE and RMSE;
  - the force RMSE;
  - for MACE-LES, the net latent charge per molecule;
  - for MACE-LES (v0.0.40), the latent charges' mean on O and on H and their molecular dipole (each molecule's net
    charge spread evenly over its atoms, the H atoms taken to their O by the minimum image), in debye.

## MACE-LES, patched (Phase A)

The arm of `notes/programme-plan.md` §4.2 and `notes/e4-a2-registration.md` §3: MACE-LES with the obvious referee
fixes. `les_patched.yaml` is `les.yaml` with **dl = 1 Å** (k_max = 2π/Å; job 16.6) and **`zero_net_charge:
structure`**: in every structure q_i ← q_i − Σ_j q_j / N, inside the model, before LES's energy. LES 0.2.0 and
mace-torch 0.3.18 have no option for it. `les_patch.py` adds it (its docstring has the details):

- **The hook.** A built MACELES's `les` becomes a `ZeroNetChargeLes`, a `les.Les` that projects the latent charges
  at the top of its forward. Energy, forces, stress, the `latent_charges` output and BEC all see neutral charges.
  It adds no parameters, and the model's class stays `MACELES`.
- **Training.** Run `MODEL=MACELES_PATCHED` through `train.sh`, with job 19's settings otherwise. That runs
  `les_patch.py`, which wraps `mace_run_train` and patches the model where it is built (fresh or `--restart_latest`).
  mace-torch ignores the yaml key, so `MODEL=MACELES` and `MACELES_DIPOLE` refuse `les_patched.yaml`.
- **Loading.** The saved model needs `les_patch` importable. Every script in this folder has it. Anything else
  needs `baselines/mace` on `sys.path`, or loading fails loudly. It never loads unpatched.
  `les_patch.les_settings(model)` reads dl and the mode back.
- **Checked** by `tests/test_les_patch.py` (CPU, toy clusters, about 1.5 min), in an env with torch, les and
  mace-torch. The checks: charges sum to zero; dl is in effect; forces = −∇E; the unpatched arm is unchanged; save
  and load; and a 2-epoch training through `les_patch.py`.
- **The shift is not local.** Two clusters 1000 Å apart are shifted differently together than alone. So
  E(AB) − E(A) − E(B) keeps a constant: the shift's change times the potential each cluster's own charges make at
  its atoms. With E4-like latent charges on toy clusters of 8 + 8 and 16 + 16 molecules this is about 0.16–0.7
  kcal/mol (rms). T0a's band is 10⁻³.
  - `zero_net_charge: molecule` makes each molecule neutral instead. It is exploratory and not registered, and it
    needs rigid waters in O, H, H order. It is local.
- dl = 1 Å has 8× dl = 2 Å's k-vectors. A 128-molecule cell takes 0.09 s for LES's energy and gradient on one CPU
  thread.

## The label-free preprint's runs (v0.0.51)

Model-only, on CPU, in the mace-polar env (mace-torch 0.3.18; 0.3.17 gives the same to the last digit). Each takes
`--models` (foundation names or model files), `--device`, `--out`; outputs in `results/preprint/` (`SUMMARY.md`).

```bash
python baselines/mace/preprint_verify.py      # the guide's loader against jobs 17Q/17R's; charge and spin; 17R's numbers
python baselines/mace/preprint_radicals.py    # two doublet radicals pulled apart in the triplet: the separated limit
python baselines/mace/preprint_charging.py    # the plateau against each fragment's own charging at the charge moved
python baselines/mace/preprint_sweep.py       # the curves for the figures, 2.5 to 10^4 A
```

- `preprint_common.py` loads MACE-POLAR-1 as its guide does (`mace_polar(..., pbc_handling="auto")`), charge and spin
  in `atoms.info["charge"]` and `atoms.info["spin"]` (the multiplicity).
- Minutes a model on a CPU (L is the slowest); `preprint_charging.py` takes about 8 minutes for L alone.

## Choices, and why

- **E0s = 0 for H and O.** The labels are MB-pol interaction energies, so an isolated rigid monomer is zero.
- **LES is monopole only** (`les.yaml`), with the published defaults: σ 1 Å, k_max = π Å⁻¹, self-interaction removed.
  MACE-LES's own unit for the latent charges, `output_scale` 0.1, is written out too. E4 job 15 changes only that, in
  `les_o050.yaml` and `les_o150.yaml` (`notes/e4-job15-preregistration.md`).
  - LES now has options for latent dipoles/quadrupoles and for induced charges and dipoles (`use_induced_dipole`
    etc.). Those give it a field response, so ε_∞ ≠ 1. That puts it outside Theorem 2's class.
  - If one of those variants is wanted later, it's a separate baseline with its own yaml.
- **The legacy Ewald path** (`is_periodic` unset). It sizes the k-grid from each cell.
  - The vectorized path (`is_periodic: True`) has a fixed grid, N_max = 10. It silently truncates cells longer than
    20 Å, which are the 512- and 1024-molecule test cells.
- **Hyper-parameters**: r_max 6 Å, 2 interactions, 64 channels, max_L 1, correlation 3.
  - Loss weights: energy 10, forces 1000. Stage two (SWA) runs from epoch 350 of 500, with EMA. The model is float64.
  - These are a reasonable default and haven't been tuned. Tune them on validation, at one L₀, the same way for both
    models, before the L₀ sweep.

## Not yet here

- **ε_∞ and Z\*** (X4b, T4). Plain MACE has no field coupling. For MACE-LES, ε_∞ = 1 holds by construction, and its
  Z\* comes from `mace_eval_configs --compute_bec` or `MACECalculator(..., compute_bec=True)`.
- **Form I** (fixed clusters in growing cells) and the open far-field probes. Run them through `MACECalculator` once
  those structures exist.
- **The E3-QP8 clusters** (§7's first step, no new data). This needs an extxyz export of E3's clusters.

## MACELES-uiu (Phase B)

MACE-LES with latent dipoles and one step of induced dipoles (Kim et al., arXiv:2605.05746), the arms and the decision
rule of `notes/phaseb-uiu-registration.md`.

- `les_uiu.yaml`: the published water model's LES options.
- `train_uiu.py` (`train.sh`'s `MODEL=MACELES_UIU`): mace_run_train with the dipole and polarisability read-outs in the
  optimiser. The pinned mace-torch leaves them out and refuses the model; upstream added them in ba5ea86 (6 Dec 2026).
- `train.sh` takes `RMAX`, `LAYERS`, `CHANNELS` and `MAXL` for an arm whose backbone differs. Its defaults are unchanged.
- `run_flex_uiu.sh` trains the two arms and reads B2a's MACE-LES models again through their Born charges.
- `phaseb_read.py` writes every MACE-LES model's latent Born charges and polarisabilities; `scripts/phaseb_read.py` makes
  them physical with VASP's ε∞ (`eps-train`).
- `uiu_control.py <clone of ChengUCB/extended_les_fit>`: the same reader on the published models and data. It reproduces
  their Born-charge error and polarisability offset.
- `les_uiu_neutral.yaml` (section 9 of the note): the same with every water's latent charges neutral; `train_uiu.py`
  applies it through `les_patch.py`.
- `uiu_leak.py <models>`: T1 read again with each cluster's, or each molecule's, net latent charge taken off.
- `slab_read.py` and `resp_read.py` (26 Dec, `notes/interface-comparison.md`): a model on A3's slabs, and its exact Born
  charges, the held-out response labels and drops of the liquid. `scripts/interface_read.py` scores both.
- `train_resp.py` (`train.sh`'s `MODEL=MACELES_RESP`, `run_resp.sh`): neutral uiu trained on the response labels of our
  calibration too, the control of that note's section 7.
- `les_sc.py` with `les_uiu_neutral_sc.yaml` (28 Dec, that note's section 14; `run_fs.sh uiunsc`): neutral uiu with its
  induced dipoles solved together instead of in one step, an ablation. `train_uiu.py` applies it. Its latent quantities
  are physical ones, and the readers above read its slabs and films by themselves in vacuum. `python
  baselines/mace/les_sc.py <models>` prints every atom's own latent polarisability. `scripts/sc_read.py` scores it.
- `large_cell.py <models>` (29 Dec, `run_large_cell.sh`): latent Born charges as in a large cell, for the liquid and the
  films of water. LES's own depend on the cell. `scripts/b3_side.py` puts both side by side.
- `hfo2_read.py` (29 Dec, `notes/hfo2-films.md`): the published HfO2 models on (111) films and bulk cells.
  `scripts/hfo2_score.py` scores the films.
