# EC — the scale-separated EFT model (harness v0)

`sseft` is a compact JAX implementation of the model studied in the project notes:

    E = E_0[local equivariant network]  +  Σ_c  IR band of channel c on learned (or pinned) sources
                                        [+ band-field inputs read at the atom, degree 2]

The incumbent cutoff model, the single-band EFT rungs, the analytic-kernel rung and the v1.5 band-field
read-out are all *configurations* of one code path (`sseft.model.Rung`), so that every comparison in the
programme is between models that differ only in the piece under test.  Everything is float64, forces come
from autodiff, and the measurement utilities of the Phase 1c protocol (ensemble spread, local exponent,
closure, regulator level) ship with it.

Internal units are atomic (bohr, hartree); `sseft.units` converts from/to Å and eV at the interfaces.

## Install

    pip install -e .            # jax, optax, numpy, scipy, PyYAML (tested with jax 0.10, optax 0.2.8, numpy 2.4, scipy 1.17)
    sh external/qaqua/build.sh  # only for E3-Q: the q-AQUA truth, needs gfortran (or FC=ifort); ~10 min
    sh external/qaqua/build_pol.sh  # only for E3-QP: the q-AQUA-pol truth, likewise
    sh external/mbx/build.sh    # only for E4: MB-pol through MBX, needs g++, FFTW 3 and the autotools; 20-40 min on 8 cores
    pytest -q tests/            # 306 tests, ~6 min on a CPU; the 18 q-AQUA and q-AQUA-pol tests are skipped without the builds

For GPUs install the matching `jax[cuda]` wheel first.

## Experiment selection with YAML

Select an experiment using `configs/dimer.yaml`, `configs/water.yaml`, `configs/water_qaqua.yaml`, `configs/water_qaqua_pol.yaml`, or `configs/toy.yaml`:

```sh
python scripts/run_experiment.py --config configs/dimer.yaml --lbfgs 300
python scripts/run_experiment.py --config configs/water.yaml --cache results/cache_clusters_v2.pkl --out results/e3r_clusters_yaml.json
python scripts/run_experiment.py --config configs/water_qaqua.yaml --out_dir results/e3q      # both parts of E3-Q
python scripts/run_experiment.py --config configs/water_qaqua_pol.yaml --out_dir results/e3qp # both parts of E3-QP
python scripts/run_experiment.py --config configs/toy.yaml
```

The config contains an `experiment` mapping. `type` is required:

| Type | Optional selection fields |
| --- | --- |
| `dimer_ladder` | `systems` (list), `truth` (`tt` or `published`), `rungs` (list) |
| `water` | `part` (`dimer`, `clusters`, `far`, or `ion`, or a list of parts), `rungs` (list) |
| `x2b_toy` | `orders` (list containing `0` and/or `2`) |

Omitted fields retain the selected script's defaults. Explicit CLI flags override YAML values. Unknown fields and unsupported selections are rejected. YAML also supports the water truth, the water model (architecture) settings, the water dimer design and cluster datasets, the training settings below, and several water parts in one file; the paths of a run (`--cache`, `--out`, or `--out_dir` for several parts) stay on the command line. The examples run real experiments and may take substantial time.

Each original script also accepts `--config`, provided its experiment type matches, and `--validate_only`, which checks the configuration and the resolved arguments and exits without running. Existing commands without a config continue to work.

### Several parts in one file; the water truth

`experiment.part` may list several water parts. Shared `model`, `training` and `truth` mappings apply to all of them, and a `parts` mapping gives each part its own `rungs`, `model`, `data` and `training`, merged over the shared ones key by key (`data` exists per part only: the dimer design or the cluster data sets). `scripts/run_experiment.py` first checks every part (`--validate_only`), then runs them in sequence, each writing `<out_dir>/<part>.json` and `<part>_cache.pkl` (default `--out_dir results/<config name>`); a failed part is reported and the next one still runs. `--part dimer` runs one part alone, and explicit flags apply to every part they are given to.

The `truth` mapping (water only) selects the truth and its settings — `name: pw` (the synthetic polarisable water of the rehearsal, the default), `name: qaqua` or `name: qaqua_pol` with `root` (the build directory of `external/qaqua/build.sh` or `build_pol.sh`; omitted: `external/qaqua/build` or `external/qaqua/build_pol`), and `heldout`: the raw CCSD(T) n-body sets read in the clusters part (`sets`, `rigid_tolerance`, `strict_tolerance`, `max_pair_energy_kcal`, `max_frames`; the flags `--truth`, `--qaqua_root`, `--heldout*`). The dimer part's `data` mapping is its design: `re_angstrom` (null: the truth's own dimer minimum at φ = 0), `window_lower_over_re`, `window_ratio`, `window_nodes`, `phi_degrees`, `sigma`, `train_seed` (of the label noise), `monomer_references`, `eval_max_angstrom`, `eval_points` (the same names as flags).

### E3-Q: water on q-AQUA v1

`configs/water_qaqua.yaml` is E3 on the published CCSD(T) potential q-AQUA v1 (Q. Yu et al., J. Phys. Chem. Lett. 13, 5068 (2022); github.com/jmbowma/q-AQUA, MIT licence), pre-registered in `notes/e3q-preregistration.md` with the numbers computed from the PES before training (`scratch/e3q_preregistration.py`). Build the truth once, where there is internet access:

```sh
sh external/qaqua/build.sh            # clones q-AQUA, compiles its Fortran with a C interface into external/qaqua/build/libqaqua.so,
                                      # checks the authors' trimer and hexamer benchmarks; FC=ifort for the Intel compiler
python scripts/run_experiment.py --config configs/water_qaqua.yaml --out_dir results/e3q
```

The build copies the compiler's Fortran runtime (libgfortran, and libquadmath where that compiler uses it) to `external/qaqua/build/runtime`, which `libqaqua.so` finds through its RPATH, so the library loads in a batch job or another conda env without the compiler's module or env. A build made before this (`OSError: libgfortran.so.5: cannot open shared object file`) is repaired in seconds by `sh external/qaqua/build.sh --relink`, run in a shell where the compiler it was built with is available.

The truth is q-AQUA on rigid monomers at the harness geometry, minus its 1-body term (`sseft.qaqua`, `sseft.water.QAquaTruth`): its 2-body term is the bare point-charge Coulomb of the monomers' LTP2011 charges beyond 7.8 Å, its 3- and 4-body terms vanish beyond 9 and 7.5 Å, so the pinned-charge dagger `M_1p` is exact on its dimer tail, and the rungs pinning sources of the PW truth's polarisable model (`M_16*`, `*emb`) and the far and ion parts are refused. Two parts: (a) the dimer ladder at φ = 0 (`M_inf`, `M_G`, `M_A`, `M_1`, `M_1mu`, `M_1p`; r_c = 5 Å, K = 8) with the learned monomer dipole against the LTP2011 dipole; (c) the clusters (`M_inf`, `M_1p`, `M_S0p`, `M_S2p`, `M_1mu`; ℓ₁ = 0.75 Å, K = 4, the E3-R schedule), every trained model also read on the raw CCSD(T) 2-, 3- and 4-body sets of the q-AQUA repository (frames with near-rigid monomers inside the training domain), with the PES's own error on the same frames as the reference and the 3-body set by largest O–O distance — beyond 7–9 Å the PES's 3-body term is switched off, the CCSD(T) labels are not. Every trained model's parameters are saved next to the json (`<out>_<rung>_seed<k>.params.pkl`).

### E3-QP: water on q-AQUA-pol, hundreds of training clusters

`configs/water_qaqua_pol.yaml` is the controlled follow-up of E3-Q (`notes/e3q-results.md`): the same rungs and held-out CCSD(T) sets on q-AQUA-pol (Q. Yu et al., J. Chem. Theory Comput. 19, 3446 (2023); github.com/jmbowma/q-AQUA-pol, CC0), whose long range is TTM3-F's — geometry-dependent site charges, one Thole-smeared polarisable site per molecule with self-consistent induced dipoles and no cutoff, an O–O C₆ term — under CCSD(T) corrections that vanish beyond 7 Å; pre-registered in `notes/e3qp-preregistration.md` (`scratch/e3qp_preregistration.py`).

```sh
sh external/qaqua/build_pol.sh        # clones q-AQUA-pol (and q-AQUA for its raw CCSD(T) sets), builds external/qaqua/build_pol/libqaqua_pol.so,
                                      # checks the authors' hexamer and TTM3-F's pieces at 12 A; --relink as for build.sh
python scripts/run_experiment.py --config configs/water_qaqua_pol.yaml --out_dir results/e3qp
```

The pinned charges are the monomers' dipole-surface charges on O, H, H (TTM3-F's sites have their dipole, not their quadrupole: the daggers' tail errors are computed in the note), the `M_16` daggers also pin TTM3-F's polarisability and O–O C₆ in the dispersion band, and the embedded daggers are refused. (a) The dimer ladder as E3-Q plus `M_16p`, L-BFGS 1000; (c) the clusters with 300 training clusters (100 per size) and 160 probe configurations, 24 test hexamers and dimers, 80 test probes — `M_inf`, `M_1p`, `M_S0p`, `M_S2p`, `M_1mu`, `M_16p`, `M_16S0p` — every model read on the probes (the probe's interaction and its non-additive part, the many-body induction of a distant molecule) and on the raw CCSD(T) sets.

### E3-QP2: the response field and its higher orders on q-AQUA-pol

`configs/water_qaqua_pol2.yaml` follows E3-QP (`notes/e3qp-results.md`) on the same truth, clusters, test probes and
raw sets; pre-registered in `notes/e3qp2-preregistration.md` (`scratch/e3qp2_preregistration.py`,
`scratch/e3qp2_matched_response.py`). Three changes, each one of E3-QP's diagnosed limits:

- **The field**: the `*pm` rungs pin the truth's permanent charges exactly — TTM3-F's H charges on the atoms and its
  M-site as a virtual site placed from the molecule's atoms (`Rung.msites`, `truth.site_model`, `W.pin_site_model`) —
  so the band field the read-out answers is the truth's permanent field and the daggers `M_1pm`, `M_16pm` miss the
  dimer tail by TTM3-F's induction and C₆ term only.
- **The response, matched on the far field**: the read-out's coefficients come from the species alone
  (`Rung.bf_species`: fixed, seed-independent features instead of E₀'s), and `training.readout.stage: far_first` solves
  them before E₀ is trained, on the training probes E₀ cannot see (no probe atom within r_c of the core), labelled
  with the probe's interaction energy (`training.loss.far_labels: interaction`) and fitted on energies only, the ridge
  chosen on held-out cores; the read-out is then held through Adam and the polish (`training.lbfgs.freeze_readout`).
  Beyond r_c the trained models' probe readings are therefore computed before the run.
- **Second order and beyond**: the C rungs let the order-0 read-out's induced dipoles act on each other through the
  band kernel's dipole tensor between molecules, self-consistently (`Rung.bf_mutual = -1`; the series through order
  k with `bf_mutual = k`), against the first-order S rungs; the order-2 rungs add the read-out's field-gradient
  terms, now solved with the rest (`training.readout.orders: all`).

```sh
python scripts/run_experiment.py --config configs/water_qaqua_pol2.yaml --out_dir results/e3qp2
```

Rungs: (a) the dimer, `M_1pm`, `M_16pm`; (c) the clusters, `M_inf`, `M_16p`, `M_16pm`, `M_16C0p` (the self-consistent
response on the dipole-surface charges: the control for the field), `M_16S0pm`, `M_16C0pm`, `M_16S2pm`, `M_16C2pm`, with
384 training probes on 48 cores of 3, 4 and 5 molecules (`data.probe_train_core_sizes`) and E3-QP's test probes.
Every reading applies each rung's pins (v0.0.10 read the M_16 rungs' raw 2-body frames without their dispersion band).

### E3-QP3: the short range on q-AQUA-pol

`configs/water_qaqua_pol3.yaml` follows E3-QP2 (`notes/e3qp2-results.md`) on the same truth, training clusters,
probes, test sets and far-field matching; pre-registered in `notes/e3qp3-preregistration.md`
(`scratch/e3qp3_preregistration.py`). E3-QP2's short-range diagnostic (`scratch/e3qp3_shortrange_diagnostic.py`,
§3.5 of its results) found the pinned rungs better than M_∞ on rigid, covered dimers and worse on the compressed raw
dimers (O–O < 2.7 Å) the relaxed clusters hardly visit, E₀ fitting its own training energies no better than the test
ones, and a double count of the truth's charge flux in the raw sets' readings. The changes:

- **Data at the contact**: 600 rigid dimers and 200 rigid trimers at O–O 2.3–3.0 Å, every pair under the raw sets'
  2 kcal/mol cap (`data.contact_dimers`, `contact_trimers`, `contact_oo_angstrom`, `contact_max_pair_kcal`,
  `contact_min_atom_distance_angstrom`, `contact_seed`; `W.contact_configurations`): the raw compressed dimers beyond
  the training pairs' reach fall from 57 to 11 % (O–O 2.3–2.7 Å).
- **E₀ fitted to the energies**: `training.loss.energy_weight: 100` (the per-atom energy term was two orders of
  magnitude below the force term), Adam 4000, L-BFGS 1000.
- **The pins as trained**: `truth.heldout.pin_charges: rigid` reads the raw near-rigid frames with the rigid monomer's
  charges, as the models are trained (`frame`, the default, keeps the charges at each frame's own geometry, as up to
  v0.0.11); every held-out reading is also binned by the frame's closest contact (`by_smallest_oo_angstrom`).
- **The pinned bands' contact as a factor**: `M_16pm_e1`, `M_16C2pm_e1` are `M_16pm`, `M_16C2pm` with their own band
  edge ℓ₁ = 1.0 Å (`e3_water.RUNG_BAND_EDGE`), the read-out's at the run's (`model.response_edge_angstrom: 0.75`), so
  that the matched response and every far-field reading stay E3-QP2's.

```sh
python scripts/run_experiment.py --config configs/water_qaqua_pol3.yaml --out_dir results/e3qp3
python scratch/e3qp3_shortrange_diagnostic.py results/e3qp3 external/qaqua/build_pol --response_edge 0.75 --seeds all
```

### E3-QP4: E₀'s width, the energy term's balance, the read-out's near field

E3-QP3 (`notes/e3qp3-results.md`) fixed the 2-body short range and left the 3-body at contact, the hexamers and E₀'s own
training fit short of their registered values. Three limits, three separable changes, as two jobs that run in
parallel (pre-registered in `notes/e3qp4-preregistration.md`):

- **Job A** (`configs/water_qaqua_pol4a.yaml`): E3-QP3 at E₀'s width 32 (`model.features`; E3-QP3's energy weight
  traded training forces for training energies — E₀ at its width). The species read-out's random features share the
  width, so its matched far field is computed again before training.
- **Job B** (`configs/water_qaqua_pol4b.yaml`): job A with the contact configurations' energies at weight 0.125
  (`training.loss.contact_energy_weight`; their forces keep weight 1): the loss weighs a structure's energy by
  1 / n_atoms², so at weight 1 the 800 contacts outweigh the 300 relaxed clusters eightfold at equal errors.
- **The read-out's near field as a factor in both**: `M_16C2pm_r1` is `M_16C2pm` with the read-out's own band edge
  1.0 Å (`e3_water.RUNG_RESPONSE_EDGE`; the pinned bands at the run's 0.75 Å) — the far field the same to a point, the
  response closer to TTM3-F's induction at contact and on the hexamers (`notes/e3qp3-results.md` §3.4). The `_e1` rungs
  are dropped.

```sh
python scripts/run_experiment.py --config configs/water_qaqua_pol4a.yaml --out_dir results/e3qp4a      # job A
python scripts/run_experiment.py --config configs/water_qaqua_pol4b.yaml --out_dir results/e3qp4b      # job B
python scratch/e3qp3_shortrange_diagnostic.py results/e3qp4a external/qaqua/build_pol --F 32 --response_edge 0.75 --seeds all
```

### E3-QP5: E₀'s view of the pinned field

E3-QP4 (`notes/e3qp4-results.md`) left one reading where M_∞ wins: the pinned rungs' 3-body at contact (1.3–1.5× M_∞'s on
the raw trimers, 1.5× on the near-rigid ones, in the rigid part) — not E₀'s width, nor the energy term's balance, nor
coverage, nor the pinned bands' edge. E3-QP5 gives E₀ the field-like features it otherwise builds itself
(pre-registered in `notes/e3qp5-preregistration.md`):

- **The field term** (`Rung.e0_field`): E₀'s site energies read, at every atom, the potential, field and field gradient
  of the other molecules' pinned charges and M-sites (TTM3-F's site charges through the band kernel at ℓ₁;
  `bandfields.local_field_tensors`), every source's share tapered to zero between r_c − 1.5 and r_c − 0.5 Å
  (`e3_water.E0_FIELD_TAPER`), through an MLP of E₀'s invariants, its vector and tensor channels contracted with the
  field and its gradient, and the two squares, less the same at zero field (`heads.field_energy`; MACE-POLAR's
  non-local read-out, here local). The input never reaches beyond E₀'s own graph, so the far field is the base rung's;
  the term starts at zero, so a field rung starts as its base.
- **Rungs** (`configs/water_qaqua_pol5.yaml`: E3-QP4's job B otherwise): `M_16pm_f` and `M_16C2pm_f` beside `M_16pm` and
  `M_16C2pm` (run again as the controls), and `M_inf_f` — M_∞ with the same input and no bands: whether the field is the
  pinned rungs' missing piece or a better input for any E₀.

```sh
python scripts/run_experiment.py --config configs/water_qaqua_pol5.yaml --out_dir results/e3qp5
python scratch/e3qp3_shortrange_diagnostic.py results/e3qp5 external/qaqua/build_pol --F 32 --response_edge 0.75 --seeds all --save_frames
```

### E3-QP6: every molecule whole, and the field term's degree

E3-QP5 (`notes/e3qp5-results.md`) confirmed that the field is what the pinned rungs' E₀ lacked — M_16†ᵐ_f's near-rigid
3-body 0.110 → 0.062, below M_∞'s — and found the field term's two faults: each source tapered by its own distance
leaves a molecule straddling the taper part charged (a monopole's field where the truth has a dipole's; the extended
trimers' 3-body pushed the wrong way, the C rung's hexamers lost), and the pinned rungs' 2-body just past the contact
data's edge. E3-QP6 (pre-registered in `notes/e3qp6-preregistration.md`):

- **Every molecule whole** (`Rung.e0_field_whole`): all of a molecule's sources share one weight at an atom, the product
  of their tapers between r_c − 1 and r_c (`bandfields.local_field_tensors` with `frag_src`;
  `e3_water.E0_FIELD_TAPER_WHOLE`) — 1 when all its sites lie within 5 Å, 0 when any lies beyond 6 Å: a molecule enters
  neutral or not at all, and only when all its sites lie within E₀'s graph of the atom.
- **The term at degree 2 in the field** (`Rung.e0_field_form: quadratic`, `heads.field_energy2`): −½ (E·A·E + G:B:G),
  A and B from E₀'s features — the read-out's order-0 form on the local field and its square in the field gradient; no
  potential, no term linear in the field.
- **Rungs** (`configs/water_qaqua_pol6.yaml`: E3-QP5's otherwise): `M_16pm_w` and `M_16C2pm_w` (the field term with
  every molecule whole) and `M_16C2pm_w2` (and at degree 2) beside `M_16pm` and `M_16C2pm`, run again as the controls.

```sh
python scripts/run_experiment.py --config configs/water_qaqua_pol6.yaml --out_dir results/e3qp6
python scratch/e3qp3_shortrange_diagnostic.py results/e3qp6 external/qaqua/build_pol --F 32 --response_edge 0.75 --seeds all --save_frames
```

### E3-QP7: the field term without its 2-body

E3-QP6 (`notes/e3qp6-results.md`) made `M_16C2pm_w` the best model so far and found why the degree-2 term lost the 2-body
past the contact data: a field term that is a function of the field summed over the other molecules gives a dimer its
self terms and a trimer its cross terms, and at degree 2 one coefficient sets both — the self term, a 2-body E₀ must
cancel, comes with the cross term that carries the 3-body. E3-QP7 (pre-registered in `notes/e3qp7-preregistration.md`):

- **The term less its value on each source molecule alone** (`Rung.e0_field_cross`, with every molecule whole;
  `bandfields.local_field_tensors(..., per_frag=True)`, `heads.field_energy` / `heads.field_energy2` with `parts`):
  ε_i = h(s_i; x_i) − Σ_B h(s_i; x_i(B)) — nothing to any dimer (E₀, the bands and the read-out carry the whole 2-body),
  only what the molecules' fields do together; at degree 2 the cross terms −½ Σ_{B≠C} E_i(B)·A_i·E_i(C) (and in G), the
  leading non-additive induction.
- **Rungs** (`configs/water_qaqua_pol7.yaml`: E3-QP6's otherwise): `M_16C2pm_w2x` (degree 2, the cross terms only) and
  `M_16C2pm_wx` (the MLP form less its single-molecule values) beside `M_16C2pm` and `M_16C2pm_w`, run again.

```sh
python scripts/run_experiment.py --config configs/water_qaqua_pol7.yaml --out_dir results/e3qp7
python scratch/e3qp3_shortrange_diagnostic.py results/e3qp7 external/qaqua/build_pol --F 32 --response_edge 0.75 --seeds all --save_frames
```

### E3-QP8: the field term's two channels apart

E3-QP7 (`notes/e3qp7-results.md`) and the decomposition of every saved model (`scratch/e3qp7_decomposition.py`,
`notes/e3qp7-decomposition.md`) put `M_16C2pm_w`'s two costs on one channel of its field term each: the 2-body at O–O
5–7 Å on its self terms' response to the potential there (at fixed coefficients), the raw 4-body on its cross terms
(at degree 2 entirely their coefficients'). E3-QP8 (pre-registered in `notes/e3qp8-preregistration.md`):

- **The self terms at their own reach** (`Rung.e0_field_self_on / _off`, the last 2–1 Å inside r_c:
  `E0_FIELD_SELF_TAPER`; `bandfields.local_field_tensors(..., self_taper=)`, `heads.field_energy_split`):
  ε_i = h(s_i; x_i) − Σ_B (reach_iB − w_iB) h(s_i; x_i(B)) — the cross terms at the term's reach as before, every
  molecule's self term weighted by its own whole-molecule taper over 4–5 Å.
- **Cross terms by species** (`Rung.e0_field_cross_species`, `heads.field_cross_species`): the MLP's cross terms
  replaced by −½ Σ_{B≠C} [a_Z E_i(B)·E_i(C) + c_Z G_i(B):G_i(C)], four numbers — strictly 3-body, no gradient into E₀.
- **Rungs** (`configs/water_qaqua_pol8.yaml`: E3-QP7's otherwise): `M_16C2pm_ws` (`M_16C2pm_w`, its self terms within
  4–5 Å) and `M_16C2pm_us` (those self terms beside the species cross terms) beside `M_16C2pm` and `M_16C2pm_w`, run
  again; then the diagnostic and the decomposition (`run_e3qp8.sbatch`).

```sh
python scripts/run_experiment.py --config configs/water_qaqua_pol8.yaml --out_dir results/e3qp8
python scratch/e3qp3_shortrange_diagnostic.py results/e3qp8 external/qaqua/build_pol --F 32 --response_edge 0.75 --seeds all --save_frames
python scratch/e3qp7_decomposition.py results/e3qp8 external/qaqua/build_pol --seeds all
```

### E4: the periodic water box on MB-pol

E3 is closed (`notes/e3-summary.md`): its model is M_16C2pm_us, retrained on each new truth. E4 (`notes/e4-plan.md`)
takes the model to periodic water. It tests what clusters cannot:

- size extrapolation (X3, Forms I and II);
- the clamped-nuclei ε_∞ and Born charges (X4b);
- the band-edge level on the long-wavelength response (X2-C);
- Theorem 2's T4 and T6 against MACE-LES.

The truth is MB-pol, evaluated by MBX v1.4.0 (`sseft/mbpol.py`, built by `external/mbx/build.sh`):

- interaction energies (the 1-body polynomial off), forces and the site model, for clusters and periodic cells;
- tin-foil boundary conditions;
- a fixed real-space cutoff of 6.5 Å in every cell, because MBX's periodic dispersion depends on it;
- cells narrower than twice the 2-body reach evaluated exactly on their smallest replica, because MBX takes the
  minimum image.

```sh
sh external/mbx/build.sh                                      # then: python sseft/mbpol.py --check external/mbx/build/MBX
python scratch/e4_mbx_checks.py external/mbx/build/MBX       # the checks of e4-plan.md section 2, with timings
```

**The data** (`scripts/e4_data.py`; e4-plan.md section 3). Each trajectory is rigid-water MB-pol MD:

- rigid monomers at the harness's geometry, randomly packed at 0.997 g/cm³;
- velocity Verlet with SHAKE/RATTLE and a Bussi thermostat at 300 K, τ 100 fs (`sseft/rigidmd.py`), 2 fs steps;
- MBX's example PME settings for the dynamics.

Frames every 0.5 ps after 10 ps of equilibration are labelled with E4's truth. Each trajectory logs its conserved
energy (K + E_pot + the thermostat's heat) and reports its drift, the check that the forces are the energy's gradient.
`run_e4_data.sbatch` runs 20 trajectories: 4 seeds for each of 64, 128, 256, 512 and 1024 molecules, on CPU nodes.
`assemble` then builds the sets:

- training (seeds 0–2), validation and test (seed 3, halved) for the training sizes, and test for the larger sizes;
- an npz for the harness (`sseft.water.e4_structures`);
- an extxyz for MACE (eV, eV/Å, `REF_energy` / `REF_forces`).

```sh
python scripts/e4_data.py md --mbx external/mbx/build/MBX --n_mol 128 --seed 0   # one trajectory -> data/e4/traj_n128_s0.npz
python scripts/e4_data.py assemble                                             # data/e4/{train,valid,test}_n<n>.{npz,extxyz}
```

**The model in a cell** (`sseft/periodic.py`, v0.0.20; e4-plan.md section 5). `Rung(periodic=True)` runs every
channel of the frozen model in a cell:

- the site model's band (the charges on the atoms and M-sites), the dispersion band and the band field the read-out
  reads, by Ewald sums in reciprocal space, chunked so that memory stays bounded at any cell size;
- the read-out's self-consistent response through the periodic dipole tensor, solved directly (`bf_solver="direct"`,
  small cells) or matrix-free by GMRES with implicit derivatives (`"gmres"`);
- E₀'s view of the pinned field, every other molecule whole at its nearest image;
- a uniform external field `E_ext` at clamped nuclei (`model.dielectric_inf`: ε_∞).

The interaction energy is the cell's periodic energy less every molecule alone, open. A molecule keeps its
interactions with its own images, as MBX's labels do. `ewald_n_max` has to reach k_max along every lattice vector
(`periodic.n_max_for(cell, l1, b_max)`); otherwise the energy is NaN, and so it is in cells narrower than 2 r_c.
`sseft.water.e4_structures(path, pins=True)` gives the frames with MB-pol's site model and its long-range c₆ as the
dispersion pins.

```sh
python scratch/e4_periodic_timing.py --dir data/e4     # cost by size and solver on the GPU (run_e4_periodic_timing.sbatch)
python scratch/e4_periodic_memory.py --rep 2           # where a 512-molecule cell's memory goes (E_0's all-pairs arrays)
```

**Training on the cells** (`scripts/e4_water.py`, v0.0.21; `configs/e4_water.yaml`; pre-registration
`notes/e4-x3-preregistration.md`). Job 1 trains the ladder on the 64-molecule cells, 4 seeds, as 4 jobs of the same
length (one per seed, the 7 rungs in turn; `--task` also picks one rung and seed for an array job):

- the read-out of the C rungs is matched first, open, on MB-pol's far-field probes (E3-QP2's matching), and held through
  training (`train.fit(..., readout_init=...)`); it depends on neither E₀ nor the seed, so it is solved once per rung;
- the loss reads the energies and the forces' rigid-body part, each molecule's net force and torque
  (`train.rigid_force_sums`, `force_mode="rigid"`): the internal components of MBX's atomic forces carry the flux of
  MB-pol's geometry-dependent charges, which rigid pinned charges cannot represent;
- every rung is read on every frame of 64, 128 and 256 molecules (energy per molecule, net forces, torques, atomic
  forces), on the far-field test probes and, for the C rungs, on ε_∞.

```sh
python scripts/e4_water.py probes --mbx external/mbx/build/MBX           # data/e4/probes_mbpol.npz (run_e4_probes.sbatch)
python scripts/e4_water.py train --config configs/e4_water.yaml --task 20 --out_dir results/e4_job1   # M_16C2pm_us, seed 0
python scripts/e4_water.py summary --out_dir results/e4_job1
python scratch/e4_x3_preregistration.py --mbx external/mbx/build/MBX     # the pre-registration's numbers
python scripts/e4_report.py --out_dir results/e4_job1 --data data/e4 --json results/e4_job1/report.json   # job 1 read
python scripts/e4_far.py read data/e4/probes_mbpol.npz energies.npy      # any model's probes and T5 (NumPy only)
python scripts/e4_far.py cells data/e4/test_n128.npz mace_test_n128.npz  # any model's bulk readings (NumPy only)
```

`model.mutual_edge_angstrom` (v0.0.23, `Rung.bf_l_mutual`) smears the mutual response's dipole tensor alone on its own
edge, the field the read-out reads left at the response edge: MB-pol damps the dipole-dipole coupling at contact and
hardly the charge-dipole field (`notes/e4-response-regulator.md`). `null` is job 1's model.

**Job 2** (v0.0.24; `configs/e4_job2a.yaml`, `configs/e4_job2b.yaml`; pre-registration
`notes/e4-job2-preregistration.md`) trains with the mutual edge at 2.0 Å: arm A the frozen form, its field-term
ablation and `M_16pm_us` (the dagger with the frozen form's field term), the read-out matched on the far probes as in
job 1; arm B the frozen form with its read-out then calibrated on MB-pol's response in the liquid.

- `scripts/e4_water.py response` computes MB-pol's induced dipoles in 64-molecule cells through MBX at clamped nuclei,
  every molecule's at zero field and its response to a uniform field, on calibration frames spread over the training
  frames and held-out frames spread over the test frames (`data/e4/response_mbpol.npz`, checked against the frames).
- With `training.readout.liquid` the matching gains a second stage: from the far-field solution, every calibration
  cell's induced dipole and field response (12 numbers a cell, `model.induced_response`) become further rows of the
  read-out's least squares (`linear.solve_readout(..., extra=...)`, its Gauss-Newton steps halved where they
  overshoot), the probes' ridge kept. `liquid.orders: zero` (v0.0.25) lets that stage move the order-0 columns alone,
  as the derivative counting gives k = 0 data (`notes/e4-job2-results.md` §4b, §4f).
- Every rung with a read-out is read on the held-out liquid frames before and after training: ε_∞, the cells' induced
  dipole, and every molecule's induced dipole and field response against MB-pol's (`model.molecular_response`).

```sh
python scripts/e4_water.py response --mbx external/mbx/build/MBX --config configs/e4_job2b.yaml   # run_e4_response.sbatch
python scripts/e4_water.py train --config configs/e4_job2a.yaml --rungs M_16C2pm_us --seeds 0 --out_dir results/e4_job2a
python scripts/e4_water.py train --config configs/e4_job2b.yaml --rungs M_16C2pm_us --seeds 0 --out_dir results/e4_job2b
python scratch/e4_job2_preregistration.py --config local.yaml --arm A    # the pre-registration's numbers; then --arm B
python scripts/e4_report.py --job2 results/e4_job2a,results/e4_job2b --job1 results/e4_job1   # job 2 read
```

Job 2's read is `notes/e4-job2-results.md`. Its arm C (v0.0.26; `configs/e4_job2c.yaml`, `run_e4_job2c.sbatch`,
pre-registration `notes/e4-job2c-preregistration.md`) is arm B with the calibration on the order-0 columns alone. It is
read with the other arms:

```sh
python scripts/e4_report.py --job2 results/e4_job2a,results/e4_job2b,results/e4_job2c --job1 results/e4_job1
```

Arm C's read is `notes/e4-job2c-results.md`. Its frozen form is E4's model: the rigid forces 0.545 kcal/mol/Å at 64
molecules, ε_∞ 1.6893 against MB-pol's 1.6885.

**Job 3** (v0.0.27; `configs/e4_job3.yaml`; pre-registration `notes/e4-job3-preregistration.md`) needs no training. It
reads the read-outs job 2 matched against MB-pol's finite-k response.

- `sseft/modes.py`: longitudinal plane waves of a cell, u = k̂ cos(k·x − pπ/2) with k = 2πn b_axis, and their first and
  second derivatives at any points.
- `scripts/e4_water.py response_k`: MB-pol's response of job 2's liquid cells to every mode of `liquid_k`, through a
  field set at every site MBX evaluates (`mbpol.set_site_fields`). It records every molecule's induced dipole per unit
  amplitude and each mode's susceptibility (`data/e4/response_k_mbpol.npz`). `--part i/n` and `--merge n` split the
  frames across tasks.
- `model.mode_response`: the model's response to a mode. The mode's field and its gradients are added to the band field
  the read-out reads. It returns every molecule's induced dipole and χ_mode = −d²E/da².
- `scripts/e4_water.py kread` reads each arm's cached read-out on the finite-k and uniform responses, with the far probes
  and T5. It also reads the arms of `kread.order_zero_of` with their orders ≥ 1 off, and runs the locality test
  (`kread.locality`).
  - The locality test solves the order-0 columns on every calibration molecule's induced dipole and field response
    alone.
  - It uses `liquid_block`'s rows `molecules` and `linear.solve_readout` with zero probe weights and forward-mode
    Jacobians.
  - The far probes are then out-of-state predictions.

```sh
python scripts/e4_water.py response_k --mbx external/mbx/build/MBX --config configs/e4_job3.yaml --part 0/2   # and 1/2
python scripts/e4_water.py response_k --config configs/e4_job3.yaml --merge 2
python scripts/e4_water.py kread --config configs/e4_job3.yaml --out_dir results/e4_job3
python scratch/e4_job3_decompose.py --config configs/e4_job3.yaml --arm C   # chi: the energy against the dipoles' share
python scripts/e4_report.py --job3 results/e4_job3/kread.json                 # the bands K0-K6
```

Job 3's read is `notes/e4-job3-results.md`. Arm C's far-probe orders ≥ 1 miss MB-pol's finite-k response at
k₂ = 1.01 Å⁻¹ (−11.0 %), and its order-0 sector does not (+3.3 %). The order-0 coefficient calibrated on the liquid
alone predicts the vacuum cores' far field, so it is local at this cutoff. `scratch/e4_job3_kdep.py` reads q(k) =
χ(k)/χ(0⁺) − 1 by read-out and mutual edge, at any harmonics of the cell, with MB-pol's beside it (`--mbx`).

- MB-pol's q is k² up to k₂.
- The read-out's orders ≥ 1 add exactly γk².
- The order-0 sector's k⁴ term is set by the mutual edge.

**Job 4** (v0.0.28; `configs/e4_job4.yaml`; pre-registration `notes/e4-job4-preregistration.md`) is arm D: arm C's
read-out, then its orders ≥ 1 calibrated on MB-pol's finite-k response. It is read at matching level first, with H3 at
the 1.5 and 2.5 Å mutual edges beside it, and trained only after that read.

- `model.mode_chi`: one mode's χ = −d²E/da² alone.
- `linear.solve_readout(orders="higher")`: the orders ≥ 1 columns alone. The order-0 columns and the node term are held.
- `scripts/e4_water.py`:
  - `k_stage` builds the third matching stage's rows: every calibration cell's χ_mode in each of job 3's 12 modes,
    relative to MB-pol's mean at the harmonic (`training.readout.finite_k: {weight: 0.1}`), beside the far probes'
    rows. With weight 0 there are no such rows (the control Dx).
  - `matched` caches the stage after arm C's, as `..._liq<h>_k<h>.pkl`.
  - `train` reads the finite-k response before training.
  - `kread` takes `set` overrides per arm, `order_zero_of` as a mapping to labels, and `--out`.
- `scripts/e4_report.py --job4` reads the bands from every `kread*.json` in a directory.

```sh
sbatch run_e4_job4.sbatch                  # three GPU tasks, one per mutual edge: results/e4_job4/kread_edge*.json
python scripts/e4_report.py --job4 results/e4_job4
sbatch run_e4_job4_train.sbatch            # only after that read: eight runs, as two GPU tasks of four seeds
python scripts/e4_report.py --job2 results/e4_job2a,results/e4_job2b,results/e4_job2c,results/e4_job4/edge2.0 \
    --job1 results/e4_job1                 # arm D's training against arm C: T0-T2 (pre-registration section 8)
```

The matching level's read is `notes/e4-job4-results.md` §1: all seven bands hold on Niflheim. Arm D reads +1.33 / −0.37 %
at k₁ / k₂ against the predicted +1.32 / −0.39 %. The control Dx swings from +0.7 % locally to +6.3 % there: the far
probes alone do not pin the orders ≥ 1.

The training's read is §2 there: T0 holds, and T1 and T2 fail high. On every seed, both rungs' rigid forces are 6.4–7.5 %
above arm C's, and the field term's gain is arm C's 23 %, so it absorbs none of the change. Arm C stays the model. Arm
D's change at contact was smaller than arm B's, so the size of such a change does not price its cost in training.

**Job 5** (v0.0.29; `configs/e4_job5.yaml`; pre-registration `notes/e4-job5-preregistration.md`) is arm D′ (the label
Da): arm D's third stage anchored at arm C. Arm D's stage both re-fitted the orders ≥ 1 on the far probes and added the
finite-k rows. D′ keeps the rows, but the ridge pulls toward arm C's orders ≥ 1 and the training probes are held at arm
C's own predictions, so the orders ≥ 1 move only where the finite-k rows need it. It is read at matching level first,
beside arms C, D and Dx, with every read-out's change at contact against arm C's; it is trained only after that read.

- `linear.solve_readout(anchor=, hold=)`: the ridge toward the start, the step formed from the residuals; the energy and
  force rows held at the starting model's own values; `.data_history` on data's own targets.
- `scripts/e4_water.py`: `training.readout.finite_k.anchor` (settings without it hash as before), the anchored stage
  in `match_readout`, and `read_contact` with `kread.contact: {reference, frames}`.
- `scripts/e4_report.py --job5` reads the bands P1–P7.

```sh
sbatch run_e4_job5.sbatch                  # one GPU task, about an hour: results/e4_job5/kread_edge2.0.json
python scripts/e4_report.py --job5 results/e4_job5
```

Locally (`scratch/e4_job5_local.json`), D′ reaches arm D's ceiling: χ +1.44 / −0.32 % at k₁ / k₂. Its change at
contact is half of arm D's (0.22 against 0.42 kcal/mol/Å rms), and its far probes are better than arm C's.

The matching level's read is `notes/e4-job5-results.md` §1: all seven bands hold on Niflheim. D′ reads +1.32 / −0.38 %,
arm D's χ to 0.01 point, and moves the read-out at contact 0.156 rms against arm D's 0.325. Every other reading is
closer to arm C's than arm D's is. Its training predictions (T0′–T3′, and the rule that makes D′'s frozen form the model
if it is within +1.0 % of arm C's) were registered before training (pre-registration §8):

```sh
sbatch run_e4_job5_train.sbatch            # two GPU tasks, one per rung, four seeds each: about 26 GPU hours
python scripts/e4_water.py summary --out_dir results/e4_job5
python scripts/e4_report.py --job2 results/e4_job2a,results/e4_job2b,results/e4_job2c,results/e4_job4/edge2.0,results/e4_job5 \
    --job1 results/e4_job1                 # D''s training against arms C and D: T1'-T3' and M'
```

On GPUs with a 4-hour limit, `run_e4_job5_train_4h.sbatch` runs the same eight runs as eight tasks
(`scripts/e4_water.py train --task i`), as job 2c's were. This is how it ran on Niflheim on 11 Nov.

The training's read is `notes/e4-job5-results.md` §2.

- T0′ and T3′ hold. T1′ and T2′ fail low: D′ trains to 0.6–0.7 % below arm C's rigid forces (frozen form) and 0.6–1.1 %
  below them (ablation), where +0.5 to +4.0 % was registered.
- So arm D's cost was its re-fit on the probes, and the finite-k fix is free in the bulk.
- By the model rule (M′), **D′'s frozen form is E4's model** (`configs/e4_job5.yaml`): rigid forces 0.541 / 0.551 /
  0.552 kcal/mol/Å at 64 / 128 / 256 molecules, ε_∞ 1.6893, and χ +1.32 / −0.38 % at k₁ / k₂.

**S0** (`notes/e4-s0-preregistration.md`; the bands of the project's note `path-integral-ir-sector.md` §4.1) reads the
polarisation sum rules on MB-pol's own trajectories, with no training and no new MD:

- L(k) = (4πβ/V)⟨|P_L|²⟩ → 1/ε_∞ − 1/ε_s, from the charge density with its induced dipoles;
- T(k) = (4πβ/V)⟨|ê·P_T|²⟩ → ε_s − ε_∞, from the molecules' dipoles at their centres of mass;
- r = b_T/b_L, the ratio of the regression slopes of MB-pol's P on a candidate's. It is ε_∞(k) for field-blind sources
  and 1 for a model that carries the response.

`scripts/e4_sumrules.py` has three steps. The read is NumPy only and runs on the login node:

```sh
sbatch run_e4_s0_mbpol.sbatch              # five CPU tasks, one per size: MBX's sites at zero field on every frame
sbatch run_e4_s0_model.sbatch              # one GPU task: arm C's and D′'s own polarisation on the 64-256 sets
python scripts/e4_sumrules.py read         # S0.1-S0.5 and the readings beside them, into results/e4_s0/s0.json
```

The read is `notes/e4-s0-results.md`.

- S0.1 and S0.2 hold: L(k → 0) = 0.610 ± 0.030, and T/L = 86–114.
- S0.3 fails high. MB-pol's own permanent sources regress at r = 1.98–1.99, not at ε_∞(k) = 1.70: b_T is 1.455 at
  every k, while b_L is about 15 % below b_T/ε_∞ at small k.
- S0.4 holds: r = 0.995 ± 0.002 and 0.994 ± 0.002 for the frozen form's polarisation (arm C; D′ reads the same).
  The model step solves as the config does (GMRES; `--solver direct` for the dense solve).
- **S0.5** (pre-registration §6, 12 Nov 14:48 CET) tests the nuclear EFT's account of S0.3:
  - the EFT's Coulomb term couples the induced dipoles' local-field residual to the sources in the longitudinal
    channel only;
  - so r = ε_∞ + v_η, with v_η the transverse regression's residual.

  It holds: ρ = (r − ε_∞(k))/v_η = 0.91 ± 0.12 and 0.95 ± 0.16, band 0.7–1.4. S0 is closed. Beside it, not
  registered, the read prints:
  - the proper stiffnesses 1/A_T and 1/A_L, with their a + bk² fits and the overscreening zero;
  - 4π/(ε_s − ε_∞) from each cell's dipole;
  - S_nn(k) and S_nZ(k)/k².
- **The tie of induction and dispersion** (`notes/v2-one-field-proposal.md` §5.1; not registered). The model step also
  stores every atom's order-0 polarisability tr C_i/3 (`aux["C_pol"]`). The read reports, per species and per
  molecule:
  - α(0) against the dispersion pins' α(0);
  - the oscillator frequency that MB-pol's long-range c6 needs from it, ω = 4C₆/3α²;
  - the cross term that one-oscillator tie implies;
  - the implied C₆'s spread over the liquid.

  Read 15 Nov: MB-pol is one field per molecule (ω = 0.577 E_h, spread 2.8 %) but not per site (ω_O 0.40, ω_H 1.34,
  cross term 0.84). The cell sizes are pooled atom by atom.

**S1 and S2** (`notes/e4-s1-preregistration.md`, 12 Nov 15:18 CET; the bands of the path-integral note §4.2–4.3) run the
models' own liquids. `scripts/e4_md.py` is the MD driver:

- `sseft/rigidmd.py` with a trained model's forces, or MB-pol's;
- 2 fs steps, Bussi at 300 K, 10 + 100 ps;
- the polarisation saved every 0.05 ps;
- checkpointed, so that a run continues exactly over 4-hour jobs.

```sh
sbatch run_e4_s1_time.sbatch               # seconds a step: D' at 64 and 128, the dagger at 64
sbatch run_e4_s1_model.sbatch              # ten GPU tasks: D' at 64 and 128 (seeds 0-3), the dagger at 64 (0, 1)
sbatch run_e4_s1_mbpol.sbatch              # eight CPU tasks: MB-pol at 64 and 128 (seeds 0-3)
python scripts/e4_md.py read               # S1.1 and S2.1, and the readings beside them, into results/e4_s1/s1.json
```

The bands:

- S1.1: |L_D′ − L_MB-pol| ≤ 0.02 + 2σ on the 64 cell's (100) shell and the 128 cell's (100) and (110);
- S2.1: the dagger's own L(k₁) ≥ 0.90 on the 64 cell.

**Job 6** (`notes/e4-job6-preregistration.md`, v0.0.30) trains job 1's learned-charge rungs again, as stage 1 of the
comparison with competing models: our architecture with learned charges, as MACE-LES has them. Job 1's M_1 and M_16 did
not train; here their sources start near zero.

- **M_1u:** the charges in units of 0.05 e (`Rung.q_unit`).
- **M_1uc:** the same at 0.15 e, the control that the learned scale has converged.
- **M_16u:** M_1u with the polarisabilities started at softplus(−6) (`Rung.alpha_ref0`).
- **The gate:** every run records its final full-batch training loss, and a learned-source rung is read only if it ends
  at or below M_∞'s (L1.1).
- **L1.2 and L1.3,** read with S0's reader on the learned charges: |b_T| near √ε_∞(k), the lemma's value for field-blind
  sources whose long-wavelength energetics are right, and r in the field-blind class.

```sh
sbatch run_e4_job6.sbatch                  # 16 GPU tasks: M_inf, M_1u, M_1uc, M_16u x seeds 0-3, then the charges on S0's frames
python scripts/e4_water.py summary --out_dir results/e4_job6         # L1.1, the learned sources
python scripts/e4_sumrules.py read --gate_dir results/e4_job6        # L1.2 and L1.3 beside S0's bands
```

Read 17 Nov (`notes/e4-job6-results.md`):

- **L1.1 holds** on 3 of 4 seeds, narrowly.
- **L1.2 is not converged.**
  - The learned charges stop at 0.37–0.81 D (M_1u) and 0.83–1.10 D (M_1uc), against MB-pol's permanent 1.864 D.
  - Their scale follows the seed and the unit.
  - Their 3–4 % in forces over M_∞ is within the seed spreads. The pinned dagger bought 20 %, with c6.
- **L1.3 holds.**
- **M_16u's dispersion never left its start.**
- **Proposed next:** a scan of pinned charges' scale without c6, and learned charges started from three scales.

**Job 7** (`notes/e4-job7-preregistration.md`, v0.0.31) asks where E4's data put a field-blind charge scale, and whether
learned charges reach it.

- **The scan:** O/H charges carrying c times MB-pol's permanent dipole, pinned without c6 or response (`Rung.q_scale`),
  at c = 0.4, 0.7, 1.0, 1.1 and 1.45. The charges are MB-pol's site model with its M-site's charge on the atoms
  (`water.oh_equivalent_charges`).
- **M_1pm:** MB-pol's site charges without c6, beside the dagger M_16pm. Together they split the dagger's gain between
  its charges and its c6.
- **The warm starts:** learned charges started at 0.5, 1 and 1.5 times those O/H charges (`Rung.q_ref_start`), in units
  of 0.15 e.
- **J7.1–J7.6:** the c6's share, where the scan is lowest and what it buys, whether the warm starts converge and buy as
  much, and their |b_T| in job 6's L1.2 band.

```sh
sbatch run_e4_job7.sbatch                  # 22 GPU tasks: 11 rungs x seeds 0, 1, then the warm starts' charges on S0's frames
python scripts/e4_job7.py --out_dir results/e4_job7 --reference_dir results/e4_job6    # J7.1-J7.5
python scripts/e4_sumrules.py read --gate_dir results/e4_job6 --job7_dir results/e4_job7   # J7.6
python scripts/e4_water.py summary --out_dir results/e4_job7
```

It ran as four tasks of 5–6 runs. Read 19 Nov (`notes/e4-job7-results.md`):

- **J7.2 and J7.3 hold.** The scan is lowest at c = 1.1, the lemma's scale, 34 % below M_∞.
- **J7.1 fails, low.** Without the c6 band MB-pol's charges buy 38 %, not the dagger's 20 %: the band, undamped at
  contact, costs 0.16 kcal/mol/Å. E4's model carries it.
- **J7.4 and J7.5 fail.** The warm starts move toward the minimum from both sides and stop short; the start at the
  monomer's dipole matches the best pinned O/H charges.
- **Proposed next:** the c6 band damped at its own edge, in the dagger and in D′.

**Job 8** (`notes/e4-job8-preregistration.md`, v0.0.32) gives the pinned c6 band its own edge (`Rung.disp_l`).

- **The dagger** at 1.5, 2.0 and 2.5 Å, beside M_16pm and M_1pm.
- **The field-term dagger** at 2.0 Å and without the band.
- **D′** at 2.0 Å and without the band, on D′'s own read-out held from job 5 (`training.readout.held_from`).
- **K8.1–K8.5** ask whether the band's cost is its contact, whether the field term had already repaired it, and whether
  E4's model should take the damped band.

```sh
sbatch run_e4_job8.sbatch                  # 11 GPU tasks: the dagger family, the field-term dagger, D''s variants
python scripts/e4_job8.py --out_dir results/e4_job8 --reference_dir results/e4_job5    # K8.1-K8.5, the model rule
python scripts/e4_water.py summary --out_dir results/e4_job8
```

It ran as three tasks on 14-hour allocations. Read 20 Nov (`notes/e4-job8-results.md`):

- **K8.1 holds.** The dagger with its band at 2.0 Å is 5 % above M_1pm, against 30 % at 0.75 Å: the band's cost was its
  contact.
- **K8.2 and K8.3 fail, low.** The field-term dagger without the band reads 0.481, between one cause (0.56) and two
  (0.43–0.44): 55 % of the field term's gain was repairing the band.
- **K8.4 and K8.5 hold, and the model rule fires.** **E4's model is now D′ with its c6 band at 2.0 Å**
  (M_16C2pm_us_d20, `configs/e4_job8d.yaml`, D′'s read-out held from `results/e4_job5`): rigid forces 0.478 / 0.485 /
  0.487 kcal/mol/Å, 12 % below D′ and 47 % below M_∞, with D′'s ε_∞, far probes and T5.
- **The response now buys 1–2 % in bulk forces;** its case rests on the infrared.

**Job 9** (`notes/e4-job9-preregistration.md`, v0.0.33) asks why job 7's learned charges stopped short of the data's
scale, and whether the charge head's own learning rate gets them there.

- **The diagnostics** (`training.trace`; `train.fit`'s `trace_fn`, `scale_gradient`, `snapshot_adam`;
  `e4_water.charge_diagnostics`), which change nothing in the training:
  - the learned dipole through Adam;
  - the pull on the charges' overall scale on every batch (`model.charge_scale_slope`);
  - the objective along that scale with the rest held, at the end of Adam and of training
    (`model.scale_learned_charges`).
- **The fix:** the charge head at ten times the rest's learning rate (`train.fit(charge_lr_scale=10)`), from 0.5 and
  1.5 times the O/H charges and from near zero (M_1x050, M_1x150, M_1x000). Job 7's warm starts run again beside them,
  traced.
- **K9.1–K9.6:**
  - K9.1–K9.2 diagnose: is the pull there (R against job 7's scan as the profile), and buried in batch noise?
  - K9.3–K9.6 ask whether the fix converges, to the data's scale, buys the scan's forces, and reads the lemma's |b_T|.

```sh
sbatch run_e4_job9.sbatch                  # 2 GPU tasks of 5 runs, 3 h each
python scripts/e4_job9.py --out_dir results/e4_job9 --job7_dir results/e4_job7 --job6_dir results/e4_job6   # K9.1-K9.5
python scripts/e4_sumrules.py read --gate_dir results/e4_job6 --job7_dir results/e4_job7 --job9_dir results/e4_job9  # K9.6
python scripts/e4_water.py summary --out_dir results/e4_job9
```

It ran as the two registered tasks. Read 21 Nov (`notes/e4-job9-results.md`):

- **K9.1 fails, in neither band; K9.2 holds.** With E₀ held, the charges' scale lies in a valley 7,000–19,000 times
  steeper than the profile: E₀ cancels a Coulomb contribution 40–100 times the residual, exactly only at the scale it
  was trained with. K9.1's slope read the end state's offset from the valley's bottom.
- **The pull is there on average** (the profile's sign in all four runs), buried 50–100 times under the batch noise the
  same stiffness makes. The charges crawl toward the data's scale at the learning rate's pace.
- **K9.3 and K9.5 fail.** Ten times the charge head's learning rate ends nearer the scale and fits worse (forces +12 to
  +18 %); from near zero it fails the gate.
- **Proposed next:** follow the valley with a long full-batch L-BFGS, or make it shallower with the charges' band
  damped at contact.

**Job 10** (`notes/e4-job10-preregistration.md`, v0.0.34) follows the valley: job 7's end states polished with 1000
L-BFGS steps on every training frame, no Adam.

- **A start from a trained run** (`training.start_from`, `train.fit(params_init=...)`): each run starts from job 7's run
  of the same rung and seed; a json recording another model is refused.
- **The charges traced through the polish** (`training.trace.lbfgs_every`, `train.fit(lbfgs_trace_every=...)`).
- **The runs:** job 7's warm starts M_1w050, M_1w100, M_1w150, and the control M_1q110 (the pinned O/H charges at the
  scan's best scale), seeds 0 and 1.
- **K10.1–K10.5:** whether the off-scale starts keep moving toward c* (2.047 D), whether the six converge there, at the
  polished control's forces and the lemma's |b_T|.

```sh
sbatch run_e4_job10.sbatch                 # 2 GPU tasks of 4 runs, 14 h each
python scripts/e4_job10.py --out_dir results/e4_job10 --job7_dir results/e4_job7 --job6_dir results/e4_job6   # K10.1-K10.4
python scripts/e4_sumrules.py read --gate_dir results/e4_job6 --job7_dir results/e4_job7 --job10_dir results/e4_job10  # K10.5
python scripts/e4_water.py summary --out_dir results/e4_job10
```

It ran as the two registered tasks. Read 22 Nov (`notes/e4-job10-results.md`):

- **K10.1 holds; K10.2 fails, narrowly; K10.4 holds.** Full-batch L-BFGS moved the off-scale charges 35–85 % of the
  way to c*: from above they arrived (3–7 % above), from below they slowed 20–27 % short.
- **The long polish alone takes 12 % off the pinned control's forces,** without over-fitting: job 7's training is
  under-converged for every model.
- **Learned charges near c* now beat the pinned O/H charges by about 6 %** (0.491 kcal/mol/Å at 64 molecules).
- **Proposed next:** the scan polished for its own minimum, with the low side continued; the long polish for E4's
  model.

**Job 11** (`notes/e4-job11-preregistration.md`, v0.0.35): the long polish, for the profile, the low side and E4's
model.

- **A wall-clock budget for the polish** (`training.lbfgs.max_minutes`, `train.fit(lbfgs_max_seconds=...)`), the start
  by rung (`training.start_from.by_rung`), and the objective traced through the polish for any rung.
- **(a)** Job 7's scan polished (`configs/e4_job11.yaml`: M_1q070, M_1q100, M_1q145), and job 10's M_1w050 and M_1w150
  continued.
- **(b)** The field-term dagger and D′ at the 2.0 Å c6 band polished from job 8 (`configs/e4_job11d.yaml` for D′, 600
  minutes).
- **K11.1–K11.5 and the model rule:** the polished profile's minimum, whether the low side still moves, the polish's
  gain on the E4-class models, D′'s infrared; if K11.4 and K11.5 hold, E4's model takes the polish.

```sh
sbatch run_e4_job11.sbatch                 # 5 GPU tasks, 14 h each
python scripts/e4_job11.py --out_dir results/e4_job11 --job7_dir results/e4_job7 --job8_dir results/e4_job8 \
    --job10_dir results/e4_job10           # K11.1-K11.5, the model rule
python scripts/e4_water.py summary --out_dir results/e4_job11
```

It ran as the five registered tasks. Read 23 Nov (`notes/e4-job11-results.md`):

- **K11.1 holds:** the polished profile's minimum is c = 1.07 (1.995 D).
- **K11.2 fails, as predicted.** The learned charges stop where their start puts them: 1.59–1.61 D from 0.5, 2.11–2.18 D
  from 1.5.
- **K11.3 holds:** the long polish takes 8 % off the field-term dagger.
- **K11.4 fails by 0.3 points** (−2.7 % at 64 molecules), D′ having taken 277–290 of 1000 steps in its budget. K11.5
  holds. The model rule does not fire.
- **Proposed next:** D′'s polish with its response, which the polish does not train, precomputed: the dagger's cost per
  step.

**Job 12** (`notes/e4-job12-preregistration.md`, v0.0.36): E4's model polished, its response precomputed.

- **`training.response_precomputed: {dagger: ...}`:** a rung whose response is a constant of the rest
  (`model.response_constant`: a read-out from the species alone on pinned sources, held) has the response's energy and
  forces computed once per training frame, as the rung less its dagger (`model.is_response_free`); the dagger is then
  trained against the remainder. Every step is the rung's own, at the dagger's cost. Checked in every run: the response
  under other shared parameters, and the two objectives at the start and the end.
- **D′ at the 2.0 Å c6 band** (`configs/e4_job12.yaml`), seeds 0–3 from job 8, 1000 L-BFGS steps.
- **K12.0–K12.3 and the model rule:** exactness; the polish's gain (at least 3 %); the infrared unchanged; the
  response's bulk gain at equal steps against job 11's polished field-term dagger. If K12.0–K12.2 hold, E4's model takes
  the long polish.

```sh
sbatch run_e4_job12.sbatch                 # 4 GPU tasks, 8 h each
python scripts/e4_job12.py --out_dir results/e4_job12 --job8_dir results/e4_job8 \
    --job11_dir results/e4_job11           # K12.0-K12.3, the model rule
python scripts/e4_water.py summary --out_dir results/e4_job12
```

It ran as the four registered tasks. Read 25 Nov (`notes/e4-job12-results.md`):

- **K12.0–K12.3 hold; the model rule fires.** E4's model is D′ with the long polish: 0.444 / 0.449 / 0.451 kcal/mol/Å,
  −7 % on job 8, its infrared unchanged; the precomputed polish is exact and ten times cheaper.
- **The response's bulk gain at equal steps is its transfer in size:** +0.5 % at 64 molecules, −1.8 % at 128 and 256.

**Job 13** (`notes/e4-job13-preregistration.md`, v0.0.37): why learned charges end where their start puts them.

- **`train.fit(freeze_charge_head=True)`:** learned charges by species alone (the charge head held, its species offsets
  trained); **`training.start_from.from_rung`:** a run started from another rung's run, pinned charges released into
  learned ones at the same scale (`e4_water.released`: the same model at the start).
- **R:** released from job 11's polished profile at c = 0.7 and 1.45, by species alone (M_1zr070, M_1zr145) and with the
  charge head (M_1r070, M_1r145). **T:** the pinned charges moved to 1.1 on the same states (M_1t070, M_1t145). **S:**
  by species alone from job 7's warm starts (M_1z050, M_1z150; `configs/e4_job13s.yaml`, then the polish).
- **K13.1–K13.5:** whether the charges reach c*_lb = 1.07 by species alone (R, S) and with the head (R), the head's part,
  and whether E₀ re-fits when the scale is moved for it (T). Three explanations — the head, the valley, E₀'s memory —
  read them differently; the valley is predicted.

```sh
mkdir -p results/e4_job13s results/e4_job13 && sbatch run_e4_job13.sbatch   # 5 GPU tasks, 14 h each
python scripts/e4_job13.py --out_dir results/e4_job13 --stage_dir results/e4_job13s --job9_dir results/e4_job9 \
    --job10_dir results/e4_job10 --job11_dir results/e4_job11   # K13.1-K13.5
python scripts/e4_water.py summary --out_dir results/e4_job13
```

It ran as the five registered tasks. Read 25 Nov (`notes/e4-job13-results.md`):

- **K13.1–K13.5 all fail;** the pattern is E₀'s memory. Released from the polished profile, the charges move 0.05–0.07 in
  c in 1000 steps, with the head or without; moved to 1.1 for it, E₀ does not re-fit in 1000 steps.
- **The head is not the cause** (it moves the scale faster under Adam). The valley's walls are the band's own, 1.087×10⁶
  c⁴; the learned scale is set by the start and frozen as E₀ trains.

**Job 14** (`notes/e4-job14-preregistration.md`, v0.0.38): the charges' scale and E₀'s reach.

- **`model.layers`:** E₀'s message-passing layers (default 2, every earlier rung and record unchanged).
- **At two shorter reaches** — one layer of 4.5 Å (as the LES water model) and one of 6 Å — job 7's scan and warm starts,
  trained as job 7 and polished as jobs 10–11 (`configs/e4_job14s_r45.yaml`, `e4_job14_r45.yaml`, and the same for
  `r6`).
- **K14.1–K14.4:** whether the profile sharpens against the walls (5 and 2 times 12 Å's), whether the warm starts find the
  reach's own c* at 4.5 Å, and whether the gap between their ends shrinks with the reach.

```sh
sbatch run_e4_job14.sbatch                 # 6 GPU tasks, 14 h each
python scripts/e4_job14.py --job9_dir results/e4_job9 --job10_dir results/e4_job10 --job11_dir results/e4_job11
```

It ran as the six registered tasks, in 24.9 GPU hours. Read 25 Nov (`notes/e4-job14-results.md`):

- **K14.1 and K14.2 fail** (the profile 2.1 and 1.2 times sharper); **K14.3 and K14.4 hold.** At 4.5 Å the warm starts
  end within 0.018 of one another, from 0.5 and from 1.5; at 6 Å the gap is 0.01–0.10, against 0.29–0.32 at 12 Å.
- **The identifying part barely grows; the mobility does.** The freezing at 12 Å was the two-layer E₀'s dynamics. Where
  the pinned minimum lies (1.006 registered, 1.07 in c²) the scan does not settle; the start still marks the fit.
- **The paths (reader v0.0.39):** the data's pull on the scale is the same at every reach; with one layer the scale
  responds two to three times more. At 4.5 Å it settles at 0.97–0.99 from both sides, below the pinned minimum; at 6 Å
  it is still converging.

**Job 15** (`notes/e4-job15-preregistration.md`, v0.0.40): the learned charges' scale after job 14, five arms.

- **A, 4.5 Å:** the pinned scan resolved (c = 0.9, 0.95, 1.05, 1.2, 1.3) and the warm starts by species alone. Where is
  the pinned minimum, and is the flexible charges' lower end their head's?
- **B, 6 Å:** job 14's warm starts polished 1000 steps more. Does depth alone give one scale?
- **C, two layers of 3 Å:** the reach of one layer of 6 Å at job 7's depth. Depth or reach?
- **D, the route:** B's warm starts with E₀ grown to two layers of 6 Å (`training.start_from.grow`, `e4_water.grown`: a
  block that adds nothing at the start). Is the scale kept, and does depth pay?
- **E, MACE-LES:** its latent charges' unit (`output_scale`) at 0.05 and 0.15 from scratch, and its trained run
  released at both. Does it freeze its scale too? (`baselines/mace/train.sh`, `les_o050.yaml`, `les_o150.yaml`;
  `eval.py` reads the latent dipole.)

```sh
sbatch run_e4_job15.sbatch                 # A-D: 11 GPU tasks
SMOKE=1 sbatch --array=0 -p sm3090el9_devel -t 00:30:00 run_e4_job15_les.sbatch    # then:
sbatch run_e4_job15_les.sbatch             # E: 6 GPU tasks
python scripts/e4_job15.py
```

Arms A–D ran (about 46 GPU hours). Read 26 Nov (`notes/e4-job15-results.md`); arm E has not run:

- **K15.1, K15.3, K15.4, K15.6, K15.8 hold; K15.2 and K15.7 fail; K15.5 reads "reach".** The pinned minimum at 4.5 Å
  is a flat bottom at 1.05–1.2, 0.06–0.15 above the learned charges' common end.
- **Reach over the cell, not depth, freezes the scale:** every E₀ reaching 6 Å or less finds one scale; job 7's, reaching
  12 Å in 12.4 Å cells, does not. Grown from one layer to two, the scale is kept and the accuracy is within 1–2 % of
  the best 12 Å learned charges.

Arm E ran (about 47 GPU hours) and was read 27 Nov (`notes/e4-job15-results.md` §9–§12):

- **K15.9 holds (predicted to fail), K15.10 fails.** From scratch MACE-LES ends at c = 0.59–0.61 at every unit;
  released late it comes back from 1.5 but not from 0.5.
- **Beside:** its energy per molecule drifts −0.0085 from 64 to 256 molecules, nearly the cutoff model's, and the
  drift scales with its charges squared.

**Job 16** (`notes/e4-job16-preregistration.md`, v0.0.41): the training cells of 128 molecules.

- **E4's L₀ sweep (Form II):** M_inf, the field-term dagger and E4's model trained and polished at L₀ = 128 on the same
  atoms as at 64 (90 frames, three a batch); M_inf at 64 polished beside them. Does M_inf carry its training cell's
  long-range energy (K16.1), and does E4's model follow the cell (K16.2–K16.3)?
- **The cell test:** job 7's warm starts at L₀ = 128 (job 7's E₀ covers 99 % of the cell) and 256 (82 %) (K16.4–K16.5).
- **`training.readout.held_from.train_size`:** E4's model's read-out, matched with the 64-molecule cells, held at 128.

```sh
sbatch run_e4_job16.sbatch                 # 3 GPU tasks
python scripts/e4_job16.py
```

Read 28 Nov (`notes/e4-job16-results.md`): K16.1–K16.3 and K16.5 as predicted, K16.4 partial where frozen was
predicted.

**Job 17** (`notes/e4-job17-preregistration.md`, v0.0.42): what a field-blind model with free latent charges cannot do,
read on every trained model at once, without training.

- **Far fields in vacuum** (`scripts/e4_job17.py make`, MB-pol through MBX): two clusters of 8 or 16 molecules pulled
  apart to 7–30 Å, and liquid frames opened into slabs with vacuum gaps of 9–24 Å.
- **Every model on them:** E4's model, the dagger, our learned charges and the cutoff model (`harness`, one run each);
  MACE-LES (`baselines/mace/energies.py`), also on the far probes and trimers.
- **K17.1–K17.9** (`read`): Proposition 1 and T5 on MACE-LES, the far probes, the clusters' and the slabs' far fields,
  the free net charges' share of MACE-LES's error, our learned charges against MACE-LES on the same data.

```sh
mkdir -p results/e4_job17
sbatch run_e4_job17.sbatch                 # 1 GPU task, about 2 h
python scripts/e4_job17.py read
```

Read 28 Nov (`notes/e4-job17-results.md`). v0.0.45: the far probes' and trimers' readings take each isolated monomer
at zero, which MACE-LES does not; `scripts/e4_far.py monomers` writes every far molecule alone, and K17.2–K17.3 are read
once each MACE model's energies of them are there:

```sh
sbatch run_e4_job17m.sbatch                # about 15 min: the monomers, every MACE model's energies of them, the read
```

**Job 18** (`notes/e4-job18-preregistration.md`, v0.0.43): from a few molecules to many, MB-pol standing in for
CCSD(T).

- **Training on what CCSD(T) affords:** MB-pol's clusters of 1–6 molecules (`scripts/e4_job18.py make`), every model
  trained on them, open. Our model's read-out is matched on the far probes and calibrated on 60 clusters' response
  (`configs/e4_job18.yaml`), or matched on the probes alone (`e4_job18p.yaml`). The dagger, learned charges, E₀ alone,
  MACE-LES and MACE are trained on the same clusters.
- **Read on clusters of 6–256 molecules** cut from the liquid (K18.1–K18.7). The pre-registration's §9 says what the
  CCSD(T) version would take.
- **`baselines/mace/train.sh`** takes TRAIN, VALID and BATCH.

```sh
mkdir -p results/e4_job18 results/e4_job18p results/e4_job18_mace
sbatch run_e4_job18.sbatch                 # 8 GPU tasks (v0.0.47); --array=0-5 when MACE's are done
python scripts/e4_job18.py read
```

v0.0.47: the first run's harness runs ran out of the GPU's memory reading the test clusters of 128 and 256 molecules.
`train` now saves a run's parameters as soon as it is trained (a run read again does not train again) and reads the test
clusters in batches of at most `--pairs` atom pairs.

**Job 17R** (`notes/e4-job17r-preregistration.md`): separability across chemistry. Pairs of identical and of
different molecules, water clusters with one molecule, NaCl and LiF pulled apart to 1000 Å, and each molecule alone
turned eight ways, for MACE-POLAR-1 and job 17P's PolarMACE models (`baselines/mace/separability_chem.py`); the
reference's own limit, ωB97M-V in PySCF (`scripts/e4_job17r.py dft`).

```sh
sbatch run_e4_job17r.sbatch                 # one RTX 3090 and its 8 cores, about an hour; then e4_job17r.py read
```

**Job 17Q** (`notes/e4-job17q-preregistration.md`): separability. Two neutral clusters' interaction must vanish as
they separate, whatever the truth. Job 17's pairs out to 1000 Å, for the MACE-POLAR-1 foundation models and job 17P's
models (`baselines/mace/separability.py`; no labels).

```sh
sbatch run_e4_job17q.sbatch                 # one RTX 3090, under an hour; the checkpoints downloaded first (its header)
```

**Job 17P** (`notes/e4-job17p-preregistration.md`): does a learned response do what ours does where nothing
screens? PolarMACE and MACE-LES with a dipole loss, trained on job 18's clusters and training probes with MB-pol's
energies, forces and dipoles, read on job 17's far field and on the clusters' polarisability, beside job 18's runs.

- **`scripts/e4_job17p.py`:** `make` (MBX: the sets with MB-pol's dipoles, the response set), `harness` (a job 18 run's
  dipoles and response), `read` (K17P.1–K17P.6).
- **`baselines/mace/response.py`:** a MACE model's dipole and polarisability on open frames.
- **`baselines/mace/train.sh`:** `MODEL=PolarMACE` and `MODEL=MACELES_DIPOLE`, with `DIPOLE`, `SWA_DIPOLE`, `POLAR`.

```sh
mkdir -p results/e4_job17p logs logs_error
sbatch run_e4_job17p.sbatch                 # 8 tasks on RTX 3090s: make and the harness; six trainings; job 18's MACE
python scripts/e4_job17p.py read
```

**Job 19, stage 0** (`notes/e4-job19-plan.md`, v0.0.48): the fair comparison, against ωB97M-V/def2-TZVPPD on gas-phase
clusters (PySCF), which no arm's form contains. Not registered yet: the dry run measures each calculation at the real
sizes first.

- **`scripts/e4_job19.py dryrun`:** the monomer (energy, gradient, dipole, finite-field polarisability), two monomers at
  10 Å, VV10's grid checked on a hydrogen-bonded pair, a 6-molecule training cluster (gradient, polarisability), job
  18's test clusters of 16 / 32 / 64 molecules and job 17's 16 + 16 pair at 12 Å. Smallest first, each timed, its
  memory recorded, a failure kept and the rest run.
- **`baselines/mace/train_dipole.py`:** MACE-LES trained with a dipole loss (its latent charges' dipole), through
  mace-torch's own training loop.

```sh
conda create -y -n qm python=3.11 && conda activate qm && pip install "pyscf>=2.8" numpy
sbatch run_e4_job19_dry_cpu.sbatch          # PySCF, one EPYC node (epyc96el9), to 32 molecules, up to 12 h
sbatch run_e4_job19_dry_gpu.sbatch          # gpu4pyscf, one A100 (a100el9), to 64 molecules, if the group may use it
sbatch run_e4_job19_dry_mace.sbatch         # PolarMACE and MACE-LES with dipoles, 3 epochs, the plumbing
```

**Job 19, the MACE family on the laptop GPU** (3 Dec, v0.0.50; `notes/e4-job19-preregistration.md` §3, §7, §8). Vadic
decided on 3 Dec that the MACE family's 18 trainings run on his laptop's GPU, not on Niflheim's RTX 3090s, where his
scheduling priority is low. Our arms (`configs/e4_job19.yaml`, `e4_job19c.yaml`) **stay on Niflheim's 3090s**: their
L-BFGS stage stops at 180 min of wall clock, so all of them must train on the same kind of GPU. The MACE family stops
after a fixed number of epochs, not a time limit, so a different GPU changes how long a run takes, not what it is
trained to. The registration names the 3090s, so the GPU actually used is recorded with the results (below).

- **The runs.** Their settings are registered (§3), and none is tuned or changed here. Every run uses float64, EMA and
  batches of 16, and three seeds (0, 1, 2).

  | tag (`NAME=<tag>_job19_s<seed>`) | script | `MODEL` and options | dipole loss | epochs (stage two from) |
  |---|---|---|---|---|
  | `polarmace` | `train.sh` | `PolarMACE`, mace-torch's defaults | `DIPOLE=1000 SWA_DIPOLE=100` | 300 (200) |
  | `polarmace1` | `train.sh` | `PolarMACE`, `POLAR=` job 17P's string: multipoles to l = 1, field features to l = 1, two recursion steps | `DIPOLE=1000 SWA_DIPOLE=100` | 300 (200) |
  | `polar-1-m_ft` | `finetune.sh` | `FOUNDATION=polar-1-m`, learning rate 10⁻⁴ | its defaults, 1000 and 100 | 60 (40) |
  | `lesdip` | `train.sh` | `MACELES_DIPOLE` (`les.yaml`) | `DIPOLE=1000 SWA_DIPOLE=100` | 300 (200) |
  | `maceles` | `train.sh` | `MACELES` (`les.yaml`) | none | 300 (200) |
  | `mace` | `train.sh` | `MACE` | none | 300 (200) |

  - **The order** puts the pivot signal's arms (§8) first, from the top of the table down.
  - **The training data:** `data/e4/job19_train.extxyz` (the 1818 clusters, the far probes' 384 training probes and
    their cores, with energies, forces and dipoles). **The validation data:** `job19_valid.extxyz` (the 202 clusters).
  - **The names matter:** `scripts/e4_job19.py read` takes each arm and seed from `^(.*)_job19_s(\d+)` in the read
    file's tag.
- **Copy from Niflheim first.** `data/e4/` and the `run_*.sbatch` files are not in git.
  - The data: `job19_train.extxyz` and `job19_valid.extxyz` (training); `job17_wb97mv.npz`, `job19_clusters.npz` and
    `job19_response.npz` (the reads).
  - The batch scripts: `run_e4_job19_mace.sbatch`, plus `run_e4_job17p.sbatch` for polarmace1's `POLAR` string. These
    hold each arm's exact variables. Compare them with the table and follow them where they differ, but run their
    commands directly, without Slurm.
- **The environment** is Niflheim's `mace-polar`: the `mace-les` env of `baselines/mace/README.md` (torch 2.5.1 cu121,
  mace-torch 0.3.18 at the pinned commit, les 0.2.0), plus graph_longrange 0.4.4. Rebuild it from that env's
  `pip freeze` on Niflheim, on Linux or WSL2 with an NVIDIA GPU.
  - Check the GPU with `nvidia-smi` and `torch.cuda.get_device_name(), torch.cuda.get_device_capability()`.
  - torch 2.5.1 cu121 does not run on RTX 50-series GPUs (sm_120). If the GPU is one of those, **stop and ask Vadic**:
    a newer torch changes the registered software.
- **Time an epoch before committing.** Run 2 epochs of polarmace1, the slowest arm, into a scratch directory
  (`EPOCHS=2 SWA=1`, `OUT=scratch/laptop_smoke`), and read its seconds per epoch and its GPU memory.
  - On a 3090 an epoch takes 17–20 s (polarmace, lesdip), so 300 epochs take about 1.5–2 h. In job 17P polarmace1 took
    about 1.6 times as long as polarmace.
  - Tell Vadic the projected total before starting. **If a run does not fit in memory, stop and ask.** The batch, the
    epochs, the weights and the dtype are registered, so do not change them to make a run fit.
- **Running.** Run one training at a time, inside tmux, with the laptop on mains power and sleep turned off. An
  interrupted run resumes from its latest checkpoint when the same command is run again (`--restart_latest`).

```sh
conda activate mace-polar && export PYTHONNOUSERSITE=1
mkdir -p results/e4_job19_mace logs
# one train.sh arm (here lesdip); N0 is required by train.sh but unused when TRAIN and VALID are set
for SEED in 0 1 2; do NAME=lesdip_job19_s$SEED
  MODEL=MACELES_DIPOLE DIPOLE=1000 SWA_DIPOLE=100 NAME=$NAME OUT=results/e4_job19_mace/$NAME N0=0 SEED=$SEED \
  EPOCHS=300 SWA=200 BATCH=16 TRAIN=data/e4/job19_train.extxyz VALID=data/e4/job19_valid.extxyz \
  bash baselines/mace/train.sh > logs/$NAME.log 2>&1
done
# MACE-POLAR-1 M fine-tuned: the files on its energy scale first (downloads the foundation to ~/.cache/mace once)
python baselines/mace/finetune_data.py polar-1-m data/e4/job19_train.extxyz data/e4/job19_valid.extxyz
for SEED in 0 1 2; do NAME=polar-1-m_ft_job19_s$SEED
  FOUNDATION=polar-1-m NAME=$NAME OUT=results/e4_job19_mace/$NAME SEED=$SEED EPOCHS=60 SWA=40 \
  TRAIN=data/e4/job19_train_polar-1-m.extxyz VALID=data/e4/job19_valid_polar-1-m.extxyz \
  bash baselines/mace/finetune.sh > logs/$NAME.log 2>&1
done
# the reads: model-only, minutes each on the GPU, into results/e4_job19_mace/read/<tag>.npz
python baselines/mace/job19_read.py results/e4_job19_mace/<NAME>/<NAME>_stagetwo.model   # every trained run
python baselines/mace/job19_read.py polar-1-m                                            # as released (registered)
python baselines/mace/job19_read.py polar-1-s; python baselines/mace/job19_read.py polar-1-l   # read beside
```

- **Read `<NAME>_stagetwo.model`, the final model.** `<NAME>.model` is only stage one's best checkpoint.
- **Record the hardware.** Write `results/e4_job19_mace/HARDWARE.md` with the GPU, the driver, the CUDA, torch and
  mace-torch versions, and each run's seconds per epoch and wall time.
- **Send the results back** by rsync to `~/EC/results/e4_job19_mace/` on Niflheim: models, logs, `read/` and
  `HARDWARE.md`. `scripts/e4_job19.py read` (`run_e4_job19_read.sbatch`, CPUs) reads them there with our arms. Vadic
  commits and pushes.
- **Not here:**
  - our arms;
  - any change to a registered setting;
  - `git push`.

**Job 16.5** (`notes/e4-job16.5-preregistration.md`, v0.0.44): MACE-LES trained on cells of 128 molecules, job 16's L₀
test for the external baseline.

- **MACE-LES at L₀ = 128,** the baseline's hyper-parameters, two seeds, against its L₀ = 64 baselines. Both models'
  energies on every frame of 64–256 molecules and the test frames of 512 and 1024 (`baselines/mace/energies.py`, which
  now sends a frame that does not fit on the GPU to the CPU).
- **K16.5.1–K16.5.5** (`scripts/e4_job16_5.py`, NumPy only): the step reversed as K16.1 read M_inf's; the size law
  ("carried" as M_inf's, or 1/L as the plan predicts for the class); the latent dipole and forces unmoved by the cell;
  plain MACE as the control (`MODEL=MACE`).

```sh
mkdir -p results/e4_baselines
sbatch run_e4_job16_5.sbatch               # 2 GPU tasks, about 8-12 h each; MODEL=MACE for the control
python scripts/e4_job16_5.py --out results/e4_job16_5.json
```

Read 28 Nov (`notes/e4-job16.5-results.md`): MACE-LES's bias falls to 256 molecules and turns back at 512 and 1024, on
every trajectory; plain MACE does not. **Job 16.6** (`notes/e4-job16.6-preregistration.md`, v0.0.46), no training: is it
LES's k-space cutoff? `scripts/e4_job16_6.py tails` computes, from each trained model's own latent charges, the energy
LES's reciprocal sum leaves out beyond |k| = π / Å, on every frame; `read` reads K16.6.1–K16.6.4.

```sh
sbatch run_e4_job16_6.sbatch               # 1 GPU task, about half an hour
python scripts/e4_job16_6.py read
```

`scripts/e4_report.py` (v0.0.22, NumPy only) reads job 1's jsons against the pre-registration: the readings the matching
fixes, the bulk table by size and frame set, predictions 1–4 (paired by seed; prediction 3 with the frame-to-frame
standard error as registered), the truth's energy per molecule by size and trajectory, and the Adam curves. Job 1's
read is `notes/e4-job1-results.md`.

`scripts/e4_far.py` serves the baselines: `probes` also writes the far-field test structures as extxyz
(`data/e4/probes_mbpol_far.extxyz`, open), and `read` turns any model's energies of those frames (eV, in the file's
order) into the same probe reading and T5 the driver gives the harness's rungs. `cells` reads any model's energies and
forces of an E4 data set (eV, eV/Å, in the set's frame order) into the driver's bulk readings: energy per molecule and
the forces' rigid-body part, which is what the harness's rungs are compared on.

`configs/water.yaml` is the E3-R cluster protocol: the E3-R cluster run (R1 of `notes/e3r-bandfield-response-preregistration.md`, final schedule of `notes/e3r-results.md` §1) — the permanent-source daggers `M_16p`, `M_16S0p`, `M_16S2p` at the band edge ℓ₁ = 0.75 Å without the radial switch, the pre-registered cluster data, K = 2, Adam 1000 with the read-out frozen, its order-0 linear solve, L-BFGS 300, batch 12, chunk 6 — i.e. `scripts/e3_water.py --part clusters --rungs M_16p,M_16S0p,M_16S2p --seeds 2 --steps 1000 --lbfgs 300 --batch 12 --lbfgs_chunk 6 --l1 0.75 --rs_over_l1 0`.

### Water model settings

The optional `model` mapping (water only) sets the architecture of every selected rung; each field maps to an existing flag of `e3_water.py`, and explicit flags override YAML:

```yaml
model:
  charges: null                    # pinned | learned | null (keep each rung's own source);  --charges
  charge_neutrality: fragment      # fragment | structure;                                  --charge_neutrality
  band_edge_angstrom: 0.75         # l_1; null = the rung's own band edge (1.5 A);            --l1
  rs_over_l1: 0.0                  # near-source switch radius of the band-field input / l_1; --rs_over_l1
  r_cut_angstrom: 6.0              # E_0's cutoff;                                            --rcut
  features: 16                     # E_0's feature width F;                                   --F
  analytic_envelope_angstrom: 4.0  # M_A's envelope;                                          --lA
```

`charges: pinned` uses the synthetic water's fixed atomic charges; `learned` uses the model's learned charge head even for presets whose names end in `p`; omission or `null` preserves each preset's own charge source, allowing a mixed learned/pinned comparison (the daggers of `configs/water.yaml` pin theirs). The setting applies to both the Coulomb band and the band-field inputs in every water part; charge-free models such as `M_inf` stay charge-free, and dipole and polarisability pinning keep their preset settings.

`charge_neutrality: fragment` (the default since v0.0.8) takes the neutrality shift of the *learned* charges fragment by fragment: every molecule is neutral and an ion carries its own charge (`Structure.frag_charges`) whatever its environment, so the charges of a fragment beyond r_c of everything else are exactly the fragment's own, the fragment reference `E_int = E(all) − Σ_f E(f)` cancels the intramolecular band energy exactly, and no molecule acquires a monopole from another molecule's environment-dependent `dq`. `structure` is one shift over the whole structure — the head before v0.0.8, which spread an ion's +1 over every atom (`notes/e3r-results.md` §4(7)) — kept for controlled comparisons only. Structures without fragments (the atomic dimers) always use the one shift to their total charge.

`band_edge_angstrom` is ℓ₁ of every band (`--l1 0` on the command line means the rung's own 1.5 Å), `rs_over_l1` the radius of the near-source switch of the band-field input as a multiple of the band edge actually used (0 disables the switch; the own fragment is excluded from the input regardless, `Rung.bf_fragments`), `r_cut_angstrom` and `features` E_0's cutoff and width, `analytic_envelope_angstrom` the envelope of `M_A`.

Rung names remain the result labels; each rung's result records the architecture as run under `model` — the sources (`charges`, `dipoles`, `polarisabilities`: pinned / learned / off), `charge_neutrality`, `band_fields`, `band_edge_angstrom`, `near_source_switch_angstrom`, `r_cut_angstrom`, `features`, `analytic_envelope_angstrom`, `periodic` — so that two runs differing only in a flag are told apart in the json. Response-readout freezing is a separate training setting and does not select the charge source. Select response rungs such as `M_S0`/`M_S2`, `M_S0p`/`M_S2p` or `M_16S0p`/`M_16S2p` when you want band-field read-outs.

### Water cluster datasets

`configs/water.yaml` selects `part: clusters` and makes the dataset defaults (the pre-registered design) explicit:

```yaml
experiment:
  type: water
  part: clusters
  rungs: [M_16p, M_16S0p, M_16S2p]

data:
  train_sizes: [3, 4, 5]
  test_sizes: [6, 2]
  n_train: 12
  n_test: 8
  train_seed: 0
  test_seed: 100
  sigma: 1.0e-9
  monomer_references: 4
  mc_steps: 300
  temperature_kelvin: 300.0
  radius_angstrom: null
  min_oo_angstrom: 2.7
  min_atom_distance_angstrom: 1.7
```

Sizes are numbers of water molecules, and sampling counts are **per size**. These defaults produce 36 training clusters plus four monomer references, and eight test clusters for each of sizes 6 and 2. Sizes must be distinct integers of at least two, and both lists must be nonempty. Change either list to evaluate other cluster sizes; evaluation computes pair-subtracted non-additive energy using the actual size.

`train_seed` controls dataset generation independently of model initialization. Test sizes use seeds `test_seed + 100 * index` in the configured list order (defaults: size 6 uses 100; size 2 uses 200). `sigma` adds training energy noise in hartree. Test labels remain noiseless. `monomer_references` controls the number of isolated monomer references added to training.

`mc_steps` sets the number of rigid-body Metropolis relaxation attempts at `temperature_kelvin`. `radius_angstrom: null` chooses a generation radius of `1.9 * size**(1/3) + 0.8` Å for each size. `min_oo_angstrom` sets the initial oxygen separation, and `min_atom_distance_angstrom` sets the intermolecular atom distance floor during generation and relaxation. Use a radius large enough to place the requested molecules. Impossible diameter/separation combinations are rejected, and placement retries are bounded with an informative error.

Contact configurations (v0.0.12, any truth): `contact_dimers` rigid dimers and `contact_trimers` rigid trimers (a third
molecule at such a distance from one of the first two) at a hydrogen-bond contact or closer — O–O drawn uniformly from
`contact_oo_angstrom` ([lower, upper], default [2.3, 3.0]), every pair's truth 2-body energy at most
`contact_max_pair_kcal` (0: no cap), no two atoms of different molecules nearer than `contact_min_atom_distance_angstrom`
— seeded by `contact_seed` (+1 for the trimers) and added to the training set after the monomer references. Both
counts 0 (the default): none, and the dataset settings of before.

Probe configurations (any truth): `probe_distances_angstrom` (a list), `probe_train` and `probe_test` (per distance and core; 0, the default, means none), `probe_train_cores`, `probe_test_cores` and `probe_seed` (the test probes use +100) add a relaxed trimer with one monomer at each distance — the training probes weighted by `training.loss.far_weight`, the test probes read with every model (the probe's interaction with the trimer and its non-additive part, by distance). Without probes the dataset settings are those of before, so older caches stay valid.

CLI overrides remain available, for example `--n_train 20 --test_sizes 4,6 --mc_steps 500`. The `data` mapping currently applies only to `water` with `part: clusters`; omit it for other parts. Existing selection-only configs keep the previous defaults.

Cluster results record resolved dataset settings and per-size energy and non-additive RMSE under `clusters_by_size` (hartree). The original `hexamer`, `dimer`, `nonadditive`, and `nadd6_truth` fields remain when the corresponding sizes are evaluated. Use a separate output file for each experiment. Cluster runs reject an existing output with different or unknown dataset metadata, preventing results from different datasets from being merged.

Cluster caches record generation settings and reject a mismatch. Older cluster caches lack this metadata; use a new cache path to regenerate them.

### Training configuration

All experiment types accept an optional `training` mapping. `configs/water.yaml` lists every supported field (with the values of the E3-R final schedule):

```yaml
training:
  seeds: [0, 1]
  adam:
    steps: 1000
    learning_rate: 0.003
    final_learning_rate_ratio: 0.01
    beta1: 0.9
    beta2: 0.999
    epsilon: 1.0e-8
    epsilon_root: 0.0
    gradient_clip_norm: null
    batch_size: 12
  readout:
    freeze_during_adam: true
    linear_solve: true
    ridge: 1.0e-8
  lbfgs:
    steps: 300
    chunk_size: 6
    learning_rate: null
    memory_size: 10
    scale_init_precond: true
    max_linesearch_steps: 20
    readout_only: false
  loss:
    energy_weight: 1.0
    force_weight: 1.0
    far_weight: 1.0
    contact_energy_weight: 1.0
  energy_scale: null
  verbose: false
```

`adam.steps` controls the initial training stage. With `readout.freeze_during_adam: true`, the entire response readout is frozen and its energy contribution remains zero; the GNN and active energy/source heads train. Thus this value controls the number of response-frozen training steps. Adam uses cosine learning-rate decay ending at `learning_rate * final_learning_rate_ratio`. `beta1`, `beta2`, `epsilon`, and `epsilon_root` configure Adam's moment estimates and numerical stabilizers. `gradient_clip_norm` optionally limits the norm of the trainable gradient; `null` disables clipping. `batch_size: null` uses all training structures each step.

After Adam, `readout.linear_solve: true` fits the order-0 response output coefficients by weighted least squares while holding the rest fixed. `ridge` sets regularization relative to the design matrix scale; it is not a general weight-decay penalty. Higher-order response coefficients are optimized in L-BFGS. Readout settings apply only when the selected rung has a response readout; for water, select rungs such as `M_16S0p` and `M_16S2p` (or `M_S0p`, `M_S2p`) to use them. The baseline models `M_inf`, `M_1`, `M_1p` and `M_16p` have no response readout and ignore them.

The solve's further fields (v0.0.11; defaults keep the behaviour above): `readout.orders: all` solves every order's
output columns (with a ridge), `readout.solve_iterations` takes Gauss-Newton steps for a read-out that is not linear in
its coefficients (the self-consistent response), `readout.ridge_selection: groups` picks the ridge from 1e-12…1e-1 on
held-out groups (each cluster, and the probes by core; chosen at the first step and kept), `readout.far_weight` weights
the training probes in the solve, and `readout.stage: far_first` matches the read-out before Adam on the training
probes beyond r_c of their cores, energies only (it needs `loss.far_labels: interaction`, `lbfgs.freeze_readout: true`
and species read-outs). `lbfgs.freeze_readout: true` keeps the read-out through the polish. `loss.far_labels:
interaction` labels the clusters part's training probes with the probe's interaction energy and its forces (subtraction
groups core and probe, `Structure.sub`) instead of their totals. `model.response_edge_angstrom` gives the read-out its
own band edge (its band field and dipole tensor smeared there; null: the band edge).

`lbfgs.steps` controls subsequent full-data optimization. With the default `readout_only: false`, the GNN, active heads, and response train jointly. Set `readout_only: true` to hold all non-readout parameters fixed in this stage; every selected model must have a response readout. `chunk_size` changes memory usage while preserving the full-data loss. `memory_size` controls the retained curvature history. `learning_rate: null` preserves automatic step scaling with the zoom line search; `max_linesearch_steps` bounds its internal trials, and `scale_init_precond` controls initial inverse-Hessian scaling. These are optimizer iterations, not epochs or line-search trial counts. Zero Adam steps allow an L-BFGS-only run; at least one optimizer step must be requested. Models with a frozen response readout require positive L-BFGS steps.

`loss.energy_weight` and `loss.force_weight` combine scaled energy and force residuals. Set `force_weight: 0.0` for energy-only training. They also determine the readout linear solve's objective. `far_weight` sets per-structure weights for water's `far` and `ion` parts. `contact_energy_weight` (v0.0.13; the clusters part with contact configurations only) weights the contact configurations' energies alone: the energy term is a weighted mean over structures (`Structure.energy_weight` on top of `Structure.weight`), their forces keep their weight. `energy_scale: null` derives the normalization from training energies; positive values supply a manual scale in hartree. Targets are never mean-centered. `verbose` controls progress output. Dataset caches remain valid when only training options change.

`seeds` explicitly selects model initialization/minibatch seeds, independently of dataset seeds. Each selected rung is trained with each seed. The toy supports multiple model seeds too and stores results under `runs`, keeping its original scalar metrics for a single-seed run. Results record the requested configuration under `training` and the effective per-seed options under `training_runs` (water/dimers) or each toy run's `training_options`, including the actual normalization scale, effective batch size, and whether a response solve ran.

Explicit CLI flags override YAML. Existing `--steps`, `--lbfgs`, `--batch`, and `--lbfgs_chunk` work; additional flags are listed by `--help`. For example:

```sh
python scripts/run_experiment.py --config configs/water.yaml --steps 100 --lbfgs 30 --learning_rate 0.001
```

For water/dimers, explicit `--seeds 2` overrides a YAML seed list with `[0, 1]`; for the toy, `--seed 7` overrides it with `[7]`. `--model_seeds 7,11` supplies an explicit list. Combining that list flag with a count/single-seed flag is rejected as ambiguous. Boolean overrides use positive/negative flags such as `--freeze_readout` / `--no-freeze_readout` and `--lbfgs_readout_only` / `--no-lbfgs_readout_only`.

Omitted training fields retain each workflow's previous defaults: water/dimer Adam learning rate 0.003 and force weight 1; water cluster/far/ion batch 12 and chunk 6; water dimer/noble-gas dimer full-batch Adam and chunk 48; toy batch 48, force weight 0, readout trained by Adam, no linear solve, and verbose output. Default step counts remain those of the original scripts (`e3_water.py` without a config: 4 seeds, Adam 1500, L-BFGS 300 — the dimer design; the cluster, far-field and ion runs of the notes used 2 seeds, Adam 1000 and L-BFGS 150 or 300, which `configs/water.yaml` encodes).

## The rungs

| rung    | bands                | sources                | band fields | stands for |
|---------|----------------------|------------------------|-------------|------------|
| `M_inf` | none                 | –                      | –           | the incumbent (cutoff model); interaction energy exactly 0 beyond `r_cut` |
| `M_A`   | analytic pair kernel | scalar `s_i` learned   | –           | learned kernel analytic in `q²` (branch 3 of Theorem 3, `x1-prediction.md`) |
| `M_1`   | Coulomb              | `q_i` learned (+`μ_i` optional) | –  | LES / 4G-type: Coulomb added, no dispersion band |
| `M_6`   | dispersion           | `α_i(iω)` learned      | –           | EFT leading order for neutral fragments (L6a) |
| `M_68`  | dispersion, C₆ + C₈  | `α_i`, `α₂,i` learned  | –           | next order: the `p = 8` band on the quadrupole polarisability (L6b) |
| `M_16`  | Coulomb + dispersion | `q_i`, `α_i` learned   | –           | both bands, sources free |
| `M_16p` | Coulomb + dispersion | pinned                 | –           | same architecture, sources from an independent calculation (the dagger models) |
| `M_S0`  | as `M_16p`           | pinned                 | order 0     | v1.5: `E_1`, `|E_1|²`-type invariants at the atom |
| `M_S2`  | as `M_16p`           | pinned                 | order 2     | v1.5: field, gradient and Hessian tensors at the atom, degree 2 |
| `M_G`   | global pair block    | –                      | –           | the null: `Σ_{i≠j} MLP(s_i, s_j, r_ij)` with no cutoff and no envelope (an MLP in `r`) |

Every energy the model returns is an interaction (atomisation) energy: the model's own isolated-atom
energies are subtracted inside `energy_single`, so non-interacting fragments give exactly zero and the
asymptotic measurements are never contaminated by a constant.  Structures that carry fragments (the
molecules of a cluster, `Structure.frag`) subtract instead the model's own energy of each fragment alone at
its own geometry, `E_int = E(all) − Σ_f E(f)` — the atomic case is one atom per fragment — so that a
learned monomer energy never leaves a constant at infinity either.  The E3 script adds learned-source
variants of the band-field rungs (`M_S0mu`, `M_S2mu`: learned `q_i`, `μ_i` and the read-out) and the
*embedded daggers* (`M_1pemb`, `M_16pemb`): charges, atomic dipoles and `α(iω)` pinned to the monomer's values
*in its cluster*, plus a pinned per-atom self energy (`Structure.pinned["eself"]`, the polarisation work
`½|μ_ind|²/α`), without which a Coulomb band double counts the induction of pinned induced dipoles (the
identity band + self = E_es + E_ind is a test).

Pieces (one module each):

* `e0.py` — PaiNN-style message passing with scalar, vector and traceless rank-2 tensor channels; Bessel
  radial basis with a cosine cutoff; messages are exactly zero beyond the cutoff (no bias in the radial
  weights).
* `heads.py` — site energies (data-derived output scale), charges with an exact neutrality shift taken per
  fragment (every molecule neutral, an ion at its own charge, `Structure.frag_charges`; one shift over the
  structure where no fragments are given), gated dipoles, dipole and quadrupole dynamic polarisabilities at
  K = 8 Gauss–Legendre imaginary frequencies (softplus or one-oscillator), the scalar source of `M_A`.  Each
  source can be *pinned* to values carried by the structure.
* `kernels.py` — the split kernels: `erf(r/l)/r` and its derivatives (p = 1, dipoles), the `p = 6` and
  `p = 8` long parts `[1 − e^{−x}P(x)]/r^p` with their small-`x` series, the Gaussian Laplacian family
  `(−l²∇²)ⁿ e^{−r²/l²}` (exact rational recursion; used column-normalised, since the raw family's
  window Gram matrix has condition number ~10¹⁰) for `M_A`, the Casimir–Polder quadrature.
* `bands.py` — the band energies for open systems (direct pair sums).
* `ewald.py` — the same bands under periodic boundary conditions: the long parts of the p = 1 (charges and
  dipoles), 6 and 8 kernels summed over all images in reciprocal space with the band edge as the Ewald width
  (no real-space sum: the short remainders are E₀'s); tin-foil boundary conditions.  Checked against the
  Madelung constant of NaCl (1e-9), the simple-cubic lattice sums of r⁻⁶ and r⁻⁸ (1e-8), the point-charge
  limit of the dipole terms, and finite-difference forces.  Switched on per rung with `periodic=True`.  The
  band-field tensors of the v1.5 rungs come from the same Ewald potential under periodic boundary conditions
  (own charge removed analytically; checked against explicit image sums, with the depolarisation field of a
  spherical sum accounted for).  `M_A` under periodic boundary conditions is the polynomial in `k²` times the
  Gaussian envelope in reciprocal space (checked against explicit images to 1e-10).  Every rung now runs on
  open clusters and on periodic cells.
* `bandfields.py` — band-field tensors at the atom by nested forward-mode differentiation of the band
  potential (own charge excluded; optionally the near sources excluded by a smooth switch
  `1 − exp(−(r/r_s)¹⁰)`, `Rung.bf_rs`, because `|E_near + E_far|²` contains a term linear in the far field
  that is degenerate with a dipole source), and two read-outs of degree 2: the *pair* read-out (default), a
  Taylor class on the structure — `ε_i = Σ_j Σ_m w_m(r_ij; s_i, s_j) I_m(n̂_ij; E_i, ℓ∇E_i, ℓ²∇∇E_i)` over the
  14 invariants through order 2, higher orders zero-initialised — and the node read-out (`L ≤ 2`, which cannot
  carry the `L = 4` environment tensors of the order-2 operators; kept as `Rung.readout = "node"`).
* `model.py`, `train.py`, `measure.py`, `data.py`, `toys.py` — assembly, training (Adam + optional
  L-BFGS polish on an exact, memory-bounded full-data loss — a rematerialised `lax.map` over padded
  chunks — targets scaled never shifted; since v0.0.21 a read-out matched elsewhere and held, `readout_init`, and the
  forces' rigid-body projection, `force_mode="rigid"`), the Phase 1c / X2 measurements, the dimer truths
  (Tang–Toennies, and the published ab initio Ar₂ / Ne₂ potentials in the Rostock form with their
  provenance check), the windows of `phase2-reference-data.md`, the sealed E2 targets, and the X2-B
  dielectric toy (with its exact Taylor-class ceiling).
* `water.py` — the synthetic polarisable water truth of the E3 rehearsal: rigid gas-phase monomers with
  point charges (μ = 1.855 D), intermolecular Coulomb smeared at 0.5 Å, a self-consistent isotropic
  polarisable site on each O (α = 9.72 a.u.), exponential repulsion and damped C₆, and a sodium-like
  non-polarisable ion (`ION`) for the band-field response test; dimer scans, relaxed random clusters
  (rigid-body Metropolis on the truth), probe and ion configurations for the far-field tests, the exact
  decomposition of an ion's induction, and an extxyz loader for the real data.
* `qaqua.py` — q-AQUA v1 as a truth (E3-Q), through the C interface `external/qaqua/qaqua_capi.f90` of the library
  `external/qaqua/build.sh` builds: interaction energies and forces of water clusters in the harness's atom order
  (q-AQUA minus its 1-body term; the gradient analytic except q-AQUA's own switching and charge derivatives, exact
  to ~1e-7, and the energy carrying ~1e-10 E_h of rounding noise), the LTP2011 charges and dipole of a monomer, the
  many-body decomposition by subset energies (exact for this 4-body-truncated potential), the raw CCSD(T) n-body
  sets of the q-AQUA repository with the near-rigid filter, and the authors' benchmarks (`python sseft/qaqua.py
  --check external/qaqua/build`).  Only numpy and ctypes: it runs without JAX.
* `mbpol.py` — MB-pol through MBX v1.4.0 (E4's truth), through MBX's C entry points (`external/mbx/build.sh`):
  interaction energies and forces of clusters and periodic cells (narrow cells on their smallest replica), the site
  model, the field at points and a uniform external field (`python sseft/mbpol.py --check external/mbx/build/MBX`).
  `water.MBPolTruth` wraps it for the harness and `water.e4_structures` reads E4's frames. Only numpy and ctypes.
* `rigidmd.py` — rigid-water MD for sampling E4's frames: velocity Verlet with SHAKE/RATTLE, the Bussi thermostat,
  and the conserved energy K + E_pot + the thermostat's heat. NumPy only; the forces come from a callable.
* `periodic.py` — the model's channels in a cell (E4): chunked half-space Ewald sums for the site model's band, the
  dispersion bands and the band-field tensors; the response's periodic dipole tensor (explicit or as a matrix-free
  product), its direct and GMRES solves; molecules made whole and grouped by fragment; E₀'s view of the pinned field by
  the nearest image of every molecule.
* `linear.py` — the weighted linear least-squares solve of the band-field read-out's order-0 output layers
  under the training objective (energies, forces, per-structure weights), the rest of the model fixed: the
  read-out is a linear-in-coefficients term inside a non-linear model, and like `M_A`'s analytic family it is
  initialised by its solve and polished by L-BFGS, never trained by Adam (`train.fit` freezes it during the
  Adam stage; the five rules are in `notes/e3r-results.md` §5).

A note on optimisation: the analytic rung `M_A` and the band-field read-out are ill-conditioned linear
problems inside a non-linear model; Adam alone leaves them far from the floor (`M_A` window rmse 3e-5 E_h
after 1500 steps), the L-BFGS polish (`--lbfgs 300`) brings them within reach (3e-8 E_h).  Always polish.

## Scripts

    python scripts/dimer_ladder.py --system Ar2 --truth tt --rungs M_inf,M_6,M_A,M_G --seeds 4 --steps 1500 --lbfgs 300
    python scripts/dimer_ladder.py --system Ne2,Ar2 --truth published --rungs M_6,M_16 --seeds 8 --lbfgs 300
    python scripts/x2b_toy_regression.py --steps 1500 --lbfgs 200
    python scripts/e3_water.py --part dimer --rungs M_inf,M_G,M_A,M_1,M_1mu,M_1p --seeds 4 --steps 1500 --lbfgs 300
    python scripts/e3_water.py --part clusters --rungs M_1p,M_S0p,M_S2p --seeds 2 --steps 1000 --lbfgs 150
    python scripts/e3_water.py --part far --train_far 1 --train_far_cores 8 --rungs M_1p,M_1mu,M_S0mu --seeds 2 --steps 1000 --lbfgs 150
    python scripts/e3_water.py --part ion --rungs M_16p,M_16S0p --l1 0.75 --rs_over_l1 0 --train_far 1 --train_far_cores 8 \
        --test_cores 4 --extra_far 2 --seeds 2 --steps 1000 --lbfgs 300      # E3-R: the band-field response on an ion probe
    python scripts/run_experiment.py --config configs/water_qaqua.yaml --out_dir results/e3q   # E3-Q (after external/qaqua/build.sh)
    python scripts/run_experiment.py --config configs/water_qaqua_pol.yaml --out_dir results/e3qp  # E3-QP (after build_pol.sh)
    python scripts/run_experiment.py --config configs/water_qaqua_pol2.yaml --out_dir results/e3qp2  # E3-QP2
    python scripts/run_experiment.py --config configs/water_qaqua_pol3.yaml --out_dir results/e3qp3  # E3-QP3
    python scripts/run_experiment.py --config configs/water_qaqua_pol4a.yaml --out_dir results/e3qp4a  # E3-QP4, job A
    python scripts/run_experiment.py --config configs/water_qaqua_pol4b.yaml --out_dir results/e3qp4b  # E3-QP4, job B
    python scripts/run_experiment.py --config configs/water_qaqua_pol5.yaml --out_dir results/e3qp5    # E3-QP5
    python scripts/run_experiment.py --config configs/water_qaqua_pol6.yaml --out_dir results/e3qp6    # E3-QP6
    python scripts/run_experiment.py --config configs/water_qaqua_pol7.yaml --out_dir results/e3qp7    # E3-QP7
    python scripts/run_experiment.py --config configs/water_qaqua_pol8.yaml --out_dir results/e3qp8    # E3-QP8
    python scripts/run_experiment.py --config configs/water.yaml --cache results/cache_clusters_v2.pkl \
        --out results/e3r_clusters_yaml.json                                  # E3-R R1, the cluster protocol from YAML
    sh scripts/run_e1_k16.sh      # the K = 16 batch of E1 / E2 (GPU-sized)

`dimer_ladder.py` trains an ensemble of each rung on the Phase 2 window (40 log-uniform nodes on
`[R₋, 1.8 R₋]`, label noise `σ = 1e-9 E_h`) and prints the Phase 1c table on the evaluation grid out to
500 Å: ensemble mean, relative error, spread `W`, `W/|f*|`, local exponent `q`, and the plateau slope of
`log(W/|f*|)` on [30, 300] Å (branch 2 predicts 0).  With `--truth published` the truths are the ab initio
potentials; with several systems one model is trained on the union, and for the dispersion rungs the
learned free-atom `α(iω)` and the Casimir–Polder `C₆` of every pair of species — including the mixed pair
the model never saw — are compared with the sealed targets (E2).  `x2b_toy_regression.py` trains the
band-field path (orders 0 and 2) on the X2-B toy of `x2-protocol.md` §3 (truth T3, `a/l₁ = 1/4`).
`e3_water.py` is the E3 protocol — the fixed-orientation dimer ladder (p⋆ = 3, learned monomer dipole),
the clusters (n = 3–5 train, hexamers held out, non-additive energy against the model's own dimers) and
the far-field induction test (a probe monomer at 6–10 Å from a relaxed trimer; the reading is the error as
a share of the induction) — run here on the synthetic truth and, with `sseft.water.read_extxyz`, on the
CCSD(T) data when they exist.  Every part saves its json after each rung.

## What v0 reproduces

* Forces of every rung agree with four-point finite differences to the float64 floor (`tests/`), the
  Coulomb band with learned/pinned charges and dipoles reduces to the closed-form two-body energy and to the
  classical multipole limit, the dispersion band to `−C₆ f₆(R)` and to London's formula, and energies are
  invariant (forces covariant) under rigid motions for the vector- and tensor-channel rungs.
* Ar₂, Tang–Toennies truth, window [5.15, 9.26] Å, `r_cut = 6` Å, 4 seeds (`scripts/dimer_ladder.py`):
  `M_inf` has relative error exactly 1 beyond the cutoff (branch 3); `M_6` has local exponent `q = 6.00`
  at every evaluation point with a flat relative spread `W/|f*| ≈ 1.2e-3` (the branch-2 plateau) and a
  16–25 % relative error from the `C₈, C₁₀` truncation (learned `C₆ = 80.4` vs 64.3 `E_h a₀⁶`, the L6a
  bias of the proof document); `M_A(ℓ = 4 Å, N = 4)` shows the three regimes of `x1-prediction.md` — a
  burst beyond `R₊` with negative `q`, `q` rising through 6 near `ℓ√(N+3)` and then growing linearly in
  `R′²` with the slope `2/ℓ²` (measured 0.132 Å⁻² against 0.125), the mean's relative error settling at 1
  and the spread collapsing to the float64 floor by 30 Å.  A `C₈` channel (quadrupole polarisability) is
  the L6b item of the build plan.
* E1 / E2 on the published Ar₂ and Ne₂ potentials (every branch assignment as pre-registered; the unseen
  Ne–Ar C₆ from the learned α(iω); the C₆ bias computed under the training objective), the L6b rung M_68,
  and the E3 rehearsal on the synthetic water truth — the dimer ladder with p⋆ = 3 and the learned monomer
  dipole (1.861 ± 0.003 D against 1.855 once the identifying nodes are defined by the smallest intermolecular
  pair), the clusters, and the far-field induction test with eight pre-registered runs, ending with the
  embedded dagger `M_16pemb` reproducing the dimer tail to 6e-8 at 20 Å, the far field to the mutual response
  (5 % at 10 Å) and, at a band edge of 0.75 Å, the hexamers' non-additive energy to 4–9 %: `RESULTS.md`, with
  the pre-registration and result notes in `notes/`.
* E3-R, the band-field response tested explicitly (`notes/e3r-*.md`): with permanent sources, the own fragment
  excluded from the band-field input and the band edge at 0.75 Å, the order-0 read-out carries the first-order
  induction — the hexamers' non-additive error from 90–106 % to 15–51 %, an ion's induction at 6–12 Å from
  87–95 % to 32–34 %, and the response coefficient of an isolated monomer read at 1.05 and 1.00 of α — once
  the training set holds configurations with the source beyond r_c of every atom and the read-out is trained
  by its linear solve rather than by Adam.
* The X2-B toy and the numbers behind the lines above: `RESULTS.md`.

## Layout

    sseft/        the package
    scripts/      the experiments (each prints its table and writes a json)
    tests/        pytest (fast; the ladder and the toy are scripts)
    notes/        the pre-registration and result notes of the experiments run from this repository
    configs/      the YAML configurations (configs/water_qaqua.yaml: E3-Q; configs/water_qaqua_pol.yaml: E3-QP;
                  configs/water_qaqua_pol2.yaml: E3-QP2; configs/water_qaqua_pol3.yaml: E3-QP3;
                  configs/water_qaqua_pol4a.yaml, pol4b.yaml: E3-QP4's two jobs; configs/water_qaqua_pol5.yaml: E3-QP5;
                  configs/water_qaqua_pol6.yaml: E3-QP6; configs/water_qaqua_pol7.yaml: E3-QP7;
                  configs/water_qaqua_pol8.yaml: E3-QP8)
    external/     the q-AQUA and q-AQUA-pol build scripts and their C interfaces (the builds, external/qaqua/build*/, are not committed)
    scratch/      one-off computations quoted in the notes (not part of the package)
    results/      the logs and jsons of every run quoted in RESULTS.md
    RESULTS.md    running log of the regression numbers per commit

The design, the predictions and the measurement protocols live in the project notes
(`multiscale-eft-proposal.md`, `phase-d-build-plan.md`, `x1-prediction.md`, `x2-protocol.md`,
`phase1c-pmin-measurement.md`); this repository is the executable part.

License: Apache 2.0 (see `LICENSE`).
