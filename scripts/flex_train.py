"""
flex_train.py -- Phase B's first training (18 Dec 2026; notes/phase-b-flex.md section 8): our flexible model and the
MACE family on the flexible labels. Exploratory: training data only.

    python scripts/flex_train.py data                    # the sets' counts and labels' checks (NumPy and JAX, CPU)
    python scripts/flex_train.py train --seed 0          # ours (GPU): run_flex_train.sh
    python scripts/flex_train.py score --seed 0          # ours on the validation tenth, and the rigid base beside
    python scripts/flex_train.py export-mace             # data/e4/flex/flex_{train,valid}.extxyz for run_flex_mace.sh
    python scripts/flex_train.py report                  # ours against the MACE family (their lc_score.py scores)

Ours. The recipe that passed T5' (configs/e4_a3_bulk.yaml's adam30kew1w3, ours_born: A3's pins and rung, the read-out
refitted on WP5's Born charges and held, E_0 trained under it), made flexible (sseft.flexible): every water's H1, H2
and M charges the revPBE0 surfaces' at its own geometry, the charge flux in the forces, E_0 intermolecular, E1 the
surface's. It starts from that run's seed-0 parameters (Vadic, 18 Dec: the warm start) and trains E_0 on the flexible
clusters and cells, every atomic force, the read-out held: what the field does is unchanged (E_0 never sees it), so
T5''s 0.031 carries over at the rigid geometry. Not yet in it: alpha's dependence on the geometry (the read-out's
order-zero alpha stays the species'), and a read-out matched on flexible probes.

The labels, what sseft.flexible trains on (hartree, bohr), with A2a's D3 added (two-body, zero damping):
  clusters  E_int = E - sum_m [E1(m) + e0], F_int = F + grad sum_m E1(m) (flex_data.py assemble: PySCF at A1's
            settings, e0 from the same backend's monomer), plus the intermolecular D3 (flex_data.py d3)
  cells     VASP's E and F at A1's settings, made the same way: e0 = E_mono(VASP, the rigid E4 monomer) - E1(that
            geometry), so E1's shape is PySCF's fit and its zero VASP's (flexible_labels' monomer=; the shape is
            checked by run_flex_vasp_check.sh), plus the periodic intermolecular D3
The validation tenth (every tenth structure of each set, flex_data.py cut) is held out of every model's training.

The MACE family (run_flex_mace.sh) trains on the same structures as totals: E_int + D3 + sum_m E1(m) (relative to the
monomer at the fit's minimum, E0s zero) and the total forces, with the dipoles (clusters: PySCF's; cells: VASP's Berry
phase on its branch, e4_a1.cell_dipoles). The scores compare totals, where sum E1 cancels, so ours and theirs read the
same numbers (baselines/mace/lc_score.py's measures: e4_a3_bulk.metrics).
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

CONFIG = "configs/flex_train.yaml"
BOHR = 0.529177210903
EV_PER_HARTREE = 27.211386245988
EV_A_PER_HARTREE_BOHR = EV_PER_HARTREE / BOHR


def load_config(path=CONFIG):
    import yaml
    return yaml.safe_load(open(path))


# -------------------------------------------------------------------------------------------------------- data
def surfaces(cfg):
    """the monomer surfaces; with the config's model.alpha_geometry (configs/flex_train_alpha.yaml, v0.0.55) every
    water's polarisability follows the surface's alpha (sseft.flexible.with_alpha_geometry)."""
    from sseft.monomer import MonomerSurfaces
    S = MonomerSurfaces.load(cfg["data"]["fit"])
    if (cfg.get("model") or {}).get("alpha_geometry"):
        from sseft.flexible import with_alpha_geometry
        S = with_alpha_geometry(S)
    cf = (cfg.get("model") or {}).get("charge_flux")
    if cf:                                        # v0.0.56: the H-bond charge flux, its gamma from flex_born.py
        from sseft.flexible import with_charge_flux
        g = json.load(open(cf)) if isinstance(cf, str) else cf
        S = with_charge_flux(S, g["gamma"], g.get("on_A", 5.0), g.get("off_A", 6.0))
    return S


def cell_surfaces(cfg, S):
    """the surfaces whose E1 the VASP cells' labels take off: with data.vasp_e1_delta (flex_monomer.py vasp-fit,
    v0.0.56), E1 in VASP's shape -- the PySCF fit plus VASP's difference, zero at the rigid monomer, so a cell's total is
    unchanged and its interaction labels lose the two codes' monomer mismatch; else the fit's own."""
    path = (cfg.get("data") or {}).get("vasp_e1_delta")
    return S.with_energy_delta(json.load(open(path))) if path else S


def e1_gradient(S):
    """jit(grad of sum_m E1(m)) on (n, 3, 3) bohr."""
    import jax
    import jax.numpy as jnp
    return jax.jit(jax.grad(lambda x: jnp.sum(S.energy(x))))


def cluster_labels(cfg):
    """{positions [A] list, energy [hartree], forces [hartree/bohr] list, dipole [e A] (C, 3), valid, set, index}: the
    labelled clusters' interaction labels with the D3 variant added."""
    L = np.load(cfg["data"]["labels"], allow_pickle=False)
    D = np.load(cfg["data"]["d3"], allow_pickle=False)
    v = cfg["data"]["d3_variant"]
    off, doff = np.asarray(L["offsets"]), np.asarray(D["cluster_offsets"])
    idx = np.asarray(L["index"], int)
    P, F = [], []
    for j, i in enumerate(idx):
        p = np.asarray(L["positions_bohr"][off[j]:off[j + 1]], float)
        f = np.asarray(L["forces_int"][off[j]:off[j + 1]], float)
        fd = np.asarray(D[f"cluster_{v}_forces"][doff[i]:doff[i + 1]], float)
        if fd.shape != f.shape:
            raise SystemExit(f"cluster {i}: D3's forces {fd.shape} against the labels' {f.shape}: d3.npz is not of "
                             "this clusters.npz")
        P.append(p * BOHR)
        F.append(f + fd)
    E = np.asarray(L["energy_int"], float) + np.asarray(D[f"cluster_{v}_energy"], float)[idx]
    return {"positions": P, "energy": E, "forces": F, "dipole": np.asarray(L["dipole"], float) * BOHR,
            "valid": np.asarray(L["valid"], bool), "set": np.asarray(L["set"]).astype(str), "index": idx}


def cell_labels(cfg, S):
    """{positions [A] (X, 3n, 3), cell [A], energy [hartree], forces [hartree/bohr], valid, index, dipole_ion,
    dipole_elc}: VASP's parsed cells made the flexible model's interaction labels (flexible_labels with VASP's monomer
    zero) with the D3 variant added."""
    import e4_a1 as A1
    from sseft.flexible import flexible_labels, whole_molecules
    from sseft.mbpol import monomer_ang
    idx = sorted(int(os.path.basename(f)[5:-4]) for f in glob.glob(os.path.join(cfg["data"]["cells_dir"], "cell_*.npz")))
    if not idx:
        raise SystemExit(f"no parsed cells in {cfg['data']['cells_dir']} (flex_data.py cell-parse)")
    C = [np.load(os.path.join(cfg["data"]["cells_dir"], f"cell_{k}.npz"), allow_pickle=False) for k in idx]
    D = np.load(cfg["data"]["d3"], allow_pickle=False)
    v = cfg["data"]["d3_variant"]
    cell = np.asarray(C[0]["cell"], float)
    P = np.stack([np.asarray(c["positions"], float) for c in C])
    E_tot = np.array([float(c["energy_eV"]) for c in C]) / EV_PER_HARTREE
    F_tot = np.stack([np.asarray(c["forces_eV_A"], float) for c in C]) / EV_A_PER_HARTREE_BOHR
    E_m = A1.monomer_energy(cfg["data"]["vasp_monomer"]) / EV_PER_HARTREE
    S = cell_surfaces(cfg, S)                     # VASP's E1 shape where the config gives it (v0.0.56)
    E_int = flexible_labels(E_tot, P / BOHR, S, cells=[cell / BOHR] * len(P), monomer=(E_m, monomer_ang() / BOHR))
    g = e1_gradient(S)
    F_int = np.stack([f + np.asarray(g(whole_molecules(p / BOHR, cell / BOHR))).reshape(-1, 3)
                      for f, p in zip(F_tot, P)])
    return {"positions": P, "cell": cell, "energy": E_int + np.asarray(D[f"cell_{v}_energy"], float)[idx],
            "forces": F_int + np.asarray(D[f"cell_{v}_forces"], float)[idx],
            "valid": np.array([bool(c["valid"]) for c in C]), "index": np.array(idx),
            "dipole_ion": np.stack([np.asarray(c["dipole_ion_eA"], float) for c in C]),
            "dipole_elc": np.stack([np.asarray(c["dipole_elc_eA"], float) for c in C]),
            "E_monomer_vasp_hartree": E_m}


def structures(Cl, X, which, d3pins, K, om, S):
    """(clusters, cells) of a split as harness Structures with the flexible site model and D3's pins."""
    from sseft import water as W
    from sseft.flexible import pin_flexible_site_model
    pick_c = np.flatnonzero(~Cl["valid"] if which == "train" else Cl["valid"])
    cl = [W.water_structure(Cl["positions"][k], energy=float(Cl["energy"][k]), forces=np.asarray(Cl["forces"][k]),
                            pinned_q=False, info={"index": int(Cl["index"][k]), "kind": "cluster"}) for k in pick_c]
    ce = []
    for k in np.flatnonzero(~X["valid"] if which == "train" else X["valid"]):
        st = W.water_structure(X["positions"][k], energy=float(X["energy"][k]), forces=X["forces"][k], pinned_q=False,
                               info={"cell": int(X["index"][k]), "kind": "cell"})
        st.cell, st.pbc = W.ang_to_bohr(X["cell"]), True
        ce.append(st)
    pin_flexible_site_model(cl + ce, S, K, om)
    W.pin_d3_dispersion(cl + ce, d3pins, K, om)
    return cl, ce


def start_params(cfg, base_params, seed):
    """(the training's starting parameters, their record): the base run's (the warm start), or a trained arm's where
    the config gives `warm_start` (a path with {seed}), with the held read-out replaced by `model.readout` where given
    (flex_born.py born-step's read-out).  21 Dec, configs/flex_train_v3.yaml."""
    import hashlib
    import jax
    p, rec = base_params, {"from": "base"}
    ws = cfg.get("warm_start")
    if ws:
        path = ws.format(seed=seed)
        with open(path, "rb") as fh:
            p = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(fh))
        rec = {"from": path, "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}
    ro = (cfg.get("model") or {}).get("readout")
    if ro:
        with open(ro, "rb") as fh:
            new = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(fh))
        if jax.tree_util.tree_structure(new) != jax.tree_util.tree_structure(p["readout"]):
            raise SystemExit(f"{ro}: not a read-out of this model")
        p = {**p, "readout": new}
        rec["readout"] = {"from": ro, "sha256": hashlib.sha256(open(ro, "rb").read()).hexdigest()}
    return p, rec


def base_run(cfg):
    """(the base variant's cfg, j18, a3, setup, params, record): the rigid recipe's trained run."""
    import e4_a3_bulk as B
    b = cfg["base"]
    return B.load_run(b["variant"], b["arm"], int(b["seed"]))


def setup_all(cfg, verbose=True):
    """everything a run or a score needs: the base run, the surfaces, the flexible structures of both splits, the
    rungs (open, and in the flexible cells' box)."""
    import e4_water as E4
    S = surfaces(cfg)
    bcfg, j18, a3, setup, params, rec = base_run(cfg)
    K, om = int(bcfg["model"]["K"]), float(bcfg["model"]["omega0"])
    d3pins = json.load(open(a3["pins"]))["d3"]
    Cl, X = cluster_labels(cfg), cell_labels(cfg, S)
    if not setup["rung_open"].msites:
        raise SystemExit("the base rung has no site model: the flexible charges enter through it")
    rung_open = setup["rung_open"]
    rung_cell = E4.in_cell(setup["rung_cell"], X["cell"] / BOHR)
    tr = structures(Cl, X, "train", d3pins, K, om, S)
    va = structures(Cl, X, "valid", d3pins, K, om, S)
    if verbose:
        print(f"flexible data: {len(tr[0])} + {len(va[0])} clusters, {len(tr[1])} + {len(va[1])} cells (training + "
              f"validation); base {cfg['base']}", flush=True)
    return {"S": S, "base": (bcfg, j18, a3, setup, params, rec), "rung_open": rung_open, "rung_cell": rung_cell,
            "train": tr, "valid": va, "clusters": Cl, "cells": X}


def run_data(a):
    """the sets' counts and a check of the labels: every structure's E_int per molecule and the force sizes, and the
    rigid base's energies on a few cells against the labels (the warm start's starting error)."""
    cfg = load_config(a.config)
    S = surfaces(cfg)
    Cl, X = cluster_labels(cfg), cell_labels(cfg, S)
    kcal = 627.5094740631
    n_c = np.array([len(p) // 3 for p in Cl["positions"]])
    rep = {"clusters": {"n": len(n_c), "valid": int(Cl["valid"].sum()),
                        "by_set": {s: int((Cl["set"] == s).sum()) for s in sorted(set(Cl["set"]))},
                        "E_int_per_mol_kcal": [float(np.min(Cl["energy"] / n_c * kcal)),
                                               float(np.max(Cl["energy"] / n_c * kcal))],
                        "force_rms_kcal_A": float(np.sqrt(np.mean(np.concatenate(Cl["forces"]) ** 2)) * kcal / BOHR)},
           "cells": {"n": len(X["energy"]), "valid": int(X["valid"].sum()),
                     "E_int_per_mol_kcal": [float(x) for x in np.percentile(X["energy"] / 64 * kcal, [0, 50, 100])],
                     "force_rms_kcal_A": float(np.sqrt(np.mean(X["forces"] ** 2)) * kcal / BOHR),
                     "E_monomer_vasp_hartree": X["E_monomer_vasp_hartree"]}}
    print(json.dumps(rep, indent=1))


# ---------------------------------------------------------------------------------------------------- training
def run_train(a):
    # 19 Dec (memory; notes/phaseb-registration.md's addendum): XLA's autotuner off and JAX's cap on a 3090 at 95 %
    # (about 22.4 GiB, not the default 75 %), both before JAX's backend starts
    import e4_job17 as J17
    J17.no_gpu_autotune()
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")
    import jax
    import sseft
    import e4_a3_train as TR
    import e4_a3_bulk as B
    from sseft import train as T
    cfg = load_config(a.config)
    out = cfg["out"]
    stem = os.path.join(out, f"ours_seed{a.seed}")
    if os.path.exists(stem + ".json"):
        print(f"seed {a.seed}: trained already ({stem}.json)")
        return
    os.makedirs(out, exist_ok=True)
    su = setup_all(cfg)
    bcfg, j18, a3, setup, params0, rec0 = su["base"]
    params0, start = start_params(cfg, params0, a.seed)          # 21 Dec: v3's warm start and Born read-out
    # 19 Dec (memory): the clusters in two groups, 2-6 molecules (<= 18 atoms) and 12-16, so the small ones
    # pad to 18 atoms, not 48.  fit_mixed adds every group's sums and counts before the means and scales Adam's draws
    # by N/B, so the objective is the same; Adam draws 24 + 8 clusters a step (32, as before) and 3 cells.  L-BFGS's
    # chunks 128 (small), 16 (large), 3 (cells): measured 5.5, 10.5 and 2.1 GiB (job 11512946), 41.5 GiB before.
    cl = su["train"][0]
    small, large = [s for s in cl if s.n_atoms <= 18], [s for s in cl if s.n_atoms > 18]
    groups = [(su["rung_open"], small), (su["rung_open"], large), (su["rung_cell"], su["train"][1])]
    setup = {**setup, "readout": params0["readout"], "scale": T.energy_scale(su["train"][0] + su["train"][1])}
    kw = TR.fit_kwargs(bcfg, a3, setup, a.seed)
    tr = cfg["training"]
    f_cl, f_cell = tr["loss"]["forces"]
    kw.update(steps=int(tr["adam"]["steps"]), lr=float(tr["adam"]["learning_rate"]),
              w_energy=float(tr["loss"]["energy_weight"]), w_force=float(tr["loss"]["force_weight"]),
              force_mode=[f_cl, f_cl, f_cell], surfaces=su["S"], params_init=params0,
              batch_sizes=[24, 8, int(kw["batch_sizes"][1])],
              lbfgs_chunks=[int(kw["lbfgs_chunks"][0]), 16, int(kw["lbfgs_chunks"][1])])
    if tr.get("lbfgs_max_hours"):
        kw["lbfgs_max_seconds"] = 3600.0 * float(tr["lbfgs_max_hours"])
    if a.smoke:                                   # the production sizes: only the step counts change
        kw.update(steps=a.smoke, lbfgs_steps=1)
    print(f"groups: {len(small)} small + {len(large)} large clusters, {len(su['train'][1])} cells; batches "
          f"{kw['batch_sizes']}, L-BFGS chunks {kw['lbfgs_chunks']}, forces {kw['force_mode']}", flush=True)
    t0 = time.time()
    # 19 Dec (host memory): Adam's end is saved (stem.adam.pkl) and FLEX_STAGE=adam stops there; a run that finds it
    # skips Adam (steps=0 from the saved parameters: fit_mixed's L-BFGS starts from them with a fresh state, as it
    # would in one run), so L-BFGS runs in a process and a job of its own, with more host memory (11516051_1 and _2 ran
    # out of 18G in L-BFGS's second step).  The same training.
    adam_pkl, adam = stem + ".adam.pkl", None
    if not a.smoke and os.path.exists(adam_pkl):
        with open(adam_pkl, "rb") as fh:
            adam = pickle.load(fh)
        print(f"seed {a.seed}: Adam's end from {adam_pkl} ({adam['seconds']:.0f} s): L-BFGS only", flush=True)
    elif not a.smoke:
        params, info = T.fit_mixed(groups, **{**kw, "lbfgs_steps": 0})
        adam = {"params": jax.tree_util.tree_map(np.asarray, params), "history": info["history"],
                "options": info["training_options"], "seconds": time.time() - t0}
        with open(adam_pkl + ".tmp", "wb") as fh:
            pickle.dump(adam, fh)
        os.replace(adam_pkl + ".tmp", adam_pkl)
        print(f"seed {a.seed}: Adam done, {adam_pkl}", flush=True)
        if os.environ.get("FLEX_STAGE") == "adam":
            return
    if adam is not None:
        kw.update(steps=0, params_init=adam["params"])
    params, info = T.fit_mixed(groups, **kw)
    if adam is not None:
        info = {**info, "history": adam["history"],
                "training_options": {**info["training_options"], "steps": adam["options"]["steps"],
                                     "adam_options": adam["options"], "adam_seconds": adam["seconds"],
                                     "stages": "Adam and L-BFGS in separate processes (19 Dec, host memory)"}}
        t0 -= adam["seconds"]
    with open(stem + ".params.pkl.tmp", "wb") as fh:
        pickle.dump(jax.tree_util.tree_map(np.asarray, params), fh)
    os.replace(stem + ".params.pkl.tmp", stem + ".params.pkl")
    held = all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in
               zip(jax.tree_util.tree_leaves(params["readout"]), jax.tree_util.tree_leaves(params0["readout"])))
    rec = {"exploratory": True, "phase": "B", "seed": int(a.seed), "base": cfg["base"], "base_record": rec0["written"],
           "sseft": sseft.__version__, **TR.device_record(), "rung_open": repr(su["rung_open"]),
           "rung_cell": repr(su["rung_cell"]), "n_params": B.n_params(params), "readout_held": bool(held),
           "alpha_geometry": bool(getattr(su["S"], "alpha_geometry", False)), "start": start,
           "charge_flux": getattr(su["S"], "charge_flux", None),
           "local_fix": "19 Dec memory fix: clusters split at 18 atoms (memory), batches 24+8+3, L-BFGS chunks "
                        "128/16/3, autotune off, JAX memory fraction 0.95; Adam saved and L-BFGS in its own process (host memory)",
           "data": {"clusters_train": len(su["train"][0]), "cells_train": len(su["train"][1]),
                    "clusters_valid": len(su["valid"][0]), "cells_valid": len(su["valid"][1]),
                    "fit": cfg["data"]["fit"], "d3": cfg["data"]["d3_variant"]},
           "training": {"time": time.time() - t0, "history": info["history"], "options": info["training_options"]},
           "smoke": bool(a.smoke), "written": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(rec, open(stem + ".json.tmp", "w"), indent=1, default=str)
    os.replace(stem + ".json.tmp", stem + ".json")
    o = info["training_options"]
    print(f"seed {a.seed}: {rec['n_params']} parameters, {time.time() - t0:.0f} s; L-BFGS {o.get('lbfgs_steps_done')} "
          f"steps ({o.get('lbfgs_stopped')}); read-out held: {held}; {stem}.json", flush=True)


# ----------------------------------------------------------------------------------------------------- scoring
def predict_flexible(params, rung, sts, S, chunk=8):
    """energies (hartree) and forces (hartree/bohr) of the flexible model's interaction, grouped by atom count."""
    import jax
    from sseft import flexible as FX
    from sseft.structure import pad_batch
    f = jax.jit(lambda p, b: FX.energy_forces(p, rung, b, S))
    E, F = np.zeros(len(sts)), [None] * len(sts)
    groups = {}
    for i, s in enumerate(sts):
        groups.setdefault(s.n_atoms, []).append(i)
    for idx in groups.values():
        size = min(chunk, len(idx))
        for i0 in range(0, len(idx), size):
            sel = idx[i0:i0 + size]
            batch = [sts[i] for i in sel]
            batch += [batch[0]] * (size - len(batch))
            e, fr = f(params, pad_batch(batch, n_freq=rung.K))
            e, fr = np.asarray(e), np.asarray(fr)
            for j, i in enumerate(sel):
                E[i], F[i] = e[j], fr[j, :sts[i].n_atoms]
    return E, F


def score_sets(params, su, which="valid"):
    """{clusters, cells}: e4_a3_bulk.metrics of the flexible model on a split (positions A for the rigid terms)."""
    import e4_a3_bulk as B
    out = {}
    for kind, sts, rung in (("clusters", su[which][0], su["rung_open"]), ("cells", su[which][1], su["rung_cell"])):
        if not sts:
            continue
        E, F = predict_flexible(params, rung, sts, su["S"])
        P = [np.asarray(s.positions) * BOHR for s in sts]
        cell = None if kind == "clusters" else su["cells"]["cell"]
        out[kind] = B.metrics(E, F, [s.energy for s in sts], [s.forces for s in sts], P,
                              [s.n_atoms // 3 for s in sts], cell)
    return out


def run_score(a):
    """ours (seed) on the validation tenth; beside it the rigid base's parameters through the same flexible model
    (the warm start, before training: what the flexible data's training bought)."""
    import e4_job17 as J17
    J17.no_gpu_autotune()                         # 19 Dec: outputs unchanged, compiles faster
    import jax
    cfg = load_config(a.config)
    out = os.path.join(cfg["out"], "scores")
    os.makedirs(out, exist_ok=True)
    su = setup_all(cfg)
    rec = {"exploratory": True, "base": cfg["base"], "written": time.strftime("%Y-%m-%d %H:%M"), "splits": {}}
    dest = os.path.join(out, f"ours_seed{a.seed}.json")
    with open(os.path.join(cfg["out"], f"ours_seed{a.seed}.params.pkl"), "rb") as fh:
        params = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(fh))
    rec["splits"]["valid"] = score_sets(params, su)
    base = os.path.join(out, "warm_start.json")
    if not os.path.exists(base):
        json.dump({"exploratory": True, "base": cfg["base"], "splits": {"valid": score_sets(su["base"][4], su)},
                   "note": "the rigid recipe's parameters on the flexible model, before the flexible training"},
                  open(base, "w"), indent=1)
    json.dump(rec, open(dest, "w"), indent=1)
    for kind, m in rec["splits"]["valid"].items():
        print(f"seed {a.seed} {kind}: energy {m['energy_rmse_per_mol']:.3f} kcal/mol/molecule, atomic force "
              f"{m['atomic_force_rmse']:.3f}, net force {m['net_force_rmse']:.3f} ({m['net_force_rel']:.1%}), torque "
              f"{m['torque_rmse']:.3f} ({m['torque_rel']:.1%})")
    print(dest)


# -------------------------------------------------------------------------------------------- the MACE family
def mace_frames(cfg, which):
    """[(positions A, energy eV, forces eV/A, dipole e A, cell A or None, tags)] of a split, as totals: the interaction
    labels plus each molecule's E1 (relative to the fit's minimum) and its forces."""
    import e4_a1 as A1
    from sseft.flexible import whole_molecules
    S = surfaces(cfg)
    g = e1_gradient(S)
    Cl, X = cluster_labels(cfg), cell_labels(cfg, S)
    out = []
    pick = ~Cl["valid"] if which == "train" else Cl["valid"]
    for k in np.flatnonzero(pick):
        p = np.asarray(Cl["positions"][k], float)
        mol = whole_molecules(p / BOHR)
        e1 = float(np.sum(np.asarray(S.energy(mol))))
        F = np.asarray(Cl["forces"][k]) - np.asarray(g(mol)).reshape(-1, 3)
        out.append((p, (Cl["energy"][k] + e1) * EV_PER_HARTREE, F * EV_A_PER_HARTREE_BOHR, Cl["dipole"][k], None,
                    {"n_mol": len(p) // 3, "kind": "cluster", "index": int(Cl["index"][k]), "set": Cl["set"][k]}))
    pins = json.load(open("results/e4_a1/pins.json"))["fit"]
    D, s, worst, _ = A1.cell_dipoles(X["positions"], X["cell"], X["dipole_ion"], X["dipole_elc"], pins["q_H"],
                                     pins["q_M"], pins["gamma"])
    if worst > A1.WP7["dipole_frac"]:
        raise SystemExit(f"a cell dipole sits {worst:.2f} lattice lengths from its model: its branch is not clear")
    pick = ~X["valid"] if which == "train" else X["valid"]
    Sc = cell_surfaces(cfg, S)
    gc = e1_gradient(Sc)
    for k in np.flatnonzero(pick):
        mol = whole_molecules(X["positions"][k] / BOHR, X["cell"] / BOHR)
        e1 = float(np.sum(np.asarray(Sc.energy(mol))))
        F = X["forces"][k] - np.asarray(gc(mol)).reshape(-1, 3)
        out.append((X["positions"][k], (X["energy"][k] + e1) * EV_PER_HARTREE, F * EV_A_PER_HARTREE_BOHR, D[k],
                    X["cell"], {"n_mol": 64, "kind": "cell", "cell_index": int(X["index"][k])}))
    return out, {"dipole_s": s, "dipole_worst": worst}


def run_export_mace(a):
    import e4_a3_train as TR
    cfg = load_config(a.config)
    d = cfg["data"]["mace_dir"]
    os.makedirs(d, exist_ok=True)
    rec = {"written": time.strftime("%Y-%m-%d %H:%M"), "d3": cfg["data"]["d3_variant"], "fit": cfg["data"]["fit"]}
    for which in ("train", "valid"):
        path = os.path.join(d, f"flex_{which}.extxyz")
        if os.path.exists(path) and not a.replace:
            raise SystemExit(f"{path} exists; --replace to write it again")
        fr, dip = mace_frames(cfg, which)
        TR.write_xyz(path, fr)
        rec[which] = {"path": path, "frames": len(fr), "clusters": sum(t[5]["kind"] == "cluster" for t in fr),
                      "cells": sum(t[5]["kind"] == "cell" for t in fr), **dip}
    json.dump(rec, open(os.path.join(d, "flex_extxyz.json"), "w"), indent=1)
    print("; ".join(f"{w}: {rec[w]['frames']} frames ({rec[w]['clusters']} clusters, {rec[w]['cells']} cells)"
                    for w in ("train", "valid")))


def run_report(a):
    """ours against the MACE family on the validation tenth: every score in results/flex_train/scores."""
    cfg = load_config(a.config)
    rows = []
    for f in sorted(glob.glob(os.path.join(cfg["out"], "scores", "*.json"))):
        r = json.load(open(f))
        v = r["splits"]["valid"]
        tag = os.path.basename(f)[:-5]
        for kind in ("clusters", "cells"):
            if kind in v:
                m = v[kind]
                rows.append(f"{tag:22s} {kind:8s} E {m['energy_rmse_per_mol']:.3f}  F {m['atomic_force_rmse']:.3f}  "
                            f"net {m['net_force_rmse']:.3f} ({m['net_force_rel']:.1%})  torque {m['torque_rmse']:.3f} "
                            f"({m['torque_rel']:.1%})")
    print("validation tenth, kcal/mol per molecule and kcal/mol/A (totals: sum E1 cancels)\n" + "\n".join(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--smoke", type=int, default=0, help="this many Adam steps and one L-BFGS step (a check)")
    s = sub.add_parser("score")
    s.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("export-mace")
    e.add_argument("--replace", action="store_true")
    sub.add_parser("report")
    a = ap.parse_args()
    os.chdir(REPO)
    {"data": run_data, "train": run_train, "score": run_score, "export-mace": run_export_mace,
     "report": run_report}[a.cmd](a)


if __name__ == "__main__":
    main()
