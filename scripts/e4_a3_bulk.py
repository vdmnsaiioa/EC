"""
e4_a3_bulk.py -- exploratory (15 Dec 2026, after A3's reading; notes/e4-a3-bulk-diagnosis.md): why our arms' bulk
rigid-body forces are about 5x the MACE family's (T3b, read beside: molecular torques 0.43 kcal/mol for the calibrated
arm, 0.37 for the dagger, 0.08-0.09 for MACE, MACE-LES and PolarMACE).

    python scripts/e4_a3_bulk.py score --variant a3 --arm dagger --seed 0       # a registered A3 run (no training)
    python scripts/e4_a3_bulk.py train --variant f128 --arm dagger --seed 0     # a variant's run, then its score
    python scripts/e4_a3_bulk.py score --variant f128 --arm dagger --seed 0
    python scripts/e4_a3_bulk.py report                                         # every score, and the rules' readings
    python scripts/e4_a3_bulk.py variants                                       # the variants and their overrides

The recipe (16 Dec; notes/e4-a3-bulk-diagnosis.md section 7): an arm whose spec has `born` (configs/e4_a3_bulk.yaml's
arms: ours_born) has its read-out matched on the far probes and calibrated on the calibration clusters, as the
calibrated arm's, then refitted with VASP's Born charges on A1's WP5 cells beside that matching objective
(scripts/e4_a3_born_fit.py's objective and functions), and E_0 is trained under it, held:

    python scripts/e4_a3_bulk.py born  --variant same --arm ours_born               # the read-out (once a variant)
    python scripts/e4_a3_bulk.py train --variant same --arm ours_born --seed 0      # E_0 under it
    python scripts/e4_a3_bulk.py score --variant same --arm ours_born --seed 0

The Born step needs no E_0: a field's forces F(E) - F(0) do not depend on it (E_0 never sees the external field), so
it runs on E_0 at its initialisation (tests/test_e4_a3_bulk.py checks that). Its 15 training cells and 5 held-out
cells are e4_a3_born_fit's split. The score adds, for every arm, the field's torques on the 20 WP5 cells against VASP's
Born charges (the held-out 5 apart) and the far probes' reading, beside the zero-field scores.

Training data only. Every run and every score uses A1's training files: the clusters (data/e4/a1_clusters.npz) and the
cells (results/e4_a1/a1_cells_n64.npz), each in its training and validation splits. No test structure and no test
label is read: the scores are on the training split (how well a run fits) and the validation split (how well it
generalises), and the variants are compared on the validation split.

A variant is configs/e4_a3.yaml with overrides (configs/e4_a3_bulk.yaml): E_0's width and depth, the training's
length, the loss weights, and the chunks that keep a wider E_0 inside a 3090. "a3" is the registered runs themselves
(results/e4_a3_train), scored as they are. A variant's runs go to results/e4_a3_bulk/<variant>/, with its own matched
read-out (the read-out's tree follows E_0's width).

The score (per split, cells and clusters apart): the interaction energy's error per molecule (rms and mean,
kcal/mol), each molecule's net force and torque about its centre of mass (the rigid-body forces our arms train on;
per-component rms, kcal/mol/A and kcal/mol, with the truth's rms beside, as e4_a3_read.py's T3b), and the atomic
forces' rms (which our rigid arms never fit: beside only).
"""
import argparse
import copy
import glob
import json
import math
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

BULK_CONFIG = "configs/e4_a3_bulk.yaml"
KCAL = 627.5094740631                                    # kcal/mol per hartree
BOHR_A = 0.529177210903
KCAL_A = KCAL / BOHR_A                                   # kcal/mol/A per hartree/bohr
MASS = np.array([15.999, 1.008, 1.008])
OVERRIDABLE = ("model", "training", "a3")
A1_FILES = {"clusters": "data/e4/a1_clusters.npz", "cells": "results/e4_a1/a1_cells_n64.npz"}


# --------------------------------------------------------------------------------------------------- the variants
def _check_keys(base, over, where):
    """an override may only change keys that exist (a typo would otherwise add a key nothing reads)."""
    for k, v in over.items():
        if k not in base:
            raise SystemExit(f"{where}.{k}: no such key in the base configuration")
        if isinstance(v, dict) and isinstance(base[k], dict):
            _check_keys(base[k], v, f"{where}.{k}")


def load_bulk(path=BULK_CONFIG):
    import yaml
    raw = yaml.safe_load(open(path)) or {}
    for k in ("base", "out", "variants", "tasks"):
        if k not in raw:
            raise SystemExit(f"{path}: no {k}")
    if "a3" in raw["variants"]:
        raise SystemExit(f"{path}: 'a3' is the registered runs, not a variant")
    return raw


def variant_config(name, path=BULK_CONFIG):
    """(cfg, j18, a3, overrides) of a variant: e4_a3_train's configuration with the variant's overrides, its runs in
    <out>/<name>; "a3": the registered configuration and runs, unchanged."""
    import e4_a3_train as TR
    import e4_water as E4
    raw = load_bulk(path)
    cfg, j18, a3 = TR.load_config(raw["base"])
    if j18.get("clusters") != A1_FILES["clusters"] or a3.get("cells") != A1_FILES["cells"]:
        raise SystemExit(f"{raw['base']}: the data are not A1's training files {A1_FILES}")
    if name == "a3":
        return cfg, j18, a3, {}
    if name not in raw["variants"]:
        raise SystemExit(f"no variant {name!r} ({', '.join(['a3'] + list(raw['variants']))})")
    clash = set(raw.get("arms") or {}) & set(a3["arms"])
    if clash:
        raise SystemExit(f"{path}: arms {sorted(clash)} are registered arms")
    a3 = {**a3, "arms": {**a3["arms"], **copy.deepcopy(raw.get("arms") or {})}}
    over = {k: v for k, v in (raw["variants"][name] or {}).items() if k not in ("note", "e0_of")}
    ref = (raw["variants"][name] or {}).get("e0_of")
    if ref is not None and (ref not in raw["variants"] or _e0_settings(raw["variants"][name]) != _e0_settings(
            raw["variants"][ref])):
        raise SystemExit(f"variant {name}: e0_of {ref!r}, but that is no variant with the same E_0 settings")
    bad = set(over) - set(OVERRIDABLE)
    if bad:
        raise SystemExit(f"variant {name}: only {OVERRIDABLE} may be overridden, not {sorted(bad)}")
    for sec in ("model", "training"):
        _check_keys(cfg[sec], over.get(sec, {}), f"{name}.{sec}")
    a3_over = dict(over.get("a3", {}))
    extra = {k: a3_over.pop(k) for k in ("lbfgs_max_hours", "fraction", "born_from") if k in a3_over}
    if "fraction" in extra and not 0 < float(extra["fraction"]) <= 100:
        raise SystemExit(f"variant {name}: a3.fraction is a percentage in (0, 100]")
    if "born_from" in extra and extra["born_from"] not in raw["variants"]:
        raise SystemExit(f"variant {name}: born_from {extra['born_from']!r} is no variant")
    _check_keys(a3, a3_over, f"{name}.a3")
    w_match = float(cfg["training"]["loss"]["energy_weight"])
    cfg = E4.merge(cfg, {k: over[k] for k in ("model", "training") if k in over})
    a3 = E4.merge(a3, a3_over)
    a3.update(extra)
    if float(cfg["training"]["loss"]["energy_weight"]) != w_match:
        # 16 Dec: the read-out's matching weighs its probe rows by the training's energy weight, but its cache's key
        # does not hold that weight. A variant that changes E_0's energy weight keeps A3's read-out: matched at A3's
        # weight (its cache, copied into the variant's directory), with the Born step's probe rows at that weight too
        a3["matching_energy_weight"] = w_match
    a3["out"] = os.path.join(raw["out"], name)
    if os.path.abspath(a3["out"]) == os.path.abspath(TR.load_config(raw["base"])[2]["out"]):
        raise SystemExit(f"variant {name}: its runs would go to the registered runs' directory")
    return cfg, j18, a3, over


def _e0_settings(spec):
    """a variant's settings but for its note, its e0_of and the arms' (the recipe's) settings: what E_0 trains under."""
    out = {}
    for k, v in (spec or {}).items():
        if k in ("note", "e0_of"):
            continue
        if k == "a3":
            v = {kk: vv for kk, vv in v.items() if kk != "arms"}
        if v:
            out[k] = v
    return out


def e0_refs(path=BULK_CONFIG):
    """{variant: the variant whose E_0 runs it is read against} (16 Dec): "same" against the registered runs, and a
    variant that changes only the recipe's settings (its e0_of) against that variant's."""
    return {"same": "a3"} | {v: spec["e0_of"] for v, spec in load_bulk(path)["variants"].items()
                             if spec and spec.get("e0_of")}


def matching_guard(a3, arm):
    """a variant that changes the energy weight must find A3's matching in its directory, never match again at its
    own weight (variant_config's matching_energy_weight)."""
    spec = a3["arms"][arm]
    if a3.get("matching_energy_weight") is None or not spec.get("match"):
        return
    if not glob.glob(os.path.join(a3["out"], f"matched_{spec['match']}_*.pkl")):
        raise SystemExit(f"{arm}: this variant changes the energy weight, so its read-out must be A3's matching, "
                         f"matched at {a3['matching_energy_weight']:g}: copy results/e4_a3_train/matched_"
                         f"{spec['match']}_*.pkl into {a3['out']}/ first")


LC_SEED = 20261216                          # the learning curves' fixed permutation (nested subsets)


def fraction_subset(C, X, pct):
    """the learning curves' training subset at pct % (16 Dec): the first ceil(pct/100 N) of a fixed permutation of the
    training clusters (job 18's split) and, apart, of the training cells -- nested, so that 10 % lies inside 25 % inside
    50 %.  Returns (cluster indices, cell frames) as sets."""
    tr_c = np.flatnonzero(~np.asarray(C["valid"], bool))
    tr_x = np.flatnonzero(np.asarray(X["split"]) == "train")
    pc = np.random.default_rng(LC_SEED).permutation(len(tr_c))
    px = np.random.default_rng(LC_SEED + 1).permutation(len(tr_x))
    kc, kx = (max(1, math.ceil(float(pct) / 100.0 * n)) for n in (len(tr_c), len(tr_x)))
    return set(int(i) for i in tr_c[pc[:kc]]), set(int(f) for f in tr_x[px[:kx]])


def born_source(a3):
    """the a3 section whose directory holds the Born read-out: the variant's own, or born_from's (16 Dec: a learning
    curve's variants share one Born step, which does not depend on E_0's training data)."""
    if not a3.get("born_from"):
        return a3
    return {**a3, "out": os.path.join(os.path.dirname(a3["out"]), a3["born_from"])}


def tasks(path=BULK_CONFIG):
    """the default task list: [(variant, arm, seed)], one an array task (run_a3_bulk.sh)."""
    out = []
    for t in load_bulk(path)["tasks"]:
        v, arm, seed = t.split(":")
        out.append((v, arm, seed if seed == "born" else int(seed)))
    return out


# ----------------------------------------------------------------------------------------------- rigid-body terms
def rigid_terms(F, P, cell=None):
    """each molecule's net force (n, 3) and torque about its centre of mass (n, 3) from atomic forces F (3n, 3) at
    positions P (3n, 3), A; in a cell (A) each molecule made whole first (its H atoms at the minimum image of its O)."""
    n = len(P) // 3
    X = np.asarray(P, float).reshape(n, 3, 3).copy()
    if cell is not None:
        cell = np.asarray(cell, float)
        d = X[:, 1:] - X[:, :1]
        d -= np.round(d @ np.linalg.inv(cell)) @ cell
        X[:, 1:] = X[:, :1] + d
    Fm = np.asarray(F, float).reshape(n, 3, 3)
    com = (MASS[None, :, None] * X).sum(1) / MASS.sum()
    return Fm.sum(1), np.cross(X - com[:, None, :], Fm).sum(1)


def _rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2))) if x.size else float("nan")


def metrics(E_m, F_m, E_t, F_t, P, n_mol, cell=None):
    """the score of one set: E (hartree) and F (hartree/bohr) per structure, model and truth; P (A); n_mol per
    structure; cell (A) for periodic structures or None."""
    de = (np.asarray(E_m) - np.asarray(E_t)) * KCAL / np.asarray(n_mol, float)
    net_e, tau_e, net_t, tau_t, fa = [], [], [], [], []
    for fm, ft, p in zip(F_m, F_t, P):
        fm, ft = np.asarray(fm) * KCAL_A, np.asarray(ft) * KCAL_A
        n1, t1 = rigid_terms(fm - ft, p, cell)
        n0, t0 = rigid_terms(ft, p, cell)
        net_e.append(n1); tau_e.append(t1); net_t.append(n0); tau_t.append(t0); fa.append(fm - ft)
    cat = lambda x: np.concatenate(x) if x else np.zeros((0, 3))                    # noqa: E731
    out = {"n": int(len(de)), "molecules": int(np.sum(n_mol)),
           "energy_rmse_per_mol": _rms(de), "energy_mean_per_mol": float(np.mean(de)) if len(de) else float("nan"),
           "net_force_rmse": _rms(cat(net_e)), "net_force_rms_truth": _rms(cat(net_t)),
           "torque_rmse": _rms(cat(tau_e)), "torque_rms_truth": _rms(cat(tau_t)),
           "atomic_force_rmse": _rms(cat(fa))}
    out["net_force_rel"] = out["net_force_rmse"] / out["net_force_rms_truth"]
    out["torque_rel"] = out["torque_rmse"] / out["torque_rms_truth"]
    return out


# ------------------------------------------------------------------------------------------------ the JAX parts
def predict(params, rung, sts, chunk):
    """energies (hartree) and forces (hartree/bohr, unpadded) of structures, grouped by atom count and evaluated in
    chunks of one shape (the last padded with repeats of its first), one compilation a group shape."""
    import jax
    from sseft import model as M
    from sseft.structure import pad_batch
    f = jax.jit(lambda p, b: M.energy_forces(p, rung, b))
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


def n_params(tree):
    import jax
    return int(sum(np.size(x) for x in jax.tree_util.tree_leaves(tree)))


def load_run(variant, arm, seed, path=BULK_CONFIG):
    """(cfg, j18, a3, setup, params, record) of a run, its rung rebuilt as it was trained (the matching skipped: the
    held read-out is in the parameters) and checked against the run's record."""
    import jax
    import e4_a3_train as TR
    cfg, j18, a3, _ = variant_config(variant, path)
    stem = os.path.join(a3["out"], f"{arm}_seed{seed}")
    if not os.path.exists(stem + ".params.pkl"):
        raise SystemExit(f"{stem}.params.pkl: not trained")
    rec = json.load(open(stem + ".json"))
    a3l = copy.deepcopy(a3)
    for k in ("match", "calibration"):
        a3l["arms"][arm].pop(k, None)
    setup = TR.arm_setup(arm, cfg, j18, a3l, verbose=False)
    if repr(setup["rung_open"]) != rec["rung_open"]:
        raise SystemExit(f"{variant} {arm} seed {seed}: the rebuilt rung is not the run's\n  {setup['rung_open']!r}\n  "
                         f"{rec['rung_open']}")
    with open(stem + ".params.pkl", "rb") as fh:
        params = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(fh))
    return cfg, j18, a3, setup, params, rec


# ------------------------------------------------------------ the recipe: the read-out with the liquid's Born charges
BORN_DEFAULTS = {"w_born": 0.1, "params": "last", "terms": "torque", "maxiter": 200, "max_hours": 6.0, "scale": "leaf",
                 "eval_every": 5}


def born_spec(spec):
    """an arm's Born step's settings (its spec's `born` over BORN_DEFAULTS), or None for an arm without one."""
    b = spec.get("born")
    if b is None:
        return None
    bad = set(b) - set(BORN_DEFAULTS)
    if bad:
        raise SystemExit(f"born: unknown settings {sorted(bad)} ({sorted(BORN_DEFAULTS)})")
    out = {**BORN_DEFAULTS, **b}
    if out["params"] not in ("last", "readout") or out["terms"] not in ("torque", "torque_force") \
            or out["scale"] not in ("leaf", "none"):
        raise SystemExit(f"born: params last|readout, terms torque|torque_force, scale leaf|none, not {out}")
    if not spec.get("match") or not spec.get("calibration"):
        raise SystemExit("born: the arm needs its matching and calibration (the Born step starts from them)")
    return out


def born_paths(a3, arm, smoke=False):
    """(the read-out, the record, the checkpoint) of an arm's Born step in the variant's directory."""
    stem = os.path.join(a3["out"], f"{arm}.born" + ("_smoke" if smoke else ""))
    return stem + ".readout.pkl", stem + ".json", stem + ".ckpt.npz"


def wp5_pin(X, d3, K, om):
    """harness structures in a cell (A), built as A3's cells are (e4_a3_train.structures): A1's site model, D3's pins."""
    from sseft import water as W

    def pin(P_list, cell):
        sts = []
        for p in P_list:
            st = W.water_structure(np.asarray(p, float), pinned_q=False)
            st.cell, st.pbc = W.ang_to_bohr(np.asarray(cell, float)), True
            sts.append(st)
        W.pin_rigid_site_model(sts, X["site_q"], X["site_gamma"], K, om)
        W.pin_d3_dispersion(sts, d3, K, om)
        return sts
    return pin


def wp5_truth():
    """A1's 20 WP5 cells (e4_a3_born.wp5_cells), VASP's Z* there (LCALCEPS) and the torques and net forces Z*.E puts on
    each molecule under 0.03 V/A along x, y and z (eV, eV/A); None where the cells' OUTCARs are not on this machine."""
    import e4_a0 as A0
    import e4_a2 as A2
    import e4_a3_born as B
    import e4_a3_read as R
    if not os.path.isdir(B.A1_EPS):
        return None
    cells = B.wp5_cells()
    Zv = np.stack([A2.born_charges(os.path.join(B.A1_EPS, f"cell_{k}", "OUTCAR"), A0.vasp_order(len(P)))
                   for k, _, P, _, _ in cells])                                    # (20, 192, field i, force j)
    P = [np.asarray(c[2], float) for c in cells]
    tt = np.stack([[R.torques(B.FIELD * Zv[c, :, i, :], P[c]) for i in range(3)] for c in range(len(cells))])
    tf = np.stack([[(B.FIELD * Zv[c, :, i, :]).reshape(-1, 3, 3).sum(1) for i in range(3)] for c in range(len(cells))])
    cell = np.asarray(np.load(os.path.join(REPO, cells[0][3]))["cell"], float)
    return {"cells": cells, "P": P, "Zv": Zv, "tt": tt, "tf": tf, "cell": cell}


def born_setup(cfg, j18, a3, arm, setup, readout, truth, born, smoke=False):
    """the dict scripts/e4_a3_born_fit.py's functions read (build_fns, born_part, anchor_part, measures, _cal_read), as
    its setup builds it, for `readout` at this variant's configuration and with E_0 at its initialisation: E_0 drops out
    of F(E) - F(0), and the matching's own objective was solved with E_0 there."""
    from dataclasses import replace
    import jax
    import jax.numpy as jnp
    import e4_a3_read as R
    import e4_a3_train as TR
    import e4_job18 as J18
    import e4_water as E4
    import e3_water as E3
    from sseft import linear as LIN, model as M, structure as S, water as W
    spec = a3["arms"][arm]
    K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
    d3 = json.load(open(a3["pins"]))["d3"]
    X = TR.cell_arrays(a3["cells"], a3["d3"])
    rung = E4.in_cell(replace(setup["rung_cell"], field_on_permanent=True), W.ang_to_bohr(truth["cell"]))
    sts = wp5_pin(X, d3, K, om)(truth["P"], truth["cell"])
    batches = [R._one(st, rung.K) for st in sts]
    clusters = setup["groups"][0][1]
    cell_bohr = np.asarray(setup["groups"][1][1][0].cell)
    scale = setup["scale"]
    _, base_open = (TR.with_d3(r) for r in E4.rungs_for(spec["match"], cfg, cell_bohr))
    base_open = E4.warm_started(spec["match"], base_open, clusters)
    probes = TR.probes_d3(cfg["data"]["probes"], d3, K, om, a3["d3"])
    idx = np.flatnonzero(E3.far_field_blind(probes["train"], cfg["model"]["r_cut_angstrom"]))
    block = J18.calibration_block(base_open, J18.load_clusters(j18["clusters"]), spec["calibration"], K, om)
    params0 = M.init_params(jax.random.PRNGKey(0), base_open, energy_scale=scale)
    ro0 = jax.tree_util.tree_map(jnp.asarray, readout)
    if born["params"] == "last":
        n_all = int(ro0["theta"][-1]["w"].shape[1])
        th0, unflat = LIN._flat_last(ro0, n_all)
        ro_of = lambda th: LIN._with_last({"readout": ro0}, th, unflat)["readout"]           # noqa: E731
        flat = lambda tree: LIN._flat_last(tree, n_all)[0]                                  # noqa: E731
    else:
        from jax.flatten_util import ravel_pytree
        th0, ro_of = ravel_pytree(ro0)
        flat = lambda tree: ravel_pytree(tree)[0]                                           # noqa: E731
    sigma = np.maximum(np.asarray(flat(jax.tree_util.tree_map(
        lambda v: jnp.full_like(v, jnp.sqrt(jnp.mean(v ** 2))), ro0))), 1e-6)
    pc = E4.with_readout(M.init_params(jax.random.PRNGKey(0), setup["rung_open"], energy_scale=scale), readout)
    pa = E4.with_readout(params0, readout)
    if smoke:
        idx = idx[:8]
    data = S.pad_batch([probes["train"][i] for i in idx], n_freq=base_open.K)
    w_energy = float(a3.get("matching_energy_weight", cfg["training"]["loss"]["energy_weight"]))
    wgt = np.array(data["weight"])
    has_e = np.array(data["has_energy"]) * wgt * np.array(data.get("energy_weight", 1.0))
    cnt_e = max(float(np.sum(has_e)), 1.0)
    natoms = np.maximum(np.array(data["mask"]).sum(1), 1.0)
    we = w_energy * has_e / natoms ** 2 / cnt_e / scale ** 2
    cal = block["block"]
    cal_items = list(zip(cal["batches"], cal["targets"], cal["weights"]))
    if smoke:
        cal_items = cal_items[:4]
    return dict(rung=rung, base_open=base_open, cells=truth["cells"], P=truth["P"], batches=batches, Zv=truth["Zv"],
                tt=truth["tt"], tf=truth["tf"], th0=np.asarray(th0), sigma=sigma, ro_of=ro_of, pc=pc, pa=pa, data=data,
                we=we, cal_items=cal_items, block=block, probes=probes, n_theta=int(np.size(th0)))


class _Budget(Exception):
    pass


def probe_numbers(m):
    """the far test probes' reading (e4_water.read_probes) as relative errors: the interaction and its non-additive part,
    overall and by distance, and E3's one-line summary."""
    import e3_water as E3
    rel = lambda b, k: float(b[f"{k}_rmse"] / b[f"{k}_rms"]) if b[f"{k}_rms"] > 0 else float("nan")   # noqa: E731
    return {"interaction_rel": rel(m, "interaction"), "nonadditive_rel": rel(m, "nonadditive"),
            "by_distance": {str(d): {"interaction_rel": rel(b, "interaction"), "nonadditive_rel": rel(b, "nonadditive")}
                            for d, b in m["by_distance_angstrom"].items()}, "line": E3.probe_summary(m)}


def run_born(a):
    """an arm's Born step at a variant: its read-out, matched and calibrated as the calibrated arm's, refitted with
    VASP's Born charges on e4_a3_born_fit's 15 training cells beside the matching's objective, read on the 5 held out
    (scripts/e4_a3_born_fit.py's objective, checks and L-BFGS-B, with this variant's E_0 width).  Exploratory."""
    import jax
    from scipy.optimize import minimize
    import e4_a3_born as B
    import e4_a3_born_fit as BF
    import e4_a3_train as TR
    import e4_water as E4
    t_start = time.time()
    if a.variant == "a3":
        raise SystemExit("a3 is the registered runs; the Born step is for a variant")
    cfg, j18, a3, over = variant_config(a.variant, a.bulk)
    born = born_spec(a3["arms"][a.arm])
    if born is None:
        raise SystemExit(f"{a.arm}: no born settings")
    if a3.get("born_from"):
        raise SystemExit(f"variant {a.variant} takes its Born read-out from {a3['born_from']}: run `born` there")
    ro_path, rec_path, ckpt = born_paths(a3, a.arm, a.smoke)
    if os.path.exists(rec_path) and not a.resume:
        print(f"{rec_path}: done already (--resume continues from its checkpoint and writes it again)")
        return
    truth = wp5_truth()
    if truth is None:
        raise SystemExit(f"no WP5 cells at {B.A1_EPS} (A1's LCALCEPS runs): the Born step runs on Niflheim")
    os.makedirs(a3["out"], exist_ok=True)
    matching_guard(a3, a.arm)
    setup = TR.arm_setup(a.arm, cfg, j18, a3)
    s = born_setup(cfg, j18, a3, a.arm, setup, setup["readout"], truth, born, a.smoke)
    fn = BF.build_fns(s, None)
    train, held = BF.split()
    if a.smoke:
        train, held = train[:1], held[:1]
    St = float(sum(np.sum(s["tt"][c] ** 2) for c in train))
    Sf = float(sum(np.sum(s["tf"][c] ** 2) for c in train))
    wt = float(born["w_born"]) / St
    wf = float(born["w_born"]) / Sf if born["terms"] == "torque_force" else 0.0
    print(f"{a.variant} {a.arm}: Born step, {s['n_theta']} parameters ({born['params']}), w_born {born['w_born']:g}; "
          f"training cells {train}, held out {held}; JAX on {jax.devices()[0]}  [{time.time() - t_start:.0f} s]",
          flush=True)
    th0 = s["th0"]
    rec = {"exploratory": True, "variant": a.variant, "overrides": over, "arm": a.arm, "born": born,
           "smoke": bool(a.smoke), "n_parameters": s["n_theta"], "train_cells": train, "held_cells": held,
           "hold_seed": BF.HOLD_SEED, "field_V_A": B.FIELD, "rung_open": repr(setup["rung_open"]),
           "model": cfg["model"], "device": str(jax.devices()[0]), "checks": {},
           "matching_energy_weight": float(a3.get("matching_energy_weight", cfg["training"]["loss"]["energy_weight"]))}
    # the checks at the start: the matching's objective is the cache's; the Born term's gradient is its difference
    Lp, Lc, _ = BF.anchor_part(fn, th0, s, grad=False)
    recorded = float(setup["match"]["objective"][-1][1])
    rec["checks"]["matching_objective"] = {"probes": Lp, "calibration": Lc, "total": Lp + Lc, "recorded": recorded}
    print(f"  the matching's objective at the start: probes {Lp:.6e}, calibration {Lc:.6e}, total {Lp + Lc:.6e} "
          f"(the cache's {recorded:.6e})", flush=True)
    if not a.smoke and abs(Lp + Lc - recorded) > 1e-4 * recorded:
        raise SystemExit("the matching's objective at the start is not the cache's: stopped")
    _, _, tau, fnet = BF.born_part(fn, th0, s, train + held, wt, wf, grad=False)
    start = {"train": BF.measures(s, tau, fnet, train), "held": BF.measures(s, tau, fnet, held)}
    c = train[0]
    L, g, _, _ = BF.born_part(fn, th0, s, [c], wt, wf)
    v = np.random.default_rng(0).standard_normal(len(th0))
    v *= 1e-4 * np.linalg.norm(th0) / np.linalg.norm(v)
    fd = (BF.born_part(fn, th0 + v, s, [c], wt, wf, grad=False)[0]
          - BF.born_part(fn, th0 - v, s, [c], wt, wf, grad=False)[0]) / 2
    an = float(g @ v)
    rec["checks"]["gradient"] = {"cell": c, "finite_difference": fd, "analytic": an,
                                 "rel_dev": abs(fd - an) / max(abs(an), 1e-300)}
    print(f"  start: training cells' torques rel rms {start['train']['torques']['rel_rms']:.4f}, held out "
          f"{start['held']['torques']['rel_rms']:.4f}; the Born term's gradient against its difference "
          f"{rec['checks']['gradient']['rel_dev']:.1e}", flush=True)
    if rec["checks"]["gradient"]["rel_dev"] > 1e-3:
        raise SystemExit("the Born term's gradient is not its finite difference: stopped")
    Lb0 = sum(wt * float(np.sum((tau[c] - s["tt"][c]) ** 2)) + wf * float(np.sum((fnet[c] - s["tf"][c]) ** 2))
              for c in train)
    rec["start"] = {**start, "matching": {"probes": Lp, "calibration": Lc}, "born": Lb0,
                    "calibration_read": BF._cal_read(s, th0), "objective": Lb0 + Lp + Lc}
    # L-BFGS-B in u, theta = theta_0 + sigma u (e4_a3_born_fit's --scale)
    max_seconds = 3600.0 * float(born["max_hours"]) if not a.smoke else 1800.0
    maxiter = int(born["maxiter"]) if not a.smoke else 2
    sig = s["sigma"] if born["scale"] == "leaf" else np.ones_like(th0)
    to_theta = lambda u: th0 + sig * np.asarray(u)                                         # noqa: E731
    hist, state = [], {"it": 0, "x": th0.copy(), "f": None, "n_eval": 0}

    def fun_u(u):
        if time.time() - t_start > max_seconds:
            raise _Budget()
        x = to_theta(u)
        Lb, gb, tau_, fnet_ = BF.born_part(fn, x, s, train, wt, wf)
        Lp_, Lc_, ga = BF.anchor_part(fn, x, s)
        state["n_eval"] += 1
        state["last"] = {"born": Lb, "probes": Lp_, "calibration": Lc_,
                         "train_rel_rms": BF.measures(s, tau_, fnet_, train)["torques"]["rel_rms"]}
        return Lb + Lp_ + Lc_, sig * (gb + ga)

    def callback_u(res):
        state["it"] += 1
        state["x"], state["f"] = to_theta(res.x), float(res.fun)
        h = {"step": state["it"], "evaluations": state["n_eval"], "time": time.time() - t_start,
             "objective": state["f"], **state["last"]}
        if state["it"] % int(born["eval_every"]) == 0:
            _, _, tau_, fnet_ = BF.born_part(fn, state["x"], s, held, wt, wf, grad=False)
            h["held_rel_rms"] = BF.measures(s, tau_, fnet_, held)["torques"]["rel_rms"]
        hist.append(h)
        print(f"  step {h['step']}: objective {h['objective']:.6e}; Born {h['born']:.4e} (training {h['train_rel_rms']:.4f}"
              + (f", held out {h['held_rel_rms']:.4f}" if "held_rel_rms" in h else "") + f"), probes {h['probes']:.4e}, "
              f"calibration {h['calibration']:.4e}  [{h['time']:.0f} s]", flush=True)
        np.savez(ckpt + ".tmp.npz", theta=state["x"], step=state["it"])
        os.replace(ckpt + ".tmp.npz", ckpt)

    x0 = th0
    if a.resume and os.path.exists(ckpt):
        z = np.load(ckpt)
        x0, state["x"], state["it"] = np.asarray(z["theta"]), np.asarray(z["theta"]), int(z["step"])
        print(f"  resumed from {ckpt}, step {state['it']}", flush=True)
    stopped = "steps"
    try:
        def callback(intermediate_result):          # scipy passes the OptimizeResult to a parameter of this name
            callback_u(intermediate_result)
        res = minimize(fun_u, (x0 - th0) / sig, jac=True, method="L-BFGS-B", callback=callback,
                       options={"maxiter": maxiter, "maxfun": 3 * maxiter, "maxcor": 20, "ftol": 1e-12, "gtol": 1e-12})
        stopped = f"scipy: {res.message}"
        if state["f"] is None or res.fun <= state["f"]:
            state["x"] = to_theta(res.x)
    except _Budget:
        stopped = "budget"
    x = state["x"]
    _, _, tau, fnet = BF.born_part(fn, x, s, train + held, wt, wf, grad=False)
    Lp1, Lc1, _ = BF.anchor_part(fn, x, s, grad=False)
    end = {"train": BF.measures(s, tau, fnet, train), "held": BF.measures(s, tau, fnet, held),
           "matching": {"probes": Lp1, "calibration": Lc1}, "calibration_read": BF._cal_read(s, x)}
    Zm = []
    for c in held:
        F0, FE = BF.cell_forces(fn, x, s["batches"][c])
        n = len(s["P"][c])
        Zm.append(np.transpose((FE[:, :n] - F0[None, :n]) * B.EV_A_PER_HARTREE_BOHR, (1, 0, 2)) / B.FIELD)
    end["held_born"] = B.z_measures(np.concatenate(Zm), np.concatenate([s["Zv"][c] for c in held]))
    ro = s["ro_of"](x)
    end["far_probes"] = {"start": probe_numbers(E4.read_probes(s["pa"], s["base_open"], s["probes"])),
                         "end": probe_numbers(E4.read_probes({**s["pa"], "readout": ro}, s["base_open"], s["probes"]))}
    rec.update(end=end, history=hist, stopped=stopped, steps=state["it"], seconds=time.time() - t_start)
    with open(ro_path + ".tmp", "wb") as fh:
        pickle.dump(jax.tree_util.tree_map(np.asarray, ro), fh)
    os.replace(ro_path + ".tmp", ro_path)
    json.dump(rec, open(rec_path + ".tmp", "w"), indent=1, default=float)
    os.replace(rec_path + ".tmp", rec_path)
    print(f"{a.variant} {a.arm}: Born step stopped ({stopped}) after {state['it']} steps; torques held out "
          f"{start['held']['torques']['rel_rms']:.4f} -> {end['held']['torques']['rel_rms']:.4f}, net force held out "
          f"{start['held']['net_force']['rel_rms']:.3f} -> {end['held']['net_force']['rel_rms']:.3f}; matching probes "
          f"{Lp:.3e} -> {Lp1:.3e}, calibration {Lc:.3e} -> {Lc1:.3e}; far probes {end['far_probes']['start']['line']} -> "
          f"{end['far_probes']['end']['line']}; "
          f"{rec_path}  [{time.time() - t_start:.0f} s]", flush=True)


def born_readout(a3, arm, setup):
    """the read-out an arm with a Born step trains under: the step's, checked to be this variant's and rung's."""
    ro_path, rec_path, _ = born_paths(a3, arm)
    if not (os.path.exists(ro_path) and os.path.exists(rec_path)):
        raise SystemExit(f"{arm}: no Born read-out at {ro_path}: run `born` for this variant first "
                         f"(run_a3_bulk.sh's task <variant>:{arm}:born)")
    rec = json.load(open(rec_path))
    if rec["rung_open"] != repr(setup["rung_open"]):
        raise SystemExit(f"{rec_path}: the Born step's rung is not this run's")
    with open(ro_path, "rb") as fh:
        ro = pickle.load(fh)
    return ro, {k: rec[k] for k in ("born", "stopped", "steps", "seconds")} | {
        "held_torque_rel_rms": rec["end"]["held"]["torques"]["rel_rms"],
        "start_held_torque_rel_rms": rec["start"]["held"]["torques"]["rel_rms"],
        # R6 (16 Dec): the matching's own errors before and after the step, and the calibration's read after it
        "matching_start": rec["start"]["matching"], "matching_end": rec["end"]["matching"],
        "calibration_read_end": rec["end"].get("calibration_read"), "record": rec_path}


def run_train(a):
    """a variant's run (exploratory; no guard: training data only), into <out>/<variant>/<arm>_seed<k>."""
    import jax
    import sseft
    import e4_a3_train as TR
    from sseft import train as T
    if a.variant == "a3":
        raise SystemExit("a3 is the registered runs: scripts/e4_a3_train.py trains them; score them here")
    cfg, j18, a3, over = variant_config(a.variant, a.bulk)
    stem = os.path.join(a3["out"], f"{a.arm}_seed{a.seed}")
    if os.path.exists(stem + ".json"):
        print(f"{a.variant} {a.arm} seed {a.seed}: trained already ({stem}.json)")
        return
    os.makedirs(a3["out"], exist_ok=True)
    if born_spec(a3["arms"][a.arm]) is not None and not all(map(os.path.exists,
                                                                 born_paths(born_source(a3), a.arm)[:2])):
        raise SystemExit(f"{a.arm}: no Born read-out at {born_paths(born_source(a3), a.arm)[0]}: run `born` for "
                         f"{a3.get('born_from') or a.variant} first (run_a3_bulk.sh's task <variant>:{a.arm}:born)")
    matching_guard(a3, a.arm)
    setup = TR.arm_setup(a.arm, cfg, j18, a3)
    born = None
    if born_spec(a3["arms"][a.arm]) is not None:                 # the recipe: E_0 under the Born step's read-out, held
        setup["readout"], born = born_readout(born_source(a3), a.arm, setup)
        print(f"  the read-out held: the Born step's ({born['record']}; WP5's held-out torques "
              f"{born['start_held_torque_rel_rms']:.3f} -> {born['held_torque_rel_rms']:.3f})", flush=True)
    subset = None
    if a3.get("fraction") is not None and float(a3["fraction"]) < 100:      # a learning curve's point (16 Dec)
        C, X = TR.cluster_arrays(j18["clusters"], a3["d3"]), TR.cell_arrays(a3["cells"], a3["d3"])
        keep_c, keep_x = fraction_subset(C, X, a3["fraction"])
        (r0, cl), (r1, ce) = setup["groups"]
        cl = [st for st in cl if st.info["index"] in keep_c]
        ce = [st for st in ce if st.info["frame"] in keep_x]
        setup["groups"] = [(r0, cl), (r1, ce)]
        subset = {"fraction_pct": float(a3["fraction"]), "clusters": len(cl), "cells": len(ce), "seed": LC_SEED}
        print(f"  the learning curve's subset: {a3['fraction']} % -- {len(cl)} clusters, {len(ce)} cells "
              f"(the energy scale and the matching as at 100 %)", flush=True)
    kw = TR.fit_kwargs(cfg, a3, setup, a.seed)
    if subset is not None:
        kw["batch_sizes"] = [min(int(b), len(g[1])) for b, g in zip(kw["batch_sizes"], setup["groups"])]
    if a3.get("lbfgs_max_hours"):
        kw["lbfgs_max_seconds"] = 3600.0 * float(a3["lbfgs_max_hours"])
    t0 = time.time()
    params, info = T.fit_mixed(setup["groups"], **kw)
    with open(stem + ".params.pkl.tmp", "wb") as fh:
        pickle.dump(jax.tree_util.tree_map(np.asarray, params), fh)
    os.replace(stem + ".params.pkl.tmp", stem + ".params.pkl")
    rec = {"exploratory": True, "variant": a.variant, "overrides": over, "arm": a.arm, "seed": int(a.seed),
           "rung": setup["spec"]["rung"], "sseft": sseft.__version__, **TR.device_record(),
           "rung_open": repr(setup["rung_open"]), "model": cfg["model"], "n_params": n_params(params),
           "data": setup["data"], "subset": subset, "matching": setup["match"], "born": born,
           "training": {"time": time.time() - t0, "history": info["history"], "options": info["training_options"]},
           "written": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(rec, open(stem + ".json.tmp", "w"), indent=1, default=str)
    os.replace(stem + ".json.tmp", stem + ".json")
    o = info["training_options"]
    print(f"{a.variant} {a.arm} seed {a.seed}: {rec['n_params']} parameters, {time.time() - t0:.0f} s; L-BFGS "
          f"{o.get('lbfgs_steps_done')} steps ({o.get('lbfgs_stopped')}); {stem}.json", flush=True)


def field_score(params, setup, cfg, a3, X, d3):
    """a run's torques (and net forces) under 0.03 V/A along x, y and z on A1's 20 WP5 cells against VASP's Born
    charges there (e4_a3_born's measures): the 5 cells e4_a3_born_fit holds out, its 15 training cells, all 20.  E_0
    drops out of F(E) - F(0), so an arm with a Born step reads here what the step ended at."""
    from dataclasses import replace
    import jax
    import e4_a3_born as B
    import e4_a3_born_fit as BF
    import e4_a3_read as R
    import e4_water as E4
    from sseft import model as M, water as W
    truth = wp5_truth()
    if truth is None:
        return {"skipped": f"no WP5 cells at {B.A1_EPS}"}
    K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
    rung = E4.in_cell(replace(setup["rung_cell"], field_on_permanent=True), W.ang_to_bohr(truth["cell"]))
    sts = wp5_pin(X, d3, K, om)(truth["P"], truth["cell"])
    ef = jax.jit(lambda b, E: M.energy_forces_single(params, rung, {**b, "E_ext": E})[1])
    tau, fnet = {}, {}
    for c, st in enumerate(sts):
        b = R._one(st, rung.K)
        n = st.n_atoms
        F0 = np.asarray(ef(b, BF.fields()[0]))[:n]
        dF = [(np.asarray(ef(b, E))[:n] - F0) * B.EV_A_PER_HARTREE_BOHR for E in BF.fields()[1:]]
        tau[c] = np.stack([R.torques(d, truth["P"][c]) for d in dF])
        fnet[c] = np.stack([d.reshape(-1, 3, 3).sum(1) for d in dF])
    train, held = BF.split()
    out = {}
    for name, cells in (("held", held), ("train15", train), ("all20", train + held)):
        tm = np.concatenate([tau[c][i] for c in cells for i in range(3)])
        tt = np.concatenate([truth["tt"][c][i] for c in cells for i in range(3)])
        fm = np.concatenate([fnet[c][i] for c in cells for i in range(3)])
        ft = np.concatenate([truth["tf"][c][i] for c in cells for i in range(3)])
        out[name] = {"torques": B.torque_measures(tm, tt),
                     "net_force_rel_rms": float(np.sqrt(np.mean((fm - ft) ** 2)) / np.sqrt(np.mean(ft ** 2)))}
    out["held_cells"] = held
    out["line"] = (f"torques rel rms held out {out['held']['torques']['rel_rms']:.4f}, all 20 "
                   f"{out['all20']['torques']['rel_rms']:.4f}; net force held out {out['held']['net_force_rel_rms']:.3f}")
    return out


def run_score(a):
    """a run's score on the training and validation splits of A1's cells and clusters (the training files only)."""
    import e4_a3_train as TR
    import e4_water as E4
    from sseft import water as W
    raw = load_bulk(a.bulk)
    dest = os.path.join(raw["out"], "scores", f"{a.variant}_{a.arm}_seed{a.seed}.json")
    if os.path.exists(dest) and not a.again:
        print(f"{dest}: scored already (--again to score it again)")
        return
    cfg, j18, a3, setup, params, rec = load_run(a.variant, a.arm, a.seed, a.bulk)
    K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
    d3 = json.load(open(a3["pins"]))["d3"]
    C, X = TR.cluster_arrays(j18["clusters"], a3["d3"]), TR.cell_arrays(a3["cells"], a3["d3"])
    rung_open = setup["rung_open"]
    rung_cell = E4.in_cell(setup["rung_cell"], W.ang_to_bohr(X["cell"]))
    out = {"variant": a.variant, "arm": a.arm, "seed": int(a.seed), "trained": rec.get("written"),
           "n_params": n_params(params), "model": {k: cfg["model"][k] for k in ("features", "layers")},
           "training_hours": rec["training"]["time"] / 3600, "lbfgs_steps": rec["training"]["options"].get(
               "lbfgs_steps_done"), "lbfgs_stopped": rec["training"]["options"].get("lbfgs_stopped"),
           "splits": {}, "exploratory": True, "data": {"clusters": C["hash"], "cells": X["hash"]}}
    t0 = time.time()
    for which in ("train", "valid"):
        cl, cells, _ = TR.structures(C, X, d3, K, om, which)
        if a.max_cells is not None and which == "train":
            cells = cells[:a.max_cells]
        if a.max_clusters is not None:
            cl = cl[:a.max_clusters]
        Ec, Fc = predict(params, rung_cell, cells, chunk=1)
        fr = [st.info["frame"] for st in cells]
        sc = metrics(Ec, Fc, [st.energy for st in cells], [st.forces for st in cells], [X["positions"][f] for f in fr],
                     [st.n_atoms // 3 for st in cells], X["cell"])
        print(f"  {which}: {len(cells)} cells  [{time.time() - t0:.0f} s]", flush=True)
        El, Fl = predict(params, rung_open, cl, chunk=a.chunk)
        ix = [st.info["index"] for st in cl]
        sl = metrics(El, Fl, [st.energy for st in cl], [st.forces for st in cl], [C["positions"][k] for k in ix],
                     [st.n_atoms // 3 for st in cl])
        print(f"  {which}: {len(cl)} clusters  [{time.time() - t0:.0f} s]", flush=True)
        out["splits"][which] = {"cells": sc, "clusters": sl}
    if not a.no_field:
        out["field"] = field_score(params, setup, cfg, a3, X, d3)
        print(f"  WP5's cells under the field: {out['field'].get('line', out['field'].get('skipped'))}  "
              f"[{time.time() - t0:.0f} s]", flush=True)
    if not a.no_probes:
        import e4_water as E4w
        probes = TR.probes_d3(cfg["data"]["probes"], d3, K, om, a3["d3"])
        out["far_probes"] = probe_numbers(E4w.read_probes(params, rung_open, probes))
        print(f"  far probes: {out['far_probes']['line']}  [{time.time() - t0:.0f} s]", flush=True)
    if rec.get("born"):
        out["born"] = rec["born"]
    out["score_seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    json.dump(out, open(dest + ".tmp", "w"), indent=1)
    os.replace(dest + ".tmp", dest)
    v = out["splits"]["valid"]["cells"]
    print(f"{a.variant} {a.arm} seed {a.seed}: validation cells net force {v['net_force_rmse']:.3f} kcal/mol/A "
          f"({v['net_force_rel']:.1%}), torque {v['torque_rmse']:.3f} kcal/mol ({v['torque_rel']:.1%}); {dest}",
          flush=True)


# --------------------------------------------------------------------------------------------------- the report
# R6 (Vadic, 16 Dec, before any recipe run): the far test probes have no labels (A1 wrote their positions only), so the
# anchors are read from the Born step's record, the training probes' matching error after the step against before it;
# T1's absolute 0.10 has no counterpart on that measure and is dropped
RULES = {"underfit": 0.8, "overfit": 0.5, "lever": 0.15, "target": 0.05, "response_gap": 0.15,
         "born_field": 0.05, "born_probes_ratio": 1.3, "e0_dropout": 1e-6}


def read_scores(out):
    S = {}
    for f in sorted(glob.glob(os.path.join(out, "scores", "*.json"))):
        r = json.load(open(f))
        S.setdefault((r["variant"], r["arm"]), {})[r["seed"]] = r
    return S


def _mean(rs, split, kind, key):
    v = [r["splits"][split][kind][key] for r in rs.values() if split in r["splits"]]
    return float(np.mean(v)) if v else float("nan")


def _extra(rs, *path):
    """the seed mean of a score's optional field (the field's torques, the far probes); nan where absent."""
    v = []
    for r in rs.values():
        x = r
        for k in path:
            x = x.get(k) if isinstance(x, dict) else None
        if isinstance(x, (int, float)):
            v.append(float(x))
    return float(np.mean(v)) if v else float("nan")


def _ref(S, v, arm, refs=None):
    """the reference run of an arm at variant v: its own, or the one of the variant whose E_0 it shares (e0_refs:
    for "same", A3's settings, the registered one)."""
    if (v, arm) in S:
        return (v, arm)
    w = (refs if refs is not None else {"same": "a3"}).get(v)
    return (w, arm) if w is not None and (w, arm) in S else None


def report(S, refs=None):
    """the scores' table and the note's rules (notes/e4-a3-bulk-diagnosis.md sections 3 and 7), read on seed means."""
    lines = ["variant / arm (seeds): params | train cells: E, force, torque | valid cells: E, force (rel), torque (rel)"
             " | valid clusters: E, torque | WP5 field torques held out (rel) | far probes (rel) | h, L-BFGS"]
    for (v, arm), rs in sorted(S.items()):
        r0 = next(iter(rs.values()))
        m = lambda s, k, key: _mean(rs, s, k, key)                                    # noqa: E731
        lines.append(
            f"{v:12s} {arm:16s} ({','.join(str(s) for s in sorted(rs))}): {r0['n_params']:>8d} | "
            f"{m('train', 'cells', 'energy_rmse_per_mol'):.3f} {m('train', 'cells', 'net_force_rmse'):.3f} "
            f"{m('train', 'cells', 'torque_rmse'):.3f} | {m('valid', 'cells', 'energy_rmse_per_mol'):.3f} "
            f"{m('valid', 'cells', 'net_force_rmse'):.3f} ({m('valid', 'cells', 'net_force_rel'):.1%}) "
            f"{m('valid', 'cells', 'torque_rmse'):.3f} ({m('valid', 'cells', 'torque_rel'):.1%}) | "
            f"{m('valid', 'clusters', 'energy_rmse_per_mol'):.3f} {m('valid', 'clusters', 'torque_rmse'):.3f} | "
            f"{_extra(rs, 'field', 'held', 'torques', 'rel_rms'):.3f} | {_extra(rs, 'far_probes', 'interaction_rel'):.3f} | "
            f"{np.mean([r['training_hours'] for r in rs.values()]):.1f} "
            f"{'/'.join(str(r['lbfgs_steps']) + ' ' + str(r['lbfgs_stopped']) for r in rs.values())}")
    read = {}
    tv = lambda v, arm, s: _mean(S[(v, arm)], s, "cells", "torque_rmse")           # noqa: E731
    for arm in ("dagger", "ours_calibrated"):
        if ("a3", arm) in S:
            ratio = tv("a3", arm, "train") / tv("a3", arm, "valid")
            read[f"R1 a3 {arm}: train/valid torque"] = (
                f"{ratio:.2f} -> " + ("underfit (capacity or optimisation)" if ratio >= RULES["underfit"] else
                                      "overfit (data)" if ratio <= RULES["overfit"] else "between"))
    if ("a3", "dagger") in S:
        ref = tv("a3", "dagger", "valid")
        for (v, arm) in S:
            if arm == "dagger" and v != "a3":
                ch = tv(v, arm, "valid") / ref - 1
                read[f"R2 {v} dagger: valid torque against a3's"] = (
                    f"{ch:+.1%} -> " + ("matters" if ch <= -RULES["lever"] else "does not matter"))
    for (v, arm), rs in S.items():
        f_rel, t_rel = _mean(rs, "valid", "cells", "net_force_rel"), _mean(rs, "valid", "cells", "torque_rel")
        if max(f_rel, t_rel) <= RULES["target"]:
            read[f"R3 {v} {arm}"] = f"force {f_rel:.1%}, torque {t_rel:.1%}: within the target"
    for (v, arm) in S:
        if arm == "ours_calibrated" and (v, "dagger") in S:
            g2 = tv(v, arm, "valid") ** 2 - tv(v, "dagger", "valid") ** 2
            gap = float(np.sign(g2) * np.sqrt(abs(g2)))
            read[f"R4 {v}: the response's added torque error (quadrature)"] = (
                f"{gap:.3f} kcal/mol -> " + ("a second problem (the near-range response)" if gap >= RULES["response_gap"]
                                             else "small"))
    # the recipe (section 7): an arm with a Born step, against the calibrated arm and the dagger at the same E_0
    for (v, arm), rs in S.items():
        borns = [r["born"] for r in rs.values() if r.get("born")]
        if not borns:
            continue
        held = _extra(rs, "field", "held", "torques", "rel_rms")
        drop = max(abs(r["field"]["held"]["torques"]["rel_rms"] - r["born"]["held_torque_rel_rms"])
                   for r in rs.values() if r.get("born") and "held" in r.get("field", {})) if np.isfinite(held) else None
        read[f"R5 {v} {arm}: WP5's held-out torques"] = (
            f"{held:.4f} (the Born step's {borns[0]['held_torque_rel_rms']:.4f}, from {borns[0]['start_held_torque_rel_rms']:.4f})"
            + ("" if drop is None else f"; E_0's drop-out {drop:.1e} -> " + ("holds" if drop <= RULES["e0_dropout"]
                                                                               else "BROKEN: E_0 moved the field's forces"))
            + (" -> fixed" if held <= RULES["born_field"] else " -> not fixed"))
        m0, m1 = borns[0].get("matching_start"), borns[0].get("matching_end")
        if m0 and m1:
            # the step starts from the calibrated arm's matched and calibrated read-out (checked against its cache to
            # 1e-4), and the probes are far-field-blind, so this is "against the calibrated arm at the same E_0"
            ratio = m1["probes"] / m0["probes"]
            cr = (borns[0].get("calibration_read_end") or {}).get("trace_ratio_mean")
            read[f"R6 {v} {arm}: the training far probes' matching error, after the Born step against before"] = (
                f"{m1['probes']:.3e} against {m0['probes']:.3e} ({ratio:.2f}x) -> "
                + ("the anchors hold" if ratio <= RULES["born_probes_ratio"] else "the far field gave way")
                + f"; beside, the calibration clusters' {m1['calibration']:.3e} against {m0['calibration']:.3e}"
                + ("" if cr is None else f" (polarisability trace ratio {cr:.4f})"))
        cal = _ref(S, v, "ours_calibrated", refs)
        if cal is not None:
            t, t0 = tv(v, arm, "valid"), tv(*cal, "valid")
            line = f"valid torque {t:.3f} against the calibrated arm's {t0:.3f} -> " + (
                "no zero-field cost" if t <= t0 else "a zero-field cost")
            dag = _ref(S, v, "dagger", refs)
            if dag is not None:
                g2 = t ** 2 - tv(*dag, "valid") ** 2
                gap = float(np.sign(g2) * np.sqrt(abs(g2)))
                line += f"; the response's added error over the dagger {gap:.3f} (the calibrated arm's " + (
                    f"{float(np.sign(t0 ** 2 - tv(*dag, 'valid') ** 2) * np.sqrt(abs(t0 ** 2 - tv(*dag, 'valid') ** 2))):.3f})")
            read[f"R7 {v} {arm}: the zero-field forces"] = line
    return lines, read


def run_report(a):
    raw = load_bulk(a.bulk)
    S = read_scores(raw["out"])
    if not S:
        raise SystemExit(f"no scores in {raw['out']}/scores")
    lines, read = report(S, e0_refs(a.bulk))
    print("\n".join(lines))
    print("\nThe rules (notes/e4-a3-bulk-diagnosis.md section 3):")
    for k, v in read.items():
        print(f"  {k}: {v}")
    path = os.path.join(raw["out"], "report.json")
    json.dump({"table": lines, "rules": read, "thresholds": RULES, "written": time.strftime("%Y-%m-%d %H:%M")},
              open(path, "w"), indent=1)
    print(f"\nwritten {path}")


def run_export_lc(a):
    """the MACE arms' training file at a learning curve's fraction (16 Dec): A3's (e4_a3_train export-mace) restricted to
    fraction_subset's clusters and cells, into data/e4/a3_train_f<pct>.extxyz; the validation file stays A3's."""
    import e4_a3_train as TR
    cfg, j18, a3 = TR.load_config(load_bulk(a.bulk)["base"])
    C, X = TR.cluster_arrays(j18["clusters"], a3["d3"]), TR.cell_arrays(a3["cells"], a3["d3"])
    keep_c, keep_x = fraction_subset(C, X, a.fraction)
    C2 = dict(C, valid=np.array([bool(v) or i not in keep_c for i, v in enumerate(C["valid"])]))
    X2 = dict(X, split=np.array([s if s != "train" else ("train" if f in keep_x else "left_out")
                                 for f, s in enumerate(np.asarray(X["split"]))]))
    frames = TR.mace_frames(C2, X2, "train")
    tag = f"{float(a.fraction):g}".replace(".", "p")
    path = os.path.join(cfg["data"]["dir"], f"a3_train_f{tag}.extxyz")
    if os.path.exists(path) and not a.replace:
        raise SystemExit(f"{path} exists; --replace to write it again")
    TR.write_xyz(path, frames)
    rec = {"fraction_pct": float(a.fraction), "seed": LC_SEED, "clusters": sum(t[5]["kind"] == "cluster" for t in frames),
           "cells": sum(t[5]["kind"] == "cell" for t in frames), "path": path, "written": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(rec, open(path[:-len(".extxyz")] + ".json", "w"), indent=1)
    print(f"{path}: {rec['clusters']} clusters, {rec['cells']} cells")


def run_variants(a):
    raw = load_bulk(a.bulk)
    print(f"base {raw['base']}, runs in {raw['out']}/<variant>")
    for name, v in raw["variants"].items():
        print(f"  {name:12s} {json.dumps({k: x for k, x in (v or {}).items() if k != 'note'})}"
              + (f"  -- {v['note']}" if v and v.get("note") else ""))
    print("tasks: " + " ".join(f"{i}:{t[0]}:{t[1]}:{t[2]}" for i, t in enumerate(tasks(a.bulk))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bulk", default=BULK_CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("born")
    b.add_argument("--variant", required=True)
    b.add_argument("--arm", required=True)
    b.add_argument("--resume", action="store_true", help="from the step's checkpoint (after it stopped on the clock)")
    b.add_argument("--smoke", action="store_true", help="one cell each way, 8 probes, 2 steps; written apart (_smoke)")
    for name in ("train", "score"):
        p = sub.add_parser(name)
        p.add_argument("--variant", required=True)
        p.add_argument("--arm", required=True)
        p.add_argument("--seed", type=int, required=True)
        if name == "score":
            p.add_argument("--no_field", action="store_true", help="leave WP5's cells under the field out")
            p.add_argument("--no_probes", action="store_true", help="leave the far probes out")
            p.add_argument("--chunk", type=int, default=64, help="clusters per evaluation")
            p.add_argument("--max_cells", type=int, default=None, help="score only the first N training cells")
            p.add_argument("--max_clusters", type=int, default=None)
            p.add_argument("--again", action="store_true")
    sub.add_parser("report")
    sub.add_parser("variants")
    x = sub.add_parser("export-lc")
    x.add_argument("--fraction", type=float, required=True)
    x.add_argument("--replace", action="store_true")
    a = ap.parse_args()
    os.chdir(REPO)
    if a.cmd in ("train", "score", "born"):
        import jax
        jax.config.update("jax_enable_x64", True)
        import e4_job17 as J17
        J17.no_gpu_autotune()
        arms = variant_config(a.variant, a.bulk)[2]["arms"]
        if a.arm not in arms:
            raise SystemExit(f"no arm {a.arm!r} ({', '.join(arms)})")
    {"train": run_train, "score": run_score, "born": run_born, "report": run_report,
     "variants": run_variants, "export-lc": run_export_lc}[a.cmd](a)


if __name__ == "__main__":
    main()
