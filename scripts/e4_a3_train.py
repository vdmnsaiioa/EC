"""
e4_a3_train.py -- Phase A, A3: the training of every arm on A1's labels (notes/e4-a2-registration.md section 4), at
revPBE0-D3(0).  The four harness arms train here (job 20's protocol, configs/e4_a3.yaml); the five MACE arms train with
baselines/mace/train.sh on the files `export-mace` writes (run_a3_mace.sh).

    python scripts/e4_a3_train.py probe --arm ours [--adam 20 --lbfgs 4]   # exploratory: timing and memory
    python scripts/e4_a3_train.py train --arm ours --seed 0                 # refused until A2a is registered
    python scripts/e4_a3_train.py export-mace                               # data/e4/a3_{train,valid}.extxyz
    python scripts/e4_a3_train.py guard                                     # exit 0 once registered (the batch scripts)
    python scripts/e4_a3_train.py data                                      # the training set's counts, no JAX

The training set, every arm the same:
- A1's clusters (data/e4/a1_clusters.npz, WP1): job 18's training split; the every-tenth validation split is held out
  for the MACE arms' checkpoint choice, as in jobs 18-20.
- A1's cells (results/e4_a1/a1_cells_n64.npz, WP2): the 180 training cells; the 30 validation cells go with the
  clusters' validation split.
- The labels: revPBE0 (energies relative to the monomer) plus D3 with zero damping, two-body (WP3's d3zero), the
  truth A2a registers.  The harness arms' dispersion pins are D3's C6 and C8 (results/e4_a1/pins.json, v0.0.54), with
  the rungs' C8 band switched on, so that their far tail is D3's own.
- Our arms' read-out is matched on A1's far probes (data/e4/a1_probes.npz, D3 added the same way) and held through
  training (job 20); the calibrated arm then also on the calibration clusters' polarisability (D1: clusters only).

The objective is job 20's over the clusters and the cells together (sseft.train.fit_mixed): energies per atom with each
structure once, rigid-body forces, Adam 3000 steps with 32 clusters and 3 cells a step, then L-BFGS to A2a's stopping
rule (the loss falls by less than 0.1 % over 10 steps; at most 500).

`probe` trains nothing to keep: a few Adam and L-BFGS steps on the training set, each timed (synchronised), with the
device's peak memory, into results/e4_a3_train/probe_<arm>.json -- how long a run takes on this hardware, before it
is committed.  It reads no test structure and is exempt from the guard, as A3's cost probe and --dry were.
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

CONFIG = "configs/e4_a3.yaml"
EV_PER_HARTREE = 27.211386245988
BOHR_A = 0.529177210903                                   # A per bohr
EV_ANG_PER_HARTREE_BOHR = EV_PER_HARTREE / BOHR_A
MACE_ARMS = ("mace", "maceles", "maceles_patched", "lesdip", "polarmace")


# --------------------------------------------------------------------------------------------------- the config
def load_config(path=CONFIG):
    """(e4_water's configuration with the file's sections over its defaults, the job18 section, the a3 section)."""
    import yaml
    import e4_water as E4
    raw = yaml.safe_load(open(path)) or {}
    j18, a3 = raw.pop("job18", None) or {}, raw.pop("a3", None) or {}
    unknown = set(raw) - set(E4.DEFAULTS) - {"experiment"}
    if unknown:
        raise ValueError(f"unknown sections in {path}: {sorted(unknown)}")
    if not a3.get("arms"):
        raise ValueError(f"{path}: no a3.arms")
    return E4.merge(E4.DEFAULTS, {k: v for k, v in raw.items() if k != "experiment"}), j18, a3


# -------------------------------------------------------------------------------------------------- the data (NumPy)
def _unragged(cat, off):
    return [np.asarray(cat[off[i]:off[i + 1]]) for i in range(len(off) - 1)]


def cluster_arrays(path, variant="d3zero"):
    """A1's clusters with D3 added: {positions [A], energy [hartree], forces [hartree/bohr], dipole [e A], valid (bool),
    calibration_index, site_q, site_gamma, hash}; the energies relative to the monomer, revPBE0 plus the D3 variant."""
    d = np.load(path, allow_pickle=False)
    off = np.asarray(d["train_offsets"], int)
    for k in (f"train_{variant}_energy", f"train_{variant}_forces"):
        if k not in d.files:
            raise SystemExit(f"{path}: no {k} (scripts/e4_a1.py assemble adds WP3's D3 to the clusters)")
    P = _unragged(d["train_positions"], off)
    F = _unragged(np.asarray(d["train_forces"]) + np.asarray(d[f"train_{variant}_forces"]), off)
    E = np.asarray(d["train_energy"], float) + np.asarray(d[f"train_{variant}_energy"], float)
    meta = json.loads(str(d["meta"]))
    return {"positions": P, "energy": E, "forces": F, "dipole": np.asarray(d["train_dipole"], float),
            "valid": np.asarray(d["train_valid"], bool), "calibration_index": np.asarray(d["calibration_index"], int),
            "site_q": np.asarray(d["site_q"], float), "site_gamma": float(d["site_gamma"]),
            "hash": f"{meta['hash']}_{variant}", "path": path}


def cell_arrays(path, variant="d3zero"):
    """A1's cells with D3 added: {positions [A], cell [A], energy [hartree], forces [hartree/bohr], dipole [e A],
    split, site_q, site_gamma, hash}."""
    d = np.load(path, allow_pickle=False)
    for k in (f"{variant}_energy", f"{variant}_forces"):
        if k not in d.files:
            raise SystemExit(f"{path}: no {k}")
    E = np.asarray(d["energy"], float) + np.asarray(d[f"{variant}_energy"], float)
    F = np.asarray(d["forces"], float) + np.asarray(d[f"{variant}_forces"], float)
    h = hashlib.sha256(np.ascontiguousarray(d["positions"]).tobytes() + E.tobytes()).hexdigest()[:16]
    return {"positions": np.asarray(d["positions"], float), "cell": np.asarray(d["cell"], float), "energy": E,
            "forces": F, "dipole": np.asarray(d["dipole"], float), "split": np.asarray(d["split"]).astype(str),
            "site_q": np.asarray(d["site_q"], float), "site_gamma": float(d["site_gamma"]), "hash": f"{h}_{variant}",
            "path": path}


def counts(C, X):
    tr, va = int((~C["valid"]).sum()), int(C["valid"].sum())
    return {"clusters_train": tr, "clusters_valid": va, "cells_train": int((X["split"] == "train").sum()),
            "cells_valid": int((X["split"] == "valid").sum()), "calibration": int(len(C["calibration_index"]))}


# ------------------------------------------------------------------------------------------ the harness's structures
def with_d3(rung):
    """a rung whose dispersion is pinned, with D3's C8 band on beside its C6 band (v0.0.54); others unchanged."""
    return replace(rung, dispersion8=True, pin_alpha2=True) if (rung.dispersion and rung.pin_alpha) else rung


def structures(C, X, d3, K, om, which="train"):
    """(clusters, cells) as harness Structures, A1's site model and D3's pins on every one: the training split, or the
    validation split (which="valid")."""
    from sseft import water as W
    pick = ~C["valid"] if which == "train" else C["valid"]
    cl = [W.water_structure(C["positions"][k], energy=float(C["energy"][k]), forces=np.asarray(C["forces"][k]),
                            pinned_q=False, info={"index": int(k)}) for k in np.flatnonzero(pick)]
    W.pin_rigid_site_model(cl, C["site_q"], C["site_gamma"], K, om)
    cells = []
    for f in np.flatnonzero(X["split"] == which):
        st = W.water_structure(X["positions"][f], energy=float(X["energy"][f]), forces=X["forces"][f], pinned_q=False,
                               info={"frame": int(f)})
        st.cell, st.pbc = W.ang_to_bohr(X["cell"]), True
        cells.append(st)
    W.pin_rigid_site_model(cells, X["site_q"], X["site_gamma"], K, om)
    rep = W.pin_d3_dispersion(cl + cells, d3, K, om)
    return cl, cells, rep


def probes_d3(path, d3, K, om, variant="d3zero"):
    """A1's far probes (e4_water.load_probes) with D3 added to the training probes' interaction labels (the probe's
    D3 less its core's, energies and forces, as load_probes subtracts the core) and D3's pins on every structure; the
    hash tagged with the variant, so that a read-out matched on them is cached apart from one without D3."""
    import e4_water as E4
    from sseft import water as W
    P = E4.load_probes(path, K, om)
    d = np.load(path, allow_pickle=False)
    off = np.asarray(d["train_offsets"], int)
    for i, st in enumerate(P["train"]):
        n = (off[i + 1] - off[i]) // 3
        st.energy = float(st.energy + d[f"train_{variant}_energy"][i] - d[f"train_{variant}_E_core"][i])
        f = np.array(d[f"train_{variant}_forces"][off[i]:off[i + 1]], float)
        f[:3 * (n - 1)] -= d[f"train_{variant}_F_core"][off[i] - 3 * i:off[i + 1] - 3 * (i + 1)]
        st.forces = np.asarray(st.forces, float) + f
    every = P["train"] + P["test"] + (P["trimers"]["structures"] + P["trimers"]["pairs"] if "trimers" in P else [])
    W.pin_d3_dispersion(every, d3, K, om)
    P["hash"] = f"{P['hash']}_{variant}"
    return P


# ---------------------------------------------------------------------------------------------- one arm's training
def arm_setup(arm, cfg, j18, a3, verbose=True):
    """everything an arm's run needs: its rungs (open and in A1's cells), the two training groups, the energy scale,
    the matched (and calibrated) read-out to hold, and the records of the data and the pins."""
    import e4_water as E4
    import e4_job18 as J18
    from sseft import train as T
    spec = a3["arms"][arm]
    K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
    d3 = json.load(open(a3["pins"]))["d3"]
    C, X = cluster_arrays(j18["clusters"], a3["d3"]), cell_arrays(a3["cells"], a3["d3"])
    clusters, cells, pins = structures(C, X, d3, K, om)
    cell_bohr = np.asarray(cells[0].cell)
    _, rung_open = (with_d3(r) for r in E4.rungs_for(spec["rung"], cfg, cell_bohr))
    rung_open = E4.warm_started(spec["rung"], rung_open, clusters)
    rung_cell = replace(rung_open, periodic=True)             # rungs_for's open rung keeps the cell's k-grid and solver
    scale = T.energy_scale(clusters + cells)
    readout, match = None, None
    if spec.get("match"):
        probes = probes_d3(cfg["data"]["probes"], d3, K, om, a3["d3"])
        _, base_open = (with_d3(r) for r in E4.rungs_for(spec["match"], cfg, cell_bohr))
        base_open = E4.warm_started(spec["match"], base_open, clusters)
        block = None
        if spec.get("calibration"):
            Cj = J18.load_clusters(j18["clusters"])
            block = J18.calibration_block(base_open, Cj, spec["calibration"], K, om)
        readout, match = E4.matched(spec["match"], base_open, probes, scale, cfg, a3["out"], liquid=block)
        match = {**match, "matched_rung": spec["match"], "probes_hash": probes["hash"],
                 "calibrated": block is not None}
    if verbose:
        print(f"{arm}: {spec['rung']}, {len(clusters)} clusters and {len(cells)} cells (training), energy scale "
              f"{scale * 627.5094740631:.4f} kcal/mol per atom; D3 pins C6, C8 to {pins['c6_max_rel_error']:.1e}, "
              f"{pins['c8_max_rel_error']:.1e}" + ("; read-out held from " + spec["match"] if readout is not None else ""),
              flush=True)
    return {"spec": spec, "rung_open": rung_open, "rung_cell": rung_cell, "groups": [(rung_open, clusters),
                                                                                     (rung_cell, cells)],
            "scale": scale, "readout": readout, "match": match, "pins": pins,
            "data": {"clusters": C["hash"], "cells": X["hash"], **counts(C, X)}}


def fit_kwargs(cfg, a3, setup, seed):
    import e4_water as E4
    tr = cfg["training"]
    ad, lb, ls = tr["adam"], tr["lbfgs"], tr["loss"]
    kw = dict(seed=int(seed), steps=int(ad["steps"]), lr=float(ad["learning_rate"]),
              lr_final_ratio=float(ad["final_learning_rate_ratio"]), adam_b1=float(ad["beta1"]),
              adam_b2=float(ad["beta2"]), adam_eps=float(ad["epsilon"]), w_energy=float(ls["energy_weight"]),
              w_force=float(ls["force_weight"]), force_mode=ls["forces"],
              batch_sizes=[int(ad["batch_size"]), int(a3["cell_batch"])], lbfgs_steps=int(lb["steps"]),
              lbfgs_chunks=[int(lb["chunk_size"]), int(a3["cell_chunk"])], lbfgs_memory=int(lb["memory_size"]),
              lbfgs_max_linesearch_steps=int(lb["max_linesearch_steps"]), scale=setup["scale"],
              lbfgs_stop_window=int(a3["lbfgs_stop"]["window"]), lbfgs_stop_rel=float(a3["lbfgs_stop"]["rel"]),
              readout_init=setup["readout"], verbose=True)
    c = E4.CHARGE_LR.get(setup["spec"]["rung"], 1.0)
    if c != 1.0:
        kw["charge_lr_scale"] = float(c)
    return kw


def device_record():
    import jax
    dev = jax.devices()[0]
    rec = {"jax": jax.__version__, "device": str(dev), "platform": dev.platform}
    try:
        ms = dev.memory_stats() or {}
        rec.update({k: (ms[m] / 2 ** 30 if m in ms else None) for k, m in (("peak_gib", "peak_bytes_in_use"),
                                                                             ("limit_gib", "bytes_limit"))})
    except Exception:                                   # noqa: BLE001 -- CPU backends have none
        pass
    return rec


def run_probe(a):
    """exploratory: a few timed Adam and L-BFGS steps of an arm on the training set (no guard; nothing kept but the
    timing).  The projection uses the configured step counts; L-BFGS's at its cap of 500 (the rule stops it earlier)."""
    import sseft
    from sseft import train as T
    cfg, j18, a3 = load_config(a.config)
    t0 = time.time()
    setup = arm_setup(a.arm, cfg, j18, a3)
    t_setup = time.time() - t0
    kw = fit_kwargs(cfg, a3, setup, 0)
    kw.update(steps=int(a.adam), lbfgs_steps=int(a.lbfgs), lbfgs_stop_window=0, time_steps=True, verbose=False)
    _, info = T.fit_mixed(setup["groups"], **kw)
    adam, lb = info["adam_step_seconds"], info["lbfgs_step_seconds"]
    a_s = float(np.median(adam[1:])) if len(adam) > 1 else None          # the first carries the compilation
    l_s = float(np.median(lb[1:])) if len(lb) > 1 else None
    n_adam, n_lb = int(cfg["training"]["adam"]["steps"]), int(cfg["training"]["lbfgs"]["steps"])
    rec = {"arm": a.arm, "sseft": sseft.__version__, **device_record(), "setup_seconds": t_setup,
           "adam_first_seconds": adam[0] if adam else None, "adam_step_seconds": a_s,
           "lbfgs_first_seconds": lb[0] if lb else None, "lbfgs_step_seconds": l_s,
           "projected_hours_at_cap": None if a_s is None or l_s is None else (n_adam * a_s + n_lb * l_s) / 3600,
           "data": setup["data"], "groups": info["training_options"]["groups"], "written": time.strftime("%Y-%m-%d %H:%M")}
    os.makedirs(a3["out"], exist_ok=True)
    path = os.path.join(a3["out"], f"probe_{a.arm}.json")
    json.dump(rec, open(path, "w"), indent=1)
    print(f"{a.arm}: Adam {a_s} s a step, L-BFGS {l_s} s a step (first steps {rec['adam_first_seconds']}, "
          f"{rec['lbfgs_first_seconds']} s); peak {rec.get('peak_gib')} GiB; a run at the cap about "
          f"{rec['projected_hours_at_cap']} h; {path}", flush=True)


def run_train(a):
    """an arm's run on one seed, after the registration: parameters and the record into results/e4_a3_train/."""
    import jax
    import sseft
    import e4_a3 as A3
    from sseft import train as T
    reg = A3.require_registered(REPO, f"train {a.arm}")
    cfg, j18, a3 = load_config(a.config)
    stem = os.path.join(a3["out"], f"{a.arm}_seed{a.seed}")
    if os.path.exists(stem + ".json"):
        print(f"{a.arm} seed {a.seed}: done already ({stem}.json)")
        return
    setup = arm_setup(a.arm, cfg, j18, a3)
    kw = fit_kwargs(cfg, a3, setup, a.seed)
    t0 = time.time()
    params, info = T.fit_mixed(setup["groups"], **kw)
    os.makedirs(a3["out"], exist_ok=True)
    with open(stem + ".params.pkl.tmp", "wb") as fh:
        pickle.dump(jax.tree_util.tree_map(np.asarray, params), fh)
    os.replace(stem + ".params.pkl.tmp", stem + ".params.pkl")
    rec = {"arm": a.arm, "seed": int(a.seed), "rung": setup["spec"]["rung"], "sseft": sseft.__version__,
           **device_record(), "registration": {k: reg[k] for k in ("commit", "time", "why")},
           "rung_open": repr(setup["rung_open"]), "data": setup["data"], "d3_pins": setup["pins"],
           "matching": setup["match"], "training": {"time": time.time() - t0, "history": info["history"],
                                                    "options": info["training_options"]}, "config": a.config}
    json.dump(rec, open(stem + ".json.tmp", "w"), indent=1, default=str)
    os.replace(stem + ".json.tmp", stem + ".json")
    o = info["training_options"]
    print(f"{a.arm} seed {a.seed}: {time.time() - t0:.0f} s; L-BFGS {o.get('lbfgs_steps_done')} steps "
          f"({o.get('lbfgs_stopped')}), objective {o.get('objective_start'):.4e} -> {o.get('objective_end'):.4e}; "
          f"{stem}.json", flush=True)


# ------------------------------------------------------------------------------------------------- the MACE arms
def mace_frames(C, X, which="train"):
    """[(positions A, energy eV, forces eV/A, dipole e A, cell A or None, tags)] of the clusters' and the cells' split."""
    pick = ~C["valid"] if which == "train" else C["valid"]
    out = [(C["positions"][k], C["energy"][k] * EV_PER_HARTREE, C["forces"][k] * EV_ANG_PER_HARTREE_BOHR,
            C["dipole"][k], None, {"n_mol": len(C["positions"][k]) // 3, "kind": "cluster", "index": int(k)})
           for k in np.flatnonzero(pick)]
    out += [(X["positions"][f], X["energy"][f] * EV_PER_HARTREE, X["forces"][f] * EV_ANG_PER_HARTREE_BOHR,
             X["dipole"][f], X["cell"], {"n_mol": len(X["positions"][f]) // 3, "kind": "cell", "frame": int(f)})
            for f in np.flatnonzero(X["split"] == which)]
    return out


def write_xyz(path, frames):
    """MACE's extxyz (scripts/e4_job19.py's format; periodic frames with their Lattice): REF_energy (eV, relative to
    the monomers: E0s zero), REF_forces (eV/A), REF_dipole (e A).  Written atomically."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        for pos, E, F, mu, cell, tags in frames:
            box = ("pbc=\"F F F\"" if cell is None else
                   "Lattice=\"" + " ".join(f"{x:.10f}" for x in np.asarray(cell).ravel()) + "\" pbc=\"T T T\"")
            head = (f'Properties=species:S:1:pos:R:3:REF_forces:R:3 REF_dipole="{mu[0]:.10f} {mu[1]:.10f} {mu[2]:.10f}" '
                    f"{box} REF_energy={E:.12f}" + "".join(f" {k}={v}" for k, v in tags.items()))
            fh.write(f"{len(pos)}\n{head}\n")
            for s_, (x, y, z), f in zip(np.tile(["O", "H", "H"], len(pos) // 3), pos, F):
                fh.write(f"{s_} {x:.10f} {y:.10f} {z:.10f} {f[0]:.10f} {f[1]:.10f} {f[2]:.10f}\n")
    os.replace(tmp, path)
    return path


def run_export(a):
    cfg, j18, a3 = load_config(a.config)
    C, X = cluster_arrays(j18["clusters"], a3["d3"]), cell_arrays(a3["cells"], a3["d3"])
    out = {}
    for which in ("train", "valid"):
        path = os.path.join(cfg["data"]["dir"], f"a3_{which}.extxyz")
        if os.path.exists(path) and not a.replace:
            raise SystemExit(f"{path} exists; --replace to write it again")
        fr = mace_frames(C, X, which)
        write_xyz(path, fr)
        out[which] = {"path": path, "frames": len(fr), "clusters": sum(t[5]["kind"] == "cluster" for t in fr),
                      "cells": sum(t[5]["kind"] == "cell" for t in fr)}
    rec = {"written": time.strftime("%Y-%m-%d %H:%M"), "d3": a3["d3"], "clusters": C["hash"], "cells": X["hash"], **out}
    json.dump(rec, open(os.path.join(cfg["data"]["dir"], "a3_extxyz.json"), "w"), indent=1)
    print("; ".join(f"{w}: {v['frames']} frames ({v['clusters']} clusters, {v['cells']} cells), {v['path']}"
                    for w, v in out.items()))


def run_data(a):
    cfg, j18, a3 = load_config(a.config)
    C, X = cluster_arrays(j18["clusters"], a3["d3"]), cell_arrays(a3["cells"], a3["d3"])
    print(json.dumps({"clusters": C["hash"], "cells": X["hash"], **counts(C, X)}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--arm", required=True)
    p.add_argument("--adam", type=int, default=20)
    p.add_argument("--lbfgs", type=int, default=4)
    t = sub.add_parser("train")
    t.add_argument("--arm", required=True)
    t.add_argument("--seed", type=int, required=True)
    e = sub.add_parser("export-mace")
    e.add_argument("--replace", action="store_true")
    sub.add_parser("guard")
    sub.add_parser("data")
    a = ap.parse_args()
    os.chdir(REPO)
    if a.cmd in ("probe", "train"):
        import jax
        jax.config.update("jax_enable_x64", True)
        arms = load_config(a.config)[2]["arms"]
        if a.arm not in arms:
            raise SystemExit(f"no arm {a.arm!r} ({', '.join(arms)})")
    if a.cmd == "probe":
        run_probe(a)
    elif a.cmd == "train":
        run_train(a)
    elif a.cmd == "export-mace":
        run_export(a)
    elif a.cmd == "guard":
        import e4_a3 as A3
        r = A3.registration(REPO)
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["registered"] else 3)
    else:
        run_data(a)


if __name__ == "__main__":
    main()
