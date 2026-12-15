"""
e4_a3_bulk.py -- exploratory (15 Dec 2026, after A3's reading; notes/e4-a3-bulk-diagnosis.md): why our arms' bulk
rigid-body forces are about 5x the MACE family's (T3b, read beside: molecular torques 0.43 kcal/mol for the calibrated
arm, 0.37 for the dagger, 0.08-0.09 for MACE, MACE-LES and PolarMACE).

    python scripts/e4_a3_bulk.py score --variant a3 --arm dagger --seed 0       # a registered A3 run (no training)
    python scripts/e4_a3_bulk.py train --variant f128 --arm dagger --seed 0     # a variant's run, then its score
    python scripts/e4_a3_bulk.py score --variant f128 --arm dagger --seed 0
    python scripts/e4_a3_bulk.py report                                         # every score, and the rules' readings
    python scripts/e4_a3_bulk.py variants                                       # the variants and their overrides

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
    over = {k: v for k, v in (raw["variants"][name] or {}).items() if k != "note"}
    bad = set(over) - set(OVERRIDABLE)
    if bad:
        raise SystemExit(f"variant {name}: only {OVERRIDABLE} may be overridden, not {sorted(bad)}")
    for sec in ("model", "training"):
        _check_keys(cfg[sec], over.get(sec, {}), f"{name}.{sec}")
    a3_over = dict(over.get("a3", {}))
    extra = {k: a3_over.pop(k) for k in ("lbfgs_max_hours",) if k in a3_over}
    _check_keys(a3, a3_over, f"{name}.a3")
    cfg = E4.merge(cfg, {k: over[k] for k in ("model", "training") if k in over})
    a3 = E4.merge(a3, a3_over)
    a3.update(extra)
    a3["out"] = os.path.join(raw["out"], name)
    if os.path.abspath(a3["out"]) == os.path.abspath(TR.load_config(raw["base"])[2]["out"]):
        raise SystemExit(f"variant {name}: its runs would go to the registered runs' directory")
    return cfg, j18, a3, over


def tasks(path=BULK_CONFIG):
    """the default task list: [(variant, arm, seed)], one an array task (run_a3_bulk.sh)."""
    out = []
    for t in load_bulk(path)["tasks"]:
        v, arm, seed = t.split(":")
        out.append((v, arm, int(seed)))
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
    setup = TR.arm_setup(a.arm, cfg, j18, a3)
    kw = TR.fit_kwargs(cfg, a3, setup, a.seed)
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
           "data": setup["data"], "matching": setup["match"],
           "training": {"time": time.time() - t0, "history": info["history"], "options": info["training_options"]},
           "written": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(rec, open(stem + ".json.tmp", "w"), indent=1, default=str)
    os.replace(stem + ".json.tmp", stem + ".json")
    o = info["training_options"]
    print(f"{a.variant} {a.arm} seed {a.seed}: {rec['n_params']} parameters, {time.time() - t0:.0f} s; L-BFGS "
          f"{o.get('lbfgs_steps_done')} steps ({o.get('lbfgs_stopped')}); {stem}.json", flush=True)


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
    out["score_seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    json.dump(out, open(dest + ".tmp", "w"), indent=1)
    os.replace(dest + ".tmp", dest)
    v = out["splits"]["valid"]["cells"]
    print(f"{a.variant} {a.arm} seed {a.seed}: validation cells net force {v['net_force_rmse']:.3f} kcal/mol/A "
          f"({v['net_force_rel']:.1%}), torque {v['torque_rmse']:.3f} kcal/mol ({v['torque_rel']:.1%}); {dest}",
          flush=True)


# --------------------------------------------------------------------------------------------------- the report
RULES = {"underfit": 0.8, "overfit": 0.5, "lever": 0.15, "target": 0.05, "response_gap": 0.15}


def read_scores(out):
    S = {}
    for f in sorted(glob.glob(os.path.join(out, "scores", "*.json"))):
        r = json.load(open(f))
        S.setdefault((r["variant"], r["arm"]), {})[r["seed"]] = r
    return S


def _mean(rs, split, kind, key):
    v = [r["splits"][split][kind][key] for r in rs.values() if split in r["splits"]]
    return float(np.mean(v)) if v else float("nan")


def report(S):
    """the scores' table and the note's rules (notes/e4-a3-bulk-diagnosis.md section 3), read on seed means."""
    lines = ["variant / arm (seeds): params | train cells: E, force, torque | valid cells: E, force (rel), torque (rel)"
             " | valid clusters: E, torque | h, L-BFGS"]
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
    return lines, read


def run_report(a):
    raw = load_bulk(a.bulk)
    S = read_scores(raw["out"])
    if not S:
        raise SystemExit(f"no scores in {raw['out']}/scores")
    lines, read = report(S)
    print("\n".join(lines))
    print("\nThe rules (notes/e4-a3-bulk-diagnosis.md section 3):")
    for k, v in read.items():
        print(f"  {k}: {v}")
    path = os.path.join(raw["out"], "report.json")
    json.dump({"table": lines, "rules": read, "thresholds": RULES, "written": time.strftime("%Y-%m-%d %H:%M")},
              open(path, "w"), indent=1)
    print(f"\nwritten {path}")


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
    for name in ("train", "score"):
        p = sub.add_parser(name)
        p.add_argument("--variant", required=True)
        p.add_argument("--arm", required=True)
        p.add_argument("--seed", type=int, required=True)
        if name == "score":
            p.add_argument("--chunk", type=int, default=64, help="clusters per evaluation")
            p.add_argument("--max_cells", type=int, default=None, help="score only the first N training cells")
            p.add_argument("--max_clusters", type=int, default=None)
            p.add_argument("--again", action="store_true")
    sub.add_parser("report")
    sub.add_parser("variants")
    a = ap.parse_args()
    os.chdir(REPO)
    if a.cmd in ("train", "score"):
        import jax
        jax.config.update("jax_enable_x64", True)
        import e4_job17 as J17
        J17.no_gpu_autotune()
        arms = variant_config(a.variant, a.bulk)[2]["arms"]
        if a.arm not in arms:
            raise SystemExit(f"no arm {a.arm!r} ({', '.join(arms)})")
    {"train": run_train, "score": run_score, "report": run_report, "variants": run_variants}[a.cmd](a)


if __name__ == "__main__":
    main()
