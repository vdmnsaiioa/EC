#!/usr/bin/env python
"""e4_a3_read.py -- Phase A, A3: every arm's predictions on A2a's test structures, then the registered readings
(notes/e4-a2-registration.md section 6).  Written 14 Dec 2026, after the registration and the training, before any
test label was read (Vadic: "submit the prediction jobs for the trained models now, and as soon as we have labels you
do the analysis").

The predictions are model-only: positions from the test structures' own files, never a label --
  job 17's pairs (data/e4/job17_wb97mv.npz's A and B: T1, T8b) and their T0 construction at 1000 A,
  job 18's test clusters of 6, 16, 32 (data/e4/job18_clusters.npz: T8) and job 19's response set
  (data/e4/job19_response.npz's positions: T2) -- the structures A3's test_small, test_medium, test_large label
  (scripts/e4_job19.py label_items, the same files),
  test_n64's 30 frames (T3b; the first 10 T3a's and T5's), and A3's 12 slabs (scripts/e4_a3.py unit_structure "t4").
The readings compare them with A3's assembled labels (results/e4_a3/a3_<set>.npz, scripts/e4_a3.py assemble), NumPy
only, on the login node.

    python scripts/e4_a3_read.py predict --arm ours_calibrated --seed 0 [--parts t0,clusters,response,cells,slabs,field]
        env ec, CPU: one of our four arms (results/e4_a3_train/<arm>_seed<S>.params.pkl), each part into
        results/e4_a3_read/ours/<arm>_seed<S>/<part>.npz; a part already written is skipped
    python baselines/mace/job19_read.py <model> --device cpu --out_dir results/e4_a3_read/mace/read   (and --t0)
    python baselines/mace/a3_periodic.py <model>          env mace-polar: a MACE arm on the cells and the slabs
    python scripts/e4_a3_read.py read [--out results/e4_a3_read/readings.json]

Units in the prediction files: energies hartree (an interaction: the structure less its molecules alone, as the labels
are relative to the monomer), forces hartree/bohr, dipoles e A, polarisabilities A^3, T0's energies kcal/mol.
Fields: the model's E_ext is the physical field (-E.M), the same sign as VASP's EFIELD_PEAD (T5's dry run: dF = +Z* E,
slope 1.01) and its EFIELD on a slab (A0's dmu_z > 0 at +0.1 V/A); 1 au of field = 51.422 V/A.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

OUT = "results/e4_a3_read"
PARTS = ("t0", "clusters", "response", "cells", "slabs", "field")
OUR_ARMS = ("ours", "ours_calibrated", "dagger", "learned_q")
V_A_PER_AU = 51.42206747632595                         # V/A per atomic unit of electric field (E_h / (e a_0))
BOHR = 0.529177210903                                   # A
HARTREE_KCAL = 627.5094740631
T5_FIELD = 0.03                                         # V/A along z: A3's T5 runs (A3_FIELD=0.03; checked on reading)


# ----------------------------------------------------------------------------------------------- one of our arms
def load_ours(arm, seed, config=None):
    """{params, rung_open, rung_cell, pin, K, ...} of one of our A3 runs, the rung rebuilt as e4_a3_train.arm_setup
    builds it (its matching skipped: the held read-out is in the parameters) and checked against the run's record."""
    import copy
    import pickle
    import jax
    import e4_a3_train as TR
    import e4_job17 as J17
    from sseft import water as W
    J17.no_gpu_autotune()
    cfg, j18, a3 = TR.load_config(config or TR.CONFIG)
    stem = os.path.join(a3["out"], f"{arm}_seed{seed}")
    if not os.path.exists(stem + ".params.pkl"):
        raise SystemExit(f"{stem}.params.pkl: not trained")
    rec = json.load(open(stem + ".json"))
    a3l = copy.deepcopy(a3)
    for k in ("match", "calibration"):
        a3l["arms"][arm].pop(k, None)
    setup = TR.arm_setup(arm, cfg, j18, a3l, verbose=False)
    if repr(setup["rung_open"]) != rec["rung_open"]:
        raise SystemExit(f"{arm} seed {seed}: the rebuilt rung is not the run's\n  {setup['rung_open']!r}\n  "
                         f"{rec['rung_open']}")
    with open(stem + ".params.pkl", "rb") as fh:
        params = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(fh))
    K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
    d3 = json.load(open(a3["pins"]))["d3"]
    C, X = TR.cluster_arrays(j18["clusters"], a3["d3"]), TR.cell_arrays(a3["cells"], a3["d3"])

    def pin(P_list, cell=None):
        """harness Structures at positions (A), open or in `cell` (A), with A1's site model and D3's pins, as the
        training's (e4_a3_train.structures)."""
        sts = []
        for p in P_list:
            st = W.water_structure(np.asarray(p, float), pinned_q=False)
            if cell is not None:
                st.cell, st.pbc = W.ang_to_bohr(np.asarray(cell, float)), True
            sts.append(st)
        src = X if cell is not None else C
        W.pin_rigid_site_model(sts, src["site_q"], src["site_gamma"], K, om)
        W.pin_d3_dispersion(sts, d3, K, om)
        return sts
    return {"arm": arm, "seed": int(seed), "params": params, "rung_open": setup["rung_open"],
            "rung_cell": setup["rung_cell"], "pin": pin, "K": K, "record": stem + ".json",
            "registration": rec.get("registration")}


def _one(st, K):
    from sseft import structure as S
    return {k: v[0] for k, v in S.pad_batch([st], n_freq=K).items()}


def part_t0(m):
    """T0 (job 19's K19.0): job 17's pairs with B at 1000 A, their interaction (kcal/mol); the lone molecule in 8
    orientations, its whole energy (kcal/mol)."""
    import e4_job19 as J19
    inter, rot = J19.t0_ours(m["params"], m["rung_open"], m["pin"], J19.t0_frames(J19.PAIRS19, J19.T0_GAP),
                             np.load(J19.TEST_TRUTH)["monomer_positions"])
    return {**{f"n{n}_inter": np.asarray(v) for n, v in inter.items()}, "rot_E": np.asarray(rot),
            "gap": np.array(J19.T0_GAP)}


def part_clusters(m, chunk=4):
    """T1 and T8b: job 17's pairs, E_A, E_B and E_AB at every gap; T8: job 18's test clusters of 6, 16, 32, each one's
    interaction; hartree."""
    import e4_job17 as J17
    import e4_job19 as J19
    from sseft import train as TT
    p, rung, pin = m["params"], m["rung_open"], m["pin"]
    E = lambda P: TT.predict_energies(p, rung, pin(P), chunk=chunk)               # noqa: E731
    out, t0 = {}, time.time()
    T = J17.load_truth(J19.PAIRS19)
    out["gaps"] = np.asarray(T["gaps"], float)
    for n, c in T["clusters"].items():
        A, B = np.asarray(c["A"]), np.asarray(c["B"])
        P, G = B.shape[:2]
        out[f"n{n}_E_A"] = E(list(A))
        out[f"n{n}_E_B"] = E([B[q, 0] for q in range(P)])
        out[f"n{n}_E_AB"] = E([np.concatenate([A[q], B[q, g]]) for q in range(P) for g in range(G)]).reshape(P, G)
        print(f"  pairs {n} + {n}: {P} at {G} gaps  [{time.time() - t0:.0f} s]", flush=True)
    d = np.load(J19.CLUSTERS, allow_pickle=False)
    Tc = J19.unragged(np.asarray(d["test_positions"]), np.asarray(d["test_offsets"]))
    size = np.asarray(d["test_size"], int)
    idx = np.flatnonzero(np.isin(size, J19.TEST19_SIZES))
    out.update(test_index=idx, test_size=size[idx], test_E=E([Tc[k] for k in idx]))
    print(f"  {len(idx)} test clusters  [{time.time() - t0:.0f} s]", flush=True)
    return out


def part_response(m):
    """T2: job 19's response set (the monomer and the test clusters with a polarisability): the whole dipole (the
    charges' and the read-out's at zero field, e A) and the response to a uniform field (A^3), by central differences
    of the whole induced dipole (e4_job17p.run_harness's, v0.0.49)."""
    import jax
    import e4_job17p as J17P
    import e4_job19 as J19
    from sseft import model as M
    p, rung = m["params"], m["rung_open"]
    R = J17P.load_response(J19.RESP19)
    structs = m["pin"](R["positions"])
    h = J17P.DELTA / J17P.BOHR_PER_ANGSTROM ** 2
    dip = jax.jit(lambda b, ext: M.whole_induced_dipole(p, rung, {**b, "E_ext": ext}))
    aux = jax.jit(lambda b: M.energy_single(p, rung, b)[1])
    mu, m0, rr, t0 = [], [], [], time.time()
    for k, st in enumerate(structs):
        b = _one(st, rung.K)
        if rung.band_fields >= 0:
            z = jax.numpy.zeros(3, b["positions"].dtype)
            Mi = np.asarray(dip(b, z))
            Ri = np.zeros((3, 3))
            for j in range(3):
                e = np.zeros(3)
                e[j] = h
                Ri[:, j] = (np.asarray(dip(b, z + e)) - np.asarray(dip(b, z - e))) / (2 * h)
            Mi, Ri = Mi / J17P.BOHR_PER_ANGSTROM, Ri / J17P.BOHR_PER_ANGSTROM ** 3
        else:
            Mi, Ri = np.zeros(3), np.zeros((3, 3))
        ax = aux(b)
        perm = (J17P.permanent_dipole(b, ax["q"], np.asarray(R["positions"][k]), bool(rung.msites)) if "q" in ax
                else np.full(3, np.nan))
        mu.append(perm + Mi); m0.append(Mi); rr.append(Ri)
        if (k + 1) % 10 == 0 or k + 1 == len(structs):
            print(f"  response {k + 1} of {len(structs)}  [{time.time() - t0:.0f} s]", flush=True)
    return {"kind": R["kind"], "size": R["size"], "dipole": np.array(mu), "induced": np.array(m0),
            "response": np.array(rr), "field_step_au": np.array(h)}


def _cell_fns(p, rung):
    import jax
    from sseft import model as M
    ef = jax.jit(lambda b: M.energy_forces_single(p, rung, b))
    return ef


def part_cells(m):
    """T3b: test_n64's 30 cells, energy (hartree) and forces (hartree/bohr); T3a: the first 10's eps_inf (3, 3)
    (sseft.model.dielectric_inf, clamped nuclei, tin-foil)."""
    import jax
    import e4_a3 as A3
    from sseft import model as M
    import e4_water as E4
    from sseft import water as W
    F = A3.load_frames("test_n64")
    p, rung = m["params"], E4.in_cell(m["rung_cell"], W.ang_to_bohr(F["cell"]))
    sts = m["pin"](list(F["positions"]), F["cell"])
    ef = _cell_fns(p, rung)
    eps = jax.jit(lambda b: M.dielectric_inf(p, rung, b))
    E, Fs, ep, t0 = [], [], [], time.time()
    for k, st in enumerate(sts):
        b = _one(st, rung.K)
        e, f = ef(b)
        E.append(float(e)); Fs.append(np.asarray(f)[:st.n_atoms])
        if k in A3.T3A_FRAMES:
            ep.append(np.asarray(eps(b)))
        if (k + 1) % 5 == 0:
            print(f"  cell {k + 1} of {len(sts)}  [{time.time() - t0:.0f} s]", flush=True)
    return {"frame": np.arange(len(sts)), "energy": np.array(E), "forces": np.stack(Fs),
            "eps_frames": np.array(A3.T3A_FRAMES), "eps_inf": np.stack(ep)}


def part_slabs(m):
    """T4: A3's 12 slabs (scripts/e4_a3.py unit_structure "t4": A0's construction), the rung with the slab's boundary
    condition (Rung.slab_dipole_correction, v0.0.53) and its reciprocal grid for the slab's cell (e4_water.in_cell):
    the energy at zero field (hartree) and the cell's dipole at zero field and, on units 0-7, at T4's field along z
    (e A; induced_dipole: in a slab E_ext acts on the permanent sources too, so the dipole is the whole and its change
    is the induced dipoles')."""
    import jax
    from dataclasses import replace
    import e4_a3 as A3
    import e4_water as E4
    from sseft import model as M, water as W
    p = m["params"]
    out = {k: [] for k in ("unit", "frame", "gap", "field_V_A", "energy_f0", "dipole_f0", "dipole_f1", "n_max")}
    t0 = time.time()
    for k, u in enumerate(A3.unit_defs("t4")):
        s = A3.unit_structure("t4", k)
        rung = E4.in_cell(replace(m["rung_cell"], slab_dipole_correction=True), W.ang_to_bohr(s["cell"]))
        st = m["pin"]([s["positions"]], s["cell"])[0]
        b = _one(st, rung.K)
        en = jax.jit(lambda bb: M.energy_single(p, rung, bb)[0])
        dp = jax.jit(lambda bb: M.induced_dipole(p, rung, bb))
        z = np.zeros(3)
        e0 = float(en({**b, "E_ext": z}))
        d0 = np.asarray(dp({**b, "E_ext": z})) * BOHR
        f1 = float(u["fields"][1]) if len(u["fields"]) > 1 else np.nan
        d1 = (np.asarray(dp({**b, "E_ext": np.array([0.0, 0.0, f1 / V_A_PER_AU])})) * BOHR if np.isfinite(f1)
              else np.full(3, np.nan))
        for key, v in (("unit", k), ("frame", s["frame"]), ("gap", s["gap"]), ("field_V_A", f1), ("energy_f0", e0),
                       ("dipole_f0", d0), ("dipole_f1", d1), ("n_max", rung.ewald_n_max)):
            out[key].append(v)
        print(f"  slab {k} (frame {s['frame']}, gap {s['gap']:g} A, n_max {rung.ewald_n_max})  "
              f"[{time.time() - t0:.0f} s]", flush=True)
    out = {k: np.array(v) for k, v in out.items()}
    out["dmu_z"] = out["dipole_f1"][:, 2] - out["dipole_f0"][:, 2]
    return out


def part_field(m, field=T5_FIELD):
    """T5: T3a's 10 test_n64 cells, the forces (hartree/bohr) at zero field and at `field` V/A along z, the field on
    the permanent sources too (Rung.field_on_permanent, v0.0.53), as VASP's Berry-phase field acts."""
    from dataclasses import replace
    import e4_a3 as A3
    import e4_water as E4
    from sseft import water as W
    p = m["params"]
    F = A3.load_frames("test_n64")
    rung = E4.in_cell(replace(m["rung_cell"], field_on_permanent=True), W.ang_to_bohr(F["cell"]))
    fr = list(A3.T5_FRAMES)
    sts = m["pin"]([F["positions"][f] for f in fr], F["cell"])
    ef = _cell_fns(p, rung)
    Ez = np.array([0.0, 0.0, field / V_A_PER_AU])
    F0, F1, E0, E1, t0 = [], [], [], [], time.time()
    for k, st in enumerate(sts):
        b = _one(st, rung.K)
        e0, f0 = ef({**b, "E_ext": np.zeros(3)})
        e1, f1 = ef({**b, "E_ext": Ez})
        F0.append(np.asarray(f0)[:st.n_atoms]); F1.append(np.asarray(f1)[:st.n_atoms])
        E0.append(float(e0)); E1.append(float(e1))
        print(f"  field cell {k + 1} of {len(sts)}  [{time.time() - t0:.0f} s]", flush=True)
    return {"frame": np.array(fr), "field_V_A": np.array(field), "forces_0": np.stack(F0), "forces_E": np.stack(F1),
            "energy_0": np.array(E0), "energy_E": np.array(E1)}


PART_FN = {"t0": part_t0, "clusters": part_clusters, "response": part_response, "cells": part_cells,
           "slabs": part_slabs, "field": part_field}


def run_predict(a):
    import jax
    import sseft
    parts = [s for s in a.parts.split(",") if s]
    bad = [s for s in parts if s not in PART_FN]
    if bad:
        raise SystemExit(f"unknown parts {bad} ({', '.join(PARTS)})")
    d = os.path.join(a.out, "ours", f"{a.arm}_seed{a.seed}")
    todo = [s for s in parts if not os.path.exists(os.path.join(d, f"{s}.npz"))]
    if not todo:
        print(f"{a.arm} seed {a.seed}: every part written already ({d})")
        return
    t0 = time.time()
    m = load_ours(a.arm, a.seed, a.config)
    print(f"{a.arm} seed {a.seed}: {m['rung_open'].name}, sseft {sseft.__version__}, JAX {jax.__version__} on "
          f"{jax.devices()}; parts {todo}  [{time.time() - t0:.0f} s]", flush=True)
    os.makedirs(d, exist_ok=True)
    failed = []
    for s in todo:
        ts = time.time()
        try:
            res = PART_FN[s](m)
        except Exception as e:                          # noqa: BLE001 -- one part's failure leaves the others
            import traceback
            traceback.print_exc()
            print(f"  {s}: FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
            failed.append(s)
            continue
        meta = {"arm": a.arm, "seed": int(a.seed), "part": s, "rung": repr(m["rung_open"]), "sseft": sseft.__version__,
                "record": m["record"], "seconds": time.time() - ts, "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
        path = os.path.join(d, f"{s}.npz")
        np.savez(path + ".tmp.npz", meta=np.array(json.dumps(meta)), **res)
        os.replace(path + ".tmp.npz", path)
        print(f"  {s}: written {path}  [{time.time() - ts:.0f} s]", flush=True)
    if failed:
        raise SystemExit(f"{a.arm} seed {a.seed}: parts failed: {failed}")


# ------------------------------------------------------------------------------------------- the readings (NumPy)
ARMS = OUR_ARMS + ("mace", "maceles", "maceles_patched", "lesdip", "polarmace")
MACE_ARMS = ARMS[4:]
NO_RESPONSE = ("dagger", "learned_q", "mace", "maceles", "maceles_patched", "lesdip")    # section 6: no polarisability
NO_FIELD = ("mace", "maceles", "maceles_patched", "lesdip")                             # no field input at all
EV_PER_HARTREE = 27.211386245988
EV_A_PER_HARTREE_BOHR = EV_PER_HARTREE / BOHR
KCAL_PER_EV = HARTREE_KCAL / EV_PER_HARTREE
LABELS = "results/e4_a3"
T1_FROM = 12.0                                          # A: section 6, every gap >= 12 A
T4A_UNITS = {3: (3, 8, 9), 2: (2, 10, 11)}              # frame: (the 15 A unit, 9 A, 24 A): e4_a3.unit_defs("t4")
BANDS = {"T0a": 1e-3, "T0b": 1e-6, "T1": 0.10, "T2": 0.05, "T3a": 0.05, "T4a": 0.01, "T4b": 0.10, "T5": 0.10}
QUAL = {"T2": 0.25, "T3a": 0.25, "T4a": 0.05}


def _d3var():
    import yaml
    return (yaml.safe_load(open("configs/e4_a3.yaml")).get("a3") or {}).get("d3", "d3zero")


def load_labels(d=LABELS, var=None):
    """{set: npz} of A3's assembled sets that exist, and the truth by key for the cluster sets: {key: {n, E (hartree,
    D3 added), alpha (3, 3) A^3, dipole, positions}}.  A set assembled without its D3 is refused (the truth is
    revPBE0-D3(0))."""
    var = var or _d3var()
    L, notes = {}, []
    for s in ("test_small", "test_medium", "test_large", "t3a", "t3b64", "t4", "t5"):
        p = os.path.join(d, f"a3_{s}.npz")
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False)
            if s != "t3a" and not bool(z["d3_included"]):
                notes.append(f"{p}: assembled without D3, not read (assemble it again after e4_a3.py d3 {s})")
                continue
            L[s] = z
    K = {}
    for s in ("test_small", "test_medium", "test_large"):
        if s not in L:
            continue
        z = L[s]
        off = np.asarray(z["offsets"], int)
        E = np.asarray(z["energy"], float) + np.asarray(z[f"{var}_energy"], float)
        for i, k in enumerate(np.asarray(z["keys"]).astype(str)):
            K[k] = {"n": int(z["n_mol"][i]), "E": float(E[i]), "alpha": np.asarray(z["alpha"][i], float),
                    "dipole": np.asarray(z["dipole"][i], float), "positions": np.asarray(z["positions"][off[i]:off[i + 1]])}
    return L, K, var, notes


def _npz(path):
    return np.load(path, allow_pickle=False) if os.path.exists(path) else None


def load_predictions(out=OUT):
    """{arm: {seed: {part: npz}}} of what is written: ours' parts, the MACE arms' clusters (read), t0 and periodic."""
    import glob
    import re
    P = {}
    for arm in OUR_ARMS:
        for d in sorted(glob.glob(os.path.join(out, "ours", f"{arm}_seed*"))):
            seed = int(re.search(r"_seed(\d+)$", d).group(1))
            P.setdefault(arm, {})[seed] = {s: z for s in PARTS if (z := _npz(os.path.join(d, f"{s}.npz"))) is not None}
    for arm in MACE_ARMS:
        for seed in range(5):
            tag = f"{arm}_s{seed}_stagetwo"
            got = {k: z for k, sub in (("mace_read", "read"), ("t0", "t0"), ("mace_periodic", "periodic"))
                   if (z := _npz(os.path.join(out, "mace", sub, f"{tag}.npz"))) is not None}
            if got:
                P.setdefault(arm, {})[seed] = got
    return P


def _rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2)))


def _iso(a):
    return float(np.trace(np.asarray(a, float)) / 3.0)


def torques(dF, P):
    """each molecule's torque about its centre of mass (n, 3) from forces dF (3n, 3) at positions P (3n, 3), A
    (e4_a2.molecule_terms)."""
    n = len(P) // 3
    F, X = np.asarray(dF, float).reshape(n, 3, 3), np.asarray(P, float).reshape(n, 3, 3)
    m = np.array([15.999, 1.008, 1.008])
    com = (m[None, :, None] * X).sum(1) / m.sum()
    return np.cross(X - com[:, None, :], F).sum(1)


def rigid_terms(F, P):
    """each molecule's net force (n, 3) and torque about its centre of mass (n, 3): the rigid-body forces our arms
    are trained on (A2a section 4), from atomic forces F and positions P (A)."""
    n = len(P) // 3
    return np.asarray(F, float).reshape(n, 3, 3).sum(1), torques(F, P)


def arm_quantities(arm, parts, K, L):
    """one arm and seed, in the readings' units: {t0, pairs {n: (P, G) kcal/mol}, singles {n: (E_A, E_B) kcal/mol},
    test (kcal/mol, job 18's test_index order), alpha (the response set's, A^3), cells_E (hartree), cells_F (hartree/
    bohr), eps (10, 3, 3), slab_E (hartree), dmu_z (8,), dF (10, 3n, 3) hartree/bohr}; None where not predicted."""
    q = {}
    if arm in OUR_ARMS:
        z = parts.get("t0")
        if z is not None:
            allv = np.concatenate([np.asarray(z[k]) for k in z.files if k.endswith("_inter")])
            q["t0"] = {"sep": _rms(allv), "rot": float(np.ptp(z["rot_E"]))}
        z = parts.get("clusters")
        if z is not None:
            ns = sorted(int(k[1:].split("_")[0]) for k in z.files if k.endswith("_E_AB"))
            q["pairs"] = {n: (z[f"n{n}_E_AB"] - z[f"n{n}_E_A"][:, None] - z[f"n{n}_E_B"][:, None]) * HARTREE_KCAL
                          for n in ns}
            q["singles"] = {n: (z[f"n{n}_E_A"] * HARTREE_KCAL, z[f"n{n}_E_B"] * HARTREE_KCAL) for n in ns}
            q["test"] = np.asarray(z["test_E"]) * HARTREE_KCAL
            q["test_index"] = np.asarray(z["test_index"])
        z = parts.get("response")
        if z is not None:
            q["alpha"] = np.asarray(z["response"])
        z = parts.get("cells")
        if z is not None:
            q.update(cells_E=np.asarray(z["energy"]), cells_F=np.asarray(z["forces"]), eps=np.asarray(z["eps_inf"]))
        z = parts.get("slabs")
        if z is not None:
            q.update(slab_E=np.asarray(z["energy_f0"]), dmu_z=np.asarray(z["dmu_z"])[:8])
        z = parts.get("field")
        if z is not None:
            q["dF"] = np.asarray(z["forces_E"]) - np.asarray(z["forces_0"])
            q["dF_field"] = float(z["field_V_A"])
        return q
    z = parts.get("t0")
    if z is not None:
        allv = np.concatenate([np.asarray(z[k]) for k in z.files if k.endswith("_inter")])
        q["t0"] = {"sep": _rms(allv), "rot": float(np.ptp(z["rot_E"]))}
    z = parts.get("mace_read")
    if z is not None:
        ns = sorted(int(k[1:].split("_")[0]) for k in z.files if k.endswith("_E_AB"))
        q["pairs"] = {n: (z[f"n{n}_E_AB"] - z[f"n{n}_E_A"][:, None] - z[f"n{n}_E_B"][:, None]) * KCAL_PER_EV
                      for n in ns}
        q["test"] = (np.asarray(z["test_E"]) - np.asarray(z["test_E_alone"])) * KCAL_PER_EV
        q["test_index"] = np.asarray(z["test_index"])
        tsz = np.array([K[f"test/{k}"]["n"] for k in q["test_index"]]) if all(
            f"test/{k}" in K for k in q["test_index"]) else None
        if tsz is not None:
            e1 = float(np.asarray(z["test_E_alone"])[0]) / tsz[0]          # eV: the model's lone molecule (rigid)
            q["singles"] = {n: ((z[f"n{n}_E_A"] - n * e1) * KCAL_PER_EV, (z[f"n{n}_E_B"] - n * e1) * KCAL_PER_EV)
                            for n in ns}
        if "resp_alpha" in z.files:
            q["alpha"] = (np.asarray(z["resp_alpha"]) if arm == "polarmace"
                          else np.zeros_like(np.asarray(z["resp_alpha"])))
    z = parts.get("mace_periodic")
    if z is not None:
        e1, n = float(z["mono_E"]), np.asarray(z["cell_F"]).shape[1] // 3
        q.update(cells_E=(np.asarray(z["cell_E"]) - n * e1) / EV_PER_HARTREE,
                 cells_F=np.asarray(z["cell_F"]) / EV_A_PER_HARTREE_BOHR,
                 slab_E=(np.asarray(z["slab_E"]) - n * e1) / EV_PER_HARTREE)
        if arm in NO_FIELD:
            q["eps"] = np.broadcast_to(np.eye(3), (10, 3, 3)).copy()               # no response: chi = 0
            q["dmu_z"] = np.zeros(8)
            q["dF"] = np.zeros((10,) + np.asarray(z["cell_F"]).shape[1:])
        elif ("field_FE" in z.files and "external_field_sign" in z.files
              and int(z["external_field_sign"]) == -1):    # written before 15 Dec, the field reversed: not read
            q["dF"] = (np.asarray(z["field_FE"]) - np.asarray(z["field_F0"])) / EV_A_PER_HARTREE_BOHR
            q["dF_field"] = float(z["field_V_A"])
            if "slab_mu1" in z.files and np.all(np.isfinite(z["slab_mu1"])):
                q["dmu_z_exploratory"] = np.asarray(z["slab_mu1"])[:, 2] - np.asarray(z["slab_mu0"])[:, 2]
    return q


def truth_pairs(K, sizes, P, G):
    """{n: (P, G) the pairs' interaction, kcal/mol, NaN where not labelled}; {n: (E_A, E_B)} kcal/mol."""
    inter, singles = {}, {}
    for n in sizes:
        E = lambda k: K[k]["E"] if k in K else np.nan                                  # noqa: E731
        EA = np.array([E(f"pairA/{n}/{p}") for p in range(P[n])])
        EB = np.array([E(f"pairB/{n}/{p}") for p in range(P[n])])
        EAB = np.array([[E(f"pair/{n}/{p}/{g}") for g in range(G)] for p in range(P[n])])
        inter[n] = (EAB - EA[:, None] - EB[:, None]) * HARTREE_KCAL
        singles[n] = (EA * HARTREE_KCAL, EB * HARTREE_KCAL)
    return inter, singles


def read_t1(model, truth, gaps, R):
    """section 6's T1 at every gap >= 12 A over job 17's labelled pairs (both sizes pooled; each size beside): the
    relative error of the mean interaction, the ratio of the means, and the decay exponents between 12 and 30 A (the
    slope of log |mean| on log of the pairs' mean centre distance R, by size)."""
    far = [g for g in range(len(gaps)) if gaps[g] >= T1_FROM - 1e-9]
    out = {"gaps": [float(gaps[g]) for g in far], "rel": [], "ratio": [], "by_size": {}}
    for g in far:
        m = np.concatenate([np.asarray(model[n])[:, g] for n in truth])
        t = np.concatenate([np.asarray(truth[n])[:, g] for n in truth])
        ok = np.isfinite(t) & np.isfinite(m)
        out["ratio"].append(float(np.mean(m[ok]) / np.mean(t[ok])))
        out["rel"].append(abs(out["ratio"][-1] - 1.0))
    for n in truth:
        rs, ex = [], {}
        for g in far:
            ok = np.isfinite(np.asarray(truth[n])[:, g])
            rs.append(float(np.mean(np.asarray(model[n])[ok, g]) / np.mean(np.asarray(truth[n])[ok, g])))
        lr = np.log(np.array([np.mean(R[n][:, g]) for g in far]))
        for who, v in (("model", model[n]), ("truth", truth[n])):
            mv = np.array([np.nanmean(np.where(np.isfinite(np.asarray(truth[n])[:, g]), np.asarray(v)[:, g], np.nan))
                           for g in far])
            ex[who] = float(np.polyfit(lr, np.log(np.abs(mv)), 1)[0]) if np.all(mv != 0) else float("nan")
        lg = np.log(np.array([gaps[g] for g in far]))
        exg = {}
        for who, v in (("model", model[n]), ("truth", truth[n])):
            mv = np.array([np.nanmean(np.where(np.isfinite(np.asarray(truth[n])[:, g]), np.asarray(v)[:, g], np.nan))
                           for g in far])
            exg[who] = float(np.polyfit(lg, np.log(np.abs(mv)), 1)[0]) if np.all(mv != 0) else float("nan")
        out["by_size"][str(n)] = {"ratio": rs, "exponent_model": ex["model"], "exponent_truth": ex["truth"],
                                  "exponent_gap_model": exg["model"], "exponent_gap_truth": exg["truth"]}
    lg = np.log(np.array([gaps[g] for g in far]))
    mm, tm = [], []
    for g in far:
        m = np.concatenate([np.asarray(model[n])[:, g] for n in truth])
        t = np.concatenate([np.asarray(truth[n])[:, g] for n in truth])
        ok = np.isfinite(t) & np.isfinite(m)
        mm.append(np.mean(m[ok])); tm.append(np.mean(t[ok]))
    mm, tm = np.array(mm), np.array(tm)
    out["pooled_exponent_gap_model"] = float(np.polyfit(lg, np.log(np.abs(mm)), 1)[0]) if np.all(mm != 0) else float("nan")
    out["pooled_exponent_gap_truth"] = float(np.polyfit(lg, np.log(np.abs(tm)), 1)[0])
    return out


def _mean_rel(m, t):
    r = np.asarray(m, float) / np.asarray(t, float) - 1.0
    return {"mean_abs": float(np.mean(np.abs(r))), "mean_signed": float(np.mean(r)),
            "ratio_of_means": float(np.mean(m) / np.mean(t))}


def run_read(a):
    import e4_job17 as J17
    import e4_job17p as J17P
    import e4_job19 as J19
    L, K, var, notes = load_labels(a.labels)
    P = load_predictions(a.out)
    R19 = J17P.load_response(J19.RESP19)
    T17 = J17.load_truth(J19.PAIRS19)
    gaps = np.asarray(T17["gaps"], float)
    sizes = sorted(T17["clusters"])
    Pn = {n: len(T17["clusters"][n]["A"]) for n in sizes}
    Rn = {n: np.asarray(T17["clusters"][n]["R"]) for n in sizes}
    res = {"labels": sorted(L), "d3": var, "notes": notes, "arms": {}, "verdicts": {}}
    print(f"A3 readings (scripts/e4_a3_read.py read), truth revPBE0-{var}; label sets assembled: "
          f"{', '.join(sorted(L)) or 'none'}")
    for n in notes:
        print("  note:", n)
    # the truth, where its labels are in
    have_pairs = all(f"pair/{n}/0/{len(gaps) - 1}" in K for n in sizes)
    t_inter, t_single = truth_pairs(K, sizes, Pn, len(gaps)) if have_pairs else (None, None)
    d18 = np.load(J19.CLUSTERS, allow_pickle=False)
    T18 = J19.unragged(np.asarray(d18["test_positions"]), np.asarray(d18["test_offsets"]))
    size18 = np.asarray(d18["test_size"], int)
    idx = np.flatnonzero(np.isin(size18, J19.TEST19_SIZES))
    have_test = all(f"test/{k}" in K for k in idx)
    if have_test:
        for k in idx:
            if not np.allclose(K[f"test/{k}"]["positions"], T18[k], atol=1e-8):
                raise SystemExit(f"test/{k}: the label's positions are not job 18's test cluster's")
        t_test = np.array([K[f"test/{k}"]["E"] for k in idx]) * HARTREE_KCAL
        t_size = size18[idx]
        # the response set: the monomer, then the test clusters with a polarisability, in idx order (job 19's)
        has = [k for k in idx if np.all(np.isfinite(K[f"test/{k}"]["alpha"]))]
        if len(has) != len(R19["kind"]) - 1 or not all(
                np.allclose(R19["positions"][i + 1], T18[k], atol=1e-8) for i, k in enumerate(has)):
            raise SystemExit("the response set's clusters are not the labelled ones")
        t_alpha = np.array([_iso(K[f"test/{k}"]["alpha"]) for k in has])
        t_alpha_size = np.array([K[f"test/{k}"]["n"] for k in has])
    for arm in ARMS:
        for seed, parts in sorted(P.get(arm, {}).items()):
            q = arm_quantities(arm, parts, K, L)
            r = {}
            if "t0" in q:
                r["T0"] = q["t0"]
            if have_pairs and "pairs" in q:
                r["T1"] = read_t1(q["pairs"], t_inter, gaps, Rn)
                if "singles" in q:
                    r["T8b"] = {str(n): {"rms_per_mol": _rms(np.concatenate([q["singles"][n][j] - t_single[n][j]
                                                                            for j in (0, 1)]) / n),
                                         "mean_per_mol": float(np.mean(np.concatenate(
                                             [q["singles"][n][j] - t_single[n][j] for j in (0, 1)]) / n))}
                                for n in sizes}
            if have_test and "test" in q and np.array_equal(q["test_index"], idx):
                e = (q["test"] - t_test) / t_size
                r["T8"] = {str(n): {"rms_per_mol": _rms(e[t_size == n]), "mean_per_mol": float(np.mean(e[t_size == n]))}
                           for n in J19.TEST19_SIZES}
            if have_test and "alpha" in q:
                ma = np.array([_iso(x) for x in np.asarray(q["alpha"])[1:]])
                r["T2"] = {str(n): {**_mean_rel(ma[t_alpha_size == n], t_alpha[t_alpha_size == n]),
                                    "model_per_mol": float(np.mean(ma[t_alpha_size == n]) / n),
                                    "truth_per_mol": float(np.mean(t_alpha[t_alpha_size == n]) / n)}
                           for n in J19.TEST19_SIZES}
            if "t3a" in L and "eps" in q:
                chi_t = np.asarray(L["t3a"]["eps_iso"], float) - 1.0
                fr = np.asarray(L["t3a"]["frame"], int)
                chi_m = np.array([_iso(q["eps"][f]) - 1.0 for f in fr])
                r["T3a"] = {**_mean_rel(chi_m, chi_t), "chi_model": float(np.mean(chi_m)),
                            "chi_truth": float(np.mean(chi_t))}
            if "t3b64" in L and "cells_E" in q:
                z = L["t3b64"]
                fr = np.asarray(z["frame"], int)
                Et = np.asarray(z["energy"]) + np.asarray(z[f"{var}_energy"])
                Ft = np.asarray(z["forces"]) + np.asarray(z[f"{var}_forces"])
                n = Ft.shape[1] // 3
                dE = (q["cells_E"][fr] - Et) * HARTREE_KCAL / n
                Pz = np.asarray(z["positions"], float)
                rig = [rigid_terms(q["cells_F"][f] - Ft[i], Pz[i]) for i, f in enumerate(fr)]
                rigt = [rigid_terms(Ft[i], Pz[i]) for i in range(len(fr))]
                kf = HARTREE_KCAL / BOHR
                r["T3b_rigid"] = {"net_force_rms": _rms(np.concatenate([x[0] for x in rig])) * kf,
                                  "net_force_rms_truth": _rms(np.concatenate([x[0] for x in rigt])) * kf,
                                  "torque_rms": _rms(np.concatenate([x[1] for x in rig])) * kf,
                                  "torque_rms_truth": _rms(np.concatenate([x[1] for x in rigt])) * kf,
                                  "units": "kcal/mol/A; torques kcal/mol"}
                r["T3b"] = {"energy_rms_per_mol": _rms(dE), "energy_mean_per_mol": float(np.mean(dE)),
                            "energy_sd_per_mol": float(np.std(dE)),
                            "force_rms": _rms((q["cells_F"][fr] - Ft) * HARTREE_KCAL / BOHR),
                            "force_rms_truth": _rms(Ft * HARTREE_KCAL / BOHR), "units": "kcal/mol, kcal/mol/A"}
            if "t4" in L and "slab_E" in q:
                z = L["t4"]
                un = list(np.asarray(z["unit"], int))
                if all(u in un for v in T4A_UNITS.values() for u in v):
                    Et = np.asarray(z["energy_f0"]) + np.asarray(z[f"{var}_energy"])
                    n = np.asarray(z["forces_f0"]).shape[1] // 3
                    t4a, dft = {}, {}
                    for f, (u15, u9, u24) in T4A_UNITS.items():
                        for g, u in ((9, u9), (24, u24)):
                            dd = (Et[un.index(u)] - Et[un.index(u15)]) * HARTREE_KCAL / n
                            dm = (q["slab_E"][u] - q["slab_E"][u15]) * HARTREE_KCAL / n
                            t4a[f"frame{f}_{g}"] = float(dm - dd)
                            dft[f"frame{f}_{g}"] = float(dd)
                    dft_noD3 = {f"frame{f}_{g}": float((np.asarray(z["energy_f0"])[un.index(u)]
                                                        - np.asarray(z["energy_f0"])[un.index(u15)]) * HARTREE_KCAL / n)
                                for f, (u15, u9, u24) in T4A_UNITS.items() for g, u in ((9, u9), (24, u24))}
                    r["T4a"] = {"model_less_dft": t4a, "dft": dft, "dft_without_d3": dft_noD3,
                                "worst": max(abs(v) for v in t4a.values())}
            if "t4" in L and "dmu_z" in q:
                z = L["t4"]
                un = list(np.asarray(z["unit"], int))
                if all(u in un for u in range(8)) and np.all(np.isfinite(np.asarray(z["dmu_z"])[[un.index(u) for u in range(8)]])):
                    dt = np.asarray(z["dmu_z"])[[un.index(u) for u in range(8)]]
                    r["T4b"] = {**_mean_rel(q["dmu_z"], dt), "dmu_model": float(np.mean(q["dmu_z"])),
                                "dmu_truth": float(np.mean(dt))}
            if "t5" in L and "dF" in q:
                z = L["t5"]
                fr = list(np.asarray(z["frame"], int))
                Fpos = np.load("data/e4/test_n64.npz")["positions"]
                dFt = np.asarray(z["forces"]) - np.asarray(z["forces_zero_std"])
                if abs(float(np.mean(z["field"])) - q.get("dF_field", T5_FIELD)) > 1e-9:
                    notes.append(f"T5: the labels' field {np.mean(z['field'])} V/A is not the model's")
                tt = np.concatenate([torques(dFt[i], Fpos[f]) for i, f in enumerate(fr)])
                tm = np.concatenate([torques(q["dF"][f], Fpos[f]) for f in fr])      # the model's: frames 0-9 in order
                r["T5"] = {"rel_rms": _rms(tm - tt) / _rms(tt), "rms_ratio": _rms(tm) / _rms(tt),
                           "slope": float(np.sum(tm * tt) / np.sum(tt * tt)), "torque_rms_truth_hartree": _rms(tt)}
            res["arms"].setdefault(arm, {})[str(seed)] = r
    report(res)
    if a.write:
        os.makedirs(os.path.dirname(a.write) or ".", exist_ok=True)
        with open(a.write, "w") as fh:
            json.dump(res, fh, indent=1, default=float)
        print(f"\nwritten {a.write}")


def _seedvals(by, f):
    v = []
    for r in by.values():
        try:
            x = f(r)
        except (KeyError, TypeError, IndexError):
            continue
        if x is not None and np.isfinite(x):
            v.append(float(x))
    return v


def _ms(v):
    if not v:
        return None
    return (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan"), len(v))


def report(res):
    """the readings' tables, seed means (standard error) [seeds], the verdicts against section 6's bands, and section
    1's top-up rule (seeds 3 and 4 for an arm whose seed mean on a banded test lies within 2 standard errors of the
    band's edge)."""
    A = res["arms"]
    V, topup = {}, []
    f = lambda x, s=".3f": "-" if x is None else format(x, s)                       # noqa: E731

    def show(test, label, getter, band=None, fmt=".3f", lower_is_pass=True):
        rows = []
        for arm in ARMS:
            if arm not in A:
                continue
            ms = _ms(_seedvals(A[arm], getter))
            if ms is None:
                continue
            m, se, n = ms
            rows.append((arm, m, se, n))
            if band is not None:
                V.setdefault(arm, {})[label] = "pass" if (m <= band if lower_is_pass else m >= band) else "fail"
                if n > 1 and np.isfinite(se) and abs(m - band) < 2 * se:
                    topup.append(f"{arm} {label}: {m:{fmt}} within 2 SE ({se:{fmt}}) of {band:g}")
        if rows:
            print(f"\n{test}")
            for arm, m, se, n in rows:
                print(f"  {arm:16s} {m:{fmt}} ({f(se, fmt)}) [{n}]")

    show("T0a: pairs at 1000 A, interaction rms (kcal/mol), band 1e-3", "T0a", lambda r: r["T0"]["sep"], 1e-3, ".1e")
    show("T0b: a lone molecule in 8 orientations, spread (kcal/mol), band 1e-6", "T0b", lambda r: r["T0"]["rot"],
         1e-6, ".1e")
    gaps = next((r["T1"]["gaps"] for by in A.values() for r in by.values() if "T1" in r), [])
    for i, g in enumerate(gaps):
        show(f"T1 at {g:g} A: |relative error of the mean interaction| (band 0.10)", f"T1@{g:g}",
             lambda r, i=i: r["T1"]["rel"][i], 0.10)
    if gaps:
        print("\nT1, the ratio of the means by gap (seed mean), and the decay exponents (model / truth) by size")
        for arm in ARMS:
            if arm in A and any("T1" in r for r in A[arm].values()):
                rat = [_ms(_seedvals(A[arm], lambda r, i=i: r["T1"]["ratio"][i])) for i in range(len(gaps))]
                ex = {n: (_ms(_seedvals(A[arm], lambda r, n=n: r["T1"]["by_size"][n]["exponent_model"])),
                          _ms(_seedvals(A[arm], lambda r, n=n: r["T1"]["by_size"][n]["exponent_truth"])))
                      for n in next(r["T1"]["by_size"] for r in A[arm].values() if "T1" in r)}
                qual = [g for g, x in zip(gaps, rat) if x and (abs(x[0]) < 1e-6 or x[0] < 0 or not 0.5 <= x[0] <= 2)]
                exq = {}
                for key, gm, gt in (("by size, on R", "exponent_model", "exponent_truth"),
                                    ("by size, on the gap", "exponent_gap_model", "exponent_gap_truth")):
                    bad = []
                    for n in ex:
                        em = _ms(_seedvals(A[arm], lambda r, n=n, gm=gm: r["T1"]["by_size"][n][gm]))
                        et = _ms(_seedvals(A[arm], lambda r, n=n, gt=gt: r["T1"]["by_size"][n][gt]))
                        if em and et and abs(em[0] - et[0]) >= 1:
                            bad.append(n)
                    exq[key] = bad
                pm = _ms(_seedvals(A[arm], lambda r: r["T1"]["pooled_exponent_gap_model"]))
                pt = _ms(_seedvals(A[arm], lambda r: r["T1"]["pooled_exponent_gap_truth"]))
                exq["pooled, on the gap"] = ["pooled"] if pm and pt and abs(pm[0] - pt[0]) >= 1 else []
                res.setdefault("t1_exponent_rule", {})[arm] = {
                    **exq, "pooled_exponents": [pm[0] if pm else None, pt[0] if pt else None]}
                print(f"  {arm:16s} " + ", ".join(f"{g:g} {f(x[0] if x else None)}" for g, x in zip(gaps, rat))
                      + "; exponents " + ", ".join(f"{n}: {f(em[0] if em else None, '.2f')}/"
                                                   f"{f(et[0] if et else None, '.2f')}" for n, (em, et) in ex.items())
                      + (f"; pooled on the gap {f(pm[0] if pm else None, '.2f')}/{f(pt[0] if pt else None, '.2f')}")
                      + (f"  QUALITATIVE (ratio): {qual}" if qual else "")
                      + ("  exponent off by >= 1: " + "; ".join(f"{k}: {v}" for k, v in exq.items() if v)
                         if any(exq.values()) else ""))
                if qual:
                    V.setdefault(arm, {})["T1"] = "qualitative failure"
        for arm in V:
            t1 = [v for k, v in V[arm].items() if k.startswith("T1@")]
            if t1 and V[arm].get("T1") != "qualitative failure":
                V[arm]["T1"] = "pass" if all(v == "pass" for v in t1) else "fail"
    for n in ("6", "16", "32"):
        show(f"T2, {n} molecules: mean |relative error| of alpha_iso (band 0.05; signed beside below)", f"T2@{n}",
             lambda r, n=n: r["T2"][n]["mean_abs"], 0.05)
    for n in ("6", "16", "32"):
        show(f"T2, {n} molecules: mean signed relative error of alpha_iso", f"T2s@{n}",
             lambda r, n=n: r["T2"][n]["mean_signed"])
    for arm in V:
        t2 = [V[arm].get(f"T2@{n}") for n in ("6", "16", "32") if f"T2@{n}" in V[arm]]
        if t2:
            worst = max((_ms(_seedvals(A[arm], lambda r, n=n: r["T2"][n]["mean_abs"])) or (np.inf,))[0]
                        for n in ("6", "16", "32"))
            V[arm]["T2"] = ("qualitative failure" if arm in NO_RESPONSE or worst > QUAL["T2"]
                            else ("pass" if all(v == "pass" for v in t2) else "fail"))
    show("T3a: chi = eps_inf - 1, mean |relative error| over the 10 cells (band 0.05)", "T3a",
         lambda r: r["T3a"]["mean_abs"], 0.05)
    show("T3a: chi, model's mean (truth's beside in the json)", "T3a_chi", lambda r: r["T3a"]["chi_model"])
    show("T3b (read beside): energy error per molecule, rms (kcal/mol)", "T3bE", lambda r: r["T3b"]["energy_rms_per_mol"])
    show("T3b (read beside): energy error per molecule, mean (kcal/mol)", "T3bEm",
         lambda r: r["T3b"]["energy_mean_per_mol"], fmt="+.3f")
    show("T3b (read beside): atomic force error rms (kcal/mol/A; the intramolecular part included, which our arms "
         "never fit)", "T3bF", lambda r: r["T3b"]["force_rms"])
    show("T3b (read beside): each molecule's net force, error rms (kcal/mol/A)", "T3bFn",
         lambda r: r["T3b_rigid"]["net_force_rms"])
    show("T3b (read beside): each molecule's torque, error rms (kcal/mol)", "T3bT",
         lambda r: r["T3b_rigid"]["torque_rms"])
    show("T4a: the worst |model's change less DFT's| over frames 3, 2 and gaps 9, 24 (kcal/mol per molecule, band "
         "0.01)", "T4a", lambda r: r["T4a"]["worst"], 0.01, ".4f")
    dft = next((r["T4a"]["dft"] for by in A.values() for r in by.values() if "T4a" in r), None)
    if dft:
        void = max(abs(v) for v in dft.values()) > BANDS["T4a"] / 3
        print(f"  DFT's own changes (with D3): " + ", ".join(f"{k} {v:+.4f}" for k, v in dft.items())
              + (f"  -> T4a VOID (above a third of the band, {BANDS['T4a'] / 3:.4f})" if void else ""))
        res["t4a_void"] = bool(void)
    show("T4b: dmu_z at 0.1 V/A, mean |relative error| over the 8 slabs (band 0.10)", "T4b",
         lambda r: r["T4b"]["mean_abs"], 0.10)
    show("T4b: the ratio of the means (qualitative: wrong sign, outside 0.5-2x)", "T4b_ratio",
         lambda r: r["T4b"]["ratio_of_means"])
    show("T5: the field's torques, rms relative error (band 0.10)", "T5", lambda r: r["T5"]["rel_rms"], 0.10)
    show("T5: the torques' rms ratio, model / DFT (qualitative: zero, outside 0.5-2x)", "T5_ratio",
         lambda r: r["T5"]["rms_ratio"])
    for n in ("6", "16", "32"):
        show(f"T8, {n} molecules: interaction error per molecule, rms (kcal/mol)", f"T8@{n}",
             lambda r, n=n: r["T8"][n]["rms_per_mol"], fmt=".4f")
    for n in ("8", "16"):
        show(f"T8b, job 17's single clusters of {n}: error per molecule, rms (kcal/mol)", f"T8b@{n}",
             lambda r, n=n: r["T8b"][n]["rms_per_mol"], fmt=".4f")
    def qual(arm, key, cond):                          # section 6's qualitative failures, on seed means
        if key in V.get(arm, {}) and cond:
            V[arm][key] = "qualitative failure"
    for arm in list(V):
        m = lambda g: (_ms(_seedvals(A[arm], g)) or (None,))[0]                     # noqa: E731
        t3a, t4a = m(lambda r: r["T3a"]["mean_abs"]), m(lambda r: r["T4a"]["worst"])
        chi = m(lambda r: r["T3a"]["chi_model"])
        qual(arm, "T3a", (chi is not None and abs(chi) < 1e-9) or (t3a is not None and t3a > QUAL["T3a"]))
        qual(arm, "T4a", t4a is not None and t4a > 5 * BANDS["T4a"])
        r4 = m(lambda r: r["T4b"]["ratio_of_means"])
        qual(arm, "T4b", r4 is not None and (r4 < 0.5 or r4 > 2.0))
        r5 = m(lambda r: r["T5"]["rms_ratio"])
        qual(arm, "T5", r5 is not None and (r5 < 0.5 or r5 > 2.0))
    for arm in V:
        V[arm] = {k: v for k, v in V[arm].items() if not k.startswith(("T1@", "T2@", "T2s@"))}
        for k in ("T3a", "T4b", "T5"):
            if k in V[arm] and arm in (NO_RESPONSE if k == "T3a" else NO_FIELD):
                V[arm][k] = "qualitative failure (by construction)"
        if res.get("t4a_void") and "T4a" in V[arm]:
            # A2a section 2: T4a is void, reported and not banded, when DFT's own change with the gap (either gap,
            # either frame) exceeds a third of the band
            V[arm]["T4a"] = "void"
    res["verdicts"], res["topup"] = V, topup
    print("\nVerdicts on seed means (section 6's bands; qualitative where marked):")
    for arm in ARMS:
        if arm in V:
            print(f"  {arm:16s} " + ", ".join(f"{k} {v}" for k, v in V[arm].items()))
    print("\nSection 1's top-up (seeds 3 and 4): " + ("; ".join(topup) if topup else "none flagged"))
    print("\nReadings left to Vadic (section 6's text allows more than one): T2, T3a, T4b's 'mean relative error' is "
          "read as the mean of |model / truth - 1| (signed beside); T1's decay exponent on the pairs' mean centre "
          "distance, by size, beside on the gap and pooled (the verdicts above leave the exponent rule out: it is "
          "listed per arm under 'exponent off by >= 1'); T5's and T4b's qualitative ratio as rms ratio and ratio of "
          "means.")


# ---------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("predict", help="one of our arms on the test structures (env ec)")
    pr.add_argument("--arm", required=True, choices=OUR_ARMS)
    pr.add_argument("--seed", type=int, required=True)
    pr.add_argument("--parts", default=",".join(PARTS))
    pr.add_argument("--config", default=None)
    pr.add_argument("--out", default=OUT)
    rd = sub.add_parser("read", help="the readings against A3's assembled labels (NumPy, the login node)")
    rd.add_argument("--labels", default=LABELS)
    rd.add_argument("--out", default=OUT)
    rd.add_argument("--write", default=os.path.join(OUT, "readings.json"))
    a = ap.parse_args()
    if a.cmd == "predict":
        run_predict(a)
    elif a.cmd == "read":
        run_read(a)


if __name__ == "__main__":
    main()
