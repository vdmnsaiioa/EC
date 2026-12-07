"""The label-free preprint: two more tests, registered before any run in preprint/condensed_prereg.md (7 Dec 2026); the
criteria and predictions are there, not here.

C. Condensed phase, periodic.  Liquid water from job E4's MB-pol molecular dynamics (64 rigid molecules, 12.43 A cell,
   300 K; data/e4/traj_n64_s{seed}.npz, last frame), seeds 0 and 1.  One radical in the whole supercell, the other
   images of the base cell pure water; supercells (1,1,1), (2,1,1), (2,2,1), (2,2,2), (3,3,3) = 64 to 1728 molecules
   ((3,3,3) for AIMNet2-NSE only: MACE-POLAR-1 L's needs about 1 TB; run MACE with --no_big).
   C1: the water whose O is nearest the cell's centre loses its second H (OH, doublet); its spin and charge, and the
       O-H bond dissociation energy's shift dBDE(n) = [E_rad(n) - E_pure(n)] - [E_rad(1) - E_pure(1)].
   C2: R1's images 0, 5 and 8 (CH4 + OH -> CH3 + H2O, results/preprint/spectator/paths.npz) with C on that O, every
       water with an atom within 2.5 A of a solute atom of any of the three images removed; the shifts of the reaction
       energy and barrier against (1,1,1), and the spin on the solute.
   A numerical check: E_pure(n) / cells = E_pure(1).
V. Structure and vibrations at a distance.  H2O, NH3 and HF (G2), each optimised alone; then with a spectator (H, F,
   Cl, OH, CH3: doublet; H2O: singlet) whose first atom sits at 25 or 1e4 A from B's first atom along (1,1,1)/sqrt(3):
   the force the spectator puts on B at B's own minimum, B's harmonic frequencies there (central differences of the
   forces, B's atoms only), and B re-optimised with the spectator fixed.  For MACE-POLAR-1 at 1e4 A, Proposition 1's
   prediction of the spurious force: central differences of the predicted residual (preprint_spectator.Backend.prop1).

    ~/anaconda3/envs/mace-polar/bin/python baselines/mace/preprint_condensed.py build
    ~/anaconda3/envs/mace-polar/bin/python baselines/mace/preprint_condensed.py run --backend mace --models polar-1-s
    ~/anaconda3/envs/aimnet/bin/python -s baselines/mace/preprint_condensed.py run --backend aimnet --models aimnet2-nse_0
    python baselines/mace/preprint_condensed.py read
    # smoke test: seed 3 (not registered), small cells, one V case, scratch output, timings only
    ... run --smoke --out /scratch/dir

The module imports only NumPy at the top, so that it runs in both envs.
"""
import argparse
import glob
import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import preprint_radicals as RAD                               # noqa: E402  (NumPy only at import)

OUT = os.path.join(REPO, "results/preprint/condensed")
SPEC = os.path.join(REPO, "results/preprint/spectator")
KCAL_PER_EV = 23.060547830619026
CM1 = 521.4709                                                # sqrt(eV / (A^2 amu)) in cm^-1
U = np.ones(3) / np.sqrt(3.0)

# C
SEEDS = (0, 1)
SMOKE_SEED = 3
SUPERCELLS = ((1, 1, 1), (2, 1, 1), (2, 2, 1), (2, 2, 2), (3, 3, 3))
SMALL = SUPERCELLS[:-1]
CLASH_A = 2.5
R1_IMAGES = (0, 5, 8)                                         # 5: the highest image in all seven models (spectator test)
# V
V_MOLS = ("H2O", "NH3", "HF")
V_SPECT = ("H", "F", "Cl", "OH", "CH3", "H2O")
V_DIST = (25.0, 10000.0)
H_FD = 0.005                                                  # A, forces' central differences (Hessian)
H_P1 = 0.001                                                  # A, residual's central differences (Prop. 1)
FMAX = 1e-4                                                   # eV/A
OPT_STEPS = 400
WATER = (["O", "H", "H"], [[0.0, 0.0, 0.119262], [0.0, 0.763239, -0.477047], [0.0, -0.763239, -0.477047]])  # G2 (ASE)
MACE_MODELS = "polar-1-s,polar-1-m,polar-1-l"
AIMNET_MODELS = ",".join(f"aimnet2-nse_{i}" for i in range(4))


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


# ---------------------------------------------------------------------------------------------------------- structures
def base_box(seed):
    z = np.load(os.path.join(REPO, f"data/e4/traj_n64_s{seed}.npz"))
    return z["positions"][-1].reshape(-1, 3, 3).copy(), np.array(z["cell"], float), float(z["time_ps"][-1])


def site_of(mols, cell):
    c = np.diag(cell) / 2.0
    return int(np.argmin(np.linalg.norm(mols[:, 0] - c, axis=1)))


def min_image_dist(a, b, cell):
    """smallest distance between any point of a and any of b, minimum image in an orthorhombic cell"""
    L = np.diag(cell)
    d = a[:, None, :] - b[None, :, :]
    d -= L * np.round(d / L)
    return float(np.sqrt((d ** 2).sum(-1)).min())


def r1_images():
    meta = json.load(open(os.path.join(SPEC, "paths.json")))
    z = np.load(os.path.join(SPEC, "paths.npz"))
    return meta["R1"]["symbols"], {k: z["R1_positions"][k] for k in R1_IMAGES}


def first_cells(seed):
    """the first image's content for C1 and C2: (symbols, positions, solute atom count, kept water molecules)"""
    mols, cell, t = base_box(seed)
    i = site_of(mols, cell)
    others = [m for j, m in enumerate(mols) if j != i]
    rad = (["O", "H"], mols[i, :2].copy())
    sym, imgs = r1_images()
    shift = mols[i, 0] - imgs[0][0]
    imgs = {k: p + shift for k, p in imgs.items()}
    allsol = np.concatenate(list(imgs.values()))
    kept = [m for m in others if min_image_dist(m, allsol, cell) >= CLASH_A]
    return {"cell": cell, "time_ps": t, "site": i, "mols": mols, "rad": rad, "others": others,
            "r1_symbols": sym, "r1": imgs, "r1_kept": kept, "n_removed": len(others) - len(kept) + 1}


def supercell(first, mols, cell, reps):
    """first: (symbols, positions) of image (0,0,0); every other image the base cell's waters.  Atom order: the first
    image's atoms, then the other images'."""
    sym, pos = list(first[0]), [np.asarray(first[1], float).reshape(-1, 3)]
    flat = mols.reshape(-1, 3)
    for a in range(reps[0]):
        for b in range(reps[1]):
            for c in range(reps[2]):
                if (a, b, c) == (0, 0, 0):
                    continue
                sym += ["O", "H", "H"] * len(mols)
                pos.append(flat + a * cell[0] + b * cell[1] + c * cell[2])
    return sym, np.concatenate(pos), cell * np.array(reps, float)[:, None]


def waters_flat(ms):
    return ["O", "H", "H"] * len(ms), (np.concatenate(ms) if len(ms) else np.zeros((0, 3)))


def build(a):
    out = {}
    for seed in SEEDS + (SMOKE_SEED,):
        f = first_cells(seed)
        out[str(seed)] = {"time_ps": f["time_ps"], "site": f["site"], "r1_waters_removed": f["n_removed"],
                          "r1_waters_kept": len(f["r1_kept"])}
        print(f"seed {seed}: frame at {f['time_ps']} ps, site molecule {f['site']}, R1 removes {f['n_removed']} "
              f"waters (keeps {len(f['r1_kept'])})", flush=True)
    return out


# --------------------------------------------------------------------------------------------------------- backends
class Backend:
    def __init__(self, kind, model, device="cpu", prop1=True):
        self.kind, self.model = kind, model
        if kind == "mace":
            import preprint_common as P
            self.P = P
            self.calc = P.load(model, device)
            self.sb = None
            if prop1:
                import preprint_spectator as S
                self.sb = S.Backend("mace", model, device)
            self.id = {"checkpoint_sha256": P.sha256(P.checkpoint_path(model)), "environment": P.environment()}
        else:
            sys.path.insert(0, os.path.join(REPO, "preprint"))
            import aimnet2_tests as A2
            self.A2 = A2
            self.calc = A2.load(model)
            self.method = "simple"
            import aimnet
            self.id = {"aimnet": getattr(aimnet, "__version__", "?"), "periodic_coulomb": "dsf (cutoff 15 A, alpha 0.2: the calculator default)"}

    def _aim(self, symbols, pos, mult, cell, forces):
        import torch
        want = "dsf" if cell is not None else "simple"           # dsf: the default for a periodic input
        if want != self.method:
            self.calc.set_lrcoulomb_method(want)
            self.method = want
        d = {"coord": np.asarray(pos, float), "numbers": np.asarray(self.A2.Z(list(symbols))), "charge": 0.0,
             "mult": float(mult)}
        if cell is not None:
            d["cell"] = np.asarray(cell, float)
        o = self.calc(d, forces=forces)
        g = lambda k: np.ravel(o[k].detach().to(torch.float64).numpy()) if k in o else None   # noqa: E731
        e = float(g("energy")[0])
        f = g("forces").reshape(-1, 3) if forces else None
        return e, f, g("charges"), g("spin_charges")

    def _mace(self, symbols, pos, mult, cell, forces):
        import torch
        from ase import Atoms
        from mace.tools import torch_tools
        at = Atoms(list(symbols), positions=np.asarray(pos, float), cell=cell, pbc=cell is not None)
        at.info["charge"], at.info["spin"] = 0, mult
        if forces:
            at.calc = self.calc
            e = float(at.get_potential_energy())
            return e, np.asarray(at.get_forces(), float), None, None
        batch = self.calc._atoms_to_batch(at)
        with torch_tools.default_dtype("float64"):
            out = self.calc.models[0](batch.to_dict(), compute_force=False, compute_stress=False)
        n = len(symbols)

        def per_atom(k):
            v = out.get(k)
            if not isinstance(v, torch.Tensor):
                return None
            v = v.detach().cpu().numpy()[:n]
            return v.reshape(v.shape[0], -1).sum(axis=1)
        return float(out["energy"].detach().cpu()[0]), None, per_atom("charges"), per_atom("spins")

    def energy(self, symbols, pos, mult, cell=None):
        """(kcal/mol, charges, spins)"""
        e, _, q, s = (self._mace if self.kind == "mace" else self._aim)(symbols, pos, mult, cell, False)
        return e * KCAL_PER_EV, q, s

    def ef(self, symbols, pos, mult):
        """(eV, forces eV/A), open structure"""
        e, f, _, _ = (self._mace if self.kind == "mace" else self._aim)(symbols, pos, mult, None, True)
        return e, f


def fsum(x, sl):
    return float(np.sum(x[sl])) if x is not None else None


# ------------------------------------------------------------------------------------------------------------ test C
def test_C(be, seeds, cells, prev=None, save=None):
    out = prev if prev is not None else {}
    for seed in seeds:
        f = first_cells(seed)
        mols, cell = f["mols"], f["cell"]
        res = out.setdefault(str(seed), {"time_ps": f["time_ps"], "site": f["site"],
                                         "r1_waters_removed": f["n_removed"], "cells": {}})
        wr_s, wr_p = waters_flat(f["others"])
        rad_first = (f["rad"][0] + wr_s, np.concatenate([f["rad"][1], wr_p]))
        pure_first = (["O", "H", "H"] * len(mols), mols.reshape(-1, 3))
        k_s, k_p = waters_flat(f["r1_kept"])
        nsol = len(f["r1_symbols"])
        for reps in cells:
            key = "x".join(map(str, reps))
            if key in res["cells"]:
                continue
            t0 = time.time()
            ncell = int(np.prod(reps))
            sym, pos, sc = supercell(pure_first, mols, cell, reps)
            e_pure = be.energy(sym, pos, 1, sc)[0]
            sym, pos, sc = supercell(rad_first, mols, cell, reps)
            e_rad, q, s = be.energy(sym, pos, 2, sc)
            row = {"n_waters": 64 * ncell, "n_atoms_rad": len(sym), "E_pure": e_pure, "E_rad": e_rad,
                   "E_pure_per_cell": e_pure / ncell, "spin_radical": fsum(s, slice(0, 2)),
                   "charge_radical": fsum(q, slice(0, 2)), "spin_rest": fsum(s, slice(2, None)), "R1": {}}
            for k, p in f["r1"].items():
                sym, pos, sc = supercell((list(f["r1_symbols"]) + k_s, np.concatenate([p, k_p])), mols, cell, reps)
                e, q, s = be.energy(sym, pos, 2, sc)
                row["R1"][str(k)] = {"E": e, "spin_solute": fsum(s, slice(0, nsol)),
                                     "charge_solute": fsum(q, slice(0, nsol))}
            row["seconds"], row["peak_rss_gb"] = time.time() - t0, peak_gb()
            res["cells"][key] = row
            print(f"  C seed {seed} {key}: {row['seconds']:.0f} s, peak {row['peak_rss_gb']:.1f} GB", flush=True)
            if save:
                save()
    return out


# ------------------------------------------------------------------------------------------------------------ test V
def molecule(name):
    if name == "H2O":
        return list(WATER[0]), np.array(WATER[1], float)
    from ase.build import molecule as m
    a = m(name)
    return list(a.get_chemical_symbols()), a.get_positions()


def spectator(x):
    return (list(WATER[0]), np.array(WATER[1], float)) if x == "H2O" else (list(RAD.RADICALS[x][0]),
                                                                           np.array(RAD.RADICALS[x][1], float))


def optimise(be, symbols, pos, mult, n_free):
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
    from ase.constraints import FixAtoms
    from ase.optimize import BFGS

    class Fn(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            e, f = be.ef(list(atoms.get_chemical_symbols()), atoms.get_positions(), mult)
            self.results = {"energy": e, "forces": f}

    at = Atoms(symbols, positions=np.asarray(pos, float))
    if n_free < len(symbols):
        at.set_constraint(FixAtoms(indices=list(range(n_free, len(symbols)))))
    at.calc = Fn()
    opt = BFGS(at, logfile=None, maxstep=0.05)
    ok = bool(opt.run(fmax=FMAX, steps=OPT_STEPS))
    return at.get_positions(), ok, opt.get_number_of_steps()


def hessian(be, symbols, pos, mult, n_free):
    n = 3 * n_free
    H = np.zeros((n, n))
    for i in range(n):
        a, c = divmod(i, 3)
        fs = []
        for sgn in (1, -1):
            p = np.array(pos, float)
            p[a, c] += sgn * H_FD
            fs.append(be.ef(symbols, p, mult)[1][:n_free].ravel())
        H[i] = -(fs[0] - fs[1]) / (2 * H_FD)
    return 0.5 * (H + H.T)


def frequencies(H, symbols, pos):
    from ase.data import atomic_masses, atomic_numbers
    m = np.array([atomic_masses[atomic_numbers[s]] for s in symbols])
    r = pos - (m[:, None] * pos).sum(0) / m.sum()
    sm = np.sqrt(m)[:, None]
    vecs = [(np.tile(np.eye(3)[k], (len(m), 1)) * sm).ravel() for k in range(3)]
    vecs += [(np.cross(np.eye(3)[k], r) * sm).ravel() for k in range(3)]
    Uv, S, _ = np.linalg.svd(np.array(vecs).T, full_matrices=False)
    Uv = Uv[:, S > 1e-6 * S.max()]
    mm = np.repeat(m, 3)
    Hm = H / np.sqrt(np.outer(mm, mm))
    Pm = np.eye(len(mm)) - Uv @ Uv.T
    w = np.sort(np.linalg.eigvalsh(Pm @ Hm @ Pm))[Uv.shape[1]:]
    return np.sign(w) * np.sqrt(np.abs(w)) * CM1


def internals(symbols, pos):
    hv = [i for i, s in enumerate(symbols) if s != "H"][0]
    hs = [i for i, s in enumerate(symbols) if s == "H"]
    bonds = [float(np.linalg.norm(pos[h] - pos[hv])) for h in hs]
    ang = []
    for a in range(len(hs)):
        for b in range(a + 1, len(hs)):
            u, v = pos[hs[a]] - pos[hv], pos[hs[b]] - pos[hv]
            ang.append(float(np.degrees(np.arccos(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v)))))
    return bonds, ang


def test_V(be, mols, spects, dists, prev=None, save=None):
    out = prev if prev is not None else {}
    for name in mols:
        if name in out and out[name].get("done"):
            continue
        t0 = time.time()
        sB, pB = molecule(name)
        nB = len(sB)
        g0, ok, steps = optimise(be, sB, pB, 1, nB)
        f_alone = be.ef(sB, g0, 1)[1]
        nu0 = frequencies(hessian(be, sB, g0, 1, nB), sB, g0)
        t = np.ones(3)                                           # numerical floor: B translated by (1, 1, 1) A
        nu_t = frequencies(hessian(be, sB, g0 + t, 1, nB), sB, g0)
        b0, a0 = internals(sB, g0)
        res = {"opt_converged": ok, "opt_steps": steps, "geometry": g0.tolist(), "freq_alone": nu0.tolist(),
               "fmax_alone": float(np.abs(f_alone).max()), "freq_floor_translation": float(np.abs(nu_t - nu0).max()),
               "bonds_alone": b0, "angles_alone": a0, "spectators": {}}
        for x in spects:
            sX, pX = spectator(x)
            mult = 1 if x == "H2O" else 2
            byd = {}
            for d in dists:
                X = pX - pX[0] + g0[0] + d * U
                sym, pos = sB + sX, np.concatenate([g0, X])
                f_with = be.ef(sym, pos, mult)[1][:nB]
                df = f_with - f_alone
                nu = frequencies(hessian(be, sym, pos, mult, nB), sB, g0)
                g1, ok1, st1 = optimise(be, sym, pos, mult, nB)
                b1, a1 = internals(sB, g1[:nB])
                r = {"spurious_force": df.tolist(), "f_spur_max": float(np.linalg.norm(df, axis=1).max()),
                     "freq": nu.tolist(), "dfreq_max": float(np.abs(nu - nu0).max()),
                     "dbond_max": float(np.abs(np.array(b1) - b0).max()),
                     "dangle_max": float(np.abs(np.array(a1) - a0).max()) if a0 else 0.0,
                     "reopt_converged": ok1, "reopt_steps": st1}
                if be.kind == "mace" and be.sb is not None and x != "H2O" and d == max(V_DIST):
                    gm, gp = np.zeros((nB, 3)), np.zeros((nB, 3))
                    for i in range(nB):
                        for c in range(3):
                            v = []
                            for sgn in (1, -1):
                                p = g0.copy()
                                p[i, c] += sgn * H_P1
                                v.append(be.sb.prop1(sB, p, 1, sX, X, 2, mult))
                            gm[i, c] = (v[0]["measured"] - v[1]["measured"]) / (2 * H_P1) / KCAL_PER_EV
                            gp[i, c] = (v[0]["predicted"] - v[1]["predicted"]) / (2 * H_P1) / KCAL_PER_EV
                    r["prop1"] = {"force_measured_fd": (-gm).tolist(), "force_predicted_fd": (-gp).tolist(),
                                  "rms_measured": float(np.sqrt(np.mean(gm ** 2))),
                                  "rms_difference": float(np.sqrt(np.mean((gm - gp) ** 2))),
                                  "fd_vs_forces": float(np.abs(-gm - df).max())}
                byd[str(d)] = r
            res["spectators"][x] = byd
        res["done"], res["seconds"] = True, time.time() - t0
        out[name] = res
        print(f"  V {name}: {res['seconds']:.0f} s", flush=True)
        if save:
            save()
    return out


# -------------------------------------------------------------------------------------------------------------- run
def run(a):
    out_dir = a.out or OUT
    os.makedirs(out_dir, exist_ok=True)
    default = MACE_MODELS if a.backend == "mace" else AIMNET_MODELS
    for model in (a.models or default).split(","):
        path = os.path.join(out_dir, f"{model}.json")
        doc = json.load(open(path)) if os.path.exists(path) else {}
        t0 = time.time()
        be = Backend(a.backend, model, prop1=not a.smoke)
        doc.setdefault("meta", {})
        doc["meta"].update({"model": model, "backend": a.backend, "id": be.id, "smoke": a.smoke})

        def save():
            with open(path, "w") as fh:
                json.dump(doc, fh, indent=1, default=float)
        print(f"{model}: loaded [{time.time() - t0:.0f} s]", flush=True)
        if a.smoke:
            doc["C"] = test_C(be, (SMOKE_SEED,), [tuple(map(int, c.split("x"))) for c in a.smoke_cells.split(",")],
                              doc.get("C"), save)
            doc["V"] = test_V(be, ("CH4",), ("H",), (max(V_DIST),), doc.get("V"), save)   # CH4: not registered
        else:
            # results go into doc as they come, so that save() keeps every finished step (7 Dec, after the
            # registered runs: before this, V's results reached doc only when all three molecules had finished)
            mols = tuple(a.mols.split(",")) if a.mols else V_MOLS
            if "C" in a.tests:
                doc["C"] = test_C(be, SEEDS, SMALL, doc.setdefault("C", {}), save)
            if "V" in a.tests:
                doc["V"] = test_V(be, mols, V_SPECT, V_DIST, doc.setdefault("V", {}), save)
            if "C" in a.tests and not a.no_big:
                doc["C"] = test_C(be, SEEDS, SUPERCELLS, doc.setdefault("C", {}), save)
        doc["meta"]["seconds_total"] = doc["meta"].get("seconds_total", 0.0) + time.time() - t0
        save()
        print(f"{model}: written {path} [{time.time() - t0:.0f} s, peak {peak_gb():.1f} GB]", flush=True)


# ------------------------------------------------------------------------------------------------------------- read
BAND_SPIN, MATTER_SPIN = 0.01, 0.1
BAND_E_C, MATTER_E = 0.5, 1.0
BAND_F, MATTER_F = 1e-3, 0.05
BAND_NU, MATTER_NU = 1.0, 10.0
BAND_R, MATTER_R = 1e-4, 0.005
BAND_ANG, MATTER_ANG = 0.01, 0.5
REPL = 1e-3


def c_rows(doc):
    """per seed: the shifts against (1,1,1) for every supercell that ran"""
    out = {}
    for seed, r in doc.get("C", {}).items():
        cells = r["cells"]
        if "1x1x1" not in cells:
            continue
        b = cells["1x1x1"]
        b_bde = b["E_rad"] - b["E_pure"]
        b_rxn = b["R1"]["8"]["E"] - b["R1"]["0"]["E"]
        b_ts = b["R1"]["5"]["E"] - b["R1"]["0"]["E"]
        rows = {}
        for key, c in cells.items():
            rows[key] = {"n_waters": c["n_waters"], "spin_radical": c["spin_radical"],
                         "dspin": c["spin_radical"] - b["spin_radical"],
                         "dBDE": (c["E_rad"] - c["E_pure"]) - b_bde,
                         "d_rxn": (c["R1"]["8"]["E"] - c["R1"]["0"]["E"]) - b_rxn,
                         "d_ts": (c["R1"]["5"]["E"] - c["R1"]["0"]["E"]) - b_ts,
                         "spin_solute_0": c["R1"]["0"]["spin_solute"], "spin_solute_8": c["R1"]["8"]["spin_solute"],
                         "replication": c["E_pure_per_cell"] - b["E_pure_per_cell"]}
        out[seed] = {"largest": max(rows, key=lambda k: rows[k]["n_waters"]), "rows": rows}
    return out


def read(a):
    files = sorted(glob.glob(os.path.join(a.out or OUT, "*.json")))
    files = [f for f in files if os.path.basename(f) != "summary.json"]
    summary = {}
    for f in files:
        doc = json.load(open(f))
        if doc.get("meta", {}).get("smoke"):
            continue
        m = doc["meta"]["model"]
        mace = doc["meta"]["backend"] == "mace"
        v = {}
        C = c_rows(doc)
        if C:
            big = {s: C[s]["rows"][C[s]["largest"]] for s in C}
            v["C_largest_cell"] = {s: C[s]["largest"] for s in C}
            v["C1a_spin_changes"] = all(abs(r["dspin"]) > BAND_SPIN for r in big.values())
            v["C1a_spin_matters"] = any(abs(r["dspin"]) >= MATTER_SPIN for r in big.values())
            v["C1b_dBDE_beyond_band"] = all(abs(r["dBDE"]) > BAND_E_C for r in big.values())
            v["C1b_dBDE_matters"] = any(abs(r["dBDE"]) >= MATTER_E for r in big.values())
            v["C2_shift_beyond_band"] = all(max(abs(r["d_rxn"]), abs(r["d_ts"])) > BAND_E_C for r in big.values())
            v["C2_shift_matters"] = any(max(abs(r["d_rxn"]), abs(r["d_ts"])) >= MATTER_E for r in big.values())
            v["C3_replication_holds"] = all(abs(r["replication"]) <= REPL for s in C for r in C[s]["rows"].values())
            v["C_table"] = C
        V = doc.get("V", {})
        if V:
            far = str(max(V_DIST))
            rad = [x for x in V_SPECT if x != "H2O"]
            fmax = {b: max(V[b]["spectators"][x][far]["f_spur_max"] for x in rad) for b in V}
            numax = {b: max(V[b]["spectators"][x][far]["dfreq_max"] for x in rad) for b in V}
            v["V1_force_every_molecule"] = all(fmax[b] > BAND_F for b in V)
            v["V2_freq_every_molecule"] = all(numax[b] > BAND_NU for b in V)
            v["V3_matters"] = any(V[b]["spectators"][x][d]["f_spur_max"] >= MATTER_F
                                  or V[b]["spectators"][x][d]["dfreq_max"] >= MATTER_NU
                                  for b in V for x in rad for d in (str(dd) for dd in V_DIST))
            v["V_largest_force_far"] = fmax
            v["V_largest_dfreq_far"] = numax
            v["V_largest_dbond_far"] = {b: max(V[b]["spectators"][x][far]["dbond_max"] for x in rad) for b in V}
            v["V_freq_floor"] = {b: V[b]["freq_floor_translation"] for b in V}
            if mace:
                pm, dd = [], []
                for b in V:
                    for x in rad:
                        p = V[b]["spectators"][x][far].get("prop1")
                        if p:
                            pm.append(np.array(p["force_measured_fd"]).ravel())
                            dd.append((np.array(p["force_measured_fd"]) - np.array(p["force_predicted_fd"])).ravel())
                if pm:
                    rms_m = float(np.sqrt(np.mean(np.concatenate(pm) ** 2)))
                    rms_d = float(np.sqrt(np.mean(np.concatenate(dd) ** 2)))
                    v["V4_prop1_reproduces"] = rms_d <= max(0.01 * rms_m, 1e-4)
                    v["V4_rms_difference_vs_rms"] = [rms_d, rms_m]
        summary[m] = v
        print(f"\n== {m}")
        for s, c in (C or {}).items():
            for key, r in c["rows"].items():
                print(f"  C seed {s} {key:>6} ({r['n_waters']:4d} waters): s_R {r['spin_radical']:+.3f} "
                      f"(d {r['dspin']:+.3f})  dBDE {r['dBDE']:+.3f}  d_rxn {r['d_rxn']:+.3f}  d_TS {r['d_ts']:+.3f}"
                      f"  repl {r['replication']:+.1e}")
        if V:
            for b in V:
                print(f"  V {b}: largest at 1e4 A over radicals: force {fmax[b]:.2e} eV/A, dfreq {numax[b]:.2f} "
                      f"cm-1, dbond {v['V_largest_dbond_far'][b]:.1e} A (floor {V[b]['freq_floor_translation']:.2f})")
        print("  " + "  ".join(f"{k}: {val}" for k, val in v.items() if isinstance(val, bool)))
    with open(os.path.join(a.out or OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("build", "run", "read"))
    ap.add_argument("--backend", choices=("mace", "aimnet"), default="mace")
    ap.add_argument("--models", default=None)
    ap.add_argument("--tests", default="C,V")
    ap.add_argument("--mols", default=None, help="V's molecules (default: H2O,NH3,HF); to split a resubmission")
    ap.add_argument("--no_big", action="store_true", help="skip the (3,3,3) supercells")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke_cells", default="1x1x1,2x1x1")
    a = ap.parse_args()
    {"build": build, "run": run, "read": read}[a.stage](a)


if __name__ == "__main__":
    main()
