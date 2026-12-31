#!/usr/bin/env python
"""hfo2_film.py -- films of HfO2 and their DFT (29 Dec 2026; notes/hfo2-films.md).  Env ec:

    python scripts/hfo2_film.py inputs SET K      # results/hfo2/vasp/<set>_K/: VASP's files, INCAR and KPOINTS by stage
    python scripts/hfo2_film.py parse SET K       # results/hfo2/dft/<set>_K.npz
    python scripts/hfo2_film.py status            # what is there; whether the check cell agrees with the public data
    python scripts/hfo2_film.py bulk --public ~/extended_les_fit    # results/hfo2/bulk.npz, bulk_m.npz, check_cell.npz

THE FILMS (results/hfo2/films.npz; made by baselines/mace/hfo2_read.py sample).  Two, three and four O-Hf-O layers of
the polar phase Pca2_1 along [111], 24, 36 and 48 atoms, whole layers on both faces, in the bulk's in-plane cell at the
public data set's own lattice (5.213, 5.003, 5.024 A), 20 A of vacuum.  Four frames a thickness from 300 K dynamics with
the published short-range model: two with the film's dipole held near zero, two with it held where the film's own field
drops about 1.2 V across it, the size it has in DFT's relaxed free-standing (111) films (0.13 V/A over 0.9 nm, Zhu et
al., arXiv:2509.12952).  Left alone that model keeps the bulk's dipole, and 4 layers would drop more than 4 V.

THE DFT is the public data set's (Park et al., arXiv:2605.05746): VASP, PBEsol, 500 eV, PREC Accurate, ADDGRID, EDIFF
1E-8, KSPACING 0.2, Hf_sv and O.  SETS and their stages:
  bulk 0    the unit cell of Pca2_1, 12 atoms.  e: energy and forces; r: eps_inf and Born charges (LEPSILON)
  check 0   one public bulk cell of 96 atoms, e alone: energy and forces have to come out as published
  film 0-11 2, 3 and 4 layers, 4 frames each.  e: 5 x 5 x 1, the public data's density of k points, with the dipole
            correction along z; r: 3 x 3 x 1, without it
A film's r run is periodic: 1 - 1 / eps_zz and Z / eps_zz are its answers to the field in the vacuum, eps_xx - 1 and Z
those to a field along it.

31 Dec (the note's section 14), results/hfo2/faces.npz, sampled in the same way:
  new 0-7   the blind test: four faces nobody has looked at, two frames each (FACES: the polar and the monoclinic phase,
            whole repeats cut where the fewest Hf-O bonds break, no nominal dipole; their outermost Hf have 4 or 5 O,
            on (111) 6).  Stages as a film's, meshes as dense
  thin 0-39 two layers of (111), 24 atoms, to train on.  f: energy and forces in the periodic box, no dipole correction,
            a film's r mesh.  (For film 0-11 the r run holds the same: it differs from e by the box's own field times
            DFT's response, to 0.0004 eV/A.)
  bulk 1    the monoclinic unit cell"""
import argparse
import glob
import itertools
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUT = "results/hfo2"
FILMS, BULK, CELLS, CHECK, PRED, DFT, RUNS = (os.path.join(OUT, f) for f in (
    "films.npz", "bulk.npz", "cells.npz", "check_cell.npz", "pred", "dft", "vasp"))
MONO, NEW = (os.path.join(OUT, f) for f in ("bulk_m.npz", "faces.npz"))
LAYERS, FRAMES, VACUUM = (2, 3, 4), 4, 20.0
FACES = (("Pca2_1", (1, 0, 0), 2), ("Pca2_1", (1, 1, 0), 3), ("P2_1/c", (0, 0, 1), 2), ("P2_1/c", (1, 0, 1), 3))
NOMINAL, BOND = (5.2, -2.6), 2.75                                    # e; the longest Hf-O distance that counts, A
POTCARS = "/home/energy/modules/software/VASP/vasp-potpaw-64/potpaw_PBE"
PAW = {"Hf": ("Hf_sv", "PAW_PBE Hf_sv 10Jan2008"), "O": ("O", "PAW_PBE O 08Apr2002")}
SETS = {"bulk": 2, "check": 1, "film": len(LAYERS) * FRAMES, "new": 2 * len(FACES), "thin": 40}
STAGES = {"bulk": ("e", "r"), "check": ("e",), "film": ("e", "r"), "new": ("e", "r"), "thin": ("f",)}
SPACING = {"e": 0.204, "r": 0.34, "f": 0.34}                     # a film's k points, 1/A: 5 x 5 and 3 x 3 for (111)
MJ_M2 = 16021.766                                                                     # eV / A^2


# ------------------------------------------------------------------------------------------------------ the structures
def build(n, vacuum=VACUUM):
    """(cell, positions, hf, the layers' spacing, the area): n whole O-Hf-O layers of Pca2_1's (111) planes, cut half
    way between Hf planes, the normal along z, Hf first."""
    d = np.load(BULK)
    A, f, hf = d["cell"], d["x"] @ np.linalg.inv(d["cell"]), d["hf"]
    L = np.array([[1, -1, 0], [0, 1, -1]]) @ A
    normal = np.cross(*L)
    area = np.linalg.norm(normal)
    normal, h = normal / area, abs(np.linalg.det(A)) / area
    e = L[0] / np.linalg.norm(L[0])
    R = np.stack([e, np.cross(normal, e), normal])
    g = np.stack(np.meshgrid(*[np.arange(-n - 6, n + 7)] * 3, indexing="ij"), -1).reshape(-1, 3)
    X, H, ab = ((f[None] + g[:, None]).reshape(-1, 3) @ A) @ R.T, np.tile(hf, len(g)), (L @ R.T)[:, :2]
    phase = np.angle(np.exp(2j * np.pi * X[H][:, 2] / h).mean()) / (2 * np.pi)            # where the Hf planes sit
    lo = (phase - 0.5) * h
    s = X[:, :2] @ np.linalg.inv(ab)
    keep = (X[:, 2] >= lo) & (X[:, 2] < lo + n * h) & np.all((s > -1e-6) & (s < 1 - 1e-6), 1)
    X, H = X[keep], H[keep]
    o = np.lexsort((X[:, 2].round(3), ~H))
    X, H = X[o], H[o]
    X[:, 2] += vacuum / 2 - lo
    cell = np.zeros((3, 3))
    cell[:2, :2], cell[2, 2] = ab, n * h + vacuum
    return cell, X, H, h, area


def crystal(phase):
    """(cell, fractional positions, hf) of a phase's unit cell."""
    d = np.load({"Pca2_1": BULK, "P2_1/c": MONO}[phase])
    return d["cell"], (d["x"] @ np.linalg.inv(d["cell"])) % 1, d["hf"]


def neighbours(cell, x, hf):
    """how many unlike atoms every atom of a film has within BOND."""
    d, N = x[:, None] - x[None], 0
    for t in itertools.product((-1, 0, 1), (-1, 0, 1), (0,)):
        N = N + (np.linalg.norm(d + np.array(t) @ cell, axis=-1) < BOND) * (hf[:, None] != hf[None])
    return N.sum(1)


def cut(phase, hkl, rep, vacuum=VACUUM):
    """(cell, positions, hf, a repeat's height, the area): rep whole repeats of a phase along the plane hkl, cut where
    the fewest Hf-O bonds break and, among those, where the nominal dipole is least; the normal along z, Hf first."""
    A, f, hf = crystal(phase)
    I = [np.array(v) for v in itertools.product(range(-3, 4), repeat=3) if any(v) and np.dot(v, hkl) == 0]
    I.sort(key=lambda v: (round(np.linalg.norm(v @ A), 6), *(-v)))                    # the two shortest in the plane
    a = I[0]
    b = next(v for v in I if np.linalg.norm(np.cross(a @ A, v @ A)) > 1e-6)
    n = np.linalg.inv(A) @ np.array(hkl, float)
    n /= np.linalg.norm(n)
    b = -b if np.dot(np.cross(a @ A, b @ A), n) < 0 else b
    area = np.linalg.norm(np.cross(a @ A, b @ A))
    h, e = abs(np.linalg.det(A)) / area, a @ A / np.linalg.norm(a @ A)
    R = np.stack([e, np.cross(n, e), n])
    g = np.array(list(itertools.product(range(-rep - 5, rep + 6), repeat=3)))
    X, H = ((f[None] + g[:, None]).reshape(-1, 3) @ A) @ R.T, np.tile(hf, len(g))
    ab = (np.stack([a, b]) @ A @ R.T)[:, :2]
    s, z = X[:, :2] @ np.linalg.inv(ab), np.sort((f @ A @ n) % h)
    inside, best = np.all((s > -1e-6) & (s < 1 - 1e-6), 1), None
    for lo, hi in zip(z, np.append(z[1:], z[0] + h)):
        if hi - lo < 0.05:
            continue
        k = inside & (X[:, 2] >= (lo + hi) / 2) & (X[:, 2] < (lo + hi) / 2 + rep * h)
        cell = np.zeros((3, 3))
        cell[:2, :2], cell[2, 2] = ab, rep * h + vacuum
        o = np.lexsort((X[k][:, 2].round(3), ~H[k]))
        x, w = X[k][o] + [0, 0, vacuum / 2 - (lo + hi) / 2], H[k][o]
        rank = (-int(neighbours(cell, x, w)[w].sum()), round(abs(float(np.where(w, *NOMINAL) @ x[:, 2])), 3))
        if best is None or rank < best[0]:
            best = rank, (cell, x, w, h, area)
    return best[1]


def run_bulk(a):
    """the unit cells of the polar and the monoclinic phase and the check cell, from the public data."""
    import spglib
    from ase.io import iread
    root = os.path.join(os.path.expanduser(a.public), "data-sets")
    calm = {240: ("P2_1/c", MONO), 1871: ("Pca2_1", BULK)}                   # their phase's lowest forces, 0.03 eV/A
    for i, at in enumerate(iread(os.path.join(root, "train_HfO2.xyz"), index=":1872")):
        if i in calm:
            x = (at.cell.array, at.get_scaled_positions(), at.numbers)
            assert spglib.get_spacegroup(x, symprec=0.02).startswith(calm[i][0])
            c, f, z = spglib.standardize_cell(x, to_primitive=False, no_idealize=False, symprec=0.25)
            o = np.argsort(z != 72, kind="stable")
            np.savez(calm[i][1], cell=c, x=(f @ c)[o], hf=z[o] == 72)
    for i, at in enumerate(iread(os.path.join(root, "HfO2_becs.xyz"), index=":")):
        if len(at) == 96 and np.linalg.norm(at.cell.array, axis=1).min() > 10.5:         # 3 k points a side
            break
    o = np.argsort(at.numbers != 72, kind="stable")
    np.savez(CHECK, cell=at.cell.array, x=at.positions[o], hf=at.numbers[o] == 72, index=i,
             E=at.get_potential_energy(force_consistent=True), F=at.get_forces()[o])
    print(f"{BULK}: {np.round(np.diag(c), 3).tolist()} A; {CHECK}: public cell {i}")


def unit(which, k):
    """{x, cell, hf} of a run."""
    if which in ("new", "thin"):
        d = np.load(NEW)
        i = int(d["thin_face"]) if which == "thin" else k // 2
        return {"x": d[f"{which}{k}"], "cell": d[f"cell{i}"], "hf": d[f"hf{i}"]}
    if which != "film":
        d = np.load({"bulk": (BULK, MONO)[k], "check": CHECK}[which])
        return {q: d[q] for q in ("x", "cell", "hf")}
    d, n = np.load(FILMS), LAYERS[k // FRAMES]
    return {"x": d[f"x{n}"][k % FRAMES], "cell": d[f"cell{n}"], "hf": d[f"hf{n}"]}


def thick(which, k):
    """A: a film's repeats times their height."""
    if which == "film":
        return LAYERS[k // FRAMES] * float(np.load(FILMS)["layer"])
    d = np.load(NEW)
    return float(d[f"thick{int(d['thin_face']) if which == 'thin' else k // 2}"])


# ---------------------------------------------------------------------------------------------------------------- VASP
def incar(which, stage, kpar=2):
    tags = {"SYSTEM": f"hfo2_{which}_{stage}", "PREC": "Accurate", "ENCUT": 500, "GGA": "PS", "EDIFF": "1E-8",
            "ADDGRID": ".TRUE.", "LREAL": ".FALSE.", "ISMEAR": 0, "SIGMA": 0.05, "ISYM": 0, "NELM": 150,
            "KPAR": kpar, "LWAVE": ".FALSE.", "LCHARG": ".FALSE."}
    if which in ("bulk", "check"):
        tags.update(KSPACING=0.2, KGAMMA=".TRUE.")
    elif stage == "e":
        tags.update(LDIPOL=".TRUE.", IDIPOL=3, DIPOL="0.5 0.5 0.5")
    if stage == "r":
        tags["LEPSILON"] = ".TRUE."
    return "".join(f"{k} = {v}\n" for k, v in tags.items())


def mesh(u, stage):
    """k points along a film's two sides, no further apart than SPACING."""
    G = 2 * np.pi * np.linalg.inv(u["cell"]).T
    return [int(np.ceil(np.linalg.norm(g) / SPACING[stage] - 1e-6)) for g in G[:2]]


def poscar(u, name):
    n = int(u["hf"].sum())
    assert u["hf"][:n].all(), "Hf first"
    rows = [name, "1.0", *(" ".join(f"{v:.10f}" for v in a) for a in u["cell"]), "Hf O", f"{n} {len(u['hf']) - n}",
            "Cartesian", *(" ".join(f"{v:.10f}" for v in x) for x in u["x"])]
    return "\n".join(rows) + "\n"


def potcar(root):
    text = ""
    for el, (folder, titel) in PAW.items():
        t = open(os.path.join(root, folder, "POTCAR")).read()
        got = re.search(r"TITEL\s*=\s*(.+)", t).group(1).strip()
        if got != titel:
            print(f"NOTE {el}: {got}, where the public data have {titel}; the check cell says whether it matters")
        text += t
    return text


def run_inputs(a):
    d = os.path.join(RUNS, f"{a.set}_{a.k}")
    if not 0 <= a.k < SETS[a.set]:
        raise SystemExit(f"{a.set} has units 0 to {SETS[a.set] - 1}")
    os.makedirs(d, exist_ok=True)
    files = {"POSCAR": poscar(unit(a.set, a.k), f"{a.set}_{a.k}"), "POTCAR": potcar(a.potcars),
             "stages.list": "\n".join(STAGES[a.set]) + "\n", **{f"INCAR.{s}": incar(a.set, s) for s in STAGES[a.set]}}
    if a.set in ("film", "new", "thin"):
        for s in STAGES[a.set]:
            p, q = mesh(unit(a.set, a.k), s)
            files[f"KPOINTS.{s}"] = f"{p} x {q} x 1\n0\nGamma\n{p} {q} 1\n0 0 0\n"
    for f, t in files.items():
        p = os.path.join(d, f)
        if os.path.exists(p) and open(p).read() != t:
            raise SystemExit(f"{p} is there and differs: move {d} away first")
        open(p, "w").write(t)
    print(f"{d}: {', '.join(files)}")


def run_parse(a):
    import e4_a0 as A0
    import e4_a2 as A2
    d, u, out = os.path.join(RUNS, f"{a.set}_{a.k}"), unit(a.set, a.k), {}
    n = len(u["x"])
    for s in STAGES[a.set]:
        p = os.path.join(d, f"OUTCAR.{s}")
        r = A0.parse_outcar(p, np.arange(n))
        text = open(p, errors="replace").read()
        if not r["done"] or "aborting loop because EDIFF is reached" not in text:
            raise SystemExit(f"{p}: unfinished or not converged")
        out.update({f"{s}_E": r["energy_eV"], f"{s}_F": r["forces_eV_A"], f"{s}_seconds": r["elapsed_s"],
                    f"{s}_cores": r["cores"] or 0, f"{s}_scf": r["scf_steps"]})
        if s == "e" and r["dipole_eA"] is not None:
            out["e_dipole"] = r["dipole_eA"]
        if s == "r":
            Z = A2.born_charges(p, np.arange(n))
            if r["eps_inf"] is None or Z is None:
                raise SystemExit(f"{p}: no dielectric tensor or Born charges")
            out.update(eps=r["eps_inf"], Z=Z.transpose(1, 0, 2))                    # the field's direction first
    os.makedirs(DFT, exist_ok=True)
    np.savez(os.path.join(DFT, f"{a.set}_{a.k}.npz"), **u, **out)
    eps = f", eps {np.round(np.diag(out['eps']), 3).tolist()}" if "eps" in out else ""
    print(f"{a.set}_{a.k}: E {out[STAGES[a.set][0] + '_E']:.4f} eV{eps}")


def answers(z):
    """a film's response from its box's: {along, across: polarisability A^3; Z (3, n, 3)}, across to the field in the
    vacuum.  z: x, cell, eps and Z under tin-foil, DFT's or ours.  The box has no mean field, so the film sits in a
    little less than its own depolarising field; being read in the same box is what makes the two alike."""
    V, e = abs(np.linalg.det(z["cell"])), np.asarray(z["eps"], float)
    Z = np.array(z["Z"], float)
    Z -= Z.mean(1, keepdims=True)
    Z[2] /= e[2, 2]
    return {"Z": Z, "along": V * ((e[0, 0] + e[1, 1]) / 2 - 1) / (4 * np.pi),
            "across": V * (1 - 1 / e[2, 2]) / (4 * np.pi)}


def run_status(a):
    for s, m in SETS.items():
        f = sorted(glob.glob(os.path.join(DFT, f"{s}_*.npz")))
        h = [float(sum(np.load(p)[f"{q}_seconds"] * np.load(p)[f"{q}_cores"] for q in STAGES[s])) / 3600 for p in f]
        print(f"{s}: {len(f)} of {m} parsed" + (f", {np.mean(h):.0f} core-hours each" if f else ""))
    p = os.path.join(DFT, "check_0.npz")
    if os.path.exists(p):
        z, c = np.load(p), np.load(CHECK)
        n = len(c["x"])
        print(f"the check cell against the public data: energy {1000 * (float(z['e_E']) - float(c['E'])) / n:+.2f} meV "
              f"an atom, forces {1000 * np.sqrt(np.mean((z['e_F'] - c['F']) ** 2)):.2f} meV/A rms")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("inputs", "parse"):
        p = sub.add_parser(c)
        p.add_argument("set", choices=tuple(SETS))
        p.add_argument("k", type=int)
        if c == "inputs":
            p.add_argument("--potcars", default=POTCARS)
    sub.add_parser("status")
    sub.add_parser("bulk").add_argument("--public", required=True, help="a clone of ChengUCB/extended_les_fit")
    a = ap.parse_args()
    os.chdir(REPO)
    {"inputs": run_inputs, "parse": run_parse, "status": run_status, "bulk": run_bulk}[a.cmd](a)


if __name__ == "__main__":
    main()
