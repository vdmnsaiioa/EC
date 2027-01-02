#!/usr/bin/env python
"""hfo2_read.py -- the five published HfO2 models of uiu's authors on our (111) films and on held-out bulk cells
(29 Dec 2026; notes/hfo2-films.md).  CPU, env mace-polar, 7 GB; ten minutes, the sampling 40:

    python baselines/mace/hfo2_read.py films --public ~/extended_les_fit    # results/hfo2/pred/<arm>.npz
    python baselines/mace/hfo2_read.py cells --public ~/extended_les_fit    # results/hfo2/pred/cells_uiu.npz
    python baselines/mace/hfo2_read.py sample --public ~/extended_les_fit   # results/hfo2/films.npz: the films
    python baselines/mace/hfo2_read.py faces --public ~/extended_les_fit    # results/hfo2/faces.npz: the blind test's
                                                                            # films and the thin ones to train on
    python baselines/mace/hfo2_read.py new --public ~/extended_les_fit      # pred/new_<arm>.npz: the published models
                                                                            # on the blind test's films
    python baselines/mace/hfo2_read.py trained results/hfo2/runs/*/*_stagetwo.model    # pred/<run>.npz: our trainings
                                                                            # on all twenty films (a GPU, minutes)

THE MODELS (Park et al., arXiv:2605.05746; github.com/ChengUCB/extended_les_fit), all trained by their authors on the
same 3,131 bulk cells, energies and forces: mace (short range), maceles (latent charges), maceles_u (and dipoles), uiu
(and one step of induced dipoles), uQiu (and quadrupoles).

FILMS.  Energies and forces are read in DFT's box.  The latent charges do not add up to zero, nothing makes them, so a
film's energy also grows with the vacuum: "slope", eV per A of it, and "charge", their sum, say how much.
BORN CHARGES as in a large cell (large_cell.born says why): LES's own come out a fifth smaller in the public cells of
10 A, in a film's of 7 A nearly half.  For cells both are kept, for films born()'s.  A periodic box adds a field of its
own to a film with a dipole, a / L of it; it is read at two lengths (GAPS).  Z's rows: the field along x, along y,
across in the vacuum (1 / L -> 0), and across with no field inside (L -> the film), which takes the field inside handed
over.
The bulk's unit cell is read too, for the surface's energy.
sample: 300 K Langevin dynamics of the films with the short-range model, which favours neither side.  It knows no
depolarising field and would keep a film as polar as the bulk: 4 layers would then drop more than 4 V across themselves,
the size of the gap.  So the dipole by the bulk's mean Born charges (NOMINAL) is held by a spring near DIPOLES: 0 in the
first run, and in the second at what drops about 1.2 V across a film of any thickness.  1.2 ps to get there, then a
frame at 2.4 and one at 3.6 ps.
faces (31 Dec 2026; the note's section 14): the same for hfo2_film.py's FACES, a frame at 2.4 ps of either run, the held
dipole by the face's area; and 40 frames of two (111) layers, four runs at 300 and 600 K with either dipole, a frame
every 0.4 ps after the first 1.2.
trained (run_hf.sh's models).  One step: read as the published uiu is; an atom's polarisability is a tensor here, a
number there, so a film's own may differ along and across ("alphas").  Solved together: read as DFT is, in DFT's
periodic box, eps from the sum of its atoms' answers and the Born charges by born(), and hfo2_film.answers makes both
into the film's own.  Also the two unit cells, eps_inf of the 40 held-out bulk cells and the Born charges of ten.  "one"
step with response labels (run_hf.sh oner): read alike, but its latent quantities are physical ones ("physical")."""
import argparse
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (os.path.join(REPO, "scripts"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import hfo2_film as HF                                                                 # noqa: E402
from large_cell import answers, born                                                   # noqa: E402

ARMS = {"mace": "mace-r-5.0-nl-2", "maceles": "maceles-r-5.0-nl-2", "maceles_u": "maceles-u-r-5.0-nl-2",
        "uiu": "maceles-uiu-r-5.0-nl-2", "uQiu": "maceles-uQiu-r-5.0-nl-2"}
GAPS = (20.0, 100.0)                                                                  # A of vacuum
EPS_INF = 5.365                                                                       # the authors' input for HfO2
E0 = 1 / (4 * np.pi * 14.3996454784255)                                               # e^2 / (eV A)
NOMINAL, DIPOLES, SPRING = (5.2, -2.6), (0.0, 1.6), 0.2                               # e; e A; eV / (e A)^2


def calculator(public, arm, dtype="float64"):
    from mace.calculators import MACECalculator
    path = os.path.join(os.path.expanduser(public), "MLIPs", "MACE-LES", "HfO2", ARMS[arm], "Hf02_stagetwo.model")
    return MACECalculator(model_paths=path, device="cpu", default_dtype=dtype, compute_stress=False)


def atoms_of(x, cell, hf):
    from ase import Atoms
    return Atoms(numbers=np.where(hf, 72, 8), positions=x, cell=cell, pbc=True)


def one(calc, at, les):
    """(E eV, F eV/A, the sum of the latent polarisabilities A^3 (3,): xx, yy and zz, that of the charges e)."""
    _, out = answers(calc, at, True)
    E, F, al = float(out["energy"].detach().sum()), out["forces"].detach().cpu().numpy(), np.zeros(3)
    if not les:
        return E, F, al, 0.0
    if out["latent_alphas"] is not None:
        a = out["latent_alphas"].detach().cpu().numpy().reshape(len(at), -1).sum(0)
        al = (np.full(3, a[0]) if len(a) == 1 else a.reshape(3, 3).diagonal()) / E0 / (4 * np.pi)
    return E, F, al, float(out["latent_charges"].detach().sum())


def limits(thick, L, y):
    """y (2, ...) = c + a / L at the boxes L: (c, c + a / thick)."""
    a = (y[0] - y[1]) / (1 / L[0] - 1 / L[1])
    c = y[0] - a / L[0]
    return c, c + a / thick


def by_recipe(calc, single, u, thick, les):
    """{E, F, alpha, alphas (along, across), charge, Z, slope} of a film u by a model that answers in one step, as the
    notes above say."""
    x, L, hf = u["x"], np.array(u["cell"]), u["hf"]
    E, F, al, q = one(calc, atoms_of(x, L, hf), les)
    out = {"E": E, "F": F, "alpha": al.mean(), "alphas": np.array([al[:2].mean(), al[2]]), "charge": q}
    if les:                                                # along: tin-foil is the film's own condition at any length
        box = [L + np.diag([0, 0, thick + g - L[2, 2]]) for g in GAPS]
        Z = [born(single, x, b, np.where(hf, 72, 8), film=True) for b in box]
        out["Z"] = np.concatenate([Z[0][:2], *limits(thick, [b[2, 2] for b in box], [z[2:] for z in Z])])
        out["slope"] = (one(calc, atoms_of(x, L + np.diag([0, 0, 10.0]), hf), les)[0] - E) / 10
    return out


def in_dfts_box(calc, single, u):
    """{E, F, charge, eps, Z} of a film or a cell u by a model whose dipoles are solved together: its box's own."""
    x, L, hf = u["x"], np.array(u["cell"]), u["hf"]
    _, out = answers(calc, atoms_of(x, L, hf), True)
    a = out["latent_alphas"].detach().cpu().numpy().reshape(len(x), 3, 3).sum(0) / E0 / (4 * np.pi)              # A^3
    return {"E": float(out["energy"].detach().sum()), "F": out["forces"].detach().cpu().numpy(),
            "charge": float(out["latent_charges"].detach().sum()),
            "eps": np.eye(3) + 4 * np.pi * (a + a.T) / 2 / abs(np.linalg.det(L)),
            "Z": born(single, x, L, np.where(hf, 72, 8), film=L[2, 2] > 20)}


def run_new(a):
    os.makedirs(HF.PRED, exist_ok=True)
    for arm in a.arms.split(","):
        calc, les, out = calculator(a.public, arm), arm != "mace", {}
        single = calculator(a.public, arm, "float32") if les else None
        for i in range(HF.SETS["bulk"]):
            u = HF.unit("bulk", i)
            E, _, al, _ = one(calc, atoms_of(u["x"], u["cell"], u["hf"]), les)
            out.update({f"bulk{i}_E": E, f"bulk{i}_alpha": al.mean(), f"bulk{i}_V": abs(np.linalg.det(u["cell"]))})
        for k in range(HF.SETS["new"]):
            r = by_recipe(calc, single, HF.unit("new", k), HF.thick("new", k), les)
            out.update({f"new{k}_{q}": v for q, v in r.items()})
            print(f"{arm}, new {k}: E {r['E']:.3f} eV, charge {r['charge']:+.3f}", flush=True)
        np.savez_compressed(os.path.join(HF.PRED, f"new_{arm}.npz"), eps_inf=EPS_INF, together=False, **out)


def run_trained(a):
    import torch
    from les_sc import is_self_consistent
    from mace.calculators import MACECalculator
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(HF.PRED, exist_ok=True)
    C = np.load(HF.CELLS)
    held = range(int(C["n_cal"]), len(C["x"]))[:a.cells]
    for path in a.models:
        calc, single = (MACECalculator(model_paths=path, device=device, default_dtype=t, compute_stress=False)
                        for t in ("float64", "float32"))
        sc = is_self_consistent(calc.models[0])
        out = {"eps_inf": EPS_INF, "together": sc, "physical": sc or "_oner_" in os.path.basename(path)}
        for i in range(HF.SETS["bulk"]):
            u = HF.unit("bulk", i)
            E, _, al, _ = one(calc, atoms_of(u["x"], u["cell"], u["hf"]), True)
            out.update({f"bulk{i}_E": E, f"bulk{i}_alpha": al.mean(), f"bulk{i}_V": abs(np.linalg.det(u["cell"]))})
        for w in ("film", "new"):
            for k in range(HF.SETS[w]):
                u = HF.unit(w, k)
                r = in_dfts_box(calc, single, u) if sc else by_recipe(calc, single, u, HF.thick(w, k), True)
                out.update({f"{w}{k}_{q}": v for q, v in r.items()})
        chi, Z = [], []
        for n, i in enumerate(held):
            u = {q: C[q][i] for q in ("x", "cell", "hf")}
            chi.append(4 * np.pi * one(calc, atoms_of(**u), True)[2].mean() / abs(np.linalg.det(u["cell"])))
            if n < 10:
                Z.append(born(single, u["x"], u["cell"], np.where(u["hf"], 72, 8)))
        out.update(cell_index=np.array(held), cell_chi=np.array(chi), cell_Z=np.array(Z))
        dest = os.path.join(HF.PRED, os.path.basename(path).replace("_stagetwo.model", "") + ".npz")
        np.savez_compressed(dest, model=np.array(path), **out)
        print(f"written {dest} ({'solved together' if sc else 'one step'}, on {device})", flush=True)


def run_films(a):
    d, u = np.load(HF.FILMS), np.load(HF.BULK)
    os.makedirs(HF.PRED, exist_ok=True)
    for arm in a.arms.split(","):
        calc, les, out = calculator(a.public, arm), arm != "mace", {}
        single = calculator(a.public, arm, "float32") if les else None                 # enough for Z, and it fits
        E, _, al, q = one(calc, atoms_of(u["x"], u["cell"], u["hf"]), les)
        out.update(bulk_E=E, bulk_alpha=al.mean(), bulk_V=abs(np.linalg.det(u["cell"])), bulk_charge=q)
        for n in d["layers"]:
            X, L, hf, thick = d[f"x{n}"], d[f"cell{n}"], d[f"hf{n}"], float(d["layer"]) * int(n)
            r = {k: [] for k in ("E", "F", "alpha", "charge", *(("Z", "slope") if les else ()))}
            for x in X:
                y = by_recipe(calc, single, {"x": x, "cell": L, "hf": hf}, thick, les)
                for k in r:
                    r[k].append(y[k])
                grows = f", charge {y['charge']:+.3f}, {y['slope']:+.3f} eV per A of vacuum" if les else ""
                print(f"{arm} {n} layers: E {y['E']:.4f} eV{grows}", flush=True)
            out.update({f"{k}{n}": np.array(v) for k, v in r.items()})
        np.savez_compressed(os.path.join(HF.PRED, f"{arm}.npz"), eps_inf=EPS_INF, **out)


def run_cells(a):
    """uiu's latent Born charges (Z, and Z_les by LES's routine) and chi on the first --n held-out bulk cells of
    scripts/ions_c.py; run again, it goes on where it stopped."""
    z = np.load(HF.CELLS)
    k, dest = int(z["n_cal"]), os.path.join(HF.PRED, "cells_uiu.npz")
    m = len(z["x"]) - k
    calc, chi = calculator(a.public, "uiu", "float32"), np.full(m, np.nan)
    Z, Zl = np.full((2, m, 3, z["x"].shape[1], 3), np.nan)
    if os.path.exists(dest):
        Z, Zl, chi = (np.load(dest)[q] for q in ("Z", "Z_les", "chi"))
    for i in np.flatnonzero(np.isnan(chi[:a.n])):
        x, L, kind = z["x"][k + i], z["cell"][k + i], np.where(z["hf"][k + i], 72, 8)
        chi[i] = 4 * np.pi * one(calc, atoms_of(x, L, z["hf"][k + i]), True)[2].mean() / abs(np.linalg.det(L))
        Z[i], Zl[i] = born(calc, x, L, kind), born(calc, x, L, kind, as_les=True)
        print(f"cell {i}: chi {chi[i]:.3f}", flush=True)
        os.makedirs(HF.PRED, exist_ok=True)
        np.savez_compressed(dest, Z=Z, Z_les=Zl, chi=chi, eps_inf=EPS_INF)


def held(calc, hf, dipole):
    """the calculator calc and a spring on the film's nominal dipole."""
    from ase.calculators.calculator import Calculator, all_changes

    class Held(Calculator):
        implemented_properties = ["energy", "free_energy", "forces"]
        target = dipole

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            q = np.where(hf, *NOMINAL)
            off = float(q @ atoms.positions[:, 2]) - self.target
            F = calc.get_forces(atoms).astype(float)
            F[:, 2] -= SPRING * off * q
            e = float(calc.get_potential_energy(atoms)) + 0.5 * SPRING * off ** 2
            self.results = {"energy": e, "free_energy": e, "forces": F}
    return Held()


def run_sample(a):
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from ase.optimize import FIRE
    out = {"layers": np.array(HF.LAYERS), "vacuum": HF.VACUUM}
    for n in HF.LAYERS:
        cell, x, hf, layer, area = HF.build(n)
        X = []
        for seed, dipole in enumerate(DIPOLES):
            at = atoms_of(x, cell, hf)
            at.calc = held(calculator(a.public, "mace", "float32"), hf, dipole)
            FIRE(at, logfile=None).run(fmax=0.1, steps=100)
            rng = np.random.default_rng(1000 * n + seed)
            MaxwellBoltzmannDistribution(at, temperature_K=450, rng=rng)
            Stationary(at)
            md = Langevin(at, 2 * units.fs, temperature_K=300, friction=0.02 / units.fs, rng=rng)
            md.run(600)
            for _ in range(2):
                md.run(600)
                y = at.positions.copy()
                y[:, 2] += cell[2, 2] / 2 - (y[:, 2].min() + y[:, 2].max()) / 2
                X.append(y)
                print(f"{n} layers, dipole held at {dipole}: {np.where(hf, *NOMINAL) @ y[:, 2]:+.2f} e A, "
                      f"{at.get_temperature():.0f} K, {at.get_potential_energy():.2f} eV", flush=True)
        out.update({f"x{n}": np.array(X), f"cell{n}": cell, f"hf{n}": hf, "layer": layer, "area": area})
    np.savez_compressed(HF.FILMS, **out)


def run(calc, x, cell, hf, dipole, T, seed, frames, every, tag):
    """frames of a film's dynamics at T, its nominal dipole held near dipole: settled in 1.2 ps, then every so many
    steps of 2 fs."""
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from ase.optimize import FIRE
    at, rng, X = atoms_of(x, cell, hf), np.random.default_rng(seed), []
    at.calc = held(calc, hf, dipole)
    FIRE(at, logfile=None).run(fmax=0.1, steps=100)
    MaxwellBoltzmannDistribution(at, temperature_K=1.5 * T, rng=rng)
    Stationary(at)
    md = Langevin(at, 2 * units.fs, temperature_K=T, friction=0.02 / units.fs, rng=rng)
    md.run(600)
    for _ in range(frames):
        md.run(every)
        y = at.positions.copy()
        y[:, 2] += cell[2, 2] / 2 - (y[:, 2].min() + y[:, 2].max()) / 2
        X.append(y)
        N = HF.neighbours(cell, y, hf)
        print(f"{tag}: {np.where(hf, *NOMINAL) @ y[:, 2]:+.2f} e A (held at {dipole:+.2f}), "
              f"{at.get_temperature():.0f} K, thick {np.ptp(y[:, 2]):.1f} A, "
              f"Hf with O {np.bincount(N[hf]).tolist()}, O with Hf {np.bincount(N[~hf]).tolist()}", flush=True)
    return X


def run_faces(a):
    calc, out, area0 = calculator(a.public, "mace", "float32"), {}, HF.build(2)[4]
    for i, (phase, hkl, rep) in enumerate(HF.FACES):
        cell, x, hf, h, area = HF.cut(phase, hkl, rep)
        out.update({f"cell{i}": cell, f"hf{i}": hf, f"thick{i}": rep * h, f"area{i}": area})
        for j, dipole in enumerate(DIPOLES):
            X = run(calc, x, cell, hf, dipole * area / area0, 300, 5000 + 10 * i + j, 1, 600, f"{phase} {hkl} {j}")
            out[f"new{2 * i + j}"] = X[0]
    i, (cell, x, hf, layer, area) = len(HF.FACES), HF.build(2)
    out.update({f"cell{i}": cell, f"hf{i}": hf, f"thick{i}": 2 * layer, f"area{i}": area, "thin_face": i})
    k = 0
    for T in (300, 600):
        for j, dipole in enumerate(DIPOLES):
            for y in run(calc, x, cell, hf, dipole, T, 7000 + T + j, 10, 200, f"thin, {T} K, {j}"):
                out[f"thin{k}"], k = y, k + 1
    np.savez_compressed(HF.NEW, **out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("films", "cells", "sample", "faces", "new", "trained"):
        p = sub.add_parser(c)
        if c == "trained":
            p.add_argument("models", nargs="+")
            p.add_argument("--device", default=None)
            p.add_argument("--cells", type=int, default=40, help="how many held-out bulk cells to read")
            continue
        p.add_argument("--public", required=True, help="a clone of ChengUCB/extended_les_fit")
        if c in ("films", "new"):
            p.add_argument("--arms", default="mace,maceles,uiu")
        if c == "cells":
            p.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    if a.cmd != "trained":
        a.public = os.path.abspath(os.path.expanduser(a.public))
    os.chdir(REPO)
    warnings.filterwarnings("ignore")
    {"films": run_films, "cells": run_cells, "sample": run_sample, "faces": run_faces, "new": run_new,
     "trained": run_trained}[a.cmd](a)


if __name__ == "__main__":
    main()
