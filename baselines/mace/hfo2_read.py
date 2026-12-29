#!/usr/bin/env python
"""hfo2_read.py -- the five published HfO2 models of uiu's authors on our (111) films and on held-out bulk cells
(29 Dec 2026; notes/hfo2-films.md).  CPU, env mace-polar, 7 GB; ten minutes, the sampling 40:

    python baselines/mace/hfo2_read.py films --public ~/extended_les_fit    # results/hfo2/pred/<arm>.npz
    python baselines/mace/hfo2_read.py cells --public ~/extended_les_fit    # results/hfo2/pred/cells_uiu.npz
    python baselines/mace/hfo2_read.py sample --public ~/extended_les_fit   # results/hfo2/films.npz: the films

THE MODELS (Park et al., arXiv:2605.05746; github.com/ChengUCB/extended_les_fit), all trained by their authors on the
same 3,131 bulk cells, energies and forces: mace (short range), maceles (latent charges), maceles_u (and dipoles), uiu
(and one step of induced dipoles), uQiu (and quadrupoles).

FILMS.  Energies and forces are read in DFT's box.  The latent charges do not add up to zero, nothing makes them, so a
film's energy also grows with the vacuum: "slope", eV per A of it, and "charge", their sum, say how much.
BORN CHARGES, d M / d x of the latent charges (less their mean, as LES has it) and dipoles.  LES's own routine counts a
charge that passes from one atom to another at a distance d as if it went L / 2 pi sin(2 pi d / L), L the cell: in the
public cells of 10 A HfO2's Born charges come out a fifth smaller than in a large cell, in a film's of 7 A nearly half.
born() takes the distance itself.  For cells both are kept, for films born()'s.  A periodic box adds a field of its own
to a film with a dipole, a / L of it; it is read at two lengths (GAPS).  Z's rows: the field along x, along y, across in
the vacuum (1 / L -> 0), and across with no field inside (L -> the film), which takes the field inside handed over.
The bulk's unit cell is read too, for the surface's energy.
sample: 300 K Langevin dynamics of the films with the short-range model, which favours neither side.  It knows no
depolarising field and would keep a film as polar as the bulk: 4 layers would then drop more than 4 V across themselves,
the size of the gap.  So the dipole by the bulk's mean Born charges (NOMINAL) is held by a spring near DIPOLES: 0 in the
first run, and in the second at what drops about 1.2 V across a film of any thickness.  1.2 ps to get there, then a
frame at 2.4 and one at 3.6 ps."""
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


def run(calc, at, force):
    """(the batch, the model's answers); two precisions can be loaded side by side."""
    import torch
    from mace.tools import torch_tools
    double = next(calc.models[0].parameters()).dtype == torch.float64
    with torch_tools.default_dtype("float64" if double else "float32"):
        batch = calc._atoms_to_batch(at).to_dict()
        return batch, calc.models[0](batch, compute_force=force, compute_stress=False)


def one(calc, at, les):
    """(E eV, F eV/A, the sum of the latent polarisabilities A^3 (a third of its trace), that of the charges e)."""
    _, out = run(calc, at, True)
    E, F, al = float(out["energy"].detach().sum()), out["forces"].detach().numpy(), 0.0
    if not les:
        return E, F, 0.0, 0.0
    if out["latent_alphas"] is not None:
        a = out["latent_alphas"].detach().numpy().reshape(len(at), -1)
        al = float(a.sum() if a.shape[1] == 1 else np.trace(a.sum(0).reshape(3, 3)) / 3) / E0 / (4 * np.pi)
    return E, F, al, float(out["latent_charges"].detach().sum())


def latent(calc, at):
    """(positions, the latent charges, the latent dipoles, the induced in), the graph kept."""
    batch, out = run(calc, at, False)
    q, u = out["latent_charges"].reshape(len(at), -1).sum(1), out["latent_dipoles"]
    return batch["positions"], q, None if u is None else u.reshape(len(at), -1, 3).sum(1)


def slope(y, x):
    import torch
    return torch.autograd.grad(y, x, retain_graph=True)[0].detach().double().numpy()


def born(calc, x, cell, hf, film=False, as_les=False, bins=8, room=9.8):
    """(3, n, 3) e, the dipole's component first: an atom's charge less the mean, the dipoles' slope, and what charge
    passes from i to j when i moves times x_j - x_i.  That is taken along one edge of the cell at a time, the cell
    repeated to room A along it, for a bin of atoms i at a time.  What does not come from another atom, the total not
    being kept, comes from everywhere: from around i, or across a film from all its atoms alike, as LES has it.
    as_les: LES's routine, the distance's sine, in the cell as it is."""
    import torch
    n, across = len(x), 1 / np.linalg.norm(np.linalg.inv(cell), axis=0)
    first = latent(calc, atoms_of(x, cell, hf))
    q, Z = first[1].detach().double().numpy(), 0.0
    if first[2] is not None:
        Z = np.stack([slope(first[2][:, c].sum(), first[0]) for c in range(3)])
    Z = Z + (q - q.mean())[None, :, None] * np.eye(3)[:, None]
    for a in range(3):
        m, L = 1 if as_les else int(np.ceil(room / across[a])), np.array(cell, float)
        X = np.concatenate([x + k * L[a] for k in range(m)])
        L[a] *= m
        at, q, _ = latent(calc, atoms_of(X, L, np.tile(hf, m))) if m > 1 else first
        f, dQ, g = (X @ np.linalg.inv(L))[:, a] % 1.0, slope(q.sum(), at)[:n], np.zeros((n, 3))

        def moved(w, back, at=at, q=q, dQ=dQ):
            """d / dx_i of sum_j q_j w_j, less back for all the charge that comes or goes."""
            return slope((q * torch.as_tensor(w, dtype=q.dtype)).sum(), at)[:n] - np.broadcast_to(back, n)[:, None] * dQ
        if as_les:
            c, s = np.cos(2 * np.pi * f), np.sin(2 * np.pi * f)
            g = (moved(s, s.mean()) * c[:, None] - moved(c, c.mean()) * s[:, None]) / (2 * np.pi)
        else:
            k = (f[:n] * bins).astype(int) % bins
            for b in np.unique(k):
                w = f - (b + 0.5) / bins
                w -= np.round(w)
                g[k == b] = moved(w, w.mean() if film and a == 2 else w[:n])[k == b]
        Z = Z + L[a][:, None, None] * g[None]
    return Z


def limits(thick, L, y):
    """y (2, ...) = c + a / L at the boxes L: (c, c + a / thick)."""
    a = (y[0] - y[1]) / (1 / L[0] - 1 / L[1])
    c = y[0] - a / L[0]
    return c, c + a / thick


def run_films(a):
    d, u = np.load(HF.FILMS), np.load(HF.BULK)
    os.makedirs(HF.PRED, exist_ok=True)
    for arm in a.arms.split(","):
        calc, les, out = calculator(a.public, arm), arm != "mace", {}
        single = calculator(a.public, arm, "float32") if les else None                 # enough for Z, and it fits
        E, _, al, q = one(calc, atoms_of(u["x"], u["cell"], u["hf"]), les)
        out.update(bulk_E=E, bulk_alpha=al, bulk_V=abs(np.linalg.det(u["cell"])), bulk_charge=q)
        for n in d["layers"]:
            X, L, hf, thick = d[f"x{n}"], d[f"cell{n}"], d[f"hf{n}"], float(d["layer"]) * int(n)
            r = {k: [] for k in ("E", "F", "alpha", "charge", *(("Z", "slope") if les else ()))}
            for x in X:
                E, F, al, q = one(calc, atoms_of(x, L, hf), les)
                for k, v in zip(("E", "F", "alpha", "charge"), (E, F, al, q)):
                    r[k].append(v)
                if les:                                    # along: tin-foil is the film's own condition at any length
                    box = [np.array(L) + np.diag([0, 0, thick + g - L[2, 2]]) for g in GAPS]
                    Z = [born(single, x, b, hf, film=True) for b in box]
                    across = limits(thick, [b[2, 2] for b in box], [z[2:] for z in Z])
                    r["Z"].append(np.concatenate([Z[0][:2], *across]))
                    r["slope"].append((one(calc, atoms_of(x, L + np.diag([0, 0, 10.0]), hf), les)[0] - E) / 10)
                grows = f", charge {q:+.3f}, {r['slope'][-1]:+.3f} eV per A of vacuum" if les else ""
                print(f"{arm} {n} layers: E {E:.4f} eV{grows}", flush=True)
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
        x, L, hf = z["x"][k + i], z["cell"][k + i], z["hf"][k + i]
        chi[i] = 4 * np.pi * one(calc, atoms_of(x, L, hf), True)[2] / abs(np.linalg.det(L))
        Z[i], Zl[i] = born(calc, x, L, hf), born(calc, x, L, hf, as_les=True)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("films", "cells", "sample"):
        p = sub.add_parser(c)
        p.add_argument("--public", required=True, help="a clone of ChengUCB/extended_les_fit")
        if c == "films":
            p.add_argument("--arms", default="mace,maceles,uiu")
        if c == "cells":
            p.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    a.public = os.path.abspath(os.path.expanduser(a.public))
    os.chdir(REPO)
    warnings.filterwarnings("ignore")
    {"films": run_films, "cells": run_cells, "sample": run_sample}[a.cmd](a)


if __name__ == "__main__":
    main()
