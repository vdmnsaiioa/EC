#!/usr/bin/env python
"""large_cell.py -- a MACE-LES model's latent Born charges as in a large cell (29 Dec 2026; notes/hfo2-films.md §7 and
notes/phaseb-b3-registration.md §12).  Env mace-polar, a GPU if there is one, a minute or two a model:

    python baselines/mace/large_cell.py results/fs/runs/fs_both_*/fs_both_*_stagetwo.model     # run_large_cell.sh
                                                                         # results/fs/large_cell/<tag>.npz

WHY.  A Born charge is d M / d x, M the sum of the latent charges times their places, and of the dipoles.  When atom i
moves, charge can pass to an atom j at a distance d.  LES's own routine counts that with L / 2 pi sin(2 pi d / L), L the
cell, so its answer depends on the cell: the published water model's Born charges are right in its authors' 12.4 A cell
and 9 % too large in a large one, the published HfO2 model's 9 % too small in 10 A and 12 % too large.  born() counts d.

WHAT is read, positions only: the ten test cells of the liquid that have DFT Born charges (cell_Z, in the place of
baselines/mace/phaseb_read.py's les_Z) and the four units of each film of confined water (f{1,2,3}_Z, film_read.py's
name), the polarisation's index first.  scripts/b3_side.py and sc_read.py score them beside LES's own."""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUT, ROOM = "results/fs/large_cell", 13.0                                 # two copies of the 12.4 A cells along an edge


def answers(calc, at, force):
    """(the batch, the model's answers); two precisions can be loaded side by side."""
    import torch
    from mace.tools import torch_tools
    double = next(calc.models[0].parameters()).dtype == torch.float64
    with torch_tools.default_dtype("float64" if double else "float32"):
        batch = calc._atoms_to_batch(at).to_dict()
        return batch, calc.models[0](batch, compute_force=force, compute_stress=False)


def latent(calc, x, cell, numbers):
    """(positions, the latent charges, the latent dipoles, the induced in), the graph kept."""
    from ase import Atoms
    batch, out = answers(calc, Atoms(numbers=numbers, positions=x, cell=cell, pbc=True), False)
    q, u = out["latent_charges"].reshape(len(x), -1).sum(1), out["latent_dipoles"]
    return batch["positions"], q, None if u is None else u.reshape(len(x), -1, 3).sum(1)


def slope(y, x):
    import torch
    return torch.autograd.grad(y, x, retain_graph=True)[0].detach().cpu().double().numpy()


def born(calc, x, cell, numbers, film=False, as_les=False, bins=8, room=9.8):
    """(3, n, 3) e, the dipole's component first: an atom's charge less the mean, the dipoles' slope, and what charge
    passes from i to j when i moves times x_j - x_i.  That is taken along one edge of the cell at a time, the cell
    repeated to room A along it, for a bin of atoms i at a time.  What does not come from another atom, the total not
    being kept, comes from everywhere: from around i, or across a film from all its atoms alike, as LES has it.
    as_les: LES's routine, the distance's sine, in the cell as it is."""
    import torch
    n, across = len(x), 1 / np.linalg.norm(np.linalg.inv(cell), axis=0)
    first = latent(calc, x, cell, numbers)
    q, Z = first[1].detach().cpu().double().numpy(), 0.0
    if first[2] is not None:
        Z = np.stack([slope(first[2][:, c].sum(), first[0]) for c in range(3)])
    Z = Z + (q - q.mean())[None, :, None] * np.eye(3)[:, None]
    for a in range(3):
        m, L = 1 if as_les else int(np.ceil(room / across[a])), np.array(cell, float)
        X = np.concatenate([x + k * L[a] for k in range(m)])
        L[a] *= m
        at, q, _ = latent(calc, X, L, np.tile(numbers, m)) if m > 1 else first
        f, dQ, g = (X @ np.linalg.inv(L))[:, a] % 1.0, slope(q.sum(), at)[:n], np.zeros((n, 3))

        def moved(w, back, at=at, q=q, dQ=dQ):
            """d / dx_i of sum_j q_j w_j, less back for all the charge that comes or goes."""
            w = torch.as_tensor(w, dtype=q.dtype, device=q.device)
            return slope((q * w).sum(), at)[:n] - np.broadcast_to(back, n)[:, None] * dQ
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


def structures():
    """{key: (positions (S, n, 3), cell, film)} to read."""
    sys.path.insert(0, HERE)                                # both folders have a film_read.py and a phaseb_read.py
    from film_read import FILMS, whole
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import phaseb_read as PR
    C = PR.test_cells()
    out = {"cell": (C["positions"][C["eps"]], C["cell"], False)}
    for f in (1, 2, 3):
        d = np.load(os.path.join(REPO, FILMS.format(f)), allow_pickle=False)
        cell = np.asarray(d["cell"], float)
        out[f"f{f}"] = (np.stack([whole(p, cell) for p in d["positions"]]), cell, True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out_dir", default=OUT)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    import torch
    from mace.calculators import MACECalculator
    os.chdir(REPO)
    os.makedirs(a.out_dir, exist_ok=True)
    device, S = a.device or ("cuda" if torch.cuda.is_available() else "cpu"), structures()
    for path in a.models:
        dest, t0 = os.path.join(a.out_dir, os.path.basename(path).replace(".model", ".npz")), time.time()
        if os.path.exists(dest):
            print(f"{dest}: read before, skipped")
            continue
        calc = MACECalculator(model_paths=path, device=device, default_dtype="float32", compute_stress=False)
        if type(calc.models[0]).__name__ != "MACELES":
            print(f"{path}: no latent charges, skipped")
            continue
        out = {}
        for k, (P, cell, film) in S.items():
            numbers = np.tile([8, 1, 1], P.shape[1] // 3)
            out[f"{k}_Z"] = np.stack([born(calc, p, cell, numbers, film, room=ROOM) for p in P]).transpose(0, 2, 1, 3)
        np.savez_compressed(dest, model=np.array(path), room=ROOM, **out)
        print(f"written {dest}  [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
