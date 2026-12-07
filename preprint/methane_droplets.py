"""The label-free preprint, Proposition 2's remark (exploratory, not registered): do MACELES-OFF's net latent charges
add up in a droplet of identical molecules?

    python preprint/methane_droplets.py <model> [--sizes 1,2,4,...,1024] [--samples 2] [--out results/preprint/...]

Runs in the mace-polar env, CPU.  A droplet of N methane molecules is cut from an fcc lattice (a = 5.9 A, close to
solid methane I; each molecule turned at random about its centroid, redrawn while any atom comes within 2.2 A of a
molecule already placed, and its centroid jittered by 0.2 A rms): the N
lattice sites nearest a random point, so the droplet is compact for every N.  Every frame is neutral (charge 0, spin
1).  For each droplet, from one call of the model: the energy, the LES energy, the latent charges summed over each
molecule (Q_i), their total, and the Coulomb energy of the molecules' net charges alone,
U_mono = 332.06 sum_{i<j} Q_i Q_j / r_ij (centroids; kcal/mol).  If every Q_i kept its value alone, U_mono would grow
as N^{5/3}.  Prints the table and writes <out>.npz.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import e4_job17r as R17                                      # noqa: E402  (NumPy only: geometry, rotation)

KCAL_PER_EV = 23.060547830619026
COULOMB = 332.0637                                           # kcal/mol A / e^2


def droplet(n, a, rng, jitter=0.2, dmin=2.2):
    """(symbols, positions (5n, 3), centroids (n, 3)) of n methane molecules."""
    sym, mol = R17.geometry("CH4")
    m = int(np.ceil((n / 4) ** (1 / 3))) + 3
    r = np.arange(-m, m + 1)
    cube = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3).astype(float)
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    sites = (cube[:, None, :] + basis[None]).reshape(-1, 3) * a
    origin = rng.uniform(0, a, size=3)
    sites = sites[np.argsort(np.linalg.norm(sites - origin, axis=1), kind="stable")[:n]]
    cent = sites + rng.normal(scale=jitter / np.sqrt(3), size=sites.shape)
    placed = []
    for i, c in enumerate(cent):          # each orientation redrawn until no atom is within dmin of a placed molecule
        near = [placed[j] for j in range(i) if np.linalg.norm(cent[j] - c) < 7.0]
        near = np.concatenate(near) if near else np.zeros((0, 3))
        for _ in range(2000):
            x = c + mol @ R17.rotation(rng).T
            if len(near) == 0 or np.min(np.linalg.norm(x[:, None] - near[None], axis=-1)) >= dmin:
                break
        else:
            raise RuntimeError(f"molecule {i}: no orientation without a contact below {dmin} A")
        placed.append(x)
    return sym * n, np.concatenate(placed), cent


def call(calc, symbols, pos):
    import torch
    from ase import Atoms
    from mace.tools import torch_tools
    atoms = Atoms(symbols, positions=pos, pbc=False)
    atoms.info["charge"], atoms.info["spin"] = 0, 1
    batch = calc._atoms_to_batch(atoms)
    with torch_tools.default_dtype("float64"), torch.no_grad():
        out = calc.models[0](batch.to_dict(), compute_force=False, compute_stress=False)
    q = out["latent_charges"].detach().cpu().numpy()
    q = q.reshape(q.shape[0], -1).sum(axis=1)
    return float(out["energy"].sum()) * KCAL_PER_EV, float(out["les_energy"].sum()) * KCAL_PER_EV, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--sizes", default="1,2,4,8,16,32,64,128,256,512,1024")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--a", type=float, default=5.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/preprint/les_droplets/methane_MACELES-OFF")
    a = ap.parse_args()
    from mace.calculators import MACECalculator
    calc = MACECalculator(model_paths=a.model, device="cpu", default_dtype="float64", compute_stress=False)
    print(f"{a.model} ({type(calc.models[0]).__name__}); fcc a = {a.a} A", flush=True)
    rng = np.random.default_rng(a.seed)
    sizes = [int(x) for x in a.sizes.split(",")]
    e1, les1, q1 = call(calc, *droplet(1, a.a, rng)[:2])
    print(f"one molecule alone: E {e1:.6f} kcal/mol, LES {les1:+.3e} kcal/mol, net latent charge {q1.sum():+.5f} e")
    rows = []
    t0 = time.time()
    print(f"{'N':>5} {'s':>2} {'R_g (A)':>8} {'Q_tot (e)':>10} {'<Q_i> (e)':>10} {'std Q_i':>8} "
          f"{'surface/core <Q_i>':>19} {'U_mono':>11} {'LES':>11} {'(E-N E1)/N':>11}  (kcal/mol)")
    for n in sizes:
        for s in range(a.samples if n > 1 else 1):
            sym, pos, cent = droplet(n, a.a, rng)
            e, les, q = call(calc, sym, pos)
            Q = q.reshape(n, 5).sum(axis=1)
            d = np.linalg.norm(cent[:, None] - cent[None], axis=-1)
            iu = np.triu_indices(n, 1)
            u = COULOMB * float(np.sum(Q[iu[0]] * Q[iu[1]] / d[iu])) if n > 1 else 0.0
            rc = np.linalg.norm(cent - cent.mean(0), axis=1)
            rg = float(np.sqrt(np.mean(rc ** 2)))
            core = rc < max(rc.max() - 4.5, 0) if n > 1 else np.ones(1, bool)
            sc = (f"{Q[~core].mean():+.4f}/{Q[core].mean():+.4f}" if core.any() and (~core).any() else "-")
            rows.append((n, s, rg, Q.sum(), Q.mean(), Q.std(), u, les, (e - n * e1) / n,
                         Q[core].mean() if core.any() else np.nan, Q[~core].mean() if (~core).any() else np.nan))
            print(f"{n:5d} {s:2d} {rg:8.2f} {Q.sum():+10.4f} {Q.mean():+10.5f} {Q.std():8.5f} {sc:>19} "
                  f"{u:11.4e} {les:11.4e} {(e - n * e1) / n:+11.5f}   [{time.time() - t0:.0f} s]", flush=True)
    R = np.array(rows)
    big = R[:, 0] >= 32
    if big.sum() >= 3:
        k = np.polyfit(np.log(R[big, 0]), np.log(np.abs(R[big, 6]) + 1e-300), 1)[0]
        kq = np.polyfit(np.log(R[big, 0]), np.log(np.abs(R[big, 3]) + 1e-300), 1)[0]
        print(f"N >= 32: |Q_tot| ~ N^{kq:.2f}, |U_mono| ~ N^{k:.2f} (N^1.67 if every molecule kept one charge)")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out + ".npz", rows=R, columns=np.array(["N", "sample", "R_g", "Q_tot", "Q_mean", "Q_std", "U_mono",
                                                       "E_les", "E_per_molecule_minus_E1", "Q_core", "Q_surface"]),
             e1=e1, les1=les1, q1=q1.sum(), a=a.a, model=np.array(a.model))
    print(f"written {a.out}.npz", flush=True)


if __name__ == "__main__":
    main()
