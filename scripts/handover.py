#!/usr/bin/env python
"""handover.py -- can MACE follow an arm's hand-over (27 Dec 2026; notes/interface-comparison.md section 11)?  Env ec, a
CPU, about two minutes; no label but B2a's cells and A3's slabs, both read before:

    python scripts/handover.py --arm oursc          # results/fs/read/handover_oursc.txt; oursd once it is trained

Our arms' labels hold the energy of the dipoles that near molecules induce (ours_c.py, THE HAND-OVER): a molecule's
field at an atom counts by a taper of its farthest site's distance, a pair of dipoles by the same taper of theirs.  A
MACE that does not see so far learns another taper than ours.  Its force error is then, to first order, a sum of the
forces that small changes of the taper make, distance by distance: seven places for the molecules' weights and seven for
the pairs' (KNOTS), 14 numbers.  They are fitted to the error the seeds have in common on four fifths of B2a's 30 cells
and read on the rest, for our arm and for models whose labels never held a taper.  Those fitted in the liquid are then
taken off the slabs' errors as they are."""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import interface_read as IR                                                            # noqa: E402
import ours_c as OC                                                                    # noqa: E402
import phaseb_read as PR                                                               # noqa: E402

BASE = (5.0, 6.0)                                                   # A: the base run's hand-over (OC.ARMS' None)
KNOTS = np.array([-1.0, -0.6, -0.2, 0.1, 0.3, 0.5, 0.7, 0.9, 1.2])   # hats there, from on (0) to off (1); ends out
NK = len(KNOTS) - 2
OTHERS = ("mace", "uiu", "uiun")


def near_fn(f, S0, cell, on, off):
    """(x (3n, 3) bohr, e (2 NK,)) -> hartree: the energy of the dipoles that near molecules induce, of the calibration
    f in a cell (bohr), its taper changed by e's hats: the molecules' weights (the first NK) and the pairs'."""
    import jax
    import jax.numpy as jnp
    import lean_response as LR
    from sseft import bandfields as BF
    st, phi, cj = f["settings"], np.asarray(f["phi"], float), jnp.asarray(cell)
    S, inv = OC.surfaces_at(S0, phi), jnp.linalg.inv(cj)
    k = (on + (off - on) * KNOTS) / OC.BOHR
    on, off = on / OC.BOHR, off / OC.BOHR

    def hats(r, e):
        return sum(e[i] * jnp.clip(jnp.minimum((r - k[i]) / (k[i + 1] - k[i]), (k[i + 2] - r) / (k[i + 2] - k[i + 1])),
                                   0.0, 1.0) for i in range(NK))

    def energy(x, e):
        n = x.shape[0] // 3
        p, mol = x.reshape(n, 3, 3), jnp.repeat(jnp.arange(n), 3)
        q, X = LR.charges(S, p, cj), S.sites(p)
        other = mol[:, None] != jnp.arange(n)[None]
        image = jax.lax.stop_gradient(jnp.round((x[:, None] - X[None, :, 0]) @ inv)) @ cj
        Y = X[None] + image[:, :, None]                                          # each molecule nearest the atom
        d = jnp.where(other[..., None, None], x[:, None, None] - Y, 1.0)
        r = jnp.sqrt(jnp.sum(d * d, -1))
        w = jnp.where(other, jnp.prod(BF.taper(r, on, off), -1) + hats(r.max(-1), e[:NK]), 0.0)
        flat = lambda a: jnp.broadcast_to(a, r.shape).reshape(3 * n, -1)                                  # noqa: E731
        E = BF.band_field_tensors_from(x, Y.reshape(3 * n, -1, 3), flat(q[None]), flat(other[..., None]), st["l_field"],
                                       0, 0.0, weights=flat(w[..., None]))[0]
        D = x[:, None] - x[None]
        D = D - jax.lax.stop_gradient(jnp.round(D @ inv)) @ cj
        pair = mol[:, None] != mol[None]
        s = jnp.sqrt(jnp.sum(jnp.where(pair[..., None], D, 1.0) ** 2, -1))
        T = BF.band_dipole_tensor_D(D, pair, st["l_mutual"]) * (BF.taper(s, on, off) + hats(s, e[NK:]))[..., None, None]
        return BF.mutual_response(LR.local_c(S, p, jnp.asarray(phi[:-2]), st, cj), T, E, -1)[0]
    return energy


def patterns(f, S0, X, cell, on, off):
    """(S, 3n, 3, 2 NK) kcal/mol/A: the force of every change of the taper on the structures X (S, 3n, 3) A."""
    import jax
    import jax.numpy as jnp
    g = near_fn(f, S0, np.asarray(cell, float) / OC.BOHR, on, off)
    J = jax.jit(jax.jacfwd(lambda e, x: -jax.grad(g)(x, e)))
    return np.stack([np.asarray(J(jnp.zeros(2 * NK), jnp.asarray(x / OC.BOHR))) for x in X]) * PR.HARTREE_KCAL / OC.BOHR


def fitted(d, P):
    """the 14 numbers that fit the errors d (S, 3n, 3) best."""
    return np.linalg.lstsq(P.reshape(-1, P.shape[-1]), d.ravel(), rcond=None)[0]


def left(d, P, folds=5):
    """what is left of d (S, 3n, 3) on each structure once the numbers fitted on the other folds are taken off."""
    out, k = np.zeros_like(d), np.arange(len(d)) % folds
    for i in range(folds):
        out[k == i] = d[k == i] - P[k == i] @ fitted(d[k != i], P[k != i])
    return out


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def cell_errors(arm, side="both"):
    """[(30, 3n, 3)] kcal/mol/A by seed: an arm's force errors on B2a's cells."""
    import transfer as TR
    t, out = IR.truths()["both"], []
    for p in sorted(glob.glob(os.path.join(OC.OUT, "mace", f"fs_{side}_{arm}_s?_stagetwo.npz"))):
        z = np.load(p, allow_pickle=False)
        q = (TR.quantities(z, "ours", t, PR.ours_quantities(OC.lr_dir(side, arm))) if arm in OC.ARMS
             else PR.mace_quantities(z, IR.ARM[arm], t))
        out.append((np.asarray(q["cell_F"]) - np.asarray(t["cell_F"])) * PR.HARTREE_KCAL / OC.BOHR)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=tuple(OC.ARMS), default="oursc")
    a = ap.parse_args()
    import sseft                                                                       # noqa: F401  -- float64
    from sseft.monomer import MonomerSurfaces
    f, S0, cells = OC.load_fit("both"), MonomerSurfaces.load(PR.FD.FIT), PR.test_cells()
    on, off = OC.ARMS[a.arm] or BASE
    X = np.stack([PR.whole(p, cells["cell"]).reshape(-1, 3) for p in cells["positions"]])
    P = patterns(f, S0, X, cells["cell"], on, off)
    L = [f"Can MACE follow the hand-over at {on:g}-{off:g} A ({a.arm})?  notes/interface-comparison.md section 11", "",
         "B2a's 30 cells, atomic forces, kcal/mol/A: the seeds' common error, and what the taper's 14 numbers leave of",
         "it (fitted on the other cells)"]
    d = {}
    for arm in (a.arm, *OTHERS):
        e = cell_errors(arm)
        if e:
            m = np.mean(e, 0)
            d[arm] = fitted(m, P)
            L.append(f"  {arm:8s} seeds {len(e)}   {rms(m):.3f} -> {rms(left(m, P)):.3f}   each seed "
                     + ", ".join(f"{rms(x):.3f} -> {rms(left(x, P)):.3f}" for x in e))
    L += ["", f"the taper {a.arm}'s error asks for, less ours, at these distances (A)",
          "  " + "".join(f"{x:8.2f}" for x in on + (off - on) * KNOTS[1:-1])]
    L += ["  " + "".join(f"{x:+8.2f}" for x in d[a.arm][i:i + NK]) + "   " + n
          for i, n in ((0, "the molecules' weights"), (NK, "the pairs of dipoles"))]
    D = IR.slabs_truth()
    Q = patterns(f, S0, [x.reshape(-1, 3) for x in D["X"]], np.load(OC.SLABS)["cell"][0], on, off) / PR.KCAL_PER_EV
    L += ["", "A3's slabs at zero field, the same numbers taken off as they are: net force kcal/mol/A, torque kcal/mol"]
    for arm in d:
        r = []
        for p in sorted(glob.glob(os.path.join(OC.OUT, "slabs", f"fs_both_{arm}_s?_stagetwo.npz"))):
            z, name = np.load(p, allow_pickle=False), os.path.basename(p)[:-len("_stagetwo.npz")]
            u, v = IR.zero_reading(name, z, D), IR.zero_reading(name, z, {**D, "F": D["F"] + Q @ d[arm]})
            r.append([u["net"], v["net"], u["torque"], v["torque"]])
        if r:
            L.append(f"  {arm:8s} seeds {len(r)}   " + "   ".join("{:.3f} -> {:.3f}".format(*np.mean(r, 0)[i:i + 2])
                                                                 for i in (0, 2)))
    IR.write(f"handover_{a.arm}", L)


if __name__ == "__main__":
    main()
