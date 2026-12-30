#!/usr/bin/env python
"""les_sum.py -- what LES's coarse sum does to the energy of a surface (30 Dec 2026; notes/interface-comparison.md,
section 15).  Login node, env ec, a minute or two:

    python scripts/les_sum.py          # results/fs/read/les_sum.txt, les_sum.json

WHY.  LES adds up an open cluster pair by pair and a periodic cell in reciprocal space, up to 2 pi / dl.  At its default
dl = 2 A and smearing (1 A) the second leaves a tail out, while all of every charge's and dipole's own energy is taken
off.  So a molecule with the same charges is 5 to 20 meV lower in a cell than in a cluster.  MACE, trained on both, has
to make up for it, and it can only tell where a molecule sits: inside a liquid it adds the tail back, at a cluster's
surface it does not.  A slab is summed as a cell.  Its surface molecules then come out too low, the surface too cheap,
and the inside of a large cluster too high.  dl = 1.25 A leaves 0.01 meV (les_uiu_neutral_fine.yaml).
WHAT.  For every run with latent charges trained on clusters and the liquid: the tail of its own charges and dipoles on
the fresh slabs, the sum at dl = 2 A less the same at FINE; its mean error in the energy of making those slabs and the
films; and in the energy of the clusters of 32.  Then how closely the errors follow the tail from run to run.  The
control (uiunr*) is beside, not in: its one step screens a slab too strongly as well (section 9)."""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
K_E, SIGMA, COARSE, FINE = 14.3996454784255, 1.0, 2.0, 1.25                            # eV A / e^2; A


def energy(q, u, x, cell, dl):
    """eV: LES's energy of a periodic cell of charges q (n,) and dipoles u (n, 3) at x, up to |k| = 2 pi / dl."""
    G, top = 2 * np.pi * np.linalg.inv(cell).T, 2 * np.pi / dl
    m = [np.arange(-n, n + 1) for n in np.ceil(np.linalg.norm(cell, axis=1) / dl).astype(int)]
    n = np.stack(np.meshgrid(*m, indexing="ij"), -1).reshape(-1, 3)
    first = n[np.arange(len(n)), (n != 0).argmax(1)]                                      # of every pair n, -n one
    k = n[first > 0] @ G
    k2 = (k ** 2).sum(1)
    k, k2 = k[k2 <= top ** 2], k2[k2 <= top ** 2]
    S = ((q[:, None] + 1j * (u @ k.T)) * np.exp(1j * (x @ k.T))).sum(0)
    own = (np.sum(q ** 2) / SIGMA + np.sum(u ** 2) / (3 * SIGMA ** 3)) / (2 * np.pi) ** 1.5
    all_k = 2 * np.sum(np.exp(-SIGMA ** 2 * k2 / 2) / k2 * np.abs(S) ** 2) / abs(np.linalg.det(cell))
    return 2 * np.pi * K_E * (all_k - own)


def tail(z, k, P, cell):
    """meV a molecule: the coarse sum less the fine one, of film_read.py's latent charges and dipoles (key k of z)."""
    d = [energy(q, u, x, cell, COARSE) - energy(q, u, x, cell, FINE) for q, u, x in
         zip(np.asarray(z[f"{k}_q"], float), np.asarray(z[f"{k}_u"], float), P.reshape(len(P), -1, 3))]
    return 1000 * float(np.mean(d)) / (P.shape[1] // 3)


def follows(t, y):
    """(correlation, the slope through zero, rms left over, rms before) of the errors y with the tails t."""
    b = float(t @ y / (t @ t))
    return float(np.corrcoef(t, y)[0, 1]), b, float(np.sqrt(np.mean((y - b * t) ** 2))), float(np.sqrt(np.mean(y ** 2)))


def main():
    sys.path[:0] = [HERE, os.path.dirname(HERE)]             # here: baselines/mace has a phaseb_read.py too (the tests)
    import b3_read as B
    import interface_read as IR
    import ours_c as OC
    import phaseb_interface as B3
    import phaseb_read as PR
    os.chdir(B.REPO)
    S, runs = B.now_runs("oursd")
    P, cell = S["slab"]["P"], np.asarray(np.load(B3.slabs_file(None), allow_pickle=False)["cell"], float)
    T, items, cells, rows = IR.truths(), PR.test_items(), PR.test_cells(), {}
    for f in sorted(glob.glob(os.path.join(OC.OUT, "mace", "fs_both_*_stagetwo.npz"))):
        name = B.name_of(f)
        arm, seed = name.rsplit("_s", 1)
        z = np.load(os.path.join(OC.OUT, "b3slabs", os.path.basename(f)), allow_pickle=False) if arm in runs else {}
        if arm not in runs or int(seed) >= len(runs[arm]):
            continue
        fine = arm.endswith("f")                                                        # trained and read at FINE
        r = rows[name] = {"tail": tail(z, "f0", P, cell) if "f0_q" in z.files and not fine else 0.0}
        for s, t in S.items():
            n = len(t["X"][0])
            e = (runs[arm][int(seed)][s]["E"] - (t["E"] - t["bulk"]))[t["ok"]] * n / (2 * t["area"]) * IR.MJ_M2
            r[s] = float(e.mean())
        r["films"] = float(np.mean([r[s] for s in S if s != "slab"]))
        q = PR.read_arm(IR.quantities(name, np.load(f, allow_pickle=False), T), T["both"], items, cells)
        r["clusters"] = 1000 / PR.KCAL_PER_EV * q["T8"]["test_32"]["energy_mean_per_mol"]
    use = [n for n in rows if rows[n]["tail"] and IR.CONTROL not in n]
    L = ["LES's coarse sum and the energy of a surface (scripts/les_sum.py says what is what)", "",
         f"{'':26s}{'tail, meV':>11s}{'slabs, mJ/m^2':>15s}{'films':>9s}{'clusters of 32, meV':>21s}"]
    L += [f"{n:26s}{r['tail']:11.2f}{r['slab']:+15.1f}{r['films']:+9.1f}{r['clusters']:+21.2f}"
          for n, r in rows.items()]
    res, t = {"runs": rows, "in": use}, np.array([rows[n]["tail"] for n in use])
    for k, w in (("slab", "the slabs' surface energy"), ("films", "the films'"), ("clusters", "the clusters of 32")):
        c = res[k] = follows(t, np.array([rows[n][k] for n in use]))
        L += [""] * (k == "slab") + [f"{w}, {len(use)} runs: correlation {c[0]:+.2f}, {c[1]:+.2f} per meV of tail, "
                                     f"which leaves {c[2]:.1f} of {c[3]:.1f}"]
    IR.write("les_sum", L, res)


if __name__ == "__main__":
    main()
