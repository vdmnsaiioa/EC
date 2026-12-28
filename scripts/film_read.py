#!/usr/bin/env python
"""film_read.py -- the arms on B3's films of confined water, model against model (28 Dec 2026; exploratory: written by
the Niflheim session at Vadic's request, before notes/phaseb-b3-registration.md is registered and before any film has a
DFT label; nothing here is a reading of the registration).  Env ec:

    python scripts/film_read.py ours     # results/fs/films/ours_both.npz: our electrostatics on the films (CPU job)
    python scripts/film_read.py table    # results/fs/read/films.txt, films.json (login node, seconds)

The MACE-family models are read by baselines/mace/film_read.py (results/fs/films/<run>_stagetwo.npz).

THE FILMS.  data/e4/flex/b3_film{1,2,3}.npz: 16, 32 and 48 flexible waters, one, two and three layers, sampled between
two smooth walls (phaseb_interface.py sample, cut --film); the walls are gone here.  4 units a thickness.
OURS.  ours_c.py's calibration on clusters and cells (side both) in the film's box under the slab's boundary condition
(lean_response.dipole with slab=True): along z the response to the field in the vacuum, the film screening it itself;
along x and y the field is the same inside and out.  Zero field: the electrostatics with the hand-over of each arm
(oursc 5-6 A, oursd 3-4.5 A); the arm's MACE adds its part (its film_read.py file).
THE READINGS (model against model; the reference is ours, which no reading here can call right):
  - the polarisability a molecule across (zz) and along (xx, yy) the film, over the same molecules alone at their
    geometries (our DFT monomer surfaces): a model that adds up its molecules gives the same both ways;
  - the field across: dM_z/dx of every atom.  A latent-charge model as interface_read.py reads a slab with the field in
    the vacuum: its latent dP of the film alone in vacuum (two boxes, linear in 1/V), as it comes (raw) and times the
    one number that best matches ours (shape);
  - the field along: dM_x/dx and dM_y/dx (neutral arms: the derivative of their latent dipole; the others: the published
    code's Born charges);
  each against ours as an rms difference over ours' rms, all atoms, O and H."""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import ours_c as OC                                                                    # noqa: E402
import phaseb_read as PR                                                               # noqa: E402

FILMS = "data/e4/flex/b3_film{}.npz"
DIR = os.path.join(OC.OUT, "films")
OURS = os.path.join(DIR, "ours_both.npz")
OUT = os.path.join(OC.OUT, "read")
BOHR = PR.BOHR
EV_HA, EVA_HAB = PR.EV_PER_HARTREE, PR.EV_A_PER_HARTREE_BOHR
K_E = 14.3996454784255                                   # e^2/(4 pi eps_0), eV A: latent alpha e A^2/V -> A^3


def films(f, path=FILMS):
    s = np.load(os.path.join(REPO, path.format(f)), allow_pickle=False)
    cell = np.asarray(s["cell"], float)
    return [PR.whole(p, cell).reshape(-1, 3) for p in s["positions"]], cell, s


# ------------------------------------------------------------------------------------------------ ours
def run_ours(a):
    from dataclasses import replace
    import jax
    import lean_response as LR
    import flex_train as FT
    import transfer as TR
    f, b = OC.load_fit("both"), TR.base()
    S0, phi = b[1], np.asarray(f["phi"], float)
    dest = a.out or OURS
    old = dict(np.load(dest, allow_pickle=False)) if os.path.exists(dest) else {}    # what is there is kept
    new = [arm for arm in OC.ARMS if any(f"f{fi}_E_{arm}" not in old for fi in a.films)]
    ms = {arm: OC.electrostatics(f, b, arm) for arm in new}
    out, t0 = {**old, "arms": np.array(list(OC.ARMS))}, time.time()
    for fi in a.films:
        P, cell, s = films(fi, a.films_path)
        cb = cell / BOHR
        st = f["settings"]
        kE, kT = (jax.numpy.asarray(LR.k_half(cb, st[k])) for k in ("l_field", "l_mutual"))
        cj = jax.numpy.asarray(cb)
        Zf = jax.jit(lambda ph, x: LR.born(x, OC.surfaces_at(S0, ph), ph[:-2], st, cj, kE, kT, True))
        Af = jax.jit(lambda ph, x: LR.dipole(x, OC.surfaces_at(S0, ph), ph[:-2], st, cj, kE, kT, True)[1])
        Z, A, own = [], [], []
        for u, x in enumerate(P if f"f{fi}_Z" not in old else []):          # the response is every arm's
            xb = x / BOHR
            Z.append(np.asarray(Zf(phi, xb)))
            A.append(np.asarray(Af(phi, xb)) * BOHR ** 3)
            own.append(np.asarray(S0.alpha(xb.reshape(-1, 3, 3))).sum(0) * BOHR ** 3)
            print(f"  film {fi} unit {u}: response  [{time.time() - t0:.0f} s]", flush=True)
        if Z:
            out.update({f"f{fi}_Z": np.stack(Z), f"f{fi}_alpha": np.stack(A), f"f{fi}_own": np.stack(own),
                        f"f{fi}_cell": cell, f"f{fi}_source": s["source"]})
        for arm, m in ms.items():
            rung = replace(m["in_cell"](cb), slab_dipole_correction=True)
            E, F = FT.predict_flexible(m["params"], rung, m["pin"](P, cell), m["S"], 1)
            out[f"f{fi}_E_{arm}"], out[f"f{fi}_F_{arm}"] = np.asarray(E) * EV_HA, np.asarray(F) * EVA_HAB
            print(f"  film {fi}: {arm} at zero field  [{time.time() - t0:.0f} s]", flush=True)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    np.savez(dest + ".tmp.npz", **{**out, "seconds": np.array(time.time() - t0)})
    os.replace(dest + ".tmp.npz", dest)
    print(f"written {dest}  [{time.time() - t0:.0f} s]", flush=True)


# ------------------------------------------------------------------------------------------------ the table
def rel(e, t):
    return float(np.sqrt(np.mean(np.square(e)) / np.mean(np.square(t))))


def against(X, T):
    """{all, O, H}: rms of X - T over T's rms, pooled over units [(n, 3)]."""
    X, T = np.concatenate(X), np.concatenate(T)
    O = np.arange(len(T)) % 3 == 0
    return {"all": rel(X - T, T), "O": rel(X[O] - T[O], T[O]), "H": rel(X[~O] - T[~O], T[~O])}


def shape(X, T):
    s = float(np.sum(np.concatenate(X) * np.concatenate(T)) / np.sum(np.concatenate(X) ** 2))
    return [s * x for x in X], s


def alone(dP, wide, cell, gap, wide_gap):
    """the latent dP of a film alone in vacuum: linear in 1/V through the film's box and the wide one."""
    area = cell[0, 0] * cell[1, 1]
    t = cell[2, 2] - gap
    x0, x1 = 1 / (area * (t + gap)), 1 / (area * (t + wide_gap))
    return dP + (wide - dP) * (0.0 - x0) / (x1 - x0)


def charge_sign(dP):
    """+1 or -1: what makes O negative in a model whose dM_z/dx is dP [(n, 3)] by unit.  The energy does not change when
    all latent charges change sign, so a training picks either; seed 0 of two arms picked the other one."""
    return -1.0 if np.mean([d[::3, 2].mean() for d in dP]) > 0 else 1.0


def arm_of(tag):
    m = re.match(r"fs_(both|bulk|clusters)_([a-z0-9]+)_s(\d)_stagetwo$", tag)
    return (f"{m.group(1)} {m.group(2)}", int(m.group(3))) if m else (tag, 0)


def run_table(a):
    o = np.load(a.ours or OURS, allow_pickle=False)
    files = sorted(glob.glob(os.path.join(a.dir or DIR, "fs_*_stagetwo.npz")))
    L = ["B3's films of confined water: the arms against ours, model against model (film_read.py; EXPLORATORY: no DFT",
         "label is read or exists yet; the registration is a draft).  Seed means; 4 films a thickness.", "",
         "alpha: the polarisability a molecule across (zz) and along (xx, yy) over the same molecules alone (ours: our",
         "DFT monomer surfaces at each geometry); a model that adds up its molecules gives the same both ways.",
         "across / along: dM_z/dx and dM_x,y/dx against ours, rms difference over ours' rms (all atoms; O; H).",
         "Latent-charge arms across: the film alone in vacuum, raw and at the one scale that best matches ours (shape).",
         "All latent charges of a model may carry the other sign (the same energy); they are read with O negative."]
    res = {}
    for fi in a.films:
        own = o[f"f{fi}_own"]
        lone_z, lone_xy = own[:, 2, 2].mean(), (own[:, 0, 0] + own[:, 1, 1]).mean() / 2
        Zo = o[f"f{fi}_Z"]                                           # (units, 3, 3n, 3)
        T = {ax: [z[ax] for z in Zo] for ax in range(3)}
        oa = o[f"f{fi}_alpha"]
        r = {"ours": {"alpha_across": float(oa[:, 2, 2].mean() / lone_z),
                      "alpha_along": float((oa[:, 0, 0] + oa[:, 1, 1]).mean() / 2 / lone_xy)}}
        arms = {}
        for p in files:
            z = np.load(p, allow_pickle=False)
            if f"f{fi}_dP" not in z.files:
                continue
            name, seed = arm_of(os.path.basename(p)[:-4])
            neutral = str(z["les_neutral"]) not in ("none", "")
            cell, gaps = z[f"f{fi}_cell"], z[f"f{fi}_gap"]
            vac = [alone(d[2], w, cell, g, float(z["wide_gap"])) for d, w, g in zip(z[f"f{fi}_dP"], z[f"f{fi}_wide_dPz"],
                                                                                     gaps)]
            g = charge_sign(vac)
            vac = [g * v for v in vac]
            sc, s = shape(vac, T[2])
            al = z[f"f{fi}_alpha"] * K_E
            if neutral:
                along = [[d[ax] for d in z[f"f{fi}_dP"]] for ax in (0, 1)]
            else:
                along = [[Zb[:, ax, :] for Zb in z[f"f{fi}_Z"]] for ax in (0, 1)]
            along = [[g * v for v in x] for x in along]
            alo = {k: np.mean([against(along[i], T[i])[k] for i in (0, 1)]) for k in ("all", "O", "H")}
            sh = [shape(along[i], T[i]) for i in (0, 1)]
            alo_s = {k: np.mean([against(sh[i][0], T[i])[k] for i in (0, 1)]) for k in ("all", "O", "H")}
            arms.setdefault(name, []).append({
                "alpha_across": float(al[:, 2, 2].mean() / lone_z),
                "alpha_along": float((al[:, 0, 0] + al[:, 1, 1]).mean() / 2 / lone_xy),
                "across_raw": against(vac, T[2]), "across_shape": against(sc, T[2]), "across_scale": s,
                "along_raw": alo, "along_shape": alo_s, "neutral": neutral})
        for name, rs in sorted(arms.items()):
            mean = lambda k: (float(np.mean([x[k] for x in rs])) if not isinstance(rs[0][k], dict)    # noqa: E731
                              else {q: float(np.mean([x[k][q] for x in rs])) for q in rs[0][k]})
            r[name] = {k: mean(k) for k in rs[0] if k != "neutral"} | {"seeds": len(rs), "neutral": rs[0]["neutral"]}
        res[f"film{fi}"] = r
        n = Zo.shape[2] // 3
        L += ["", f"FILM {fi} ({n} molecules, {fi} layer{'s' if fi > 1 else ''})",
              f"{'arm':22s}{'seeds':>6s}{'alpha across':>13s}{'along':>7s} |{'across raw: all':>16s}{'O':>6s}{'H':>6s}"
              f"{'shape: all':>11s}{'scale':>7s} |{'along raw: all':>15s}{'shape: all':>11s}"]
        for name, x in r.items():
            if name == "ours":
                L.append(f"{'ours (reference)':22s}{'':>6s}{x['alpha_across']:13.3f}{x['alpha_along']:7.3f} |")
                continue
            L.append(f"{name:22s}{x['seeds']:6d}{x['alpha_across']:13.3f}{x['alpha_along']:7.3f} |"
                     f"{x['across_raw']['all']:16.3f}{x['across_raw']['O']:6.3f}{x['across_raw']['H']:6.3f}"
                     f"{x['across_shape']['all']:11.3f}{x['across_scale']:7.2f} |"
                     f"{x['along_raw']['all']:15.3f}{x['along_shape']['all']:11.3f}")
    out = a.read_dir or OUT
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "films.txt"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(out, "films.json"), "w"), indent=1)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ours", "table"):
        p = sub.add_parser(name)
        p.add_argument("--films", type=int, nargs="+", default=[1, 2, 3])
        p.add_argument("--films_path", default=FILMS, help="a test's own files")
        p.add_argument("--out", default=None)
        p.add_argument("--ours", default=None)
        p.add_argument("--dir", default=None)
        p.add_argument("--read_dir", default=None)
    a = ap.parse_args()
    import e4_job17 as J17
    J17.no_gpu_autotune()
    {"ours": run_ours, "table": run_table}[a.cmd](a)


if __name__ == "__main__":
    main()
