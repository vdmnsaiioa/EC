#!/usr/bin/env python
"""interface_read.py -- the arms trained on corrected cell energies, read on B2a's structures and on A3's slabs under a
field (26 Dec 2026; notes/interface-comparison.md).  Login node, env ec:

    python scripts/interface_read.py rerun      # results/e4_a3/t4_all/*.npz, once run_t4_all.sh has finished
    python scripts/interface_read.py b2a        # results/fs/read/b2a.txt
    python scripts/interface_read.py slabs      # results/fs/read/slabs.txt, slabs.json: the comparison and its rule

THE SLABS' TRUTH.  dM_z/dx of every atom (e): minus VASP's force difference per unit EFIELD (0 and 0.1 V/A; its EFIELD
> 0 pushes O along +z).  A slab is read only if DFT passes its own check: the mean dipole from the energies at the two
fields agrees with the printed one to CHECK_EA.
OURS.  ours_c.py's calibration on clusters and bulk cells, the field in the vacuum applied to the slab, nothing else
given. A LATENT-CHARGE MODEL is read twice from the derivative dP of a slab's latent dipole along z (slab_read.py):
  - recipe: its authors' force under a field, sqrt(eps_e) dP E, with E the field inside the slab handed to it, E_0 /
    eps_inf, dP the slab's own with no other field left inside, and eps_e = eps_inf / (1 + chi of its latent
    polarisabilities in the bulk cells); eps_inf VASP's (EPS_INF, the rigid training cells');
  - best scale: dP as it comes in the slab's box times the one number that serves it best against the truth itself: more
    than any recipe with one scalar can give."""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import ours_c as OC                                                                    # noqa: E402
import phaseb_read as PR                                                               # noqa: E402

OUT = os.path.join(OC.OUT, "read")
UNITS, FIELD, CHECK_EA = "results/e4_a3/t4/unit_{}.npz", 0.1, 0.002
RERUN = "results/e4_a3/t4_all/unit_{}.npz"               # slabs run again where DFT failed its check
EPS_INF = 1.7168                                         # VASP on the 20 rigid training cells (A1's WP5)
WIN, LOSS, WIN_SCALED = 0.8, 1.25, 0.9                   # notes/interface-comparison.md section 4
K_MONOMER, K_EXX = 8000.0, 27.3                          # fix_cell_energies.py's


# ------------------------------------------------------------------------------------------------ the slabs
def unit(u):
    p = RERUN.format(u)
    return np.load(p if os.path.exists(p) else UNITS.format(u), allow_pickle=False)


def dft_check(z):
    """the mean dipole along z from the energies at 0 and FIELD less the printed one, e A."""
    m = (float(z["f0_dipole_eA"][2]) + float(z["f1_dipole_eA"][2])) / 2
    return (float(z["f0_energy_eV"]) - float(z["f1_energy_eV"])) / FIELD - m


def hydrogens(pos, cell):
    """(free, bonded) atom indices of the H atoms: free, B3's rule (no other O within 2.6 A, the molecule in the outer
    30 % of O heights on its side, the bond pointing out, |u_z| > 0.7); bonded, another O within 2.2 A."""
    X = PR.whole(pos, cell)
    z, L = X[:, 0, 2], np.diag(cell)[:2]
    top, bot = z >= np.percentile(z, 70), z <= np.percentile(z, 30)
    free, bonded = [], []
    for m in range(len(X)):
        for h in (1, 2):
            d = X[m, h] - np.delete(X[:, 0], m, 0)
            d[:, :2] -= np.round(d[:, :2] / L) * L
            near, v = np.linalg.norm(d, axis=1).min(), X[m, h] - X[m, 0]
            uz = v[2] / np.linalg.norm(v)
            if near < 2.2:
                bonded.append(3 * m + h)
            elif near > 2.6 and ((top[m] and uz > 0.7) or (bot[m] and uz < -0.7)):
                free.append(3 * m + h)
    return np.array(free, int), np.array(bonded, int)


def rel(e, t):
    return float(np.sqrt(np.mean(np.square(e)) / np.mean(np.square(t))))


def errors(F, T, sets):
    """{all, free OH, bonded OH}: rms error over the truth's rms, pooled over the slabs F, T [(n, 3)]; the two kinds of
    O-H on their H atoms' z components."""
    out = {"all": rel(np.concatenate(F) - np.concatenate(T), np.concatenate(T))}
    for name, k in (("free OH", 0), ("bonded OH", 1)):
        f, t = (np.concatenate([x[s[k], 2] for x, s in zip(y, sets)]) for y in (F, T))
        out[name] = rel(f - t, t)
    return out


def no_field_inside(dP, wide_dP, area, t, gap, wide):
    """a slab's latent dipole's derivative at the box V = area t, where a moved charge leaves no field inside: linear in
    1/V through the two boxes."""
    x = [1 / (area * (t + g)) for g in (gap, wide)]
    return dP + (wide_dP - dP) * (1 / (area * t) - x[0]) / (x[1] - x[0])


def latent_readings(z, units, T):
    """({recipe, best scale}: [(n, 3)] dM_z/dx by slab, the scale) of a latent-charge model's slab_read.py file."""
    al = np.trace(np.asarray(z["bulk_alpha"], float), axis1=1, axis2=2).mean() / 3
    eps_e = EPS_INF / (1 + al / float(z["bulk_volume"]) / PR.EPS0_E_V_A)
    t = float(z["bulk_volume"]) ** (1 / 3)                                                # the bulk box, cut along z
    raw, own = [], []
    for u in units:
        i = int(np.flatnonzero(z["unit"] == u)[0])
        a, w = np.asarray(z["slab_dP"][i], float), np.asarray(z["wide_dP"][u], float)
        raw.append(a)
        own.append(no_field_inside(a, w, t * t, t, float(z["gap"][i]), float(z["wide_gap"])))
    s = float(np.sum(np.concatenate(raw) * np.concatenate(T)) / np.sum(np.concatenate(raw) ** 2))   # its sign too
    sign = np.sign(s)
    return {"recipe": [sign * np.sqrt(eps_e) * x / EPS_INF for x in own], "best scale": [s * x for x in raw]}, s, eps_e


def judge(ours, arms):
    """the rule, on all atoms: against the best latent-charge arm by its recipe and by its best scale."""
    a = min(x["recipe"]["all"] for x in arms.values())
    b = min(x["best scale"]["all"] for x in arms.values())
    r = ours["all"] / a
    return {"over_recipe": r, "over_best_scale": ours["all"] / b,
            "outcome": "win" if r <= WIN and ours["all"] <= WIN_SCALED * b else "loss" if r >= LOSS else "tie"}


def run_slabs(a):
    s = np.load(OC.SLABS, allow_pickle=False)
    chk = {u: dft_check(unit(u)) for u in range(8)}
    units = [u for u in range(8) if abs(chk[u]) <= CHECK_EA]
    T = [-(unit(u)["f1_forces_eV_A"] - unit(u)["f0_forces_eV_A"]) / FIELD for u in units]
    sets = [hydrogens(s["positions"][u], s["cell"][u]) for u in units]
    dmu = {u: float(unit(u)["f1_dipole_eA"][2] - unit(u)["f0_dipole_eA"][2]) for u in units}
    L = ["A3's slabs under a field along the normal (notes/interface-comparison.md)", "",
         "DFT's own check, e A: " + ", ".join(f"{u} {x:+.4f}" for u, x in chk.items()) + f"; read: {units}",
         f"free O-H {sum(len(x[0]) for x in sets)}, bonded {sum(len(x[1]) for x in sets)}", "",
         f"{'error on dM_z/dx (over DFT rms)':44s}{'all':>8s}{'free OH':>9s}{'bonded':>8s}"]

    def line(name, e, more=""):
        L.append(f"{name:44s}{e['all']:8.3f}{e['free OH']:9.3f}{e['bonded OH']:8.3f}{more}")
    res = {"check": chk, "units": units, "ours": {}, "arms": {}}
    for side in OC.SIDES:
        p = os.path.join(OC.OUT, "lr", side, "slabs.npz")
        if os.path.exists(p):
            z = np.load(p)
            F = [z["slab_Mz"][int(np.flatnonzero(z["unit"] == u)[0])] for u in units]
            al = [float(z["slab_alpha_zz"][int(np.flatnonzero(z["unit"] == u)[0])]) / 14.399645 * FIELD for u in units]
            res["ours"][side] = {**errors(F, T, sets),
                                 "dipole": float(np.mean([abs(x / dmu[u] - 1) for x, u in zip(al, units)]))}
            line(f"ours, calibrated on {side}", res["ours"][side],
                 f"   induced dipole {res['ours'][side]['dipole']:.3f}")
    by = {}
    for f in sorted(glob.glob(os.path.join(a.slab_dir, "*.npz"))):
        z = np.load(f, allow_pickle=False)
        if "slab_dP" not in z.files or not bool(z["les_induced"]):
            continue
        name = os.path.basename(f)[:-len("_stagetwo.npz")]
        F, sc, eps_e = latent_readings(z, units, T)
        by.setdefault(re.sub(r"_s\d+$", "", name), []).append(
            {**{k: errors(v, T, sets) for k, v in F.items()}, "scale": sc, "eps_e": eps_e, "run": name})
    for arm, r in by.items():
        m = {k: {q: float(np.mean([x[k][q] for x in r])) for q in r[0][k]} for k in ("recipe", "best scale")}
        res["arms"][arm] = {**m, "seeds": r}
        line(f"{arm} ({len(r)}), recipe", m["recipe"])
        line(f"{arm} ({len(r)}), best scale", m["best scale"])
    if "both" in res["ours"] and res["arms"]:
        res["rule"] = judge(res["ours"]["both"], res["arms"])
        L += ["", f"ours over the best arm: {res['rule']['over_recipe']:.2f} by its recipe, "
                  f"{res['rule']['over_best_scale']:.2f} at its best scale: {res['rule']['outcome']}"]
    write("slabs", L, res)


def run_rerun(a):
    """the slabs run again with ALGO = All (run_t4_all.sh), parsed as A3 parsed them; run_slabs takes them over the old
    ones."""
    import e4_a1 as A1
    for u in (0, 1, 4, 7):
        p = {k: f"results/e4_a3/vasp/t4_all/unit_{u}/OUTCAR.{k}" for k in ("f0", "f1")}
        if not all(os.path.exists(x) for x in p.values()):
            print(f"slab {u}: not run again yet")
            continue
        order = np.asarray(json.load(open(f"results/e4_a3/vasp/t4/unit_{u}/unit.json"))["order"])
        q = {k: A1.parse_run(x, order) for k, x in p.items()}
        if not all(x["done"] and x["ediff_reached"] and x["dipole_eA"] is not None for x in q.values()):
            print(f"slab {u}: unfinished or not converged")
            continue
        keys = ("energy_eV", "forces_eV_A", "dipole_eA")
        z = {f"{k}_{n}": np.asarray(x[n], float) for k, x in q.items() for n in keys}
        os.makedirs(os.path.dirname(RERUN), exist_ok=True)
        np.savez(RERUN.format(u), unit=np.array(u), **z)
        print(f"slab {u}: DFT's own check {dft_check(z):+.4f} e A (before: "
              f"{dft_check(np.load(UNITS.format(u), allow_pickle=False)):+.4f})")


# ------------------------------------------------------------------------------------------------ B2a's structures
ARM = {"uiu": "maceles_uiu_r6", "uiun": "maceles_uiun_r6", "uiu45": "maceles_uiu_r45", "mace": "mace",
       "maceles": "maceles"}


def truths():
    """{both, one}: B2a's truth with the cells' energies corrected, on VASP's own monomer (the clusters-and-bulk file
    keeps it) and on PySCF's (transfer.common_truth)."""
    T, cells = PR.load_truth(), PR.test_cells()
    V, n = abs(np.linalg.det(cells["cell"])), cells["positions"].shape[1] // 3
    up = n * K_EXX * (1 / V - 1 / K_MONOMER) / PR.EV_PER_HARTREE
    c = np.load(os.path.join("results/transfer", "truth_cells.npz"))
    return {"both": {**T, "cell_E": T["cell_E"] + up}, "one": {**T, "cell_E": c["cell_E"] + up, "cell_F": c["cell_F"]}}


def run_b2a(a):
    import transfer as TR
    T, items, cells = truths(), PR.test_items(), PR.test_cells()
    L = [f"{'':24s}{'T1 at 12/20/30 A':>19s}{'T2 at 6/16/32':>20s}{'T5a':>7s}{'T5b':>7s} |{'cells: E mean':>14s}"
         f"{'F':>7s} |{'clusters 6/16/32: E mean':>26s}{'F':>19s}"]

    def row(xs, spec, tail=""):
        return "/".join(format(x, spec) + tail for x in xs)
    for f in sorted(glob.glob(os.path.join(OC.OUT, "mace", "*.npz"))):
        _, side, arm, seed = os.path.basename(f)[:-len("_stagetwo.npz")].split("_")
        t = T["both" if side == "both" else "one"]
        z = np.load(f, allow_pickle=False)
        if arm == "oursc":
            q = TR.quantities(z, "ours", t, PR.ours_quantities(os.path.join(OC.OUT, "lr", side)))
        else:
            q = PR.mace_quantities(z, ARM[arm], t)
        r = PR.read_arm(q, t, items, cells)
        c, b = [r["T8"][s] for s in ("test_6", "test_16", "test_32")], r["T3b"]
        t2 = [100 * x["mean_signed"] for x in r["T2"]["by_size"].values()]
        L.append(f"{side + ' ' + arm + ' ' + seed:24s}{row(r['T1']['rel'], '.3f'):>19s}{row(t2, '+.0f', '%'):>20s}"
                 f"{r['T5']['T5a']['rel']:7.3f}{r['T5']['T5b']['rel']:7.3f} |{b['energy_mean_per_mol']:+14.3f}"
                 f"{b['atomic_force_rmse']:7.3f} |{row([x['energy_mean_per_mol'] for x in c], '+.3f'):>26s}"
                 f"{row([x['atomic_force_rmse'] for x in c], '.3f'):>19s}")
    write("b2a", L)


def write(name, L, res=None):
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, f"{name}.txt"), "w").write("\n".join(L) + "\n")
    if res is not None:
        json.dump(res, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("rerun")
    sub.add_parser("b2a")
    sub.add_parser("slabs").add_argument("--slab_dir", default=os.path.join(OC.OUT, "slabs"))
    a = ap.parse_args()
    {"rerun": run_rerun, "b2a": run_b2a, "slabs": run_slabs}[a.cmd](a)


if __name__ == "__main__":
    main()
