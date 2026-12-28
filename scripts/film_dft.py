#!/usr/bin/env python
"""film_dft.py -- every arm against DFT on B3's films of confined water (28 Dec 2026; EXPLORATORY: written by the
Niflheim session at Vadic's request, "i dont care about registration anymore ... just run the comparison";
notes/phaseb-b3-registration.md is a draft and nothing here is a reading of it).

    python scripts/film_dft.py d3      # (env d3) results/phaseb_b3/film_d3.npz: the films' intermolecular D3(0)
    python scripts/film_dft.py read    # (env ec, login node, seconds) results/fs/read/films_dft.txt, films_dft.json

THE TRUTH.  results/phaseb_b3/film{1,2,3}_normal/unit_{0-3}.npz (phaseb_interface.py parse, B3_UNREGISTERED): revPBE0
at A1's settings with the dipole correction, at EFIELD 0, +0.1 and -0.1 V/A (the field in the vacuum).
  - across: dM_z/dx of every atom (e), minus the force difference per unit EFIELD, centred: -(F(+) - F(-)) / 0.2
    (interface_read.py's sign: EFIELD > 0 pushes O along +z);
  - the polarisability across: k (M(+) - M(-)) / 0.2 from VASP's printed dipole (A^3, the film's own response to the
    field in the vacuum), over the same molecules alone (ours' DFT monomer surfaces at each geometry, film_read.py);
  - zero field: forces and energy plus the periodic intermolecular D3 (zero damping, flex_data.d3_inter), as the
    training labels have it.  Energies are read within a thickness only (the mean of its 4 films taken off each side).
THE ARMS: film_read.py's files (results/fs/films).  Ours: the response is our electrostatics' (ours_both.npz, the
slab's boundary condition); at zero field oursc and oursd are their MACE's part plus their electrostatics.  fs_bulk_oursc
and fs_clusters_oursc are left out (their electrostatics was not run on the films).  Latent-charge arms across: the film
alone in vacuum (film_read.alone), raw and at the one scale that best matches DFT (best scale: no recipe with one scalar
can do better).  Their zero-field forces and energies have the periodic images' dipole field taken off
(interface_read.alone with the permanent dipole taken as the whole latent one: the induced part's own share, about
4 pi alpha / V ~ 10 %, is left in; the films' files have no wide-box charges to separate it).
Along the film (in-plane) there is no DFT yet."""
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

FILMS = (1, 2, 3)
UNITS = 4
FIELD = 0.1
DFT = "results/phaseb_b3/film{}_normal/unit_{}.npz"
D3 = "results/phaseb_b3/film_d3.npz"
PRED = "results/fs/films"
OUT = "results/fs/read"
K_E = 14.3996454784255                                   # e^2 / (4 pi eps_0), eV A
FOUR_PI_K = 4 * np.pi * K_E


def run_d3(a):
    import flex_data as FD
    out = {}
    for f in FILMS:
        E, F = [], []
        for k in range(UNITS):
            z = np.load(os.path.join(REPO, DFT.format(f, k)), allow_pickle=False)
            e, g = FD.d3_inter(z["positions"], z["cell"], "zero")
            E.append(e)
            F.append(-g)
        out[f"f{f}_energy_Ha"], out[f"f{f}_forces_Ha_bohr"] = np.array(E), np.stack(F)
        print(f"film {f}: D3(0) intermolecular {np.round(np.array(E) * 27.211386, 3)} eV", flush=True)
    import dftd3
    np.savez(os.path.join(REPO, D3), **out, meta=np.array(json.dumps(
        {"simple-dftd3": dftd3.__version__, "damping": "zero", "atm": False, "what": "flex_data.d3_inter, periodic"})))
    print(f"written {D3}")


# ------------------------------------------------------------------------------------------------ reading
def rel(e, t):
    return float(np.sqrt(np.mean(np.square(e)) / np.mean(np.square(t))))


def against(X, T):
    """{all, O, H}: rms of X - T over T's rms, pooled over units [(n, 3)]."""
    X, T = np.concatenate(X), np.concatenate(T)
    O = np.arange(len(T)) % 3 == 0
    return {"all": rel(X - T, T), "O": rel(X[O] - T[O], T[O]), "H": rel(X[~O] - T[~O], T[~O])}


def best_scale(X, T):
    s = float(np.sum(np.concatenate(X) * np.concatenate(T)) / np.sum(np.concatenate(X) ** 2))
    return [s * x for x in X], s


def truth(f, d3):
    import phaseb_read as PR
    us = [np.load(os.path.join(REPO, DFT.format(f, k)), allow_pickle=False) for k in range(UNITS)]
    s = np.load(os.path.join(REPO, f"data/e4/flex/b3_film{f}.npz"), allow_pickle=False)
    for k, z in enumerate(us):
        assert np.allclose(z["positions"], s["positions"][k]), f"film {f} unit {k}: positions differ from the sample"
    cell = np.asarray(us[0]["cell"], float)
    chk = [(float(z["fm_energy_eV"]) - float(z["fp_energy_eV"])) / (2 * FIELD) - float(z["f0_dipole_eA"][2])
           for z in us]
    dF = [(z["fp_forces_eV_A"] - z["fm_forces_eV_A"]) / (2 * FIELD) for z in us]
    O = np.arange(len(dF[0])) % 3 == 0
    signs = [(float(x[O, 2].mean()), float(x[~O, 2].mean())) for x in dF]
    assert all(o > 0 > h for o, h in signs), f"film {f}: O and H signs under the field are not A3's"
    return {"cell": cell, "X": [PR.whole(z["positions"], cell) for z in us], "check": chk, "signs": signs,
            "across": [-x for x in dF],
            "alpha": np.array([K_E * float(z["fp_dipole_eA"][2] - z["fm_dipole_eA"][2]) / (2 * FIELD) for z in us]),
            "F": [z["f0_forces_eV_A"] + d3[f"f{f}_forces_Ha_bohr"][k] * PR.EV_A_PER_HARTREE_BOHR
                  for k, z in enumerate(us)],
            "E": np.array([float(z["f0_energy_eV"]) + d3[f"f{f}_energy_Ha"][k] * PR.EV_PER_HARTREE
                           for k, z in enumerate(us)])}


def alone_in_vacuum(dP, wide, cell, gap, wide_gap):
    """film_read.alone: a latent dP of the film by itself in vacuum, linear in 1/V through the two boxes."""
    area = cell[0, 0] * cell[1, 1]
    t = cell[2, 2] - gap
    x0, x1 = 1 / (area * (t + gap)), 1 / (area * (t + wide_gap))
    return dP + (wide - dP) * (0.0 - x0) / (x1 - x0)


def no_images(z, f, X):
    """(F [(n, 3)], E (units,)) of a latent-charge file at zero field, the periodic images' dipole field taken off
    (interface_read.alone, the permanent dipole taken as the whole latent one)."""
    cell, F, E = z[f"f{f}_cell"], [np.array(x, float) for x in z[f"f{f}_F"]], np.array(z[f"f{f}_E"], float)
    if f"f{f}_dP" not in z.files:
        return F, E
    V, area = abs(np.linalg.det(cell)), cell[0, 0] * cell[1, 1]
    induced = bool(z["les_induced"])
    for i in range(len(F)):
        q, u, p = z[f"f{f}_q"][i], z[f"f{f}_u"][i], X[i].reshape(-1, 3)
        M = float((q - q.mean()) @ p[:, 2] + u[:, 2].sum())
        e, d = FOUR_PI_K / V, np.asarray(z[f"f{f}_dP"][i][2], float)
        if not induced:
            E[i] += e * M ** 2 / 2
            F[i] -= e * M * d
            continue
        a = float(z[f"f{f}_alpha"][i][2, 2])
        wide_V = area * (cell[2, 2] - float(z[f"f{f}_gap"][i]) + float(z["wide_gap"]))
        g = (d - z[f"f{f}_wide_dPz"][i]) / (FOUR_PI_K * (1 / V - 1 / wide_V))
        E[i] += e * M ** 2 / 2 - a * (e * M) ** 2 / 2
        F[i] -= e * M * d - e ** 2 * M * g
    return F, E


def zero_errors(F, E, D, n):
    import interface_read as IR
    import phaseb_read as PR
    dF = [x - t for x, t in zip(F, D["F"])]
    b = [IR.bodies(x, X) for x, X in zip(dF, D["X"])]
    rms = lambda x: float(np.sqrt(np.mean(np.concatenate(x) ** 2)))                    # noqa: E731
    dE = (E - E.mean()) - (D["E"] - D["E"].mean())
    return {"force_meV_A": 1000 * rms(dF), "force_rel": rel(np.concatenate(dF), np.concatenate(D["F"])),
            "net_kcal_A": rms([x[0] for x in b]) * PR.KCAL_PER_EV, "torque_kcal": rms([x[1] for x in b]) * PR.KCAL_PER_EV,
            "energy_meV_mol": 1000 * float(np.sqrt(np.mean(dE ** 2))) / n}


def arm_of(tag):
    m = re.match(r"fs_(both|bulk|clusters)_([a-z0-9]+)_s(\d)_stagetwo$", tag)
    return (f"{m.group(1)} {m.group(2)}", m.group(1), m.group(2), int(m.group(3))) if m else (tag, "", tag, 0)


def mean_of(rs):
    out = {}
    for k, v in rs[0].items():
        if isinstance(v, dict):
            out[k] = {q: float(np.mean([x[k][q] for x in rs])) for q in v}
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = float(np.mean([x[k] for x in rs]))
    return out


def run_read(a):
    o = np.load(os.path.join(REPO, PRED, "ours_both.npz"), allow_pickle=False)
    d3 = np.load(os.path.join(REPO, D3), allow_pickle=False)
    files = sorted(glob.glob(os.path.join(REPO, PRED, "fs_*_stagetwo.npz")))
    L = ["B3's films of confined water: every arm against DFT (revPBE0 + D3(0) at zero field; revPBE0 at +-0.1 V/A)",
         "EXPLORATORY (film_dft.py, 28 Dec 2026): no registration; seed means; 4 films a thickness, 12 in all.", "",
         "alpha: the film's polarisability across a molecule, over the same molecules alone (DFT's on the first line).",
         "across: dM_z/dx (the field across the film, in the vacuum), rms error over DFT's rms: all atoms, O, H; raw",
         "  as the model gives it (latent-charge arms: the film alone in vacuum), and at the one scale that best matches",
         "  DFT (best scale, the scale beside it).  Ours' response is one calibration, shared by oursc and oursd.",
         "zero field: per-atom force error (meV/A, and over DFT's rms), every molecule's net force (kcal/mol/A) and",
         "  torque (kcal/mol), rms; energy: rms error of the 4 films' energies about their mean, meV a molecule."]
    res = {}
    for f in FILMS:
        D = truth(f, d3)
        n = len(D["F"][0]) // 3
        own = o[f"f{f}_own"]
        lone_z = own[:, 2, 2]
        r = {"dft": {"alpha_across": float(np.mean(D["alpha"] / lone_z)), "check_eA": D["check"],
                     "signs_O_H": D["signs"], "alpha_A3": D["alpha"].tolist()}}
        Zo = [z[2] for z in o[f"f{f}_Z"]]
        r["ours (response)"] = {"alpha_across": float(np.mean(o[f"f{f}_alpha"][:, 2, 2] / lone_z)),
                                "alpha_err": float(np.mean(np.abs(o[f"f{f}_alpha"][:, 2, 2] / D["alpha"] - 1))),
                                "across_raw": against(Zo, D["across"]),
                                "across_best": against(*[best_scale(Zo, D["across"])[0], D["across"]]),
                                "scale": best_scale(Zo, D["across"])[1], "seeds": 1}
        arms = {}
        for p in files:
            z = np.load(p, allow_pickle=False)
            if f"f{f}_F" not in z.files:
                continue
            name, side, arm, seed = arm_of(os.path.basename(p)[:-4])
            x = {}
            if arm in ("oursc", "oursd"):
                if side != "both":
                    continue
                F = [np.asarray(m, float) + np.asarray(e, float) for m, e in zip(z[f"f{f}_F"], o[f"f{f}_F_{arm}"])]
                E = np.asarray(z[f"f{f}_E"], float) + np.asarray(o[f"f{f}_E_{arm}"], float)
            else:
                F, E = no_images(z, f, D["X"])
            x.update(zero_errors(F, E, D, n))
            if f"f{f}_dP" in z.files:
                vac = [alone_in_vacuum(d[2], w, z[f"f{f}_cell"], g, float(z["wide_gap"]))
                       for d, w, g in zip(z[f"f{f}_dP"], z[f"f{f}_wide_dPz"], z[f"f{f}_gap"])]
                sc, s = best_scale(vac, D["across"])
                al = np.asarray(z[f"f{f}_alpha"], float)[:, 2, 2] * K_E
                x.update({"alpha_across": float(np.mean(al / lone_z)),
                          "alpha_err": float(np.mean(np.abs(al / D["alpha"] - 1))),
                          "across_raw": against(vac, D["across"]), "across_best": against(sc, D["across"]),
                          "scale": s})
            x["run"] = os.path.basename(p)[:-4]
            arms.setdefault(name, []).append(x)
        for name, rs in sorted(arms.items()):
            r[name] = {**mean_of([{k: v for k, v in x.items() if k != "run"} for x in rs]), "seeds": len(rs),
                       "by_seed": rs}
        res[f"film{f}"] = r
        dft = r["dft"]
        L += ["", f"FILM {f} ({n} molecules, {f} layer{'s' if f > 1 else ''}): DFT alpha across {dft['alpha_across']:.3f}"
                  f" of the lone molecules' ({', '.join(f'{v:.1f}' for v in dft['alpha_A3'])} A^3); DFT's own check "
                  f"{max(abs(c) for c in dft['check_eA']):.4f} e A",
              f"{'arm':20s}{'n':>2s}{'alpha':>7s}{'err':>6s} |{'across raw':>11s}{'O':>6s}{'H':>6s}{'best':>7s}"
              f"{'scale':>7s} |{'F meV/A':>8s}{'rel':>6s}{'net':>7s}{'torque':>7s}{'E meV':>7s}"]
        for name, x in r.items():
            if name == "dft":
                continue
            s = f"{name:20s}{x['seeds']:2d}"
            s += (f"{x['alpha_across']:7.3f}{x['alpha_err']:6.2f} |{x['across_raw']['all']:11.3f}"
                  f"{x['across_raw']['O']:6.3f}{x['across_raw']['H']:6.3f}{x['across_best']['all']:7.3f}"
                  f"{x['scale']:7.2f} |") if "across_raw" in x else f"{'':13s} |{'':37s} |"
            if "force_meV_A" in x:
                s += (f"{x['force_meV_A']:8.0f}{x['force_rel']:6.3f}{x['net_kcal_A']:7.2f}{x['torque_kcal']:7.2f}"
                      f"{x['energy_meV_mol']:7.2f}")
            L.append(s)
    out = os.path.join(REPO, OUT)
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "films_dft.txt"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(out, "films_dft.json"), "w"), indent=1)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("d3", "read"))
    a = ap.parse_args()
    {"d3": run_d3, "read": run_read}[a.cmd](a)


if __name__ == "__main__":
    main()
