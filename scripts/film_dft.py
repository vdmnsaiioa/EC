#!/usr/bin/env python
"""film_dft.py -- every arm against DFT on B3's films of confined water and its liquid-vapour slabs (28 Dec 2026;
EXPLORATORY: written by the Niflheim session at Vadic's request, "i dont care about registration anymore ... just run
the comparison"; notes/phaseb-b3-registration.md is a draft and nothing here is a reading of it).

    python scripts/film_dft.py d3 [--set films|slabs]     # (env d3) results/phaseb_b3/{film,slab}_d3.npz
    python scripts/film_dft.py read [--set films|slabs]   # (env ec, login node, seconds) results/fs/read/<set>_dft.*
    python scripts/film_dft.py inplane [--set films|slabs]  # (env ec, login node) results/fs/read/<set>_inplane_dft.*

THE STRUCTURES.  Films: data/e4/flex/b3_film{1,2,3}.npz, 4 a thickness.  Slabs: data/e4/flex/b3_slabs.npz, 64
molecules, read on every slab whose DFT is parsed so far.  The arms' predictions: film_read.py's files, results/fs/films
for the films and results/fs/b3slabs for the slabs (the same readers, the slabs' file in place of a film's; key f0).
THE TRUTH.  results/phaseb_b3/<set>/unit_K.npz (phaseb_interface.py parse, B3_UNREGISTERED): revPBE0 at A1's settings
with the dipole correction, at EFIELD 0, +0.1 and -0.1 V/A (the field in the vacuum).
  - across: dM_z/dx of every atom (e), minus the force difference per unit EFIELD, centred: -(F(+) - F(-)) / 0.2
    (interface_read.py's sign: EFIELD > 0 pushes O along +z);
  - the polarisability across: k (M(+) - M(-)) / 0.2 from VASP's printed dipole (A^3, the structure's own response to
    the field in the vacuum), over the same molecules alone (ours' DFT monomer surfaces at each geometry, film_read.py);
  - zero field: forces and energy plus the periodic intermolecular D3 (zero damping, flex_data.d3_inter), as the
    training labels have it.  Energies are read within a set of structures only (their mean taken off each side).
  - slabs only: the across error on the z component of free and hydrogen-bonded O-H's H atoms (interface_read.py's
    hydrogens: B3's free O-H rule).
THE ARMS.  Ours: the response is our electrostatics' (ours_both.npz, the slab's boundary condition); at zero field
each arm is its MACE's part plus its electrostatics.  fs_bulk_oursc and fs_clusters_oursc are left out
(their electrostatics was not run on these structures).  Latent-charge arms across: the structure alone in vacuum
(film_read.alone), raw and at the one scale that best matches DFT (best scale: no recipe with one scalar can do better).
Their zero-field forces and energies have the periodic images' dipole field taken off (interface_read.alone with the
permanent dipole taken as the whole latent one: the induced part's own share, about 4 pi alpha / V ~ 10 %, is left in;
the files have no wide-box charges to separate it).
ALONG THE SURFACE (inplane; added 28 Dec 2026, also exploratory): results/phaseb_b3/<film..._>inplane/unit_K.npz, VASP's
LCALCEPS in the 3D-periodic box with no dipole correction (tangential field continuous, so the box's in-plane response is
the structure's; the models are read in the same box).  Only the in-plane parts are read, as the B3 draft's B3d has it:
  - chi = (eps_xx + eps_yy)/2 - 1 of the cell, err = mean |chi_m/chi_t - 1|; the models' chi = 4 pi alpha_par / V
    (alpha_par = (xx + yy)/2 of their polarisability, A^3); also alpha_par over the lone molecules' (DFT's on its line);
  - along: dM_x/dx and dM_y/dx of every atom (DFT: the Born charges' rows for a field along x and y) pooled, rms error
    over DFT's rms, all atoms, O, H; raw and at the one best scale.  Ours: ours_both.npz's response; neutral latent arms
    the derivative of their latent dipole, the others the published code's Born charges (film_read.py's choice).
  - DFT's Born charges break the acoustic sum rule a little (in-plane ~0.02 e an atom on the films, ~0.005 in bulk); the
    header gives the sum per atom over DFT's rms.  It is not corrected."""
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

FIELD = 0.1
DFT = "results/phaseb_b3/{}/unit_{}.npz"
OUT = "results/fs/read"
K_E = 14.3996454784255                                   # e^2 / (4 pi eps_0), eV A
FOUR_PI_K = 4 * np.pi * K_E
SETS = {   # name: ([(label, DFT set, sample file, key)], predictions, D3 file, slabs)
    "films": ([(f"FILM {f}", f"film{f}_normal", f"data/e4/flex/b3_film{f}.npz", f"f{f}") for f in (1, 2, 3)],
              "results/fs/films", "results/phaseb_b3/film_d3.npz", False),
    "slabs": ([("SLABS", "normal", "data/e4/flex/b3_slabs.npz", "f0")],
              "results/fs/b3slabs", "results/phaseb_b3/slab_d3.npz", True)}


def run_d3(a):
    import flex_data as FD
    groups, _, dest, _ = SETS[a.set]
    out = {}
    for label, _, sample, key in groups:
        s = np.load(os.path.join(REPO, sample), allow_pickle=False)
        r = [FD.d3_inter(p, s["cell"], "zero") for p in s["positions"]]
        out[f"{key}_energy_Ha"], out[f"{key}_forces_Ha_bohr"] = np.array([x[0] for x in r]), np.stack([-x[1] for x in r])
        print(f"{label}: D3(0) intermolecular {np.round(out[f'{key}_energy_Ha'] * 27.211386, 3)} eV", flush=True)
    import dftd3
    np.savez(os.path.join(REPO, dest), **out, meta=np.array(json.dumps(
        {"simple-dftd3": dftd3.__version__, "damping": "zero", "atm": False, "what": "flex_data.d3_inter, periodic"})))
    print(f"written {dest}")


# ------------------------------------------------------------------------------------------------ reading
def rel(e, t):
    return float(np.sqrt(np.mean(np.square(e)) / np.mean(np.square(t))))


def against(X, T, sets=None):
    """{all, O, H[, free OH, bonded OH]}: rms of X - T over T's rms, pooled over units [(n, 3)]; the O-H kinds on their
    H atoms' z components."""
    out = {}
    if sets is not None:
        for name, k in (("free OH", 0), ("bonded OH", 1)):
            f, t = (np.concatenate([x[s[k], 2] for x, s in zip(y, sets)]) for y in (X, T))
            out[name] = rel(f - t, t)
    X, T = np.concatenate(X), np.concatenate(T)
    O = np.arange(len(T)) % 3 == 0
    return {"all": rel(X - T, T), "O": rel(X[O] - T[O], T[O]), "H": rel(X[~O] - T[~O], T[~O]), **out}


def best_scale(X, T):
    s = float(np.sum(np.concatenate(X) * np.concatenate(T)) / np.sum(np.concatenate(X) ** 2))
    return [s * x for x in X], s


def parsed(tag):
    return sorted(int(re.search(r"unit_(\d+)\.npz$", p).group(1))
                  for p in glob.glob(os.path.join(REPO, DFT.format(tag, "*"))))


def truth(tag, sample, key, units, d3, slabs):
    import interface_read as IR
    import phaseb_read as PR
    us = [np.load(os.path.join(REPO, DFT.format(tag, k)), allow_pickle=False) for k in units]
    s = np.load(os.path.join(REPO, sample), allow_pickle=False)
    for k, z in zip(units, us):
        assert np.allclose(z["positions"], s["positions"][k]), f"{tag} unit {k}: positions differ from the sample"
    cell = np.asarray(us[0]["cell"], float)
    chk = [(float(z["fm_energy_eV"]) - float(z["fp_energy_eV"])) / (2 * FIELD) - float(z["f0_dipole_eA"][2])
           for z in us]
    dF = [(z["fp_forces_eV_A"] - z["fm_forces_eV_A"]) / (2 * FIELD) for z in us]
    O = np.arange(len(dF[0])) % 3 == 0
    signs = [(float(x[O, 2].mean()), float(x[~O, 2].mean())) for x in dF]
    assert all(o > 0 > h for o, h in signs), f"{tag}: O and H signs under the field are not A3's"
    return {"cell": cell, "X": [PR.whole(z["positions"], cell) for z in us], "check": chk, "signs": signs,
            "across": [-x for x in dF],
            "alpha": np.array([K_E * float(z["fp_dipole_eA"][2] - z["fm_dipole_eA"][2]) / (2 * FIELD) for z in us]),
            "F": [z["f0_forces_eV_A"] + d3[f"{key}_forces_Ha_bohr"][k] * PR.EV_A_PER_HARTREE_BOHR
                  for k, z in zip(units, us)],
            "E": np.array([float(z["f0_energy_eV"]) + d3[f"{key}_energy_Ha"][k] * PR.EV_PER_HARTREE
                           for k, z in zip(units, us)]),
            "sets": [IR.hydrogens(z["positions"], cell) for z in us] if slabs else None}


def alone_in_vacuum(dP, wide, cell, gap, wide_gap):
    """film_read.alone: a latent dP of the structure by itself in vacuum, linear in 1/V through the two boxes (where
    the dipoles are solved together both boxes were read as if alone, and have the same)."""
    area = cell[0, 0] * cell[1, 1]
    t = cell[2, 2] - gap
    x0, x1 = 1 / (area * (t + gap)), 1 / (area * (t + wide_gap))
    return dP + (wide - dP) * (0.0 - x0) / (x1 - x0)


def no_images(z, key, X, units):
    """(F [(n, 3)], E (units,)) of a latent-charge file at zero field, the periodic images' dipole field taken off
    (interface_read.alone, the permanent dipole taken as the whole latent one)."""
    cell = z[f"{key}_cell"]
    F, E = [np.array(z[f"{key}_F"][k], float) for k in units], np.array(z[f"{key}_E"][units], float)
    if f"{key}_dP" not in z.files or ("isolated" in z.files and bool(z["isolated"])):          # les_sc.isolated
        return F, E
    V, area = abs(np.linalg.det(cell)), cell[0, 0] * cell[1, 1]
    induced = bool(z["les_induced"])
    for i, k in enumerate(units):
        q, u, p = z[f"{key}_q"][k], z[f"{key}_u"][k], X[i].reshape(-1, 3)
        M = float((q - q.mean()) @ p[:, 2] + u[:, 2].sum())
        e, d = FOUR_PI_K / V, np.asarray(z[f"{key}_dP"][k][2], float)
        if not induced:
            E[i] += e * M ** 2 / 2
            F[i] -= e * M * d
            continue
        a = float(z[f"{key}_alpha"][k][2, 2])
        wide_V = area * (cell[2, 2] - float(z[f"{key}_gap"][k]) + float(z["wide_gap"]))
        g = (d - z[f"{key}_wide_dPz"][k]) / (FOUR_PI_K * (1 / V - 1 / wide_V))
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
    import film_read as FR
    import ours_c as OC
    groups, pred, d3p, slabs = SETS[a.set]
    o = np.load(os.path.join(REPO, pred, "ours_both.npz"), allow_pickle=False)
    d3 = np.load(os.path.join(REPO, d3p), allow_pickle=False)
    files = sorted(glob.glob(os.path.join(REPO, pred, "fs_*_stagetwo.npz")))
    what = "slabs (liquid-vapour, 64 molecules)" if slabs else "films of confined water"
    L = [f"B3's {what}: every arm against DFT (revPBE0 + D3(0) at zero field; revPBE0 at +-0.1 V/A)",
         "EXPLORATORY (film_dft.py, 28 Dec 2026): no registration; seed means; "
         + ("the slabs whose DFT is done so far." if slabs else "4 films a thickness, 12 in all."), "",
         "alpha: the polarisability across a molecule, over the same molecules alone (DFT's on the first line).",
         "across: dM_z/dx (the field across, in the vacuum), rms error over DFT's rms: all atoms, O, H"
         + (", and the z part on free and H-bonded O-H's H atoms;" if slabs else ";"),
         "  raw as the model gives it (latent-charge arms: the structure alone in vacuum), and at the one scale that",
         "  best matches DFT (best, the scale beside it).  Ours' response is one calibration, every arm's.  A model",
         "  with latent charges is read with O negative (film_read.charge_sign: the other sign gives the same energy).",
         "zero field: per-atom force error (meV/A, and over DFT's rms), every molecule's net force (kcal/mol/A) and",
         "  torque (kcal/mol), rms; energy: rms error of the structures' energies about their mean, meV a molecule."]
    res = {}
    for label, tag, sample, key in groups:
        units = parsed(tag)
        if not units:
            continue
        D = truth(tag, sample, key, units, d3, slabs)
        n = len(D["F"][0]) // 3
        lone_z = o[f"{key}_own"][units, 2, 2]
        r = {"dft": {"alpha_across": float(np.mean(D["alpha"] / lone_z)), "check_eA": D["check"],
                     "signs_O_H": D["signs"], "alpha_A3": D["alpha"].tolist()}}
        if slabs:
            r["dft"]["units"] = units
            r["dft"]["free_OH"], r["dft"]["bonded_OH"] = (sum(len(s[i]) for s in D["sets"]) for i in (0, 1))
        Zo = [o[f"{key}_Z"][k][2] for k in units]
        al_o = o[f"{key}_alpha"][units, 2, 2]
        r["ours (response)"] = {"alpha_across": float(np.mean(al_o / lone_z)),
                                "alpha_err": float(np.mean(np.abs(al_o / D["alpha"] - 1))),
                                "across_raw": against(Zo, D["across"], D["sets"]),
                                "across_best": against(best_scale(Zo, D["across"])[0], D["across"], D["sets"]),
                                "scale": best_scale(Zo, D["across"])[1], "seeds": 1}
        arms = {}
        for p in files:
            z = np.load(p, allow_pickle=False)
            if f"{key}_F" not in z.files:
                continue
            name, side, arm, seed = arm_of(os.path.basename(p)[:-4])
            x = {}
            if arm in OC.ARMS:
                if side != "both" or f"{key}_E_{arm}" not in o.files:
                    continue
                F = [np.asarray(z[f"{key}_F"][k], float) + np.asarray(o[f"{key}_F_{arm}"][k], float) for k in units]
                E = np.asarray(z[f"{key}_E"][units], float) + np.asarray(o[f"{key}_E_{arm}"][units], float)
            else:
                F, E = no_images(z, key, D["X"], units)
            x.update(zero_errors(F, E, D, n))
            if f"{key}_dP" in z.files:
                vac = [alone_in_vacuum(z[f"{key}_dP"][k][2], z[f"{key}_wide_dPz"][k], z[f"{key}_cell"],
                                       z[f"{key}_gap"][k], float(z["wide_gap"])) for k in units]
                vac = [FR.charge_sign(vac) * v for v in vac]
                sc, s = best_scale(vac, D["across"])
                al = np.asarray(z[f"{key}_alpha"], float)[units, 2, 2] * K_E
                x.update({"alpha_across": float(np.mean(al / lone_z)),
                          "alpha_err": float(np.mean(np.abs(al / D["alpha"] - 1))),
                          "across_raw": against(vac, D["across"], D["sets"]),
                          "across_best": against(sc, D["across"], D["sets"]), "scale": s})
            x["run"] = os.path.basename(p)[:-4]
            arms.setdefault(name, []).append(x)
        for name, rs in sorted(arms.items()):
            r[name] = {**mean_of([{k: v for k, v in x.items() if k != "run"} for x in rs]), "seeds": len(rs),
                       "by_seed": rs}
        res[label.lower().replace(" ", "")] = r
        dft = r["dft"]
        head = (f"{label} ({n} molecules{', units ' + ', '.join(map(str, units)) if slabs else ''}): DFT alpha across "
                f"{dft['alpha_across']:.3f} of the lone molecules' ({', '.join(f'{v:.1f}' for v in dft['alpha_A3'])} "
                f"A^3); DFT's own check {max(abs(c) for c in dft['check_eA']):.4f} e A")
        if slabs:
            head += f"; free O-H {dft['free_OH']}, bonded {dft['bonded_OH']}"
        oh = f"{'free':>6s}{'bond':>6s}" if slabs else ""
        L += ["", head,
              f"{'arm':20s}{'n':>2s}{'alpha':>7s}{'err':>6s} |{'across raw':>11s}{'O':>6s}{'H':>6s}{oh}{'best':>7s}"
              f"{'scale':>7s} |{'F meV/A':>8s}{'rel':>6s}{'net':>7s}{'torque':>7s}{'E meV':>7s}"]
        for name, x in r.items():
            if name == "dft":
                continue
            s = f"{name:20s}{x['seeds']:2d}"
            if "across_raw" in x:
                ar = x["across_raw"]
                s += (f"{x['alpha_across']:7.3f}{x['alpha_err']:6.2f} |{ar['all']:11.3f}{ar['O']:6.3f}{ar['H']:6.3f}"
                      + (f"{ar['free OH']:6.3f}{ar['bonded OH']:6.3f}" if slabs else "")
                      + f"{x['across_best']['all']:7.3f}{x['scale']:7.2f} |")
            else:
                s += f"{'':13s} |{'':37s}{'':12s} |" if slabs else f"{'':13s} |{'':37s} |"
            if "force_meV_A" in x:
                s += (f"{x['force_meV_A']:8.0f}{x['force_rel']:6.3f}{x['net_kcal_A']:7.2f}{x['torque_kcal']:7.2f}"
                      f"{x['energy_meV_mol']:7.2f}")
            L.append(s)
    out = os.path.join(REPO, OUT)
    os.makedirs(out, exist_ok=True)
    name = "slabs_dft" if slabs else "films_dft"
    open(os.path.join(out, f"{name}.txt"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(out, f"{name}.json"), "w"), indent=1)
    print("\n".join(L))


# ------------------------------------------------------------------------------------------------ in-plane
def inplane_tag(tag):
    return tag.replace("normal", "inplane")


def truth_inplane(tag, sample, units):
    us = [np.load(os.path.join(REPO, DFT.format(tag, k)), allow_pickle=False) for k in units]
    s = np.load(os.path.join(REPO, sample), allow_pickle=False)
    for k, z in zip(units, us):
        assert np.allclose(z["positions"], s["positions"][k]), f"{tag} unit {k}: positions differ from the sample"
    V = np.array([abs(np.linalg.det(np.asarray(z["cell"], float))) for z in us])
    chi = np.array([(z["eps_inf"][0, 0] + z["eps_inf"][1, 1]) / 2 - 1 for z in us])
    along = [np.asarray(z["born"], float)[:, ax, :] for ax in (0, 1) for z in us]    # rows: x for every unit, then y
    asr = rel(np.stack([x.mean(0) for x in along]), np.concatenate(along))
    ground = []          # the ground state's SCF steps and last |dE| (eV): parse's EDIFF test passes on the response loops
    for k in units:      # alone, so a ground state stopped at NELM (150) is shown here
        p = os.path.join(REPO, "results/phaseb_b3/vasp", tag, f"unit_{k}", "OSZICAR.eps")
        dav = [ln.split() for ln in open(p)] if os.path.exists(p) else []
        dav = [x for x in dav if x and x[0] == "DAV:"]
        ground.append((len(dav), abs(float(dav[-1][3])) if dav else float("nan")))
    return {"V": V, "chi": chi, "alpha": chi * V / (4 * np.pi), "along": along, "asr": asr, "ground": ground,
            "eps": [np.asarray(z["eps_inf"], float).tolist() for z in us]}


def run_inplane(a):
    import film_read as FR
    import ours_c as OC
    groups, pred, _, slabs = SETS[a.set]
    o = np.load(os.path.join(REPO, pred, "ours_both.npz"), allow_pickle=False)
    files = sorted(glob.glob(os.path.join(REPO, pred, "fs_*_stagetwo.npz")))
    dest = os.path.join(REPO, OUT, ("slabs" if slabs else "films") + "_inplane_dft")
    was = json.load(open(dest + ".json")) if os.path.exists(dest + ".json") else {}
    what = "slabs (liquid-vapour, 64 molecules)" if slabs else "films of confined water"
    L = [f"B3's {what} along the surface: every arm with a field route against DFT (revPBE0, LCALCEPS, 3D box)",
         "EXPLORATORY (film_dft.py inplane, 28 Dec 2026): no registration; seed means; the units parsed so far.", "",
         "chi: (eps_xx + eps_yy)/2 - 1 of the cell (models: 4 pi alpha_par / V); err: mean |chi_m/chi_t - 1|.",
         "alpha: alpha_par over the same molecules alone (DFT's on the first line).",
         "along: dM_x/dx, dM_y/dx of every atom (DFT: the Born charges' x and y rows), rms error over DFT's rms: all, O,",
         "  H; raw as the model gives it, and at the one scale that best matches DFT (best, the scale beside it).  A",
         "  model with latent charges is read with O negative (film_read.charge_sign: the energy is the same)."]
    res = {}
    for label, tag, sample, key in groups:
        tag = inplane_tag(tag)
        units = parsed(tag)
        if not units:
            continue
        D = truth_inplane(tag, sample, units)
        old = was.get(label.lower().replace(" ", ""), {}).get("dft", {})
        if not any(s for s, _ in D["ground"]) and old.get("units") == units:    # VASP's files are on Niflheim only
            D["ground"] = [tuple(x) for x in old["ground_steps_dE"]]
        n = len(D["along"][0]) // 3
        own = o[f"{key}_own"][units]
        lone = (own[:, 0, 0] + own[:, 1, 1]) / 2

        def reading(al, along):
            al = np.asarray(al, float)
            chi = 4 * np.pi * (al[:, 0, 0] + al[:, 1, 1]) / 2 / D["V"]
            sc, s = best_scale(along, D["along"])
            return {"chi": float(np.mean(chi)), "chi_err": float(np.mean(np.abs(chi / D["chi"] - 1))),
                    "alpha_along": float(np.mean((al[:, 0, 0] + al[:, 1, 1]) / 2 / lone)),
                    "along_raw": against(along, D["along"]), "along_best": against(sc, D["along"]), "scale": s}

        r = {"dft": {"units": units, "chi": float(np.mean(D["chi"])), "chi_units": D["chi"].tolist(),
                     "alpha_along": float(np.mean(D["alpha"] / lone)), "asr_rel": D["asr"], "eps_inf": D["eps"],
                     "ground_steps_dE": D["ground"]}}
        Zo = o[f"{key}_Z"]
        r["ours (response)"] = {**reading(o[f"{key}_alpha"][units], [Zo[k][ax] for ax in (0, 1) for k in units]),
                                "seeds": 1}
        arms = {}
        for p in files:
            z = np.load(p, allow_pickle=False)
            if f"{key}_dP" not in z.files:
                continue
            name, side, arm, seed = arm_of(os.path.basename(p)[:-4])
            if arm in OC.ARMS:
                continue
            neutral = str(z["les_neutral"]) not in ("none", "")
            along = ([z[f"{key}_dP"][k][ax] for ax in (0, 1) for k in units] if neutral
                     else [z[f"{key}_Z"][k][:, ax, :] for ax in (0, 1) for k in units])
            g = FR.charge_sign([z[f"{key}_dP"][k][2] for k in units])
            along = [g * v for v in along]
            x = reading(z[f"{key}_alpha"][units] * K_E, along)
            arms.setdefault(name, []).append({**x, "run": os.path.basename(p)[:-4], "neutral": neutral})
        for name, rs in sorted(arms.items()):
            r[name] = {**mean_of([{k: v for k, v in x.items() if k not in ("run", "neutral")} for x in rs]),
                       "seeds": len(rs), "neutral": rs[0]["neutral"], "by_seed": rs}
        res[label.lower().replace(" ", "")] = r
        dft = r["dft"]
        L += ["", f"{label} ({n} molecules, units {', '.join(map(str, units))}): DFT chi {dft['chi']:.4f} "
                  f"({', '.join(f'{c:.4f}' for c in dft['chi_units'])}), alpha along {dft['alpha_along']:.3f} of the "
                  f"lone molecules'; sum rule broken by {dft['asr_rel']:.3f} of DFT's rms; ground state "
                  + ", ".join(f"{s} steps |dE| {e:.1e} eV" for s, e in dft["ground_steps_dE"]) + " (NELM 150)",
              f"{'arm':20s}{'n':>2s}{'chi':>8s}{'err':>6s}{'alpha':>7s} |{'along raw':>10s}{'O':>6s}{'H':>6s}"
              f"{'best':>7s}{'scale':>7s}"]
        for name, x in r.items():
            if name == "dft":
                continue
            ar = x["along_raw"]
            L.append(f"{name:20s}{x['seeds']:2d}{x['chi']:8.4f}{x['chi_err']:6.3f}{x['alpha_along']:7.3f} |"
                     f"{ar['all']:10.3f}{ar['O']:6.3f}{ar['H']:6.3f}{x['along_best']['all']:7.3f}{x['scale']:7.2f}")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    open(dest + ".txt", "w").write("\n".join(L) + "\n")
    json.dump(res, open(dest + ".json", "w"), indent=1)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("d3", "read", "inplane"))
    ap.add_argument("--set", choices=tuple(SETS), default="films")
    a = ap.parse_args()
    {"d3": run_d3, "read": run_read, "inplane": run_inplane}[a.cmd](a)


if __name__ == "__main__":
    main()
