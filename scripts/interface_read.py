#!/usr/bin/env python
"""interface_read.py -- the arms trained on corrected cell energies, read on B2a's structures and on A3's slabs under a
field (26 Dec 2026; notes/interface-comparison.md).  Login node, env ec:

    python scripts/interface_read.py rerun      # results/e4_a3/t4_all/*.npz, once run_t4_all.sh has finished
    python scripts/interface_read.py b2a        # results/fs/read/b2a.txt
    python scripts/interface_read.py slabs      # results/fs/read/slabs.txt, slabs.json: the comparison and its rule
    python scripts/interface_read.py control    # results/fs/read/control.txt, control.json: section 7, neutral uiu
                                                # trained on our response labels, and its rule; after slabs
    python scripts/interface_read.py zero       # results/fs/read/zero.txt, zero.json: the slabs with no field applied

THE SLABS' TRUTH.  dM_z/dx of every atom (e): minus VASP's force difference per unit EFIELD (0 and 0.1 V/A; its EFIELD
> 0 pushes O along +z).  A slab is read only if DFT passes its own check: the mean dipole from the energies at the two
fields agrees with the printed one to CHECK_EA.
OURS.  ours_c.py's calibration on clusters and bulk cells, the field in the vacuum applied to the slab, nothing else
given. A LATENT-CHARGE MODEL is read twice from the derivative dP of a slab's latent dipole along z (slab_read.py):
  - recipe: its authors' force under a field, sqrt(eps_e) dP E, with E the field inside the slab handed to it, E_0 /
    eps_inf, dP the slab's own with no other field left inside, and eps_e = eps_inf / (1 + chi of its latent
    polarisabilities in the bulk cells); eps_inf VASP's (EPS_INF, the rigid training cells');
  - best scale: dP as it comes in the slab's box times the one number that serves it best against the truth itself: more
    than any recipe with one scalar can give.
THE CONTROL's latent quantities are physical ones (eps_e = 1): no scale, no sign to choose, no eps_inf given.  A slab is
read with the field inside handed to it, dP / (1 + its own chi); and with the field in the vacuum alone, as ours: dP of
the slab by itself in vacuum, its induced dipoles' one step the only screening.  Its Born charges are the exact
derivative's (resp_read.py), the quantity it was trained on.
AT ZERO FIELD (zero): every molecule's net force and torque on slabs 0-7 and in the bulk cells they were cut from, the
error of the field inside the slabs, and the energy of making the surfaces, each slab by itself in vacuum (alone).
NEUTRAL UIU WITH ITS DIPOLES SOLVED TOGETHER (TOGETHER; baselines/mace/les_sc.py; the note's section 14) takes eps_e =
1 like the control.  Its slabs were read by themselves in vacuum already, so its answer to a field is slab_dP as it is,
with the field in the vacuum and nothing else given, as ours."""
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
RULE_ARMS = tuple(f"fs_{s}_{x}" for s in ("both", "bulk") for x in ("uiu", "uiun", "uiu45"))      # and its arms
CONTROL = "uiunr"                                        # its arms: uiunr<the response labels' weight>
TOGETHER = "uiunsc"                                      # neutral uiu, its induced dipoles solved together
TRANSFER = "results/transfer"
K_MONOMER, K_EXX = 8000.0, 27.3                          # fix_cell_energies.py's
FOUR_PI_K = 4 * np.pi * 14.3996454784255                 # 4 pi e^2 / (4 pi eps_0), eV A
MJ_M2 = 16021.766                                        # eV/A^2 in mJ/m^2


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


def no_field_inside(dP, wide_dP, area, t, gap, wide, at=None):
    """a slab's latent dipole's derivative at the box V = area t, where a moved charge leaves no field inside: linear in
    1/V through the two boxes.  at: another 1/V; 0, the slab alone in vacuum."""
    x = [1 / (area * (t + g)) for g in (gap, wide)]
    return dP + (wide_dP - dP) * ((1 / (area * t) if at is None else at) - x[0]) / (x[1] - x[0])


def charge_sign(dM):
    """+1 or -1: what makes O negative in a model whose dM_z/dx is dM [(n, 3)] by slab or film.  The energy does not
    change when all latent charges change sign, so a training picks either; seed 0 of two arms picked the other one."""
    return -1.0 if np.mean([d[::3, 2].mean() for d in dM]) > 0 else 1.0


def isolated(z):
    """whether a file's slabs are by themselves in vacuum already (les_sc.isolated), not in the box they were read in"""
    return "isolated" in z.files and bool(z["isolated"])


def two_boxes(z, units):
    """[(slab_dP, wide_dP, area, t, gap, wide gap)] of the slabs in a slab_read.py file, and the chi of its latent
    polarisabilities in the bulk cells."""
    al = np.trace(np.asarray(z["bulk_alpha"], float), axis1=1, axis2=2).mean() / 3
    t = float(z["bulk_volume"]) ** (1 / 3)                                                # the bulk box, cut along z
    ix = [int(np.flatnonzero(z["unit"] == u)[0]) for u in units]
    return ([(np.asarray(z["slab_dP"][i], float), np.asarray(z["wide_dP"][u], float), t * t, t, float(z["gap"][i]),
              float(z["wide_gap"])) for u, i in zip(units, ix)], al / float(z["bulk_volume"]) / PR.EPS0_E_V_A)


def control_readings(z, units):
    """{inside, vacuum}: [(n, 3)] dM_z/dx by slab of the control's slab_read.py file."""
    x, chi = two_boxes(z, units)
    return {"inside": [no_field_inside(*b) / (1 + chi) for b in x], "vacuum": [no_field_inside(*b, 0.0) for b in x]}


def together_readings(z, units):
    """{vacuum: [(n, 3)]} dM_z/dx by slab of TOGETHER's slab_read.py file, O negative."""
    if not isolated(z):
        raise SystemExit("a slab file of dipoles solved together that was read with the slab's periodic images")
    d = [np.asarray(z["slab_dP"][int(np.flatnonzero(z["unit"] == u)[0])], float) for u in units]
    return {"vacuum": [charge_sign(d) * x for x in d]}


def latent_readings(z, units, T):
    """({recipe, best scale}: [(n, 3)] dM_z/dx by slab, the scale) of a latent-charge model's slab_read.py file."""
    x, chi = two_boxes(z, units)
    eps_e = EPS_INF / (1 + chi)
    raw, own = [b[0] for b in x], [no_field_inside(*b) for b in x]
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
    res = {"check": chk, "units": units, "ours": {}, "arms": {}, "control": {}, "together": {}}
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
        if CONTROL in name or TOGETHER in name:
            F = control_readings(z, units) if CONTROL in name else together_readings(z, units)
            more = {"chi": two_boxes(z, units)[1]}
        else:
            F, sc, eps_e = latent_readings(z, units, T)
            more = {"scale": sc, "eps_e": eps_e}
        by.setdefault(re.sub(r"_s\d+$", "", name), []).append(
            {**{k: errors(v, T, sets) for k, v in F.items()}, **more, "run": name})
    for arm, r in by.items():
        kinds = [k for k in r[0] if isinstance(r[0][k], dict)]
        m = {k: {q: float(np.mean([x[k][q] for x in r])) for q in r[0][k]} for k in kinds}
        res["control" if CONTROL in arm else "together" if TOGETHER in arm else "arms"][arm] = {**m, "seeds": r}
        for k in kinds:
            line(f"{arm} ({len(r)}), {k}", m[k])
    of = {k: v for k, v in res["arms"].items() if k in RULE_ARMS}
    if "both" in res["ours"] and of:
        res["rule"] = judge(res["ours"]["both"], of)
        L += ["", f"the rule's arms so far: {', '.join(of)}",
              f"ours over the best arm: {res['rule']['over_recipe']:.2f} by its recipe, "
                  f"{res['rule']['over_best_scale']:.2f} at its best scale: {res['rule']['outcome']}"]
    write("slabs", L, res)


# ------------------------------------------------------------------------------------------------ at zero field
def alone(z, V, pos, wide_V):
    """(F (U, n, 3) eV/A, E (U,) eV) of the first U slabs of a slab_read.py file, each by itself in vacuum.  In a box
    of volume V = 1/x a slab with the dipole M along z also feels its images' field, 4 pi k x M.  For latent charges
    alone that is the usual dipole term, E + 2 pi k x M^2.  Induced dipoles that answer once feel it too, but not each
    other's: with M_V the latent dipole in the box, M_p its permanent part and a the latent polarisability along z,
        M_V = M(alone) + 4 pi k x a M_p,    E(alone) - E_V = 2 pi k x M_p (2 M_V - M_p) - a (4 pi k x M_p)^2 / 2,
    and two boxes (slab_dP's and wide_dP's) give M_p and its derivative, a's own change with the positions left out.
    pos: the U slabs' positions, wide_V their volumes in the wide box."""
    F, E = (np.array(z[k][:len(pos)], float) for k in ("slab_F", "slab_E"))
    if "slab_dP" not in z.files or isolated(z):
        return F, E                                          # no long-range part to correct, or in vacuum already
    M = lambda q, u, p: float((q - q.mean()) @ p[:, 2] + u[:, 2].sum())                # noqa: E731
    for i in range(len(pos)):
        e, d = FOUR_PI_K / V[i], np.asarray(z["slab_dP"][i], float)
        MV = M(z["slab_q"][i], z["slab_u"][i], pos[i])
        if not bool(z["les_induced"]):
            E[i] += e * MV ** 2 / 2
            F[i] -= e * MV * d
            continue
        a, two = float(z["slab_alpha"][i][2, 2]), FOUR_PI_K * (1 / V[i] - 1 / wide_V[i])
        Mp = (MV - M(z["wide_q"][i], z["wide_u"][i], pos[i])) / two / a
        g = (d - z["wide_dP"][i]) / two                                  # the derivative of a M_p
        E[i] += e * Mp * (2 * MV - Mp) / 2 - a * (e * Mp) ** 2 / 2
        F[i] -= e * ((MV - Mp) * g / a + Mp * d) - e ** 2 * Mp * g
    return F, E


def bodies(F, X):
    """(every molecule's net force (n, 3), its torque about its centre of mass (n, 3))."""
    F = np.asarray(F, float).reshape(-1, 3, 3)
    r = X - (PR.MASS[None, :, None] * X).sum(1, keepdims=True) / PR.MASS.sum()
    return F.sum(1), np.cross(r, F).sum(1)


def slabs_truth():
    """slabs 0-7 and the ten bulk cells, at zero field, eV and A: DFT with D3's two-body term, the energies' finite-size
    exchange taken out as in the training labels (truths)."""
    s, b = np.load(OC.SLABS, allow_pickle=False), np.load(OC.BULK64, allow_pickle=False)
    ix = [int(np.flatnonzero(b["frame"] == k)[0]) for k in range(10)]
    V, Vb = np.array([abs(np.linalg.det(c)) for c in s["cell"][:8]]), abs(np.linalg.det(b["cell"]))
    n, H, FH = s["positions"].shape[1] // 3, PR.EV_PER_HARTREE, PR.EV_A_PER_HARTREE_BOHR
    exx = lambda v: n * K_EXX * (1 / v - 1 / K_MONOMER)                                # noqa: E731
    return {"pos": np.asarray(s["positions"][:8], float), "V": V, "Lz": s["cell"][:8, 2, 2], "gap": s["gap"][:8],
            "X": [PR.whole(p, c) for p, c in zip(s["positions"][:8], s["cell"])], "frame": s["frame"][:8],
            "bulk_X": [PR.whole(b["positions"][i], b["cell"]) for i in ix], "volume": Vb,
            "area": float(s["cell"][0, 0, 0] * s["cell"][0, 1, 1]),
            "F": (s["forces_f0"] + s["d3zero_forces"])[:8] * FH, "bulk_F": (b["forces"] + b["d3zero_forces"])[ix] * FH,
            "E": (s["energy_f0"] + s["d3zero_energy"])[:8] * H + exx(V),
            "bulk_E": (b["energy"] + b["d3zero_energy"])[ix] * H + exx(Vb),
            "M": np.array([float(unit(u)["f0_dipole_eA"][2]) for u in range(8)]),
            "dM": np.stack([-(unit(u)["f1_forces_eV_A"] - unit(u)["f0_forces_eV_A"]) / FIELD for u in range(8)])}


def zero_reading(name, z, D):
    """a run's slab_read.py file against slabs_truth's D: rms errors of the net force (kcal/mol/A) and the torque
    (kcal/mol), the error of the field inside over 4 pi M / (A t), read off the torques' errors along DFT's response to
    a field, and the energy of making the two surfaces less DFT's, mJ/m^2."""
    F, E = alone(z, D["V"], D["pos"], D["V"] / D["Lz"] * (D["Lz"] - D["gap"] + float(z["wide_gap"]))
                 if "wide_gap" in z.files else None)
    BF, BE = np.asarray(z["bulk_F"], float), np.asarray(z["bulk_E"], float)
    side, arm = (name.split("_") + ["", ""])[1:3]
    if arm in OC.ARMS:
        l = np.load(os.path.join(OC.lr_dir(side, arm), "slabs.npz"), allow_pickle=False)
        F, E = F + l["slab_F"][:8] * PR.EV_A_PER_HARTREE_BOHR, E + l["slab_E"][:8] * PR.EV_PER_HARTREE
        BF, BE = BF + l["bulk_F"] * PR.EV_A_PER_HARTREE_BOHR, BE + l["bulk_E"] * PR.EV_PER_HARTREE
    d, r = ([bodies(f, x) for f, x in zip(y, D["X"])] for y in (F - D["F"], D["dM"]))
    b = [bodies(f, x) for f, x in zip(BF - D["bulk_F"], D["bulk_X"])]
    rms = lambda x: float(np.sqrt(np.mean(np.concatenate(x) ** 2))) * PR.KCAL_PER_EV   # noqa: E731
    e = np.array([np.sum(x[1] * y[1]) / np.sum(y[1] ** 2) for x, y in zip(d, r)])      # V/A along z
    f = FOUR_PI_K * D["M"] / D["volume"]                                               # the bulk box is A x t
    g = (E - BE[D["frame"]]) - (D["E"] - D["bulk_E"][D["frame"]])
    g = g / (2 * D["area"]) * MJ_M2
    return {"net": rms([x[0] for x in d]), "torque": rms([x[1] for x in d]), "bulk_net": rms([x[0] for x in b]),
            "bulk_torque": rms([x[1] for x in b]), "field": float(np.sum(e * f) / np.sum(f ** 2)),
            "surface": float(g.mean()), "surface_by_slab": g.tolist()}


def run_zero(a):
    D, by = slabs_truth(), {}
    for f in sorted(glob.glob(os.path.join(a.slab_dir, "*.npz"))):
        name = os.path.basename(f)[:-len("_stagetwo.npz")]
        by.setdefault(re.sub(r"_s\d+$", "", name), []).append(
            {"run": name, **zero_reading(name, np.load(f, allow_pickle=False), D)})
    g = (D["E"] - D["bulk_E"][D["frame"]]) / (2 * D["area"]) * MJ_M2
    keys = ("net", "bulk_net", "torque", "bulk_torque", "field", "surface")
    res = {k: {**{q: float(np.mean([x[q] for x in v])) for q in keys}, "seeds": v} for k, v in by.items()}
    L = ["A3's slabs 0-7 with no field applied (notes/interface-comparison.md): errors against DFT, means of the seeds",
         "net force kcal/mol/A and torque kcal/mol a molecule, on the slabs and in the bulk cells they were cut from;",
         "the field inside in units of 4 pi M / (A t); the energy of making the surfaces, mJ/m^2 "
         f"(DFT's own {g.min():.0f} to {g.max():.0f})", "",
         f"{'':22s}{'n':>2s}{'net':>8s}{'bulk':>7s}{'torque':>9s}{'bulk':>7s}{'field':>9s}{'surface':>10s}   by seed"]
    for k, m in res.items():
        L.append(f"{k:22s}{len(m['seeds']):2d}{m['net']:8.3f}{m['bulk_net']:7.3f}{m['torque']:9.3f}"
                 f"{m['bulk_torque']:7.3f}{m['field']:+9.3f}{m['surface']:+10.1f}   "
                 + ", ".join(f"{x['surface']:+.1f}" for x in m["seeds"]))
    write("zero", L, {"dft_surface": g.tolist(), "arms": res})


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
ARM = {"uiu": "maceles_uiu_r6", "uiun": "maceles_uiun_r6", "uiunf": "maceles_uiun_r6", "uiu45": "maceles_uiu_r45",
       "mace": "mace", "maceles": "maceles"}


def truths():
    """{both, one}: B2a's truth with the cells' energies corrected, on VASP's own monomer (the clusters-and-bulk file
    keeps it) and on PySCF's (transfer.common_truth)."""
    T, cells = PR.load_truth(), PR.test_cells()
    V, n = abs(np.linalg.det(cells["cell"])), cells["positions"].shape[1] // 3
    up = n * K_EXX * (1 / V - 1 / K_MONOMER) / PR.EV_PER_HARTREE
    c = np.load(os.path.join("results/transfer", "truth_cells.npz"))
    return {"both": {**T, "cell_E": T["cell_E"] + up}, "one": {**T, "cell_E": c["cell_E"] + up, "cell_F": c["cell_F"]}}


def resp_file(name):
    """a neutral model's resp_read.py file, None if it is not there."""
    p = os.path.join(OC.OUT, "resp", f"{name}_stagetwo.npz")
    return np.load(p, allow_pickle=False) if os.path.exists(p) else None


def field_forces(Z):
    """phaseb_read's dF (cells, 3, 3n, 3) eV/A of Born charges (cells, 3n, 3, 3), the polarisation's index first."""
    return PR.FIELD_V_A * np.transpose(np.asarray(Z, float), (0, 2, 1, 3))


def quantities(name, z, T, exact=False):
    """a MACE arm's phaseb_read.py file in the tests' units.  The control's and TOGETHER's latent quantities are
    physical ones and their Born charges resp_read.py's; exact: a neutral arm's too, scaled by its recipe."""
    side, arm, _ = name.removeprefix("fs_").split("_")
    control, t = arm.startswith((CONTROL, TOGETHER)), T["both" if side == "both" else "one"]
    q, x = PR.mace_quantities(z, ARM["uiun" if control else arm], t), resp_file(name) if control or exact else None
    if control:
        q = {k: v for k, v in q.items() if k not in ("dF", "eps_e")}
        chi = np.trace(z["les_alpha_cell"], axis1=1, axis2=2) / 3 / float(z["cell_volume"]) / PR.EPS0_E_V_A
        q["eps"] = (1 + chi)[:, None, None] * np.eye(3)
        if x is not None:
            Z = np.asarray(x["exact_Z"], float)
            Z = -Z if np.trace(Z[:, 0::3], axis1=-2, axis2=-1).mean() > 0 else Z       # O negative (charge_sign)
            q["dF"], q["dF_field"] = field_forces(Z), PR.FIELD_V_A
    elif exact:
        q["dF"] = field_forces(PR.les_born({**{k: z[k] for k in z.files}, "les_Z": x["exact_Z"]}, t["eps_train"])[0])
    return q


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
        if arm in OC.ARMS:
            q = TR.quantities(z, "ours", t, PR.ours_quantities(OC.lr_dir(side, arm)))
        else:
            q = quantities(f"fs_{side}_{arm}_{seed}", z, T)
        r = PR.read_arm(q, t, items, cells)
        r.setdefault("T5", {k: {"rel": float("nan")} for k in ("T5a", "T5b")})
        c, b = [r["T8"][s] for s in ("test_6", "test_16", "test_32")], r["T3b"]
        t2 = [100 * x["mean_signed"] for x in r["T2"]["by_size"].values()]
        L.append(f"{side + ' ' + arm + ' ' + seed:24s}{row(r['T1']['rel'], '.3f'):>19s}{row(t2, '+.0f', '%'):>20s}"
                 f"{r['T5']['T5a']['rel']:7.3f}{r['T5']['T5b']['rel']:7.3f} |{b['energy_mean_per_mol']:+14.3f}"
                 f"{b['atomic_force_rmse']:7.3f} |{row([x['energy_mean_per_mol'] for x in c], '+.3f'):>26s}"
                 f"{row([x['atomic_force_rmse'] for x in c], '.3f'):>19s}")
    write("b2a", L)


# ------------------------------------------------------------------------------------------------ the control
def judge_control(verdicts, slab, ours):
    """section 7's rule on the control's seed mean: its verdicts on B2a's tests, and its slab error with the field
    inside handed to it against ours."""
    r = slab / ours
    if verdicts.get("T2") != "pass" or verdicts.get("T5b") != "pass" or r > LOSS:
        return "physics"
    return "labels" if r < WIN else "shape only"


def run_control(a):
    T, items, cells = truths(), PR.test_items(), PR.test_cells()
    L, res = ["The control: neutral uiu given our response labels (notes/interface-comparison.md section 7)", ""], {}

    def arm_files(pattern):                                    # the clusters-only trainings are transfer.py's
        return sorted(os.path.basename(f)[:-len("_stagetwo.npz")] for d in (OC.OUT, TRANSFER)
                      for f in glob.glob(os.path.join(d, "mace", f"{pattern}_stagetwo.npz")))

    def reading(name, exact=False):
        d = OC.OUT if name.startswith("fs_") else TRANSFER
        z = np.load(os.path.join(d, "mace", f"{name}_stagetwo.npz"), allow_pickle=False)
        return PR.read_arm(quantities(name, z, T, exact), T["both" if "_both_" in name else "one"], items, cells)
    L.append(f"{'the response labels held out':30s}{'loss':>8s}{'dipole':>8s}{'alpha':>8s}{'Z':>8s}{'chi':>8s}"
             f"{'validation forces, kcal/mol/A':>31s}")
    for name in arm_files("fs_both_uiun*"):
        x = resp_file(name)
        if x is not None and "held_loss" in x.files:
            res.setdefault("held", {})[name] = h = {k: float(x[f"held_{k}"]) for k in ("loss", "dipole", "alpha", "Z",
                                                                                      "chi")}
            h["valid_F"] = float(x["valid_F"]) * PR.KCAL_PER_EV
            L.append(f"{name:30s}{h['loss']:8.4f}{h['dipole']:8.3f}{h['alpha']:8.4f}{h['Z']:8.3f}{h['chi']:+8.3f}"
                     f"{h['valid_F']:31.3f}")
    L += ["", f"{'neutral uiu in the bulk':30s}{'T5a, T5b: published formula':>28s}{'exact derivative':>20s}"]
    for name in arm_files("fs_*_uiun_s?") + arm_files("clusters_uiun_s?"):
        if resp_file(name) is not None:
            p, e = ([reading(name, x)["T5"][k]["rel"] for k in ("T5a", "T5b")] for x in (False, True))
            res.setdefault("neutral", {})[name] = {"published": p, "exact": e}
            L.append(f"{name:30s}{p[0]:21.3f}{p[1]:7.3f}{e[0]:13.3f}{e[1]:7.3f}")
    d = {n: resp_file(n) for n in arm_files("fs_both_uiu*")}
    p = os.path.join(OC.OUT, "lr", "both", "drops.npz")
    if os.path.exists(p):
        o = np.load(p)
        iso = lambda x, ref: np.trace(x, axis1=1, axis2=2) / np.trace(ref, axis1=1, axis2=2)             # noqa: E731
        sizes = np.unique(o["n"])
        res["drops"] = {"n": sizes.tolist()}
        for name, al in [("ours", o["alpha"])] + [(k, x["drop_alpha"]) for k, x in d.items() if x is not None]:
            res["drops"][name] = [float(iso(al, o["own"])[o["n"] == n].mean()) for n in sizes]
        L += ["", f"{'drops: alpha over the lone':30s}" + "".join(f"{n:>8d}" for n in sizes) + "   molecules"]
        L += [f"{k:30s}" + "".join(f"{x:8.3f}" for x in v) for k, v in res["drops"].items() if k != "n"]
    kept = os.path.join(OC.OUT, "resp", "kept.json")
    if os.path.exists(kept):
        w = json.load(open(kept))["weight"]
        names = [n for n in arm_files(f"fs_both_{CONTROL}{w}_s?") if resp_file(n) is not None]
        r = PR.mean_tree([reading(n) for n in names])
        v = {k: x for k, x in PR.judge(r, "control").items() if k != "T0"}
        res.update(weight=w, runs=names, verdicts=v, tests={k: PR.scalar(r, k) for k in v})
        L += ["", f"weight {w}, seeds {len(names)}: "
                  + ", ".join(f"{k} {res['tests'][k]:.3f} {x}" for k, x in v.items())]
        p = os.path.join(OUT, "slabs.json")
        s = json.load(open(p)) if os.path.exists(p) else {}
        c, o = s.get("control", {}).get(f"fs_both_{CONTROL}{w}"), s.get("ours", {}).get("both")
        if c and o:
            res["slabs"] = {"inside": c["inside"]["all"], "vacuum": c["vacuum"]["all"], "ours": o["all"]}
            res["outcome"] = judge_control(v, c["inside"]["all"], o["all"])
            L.append(f"slabs: {c['inside']['all']:.3f} with the field inside handed to it, {c['vacuum']['all']:.3f} "
                     f"with the field in the vacuum alone; ours {o['all']:.3f}")
            L += ["", f"outcome: {res['outcome']}"]
    write("control", L, res)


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
    for name in ("slabs", "zero"):
        sub.add_parser(name).add_argument("--slab_dir", default=os.path.join(OC.OUT, "slabs"))
    sub.add_parser("control")
    a = ap.parse_args()
    {"rerun": run_rerun, "b2a": run_b2a, "slabs": run_slabs, "control": run_control, "zero": run_zero}[a.cmd](a)


if __name__ == "__main__":
    main()
