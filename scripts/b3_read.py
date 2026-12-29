#!/usr/bin/env python
"""b3_read.py -- the blind test's scores: our arm and its rivals on water surfaces and films of confined water that none
of them was trained on, against revPBE0-D3(0) (28 Dec 2026; notes/phaseb-b3-registration.md, sections 4-6).  Login node,
env ec:

    python scripts/b3_read.py check                # DFT's own check of every labelled unit, before any model is read
    python scripts/b3_read.py read --ours oursd    # results/phaseb_b3/read.txt, read.json: the scores and the rule
    python scripts/b3_read.py now --ours oursd     # the same from film_read.py's files, on the units DFT has done,
                                                   # now_oursd.txt, now_oursd.json; with --zero maceles the energies
                                                   # and zero-field forces of MACE-LES's runs and our response
    python scripts/b3_read.py rehearse --ours oursc   # the same on Phase A's slabs, read before: rehearsal_oursc.txt

SETS.  slab: the fresh slabs.  film1, film2, film3: one, two and three layers.  "films" is their mean.
READINGS, all errors against DFT, over the units that pass its own check:
  across   every atom's force per unit field across the surface, dM_z / dx: rms error over DFT's rms;
  along    the same for a field along the surface, dM_x / dx and dM_y / dx;
  surface  the energy of making a unit's two surfaces out of the liquid: its energy a molecule less the mean over B2a's
           test cells, per area, mJ/m^2: rms error;
  net      every molecule's net force at zero field, kcal/mol/A: rms error;
  torque   and its torque about the centre of mass, kcal/mol: rms error.
HOW AN ARM ANSWERS A FIELD.  Ours gets the field in the vacuum and nothing else.  A latent-charge model gets its
authors' recipe, sqrt(eps_e) Z E with eps_e = eps_inf / (1 + its own chi in the liquid), and the field E inside handed
to it: the vacuum's over eps_inf across, the applied one along; eps_inf is VASP's of the training cells.  Beside it,
"best scale": its latent answer as it comes in the unit's box times the one number that fits DFT's best; and "vacuum":
its latent answer alone in vacuum, as it comes.  MACE has no answer: error 1.
The control (neutral uiu trained on our response labels) takes eps_e = 1 and is read with the field inside handed
to it, over its own 1 + chi, and with the vacuum's alone.  Neutral uiu with its induced dipoles solved together
(baselines/mace/les_sc.py, an ablation) takes eps_e = 1 too and gets the field in the vacuum and nothing else, as ours.
THE RULE takes the rivals one by one.  On a reading ours is better than a rival if its error is at most 0.8 of the
rival's, worse if at least 1.25, and level between, the errors being means of the seeds.  A difference that the choice
of units could have made is level.  compare() and outcome() say it exactly.  The control and the ablation are compared
too, and do not count: nobody has published such a model."""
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
import interface_read as IR                                                            # noqa: E402
import ours_c as OC                                                                    # noqa: E402
import phaseb_interface as B3                                                          # noqa: E402
import phaseb_read as PR                                                               # noqa: E402

RIVALS = tuple(f"fs_both_{x}" for x in ("uiu", "uiun", "uiu45", "maceles", "mace"))
READINGS = ("across", "along", "surface", "net", "torque")
BETTER, WORSE, DRAWS, SEED = 0.8, 1.25, 4000, 20261228
CHECK_M, CHECK_ALPHA = 0.002, 0.005                      # e A; relative


class View(dict):
    """a set's quantities under slab_read.py's names, as interface_read.alone reads them."""
    @property
    def files(self):
        return list(self)


# ------------------------------------------------------------------------------------------------------ the truth
def label_check(z):
    """{M, alpha: from the energies at +E, 0 and -E less the printed dipoles', e A and relative; sign: whether O moves
    along +z and H along -z at EFIELD > 0; ok} of a normal unit."""
    e = {s: float(z[f"{s}_energy_eV"]) for s in ("f0", "fp", "fm")}
    m = {s: float(z[f"{s}_dipole_eA"][2]) for s in e}
    E = float(z["field_V_A"])
    al = (m["fp"] - m["fm"]) / (2 * E)
    dF = (z["fp_forces_eV_A"] - z["fm_forces_eV_A"])[:, 2].reshape(-1, 3)
    r = {"M": -(e["fp"] - e["fm"]) / (2 * E) - m["f0"], "alpha": -(e["fp"] + e["fm"] - 2 * e["f0"]) / E ** 2 / al - 1,
         "sign": bool(dF[:, 0].mean() > 0 > dF[:, 1:].mean())}
    return {**r, "ok": bool(abs(r["M"]) <= CHECK_M and abs(r["alpha"]) <= CHECK_ALPHA and r["sign"])}


def bulk_energy():
    """the DFT energy a molecule of the liquid, eV: B2a's 30 test cells, D3 and the finite-size exchange in."""
    C = PR.test_cells()
    n, V = C["positions"].shape[1] // 3, abs(np.linalg.det(C["cell"]))
    d3 = np.load("results/flex_data/d3_test.npz", allow_pickle=False)["cell_zero_energy"]
    E = [float(np.load(os.path.join(PR.CELLS_TEST, f"cell_{k}.npz"), allow_pickle=False)["energy_eV"])
         for k in range(len(C["positions"]))]
    return float(np.mean(np.array(E) + d3 * PR.EV_PER_HARTREE)) / n + exchange(V)


def exchange(V):
    """eV a molecule: what exact exchange at one k point misses in a cell of volume V against the monomer's box."""
    return IR.K_EXX * (1 / V - 1 / IR.K_MONOMER)


def d3_of(film=None):
    """{name_energy, name_forces}, hartree and bohr: a set's D3(0), phaseb_interface.py d3's or else film_dft.py d3's
    (the same function on the same positions)."""
    name, mine = B3.set_name(film), os.path.join(B3.OUT, "d3.npz")
    if os.path.exists(mine) and f"{name}_energy" in np.load(mine, allow_pickle=False).files:
        return np.load(mine, allow_pickle=False)
    theirs = os.path.join(B3.OUT, "film_d3.npz" if film else "slab_d3.npz")
    if not os.path.exists(theirs):
        raise SystemExit(f"no D3 of {name}: phaseb_interface.py d3 (env d3)")
    z, k = np.load(theirs, allow_pickle=False), FILES[name][1]
    return {f"{name}_energy": z[f"{k}_energy_Ha"], f"{name}_forces": z[f"{k}_forces_Ha_bohr"]}


def truth(film=None):
    """a set's structures and DFT labels (eV, A, e), None if it has none yet.  ok: the units that pass DFT's own check;
    every reading but along is over them; inplane: the units with a field along the surface."""
    name = B3.set_name(film)
    f = sorted(glob.glob(os.path.join(B3.OUT, B3.tag_of("normal", film=film), "unit_*.npz")),
               key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
    if not f:
        return None
    d, d3 = np.load(B3.slabs_file(film), allow_pickle=False), d3_of(film)
    P, cell, n = np.asarray(d["positions"], float), np.asarray(d["cell"], float), B3.n_mol(film)
    V, U, chk = abs(np.linalg.det(cell)), len(P), {}
    out = {"P": P, "X": [PR.whole(p, cell) for p in P], "V": V, "Lz": float(cell[2, 2]), "area": V / float(cell[2, 2]),
           "thick": float(cell[2, 2]) - B3.GAP, "gap": B3.GAP, "bulk": bulk_energy(), "E": np.full(U, np.nan),
           "F": np.full(P.shape, np.nan), "across": np.full(P.shape, np.nan), "alpha": np.full(U, np.nan)}
    for p in f:
        z = np.load(p, allow_pickle=False)
        k = int(z["unit"])
        if np.abs(z["positions"] - P[k]).max() > 1e-6:
            raise SystemExit(f"{p}: not the structure that was cut")
        chk[k] = label_check(z)
        out["E"][k] = (float(z["f0_energy_eV"]) + d3[f"{name}_energy"][k] * PR.EV_PER_HARTREE) / n + exchange(V)
        out["F"][k] = z["f0_forces_eV_A"] + d3[f"{name}_forces"][k] * PR.EV_A_PER_HARTREE_BOHR
        E = float(z["field_V_A"])
        out["across"][k] = -(z["fp_forces_eV_A"] - z["fm_forces_eV_A"]) / (2 * E)
        out["alpha"][k] = float(z["fp_dipole_eA"][2] - z["fm_dipole_eA"][2]) / (2 * E) * IR.FOUR_PI_K / (4 * np.pi)
    out["check"], out["ok"] = chk, np.array(sorted(k for k in chk if chk[k]["ok"]), int)
    g = sorted(glob.glob(os.path.join(B3.OUT, B3.tag_of("inplane", film=film), "unit_*.npz")))
    z = {int(x["unit"]): x for x in (np.load(p, allow_pickle=False) for p in g)}
    out["inplane"] = np.array(sorted(z), int)
    out["along"] = out["alpha_xy"] = None
    if z:                                                                  # VASP's rows: the field's index first
        out["along"] = np.stack([np.moveaxis(np.asarray(z[k]["born"], float)[:, :2], 1, 0) for k in sorted(z)])
        out["alpha_xy"] = np.stack([np.diagonal(z[k]["eps_inf"])[:2] - 1 for k in sorted(z)]) * V / (4 * np.pi)
    return out


# --------------------------------------------------------------------------------------------------- the arms' answers
def kind_of(name):
    """how a run answers a field: "control" and "together", whose latent quantities are physical; "", by its recipe."""
    return "control" if IR.CONTROL in name else "together" if IR.TOGETHER in name else ""


def latent_answer(z, s, t, chi, eps_inf, kind):
    """{across: {reading: (U, 3n, 3)}, along: {...}} of a latent-charge model's file z on the set s with the truth t:
    chi its latent polarisabilities' susceptibility in the liquid, kind kind_of's."""
    if kind == "together":
        if not IR.isolated(z):
            raise SystemExit("dipoles solved together, read with the periodic images of the surface")
        d, e = (np.asarray(z[f"{s}_{k}"], float) for k in ("dP", "exact"))
        sign = IR.charge_sign(d)
        return {"across": {"vacuum": sign * d}, "along": {"applied": sign * e}}
    A, wide = t["area"], t["Lz"] - t["gap"] + float(z["wide_gap"])
    dP, w = (np.asarray(z[f"{s}_{k}"], float) for k in ("dP", "wide_dP"))
    own, lone = (IR.no_field_inside(dP, w, A, t["thick"], t["gap"], wide - t["thick"], at) for at in (None, 0.0))
    ox = np.arange(dP.shape[1]) % 3 == 0
    if kind == "control":
        return {"across": {"inside": own / (1 + chi), "vacuum": lone},
                "along": {"inside": np.asarray(z[f"{s}_exact"], float)}}
    eps_e = eps_inf / (1 + chi)
    sign = -1.0 if own[:, ox, 2].mean() > 0 else 1.0                       # the latent charges' sign: O's negative
    out = {"across": {"recipe": sign * np.sqrt(eps_e) / eps_inf * own, "raw": dP, "vacuum": sign * lone}, "along": {}}
    for name, key in (("recipe", f"{s}_Z"), ("large cell", f"{s}_large")):     # LES's Born charges; large_cell.py's
        if key in z.files:
            Z = np.moveaxis(np.asarray(z[key], float), 2, 1)                   # (U, 3, 3n, 3), the polarisation's first
            Z = Z - Z.mean(2, keepdims=True)
            out["along"][name] = sign * np.sqrt(eps_e) * Z[:, :2]
            if name == "recipe":
                out["along"]["raw"] = Z[:, :2]
    return out


def liquid(mace):
    """(the energy a molecule, eV; the latent polarisabilities' susceptibility, 0 without) of a run in the liquid."""
    bulk, chi = float(np.mean(mace["cell_E"])) / (np.shape(mace["cell_F"])[1] // 3), 0.0
    if "les_alpha_cell" in mace.files:
        a = np.asarray(mace["les_alpha_cell"], float)
        chi = float(np.trace(a, axis1=1, axis2=2).mean()) / 3 / float(mace["cell_volume"]) / PR.EPS0_E_V_A
    return bulk, chi


def rival(name, z, sets, mace, eps_inf):
    """a run of a MACE-family model: {set: {E a molecule less the liquid's, F, across, along}}, eV, A, e."""
    out, kind, (bulk, chi) = {}, kind_of(name), liquid(mace)
    for s, t in sets.items():
        U, les = len(t["P"]), f"{s}_dP" in z.files
        v = View({f"slab_{k}": z[f"{s}_{k}"] for k in ("E", "F", "dP", "q", "u", "alpha") if f"{s}_{k}" in z.files})
        if les:
            v.update({f"wide_{k}": z[f"{s}_wide_{k}"] for k in ("dP", "q", "u")},
                     **{k: z[k] for k in ("les_induced", "isolated") if k in z.files})
        wide = t["V"] / t["Lz"] * (t["Lz"] - t["gap"] + float(z["wide_gap"])) if les else 0.0
        F, E = IR.alone(v, np.full(U, t["V"]), t["P"], np.full(U, wide))
        out[s] = {"E": E / (F.shape[1] // 3) - bulk, "F": F, "across": {}, "along": {}}
        if les:
            out[s].update(latent_answer(z, s, t, chi, eps_inf, kind))
            if f"{s}_alpha" in z.files:
                out[s]["alpha"] = np.asarray(z[f"{s}_alpha"], float)[:, 2, 2] * IR.FOUR_PI_K / (4 * np.pi)
    return out


def ours(z, lr, cells, sets, mace):
    """a run of our arm: MACE's file z on the sets, the electrostatics lr on them and on the test cells."""
    H, FH = PR.EV_PER_HARTREE, PR.EV_A_PER_HARTREE_BOHR
    bulk = float(np.mean(np.asarray(mace["cell_E"]) + np.asarray(cells["E"]) * H)) / (np.shape(mace["cell_F"])[1] // 3)
    out = {}
    for s in sets:
        F = np.asarray(z[f"{s}_F"]) + np.asarray(lr[f"{s}_F"]).reshape(z[f"{s}_F"].shape) * FH
        out[s] = {"E": (np.asarray(z[f"{s}_E"]) + np.asarray(lr[f"{s}_E"]) * H) / (F.shape[1] // 3) - bulk, "F": F,
                  "across": {"vacuum": np.asarray(lr[f"{s}_Mz"])}, "alpha": np.asarray(lr[f"{s}_alpha_zz"]),
                  "along": {"applied": np.asarray(lr[f"{s}_Mxy"])} if f"{s}_Mxy" in lr.files else {}}
    return out


FILES = {"slab": ("b3slabs", "f0"), **{f"film{f}": ("films", f"f{f}") for f in B3.FILMS}}   # film_read.py's folder, key


def file_run(name, files, own, cells, sets, mace, eps_inf, arm=None, large=None):
    """a run as the Niflheim session wrote it on 28 Dec 2026 (film_read.py), in rival()'s and ours()'s form: files
    {set: baselines/mace's file}, own {set: our electrostatics'}; arm: ours; large: baselines/mace/large_cell.py's file.
    The files have no latent charges in the wide box, so the images' field is taken off by film_dft.no_images."""
    import film_dft as FT
    out, (bulk, chi), kind = {}, liquid(mace), kind_of(name)
    if arm:
        bulk += float(np.mean(cells["E"])) * PR.EV_PER_HARTREE / (np.shape(mace["cell_F"])[1] // 3)
    for s, t in sets.items():
        z, o, k = files[s], own[s], FILES[s][1]
        F, E = FT.no_images(z, k, t["X"], list(range(len(t["P"]))))
        F, x = np.stack(F), {"across": {}, "along": {}}
        if arm:
            F, E = F + o[f"{k}_F_{arm}"], E + o[f"{k}_E_{arm}"]
            x.update(across={"vacuum": o[f"{k}_Z"][:, 2]}, along={"applied": o[f"{k}_Z"][:, :2]},
                     alpha=o[f"{k}_alpha"][:, 2, 2], alpha_xy=o[f"{k}_alpha"][:, [0, 1], [0, 1]])
        elif f"{k}_dP" in z.files:
            one = []                                       # its wide box has wide_gap beyond the unit's own atoms
            for u, gap in enumerate(z[f"{k}_gap"]):
                v = View({f"{s}_dP": z[f"{k}_dP"][[u], 2], f"{s}_wide_dP": z[f"{k}_wide_dPz"][[u]],
                          f"{s}_Z": z[f"{k}_Z"][[u]], f"{s}_exact": z[f"{k}_dP"][[u], :2]},
                         wide_gap=float(z["wide_gap"]) + t["gap"] - float(gap), isolated=IR.isolated(z))
                if large is not None and f"{k}_Z" in large.files:
                    v[f"{s}_large"] = large[f"{k}_Z"][[u]]
                one.append(latent_answer(v, s, t, chi, eps_inf, kind))
            al = np.asarray(z[f"{k}_alpha"], float) * IR.FOUR_PI_K / (4 * np.pi)
            x.update({r: {q: np.concatenate([y[r][q] for y in one]) for q in one[0][r]} for r in ("across", "along")},
                     alpha=al[:, 2, 2], alpha_xy=al[:, [0, 1], [0, 1]])
        out[s] = {"E": E / (F.shape[1] // 3) - bulk, "F": F, **x}
    return out


# ---------------------------------------------------------------------------------------------------------- the scores
def sums(t, p, across=None, along=None):
    """{reading: (num (u,), den (u,))}: an arm's squared errors p on a set's truth t by unit, and what they are over:
    DFT's own squares for a response, the number of components or units else.  across, along: which of the arm's answers
    to a field; None: no answer at all, all of DFT's is missed."""
    ok, sq, out = t["ok"], lambda x: np.sum(np.square(x), axis=tuple(range(1, np.ndim(x)))), {}    # noqa: E731
    T = t["across"][ok]
    out["across"] = (sq((p["across"][across][ok] if across else 0.0) - T), sq(T))
    if t["along"] is not None and (along or not p["along"]):
        T = t["along"]
        out["along"] = (sq((p["along"][along][t["inplane"]] if along else 0.0) - T), sq(T))
    k = PR.KCAL_PER_EV
    n = len(t["X"][0])
    e = ((p["E"] - (t["E"] - t["bulk"]))[ok]) * n / (2 * t["area"]) * IR.MJ_M2
    out["surface"] = (e ** 2, np.ones(len(ok)))
    b = [IR.bodies(p["F"][u] - t["F"][u], t["X"][u]) for u in ok]
    for i, name in enumerate(("net", "torque")):
        out[name] = (sq(np.stack([x[i] for x in b]) * k), np.full(len(ok), 3.0 * n))
    return out


def value(x, w=None):
    """the rms of sums()'s pair, the units weighted by w."""
    w = np.ones(len(x[0])) if w is None else w
    return float(np.sqrt(np.sum(w * x[0]) / np.sum(w * x[1])))


ANSWER = {"across": "recipe", "along": "recipe"}          # the rule's reading of a latent-charge model


def answers(arm, p):
    """(across, along): the names of the answers the rule reads."""
    pick = ANSWER["across"], ANSWER["along"]
    if "inside" in p["across"]:
        pick = "inside", "inside"
    elif list(p["across"]) == ["vacuum"]:                      # ours, and dipoles solved together: told nothing more
        pick = "vacuum", "applied"
    return tuple(k if k in p[r] else None for k, r in zip(pick, ("across", "along")))


def score(sets, runs):
    """{arm: [{set: sums by seed}]}: the rule's readings of every run."""
    return {arm: [{s: sums(t, p[s], *answers(arm, p[s])) for s, t in sets.items()} for p in seeds]
            for arm, seeds in runs.items()}


def groups(sets):
    """{slabs: [slab], films: [film1, ...]} of the sets there are."""
    g = {"slabs": [s for s in sets if s == "slab"], "films": [s for s in sets if s != "slab"]}
    return {k: v for k, v in g.items() if v}


def reading(S, arm, group, r, w=None):
    """an arm's reading r on a group: the mean over its sets and seeds, the units weighted by w {(set, r): weights}."""
    v = [value(x[s][r], None if w is None else w[s, r]) for x in S[arm] for s in group if r in x[s]]
    return float(np.mean(v)) if v else float("nan")


def compare(S, me, rivals, sets, draws=None):
    """{rival: {group: {reading: {ours, theirs, ratio, low, high, verdict}}}}: ours over each rival, and the middle 90 %
    of the ratio when the units are drawn again with replacement (the same draws for every arm).  better: at most BETTER
    and below 1 in 95 % of the draws; worse: at least WORSE and above 1 in 95 %; else level."""
    rng, out = np.random.default_rng(SEED), {a: {} for a in rivals}
    for g, names in groups(sets).items():
        for r in READINGS:
            if not any(r in x[s] for x in S[me] for s in names):
                continue
            size = {s: len(S[me][0][s][r][0]) for s in names if r in S[me][0][s]}
            draw = [{(s, r): np.bincount(rng.integers(n, size=n), minlength=n) for s, n in size.items()}
                    for _ in range(draws or DRAWS)]
            mine = np.array([reading(S, me, names, r, w) for w in draw])
            for a in rivals:
                o, x = reading(S, me, names, r), reading(S, a, names, r)
                low, high = np.quantile(mine / [reading(S, a, names, r, w) for w in draw], (0.05, 0.95))
                v = "better" if o <= BETTER * x and high < 1 else "worse" if o >= WORSE * x and low > 1 else "level"
                out[a].setdefault(g, {})[r] = {"ours": o, "theirs": x, "ratio": o / x, "low": float(low),
                                               "high": float(high), "verdict": v}
    return out


def tally(c):
    """{rival: (readings ours is better on, worse on)}."""
    v = {a: [x["verdict"] for g in c[a].values() for x in g.values()] for a in c}
    return {a: (x.count("better"), x.count("worse")) for a, x in v.items()}


def outcome(c, rivals=RIVALS):
    """the rule.  clear win: against every rival better on at least two readings and worse on none; win on balance:
    against every rival better on more readings than worse; no win: anything else.  incomplete: a rival, the slabs or
    the films are missing."""
    n = tally(c)
    if set(rivals) - set(n) or any({"slabs", "films"} - set(c[a]) for a in rivals):
        return "incomplete"
    if all(n[a][0] >= 2 and n[a][1] == 0 for a in rivals):
        return "clear win"
    return "win on balance" if all(n[a][0] > n[a][1] for a in rivals) else "no win"


# ---------------------------------------------------------------------------------------------------------- the files
def name_of(path):
    return os.path.basename(path)[:-len("_stagetwo.npz")]


def load_runs(me, sets, folder):
    """{arm: [a run's answers by seed]}: our arm, the rivals and the control that are there."""
    eps, runs = PR.load_truth()["eps_train"], {}
    lr, cells = (np.load(os.path.join(OC.lr_dir("both", me), f"{k}.npz"), allow_pickle=False) for k in ("b3", "cells"))
    for f in sorted(glob.glob(os.path.join(folder, "fs_both_*_stagetwo.npz"))):
        name, z = name_of(f), np.load(f, allow_pickle=False)
        arm, short = re.sub(r"_s\d+$", "", name), name.split("_")[2]
        if short in OC.ARMS and short != me:
            continue
        bulk = os.path.join(OC.OUT, "mace", os.path.basename(f))
        if not os.path.exists(bulk):
            raise SystemExit(f"no {bulk}: the liquid's energy of this run (baselines/mace/phaseb_read.py)")
        mace = np.load(bulk, allow_pickle=False)
        runs.setdefault(me if short == me else arm, []).append(
            ours(z, lr, cells, sets, mace) if short == me else rival(name, z, sets, mace, eps))
    return runs


def report(title, sets, runs, me):
    """(lines, results): the readings of every arm, ours against the best rival, and what is read beside."""
    S = score(sets, runs)
    rivals = [a for a in RIVALS if a in S] + [a for a in S if kind_of(a)]
    c = compare(S, me, rivals, sets)
    G, cols = groups(sets), [(g, r) for g, x in c[rivals[0]].items() for r in x]
    L = [title, "", "errors", f"{'':22s}{'n':>2s} " + "".join(f"{f'{g} {r}':>16s}" for g, r in cols)]
    for a in [me, *rivals]:
        L.append(f"{a:22s}{len(S[a]):2d} " + "".join(f"{reading(S, a, G[g], r):16.3f}" for g, r in cols))
    L += ["", "ours over each rival (the middle 90 % over the choice of units): + better, - worse"]
    mark = {"better": "+", "worse": "-", "level": " "}
    for a in rivals:
        x = [c[a][g][r] for g, r in cols]
        L.append(f"{a:24s} " + "".join(f"{y['ratio']:15.2f}{mark[y['verdict']]}" for y in x)
                 + "   better on {}, worse on {}".format(*tally(c)[a]))
        L.append(f"{'':24s} " + "".join(f"{y['low']:.2f}-{y['high']:.2f} ".rjust(16) for y in x))
    L += ["", f"the rule: {outcome(c)}", "", "every way of answering a field:"]
    beside = {}
    for a, seeds in runs.items():
        for s, t in sets.items():
            for r, T, ix in (("across", t["across"][t["ok"]], t["ok"]), ("along", t["along"], t["inplane"])):
                if T is None:
                    continue
                for k in seeds[0][s][r]:
                    e = []
                    for p in seeds:
                        F = p[s][r][k][ix]
                        if k == "raw":
                            F = F * np.sum(F * T) / np.sum(F ** 2)                          # the best single number
                        e.append(IR.rel(F - T, T))
                    beside.setdefault(a, {})[f"{s} {r} {'best scale' if k == 'raw' else k}"] = float(np.mean(e))
    for a, v in beside.items():
        L.append(f"  {a:22s}" + "  ".join(f"{k} {x:.3f}" for k, x in v.items()))
    L += ["", "the unit's polarisability across, mean error (a latent-charge model's: its atoms' summed):"]
    off = lambda p, t: p["alpha"][t["ok"]] / t["alpha"][t["ok"]] - 1                                 # noqa: E731
    al = {a: {s: float(np.mean([off(p[s], t) for p in seeds])) for s, t in sets.items()}
          for a, seeds in runs.items() if all("alpha" in p[s] for p in seeds for s in sets)}
    for a, v in al.items():
        L.append(f"  {a:22s}" + "  ".join(f"{s} {100 * x:+.1f} %" for s, x in v.items()))
    read = {a: {g: {r: reading(S, a, G[g], r) for h, r in cols if h == g} for g in G} for a in S}
    return L, {"readings": read, "against": c, "tally": tally(c), "outcome": outcome(c), "beside": beside, "alpha": al}


def write(name, L, res):
    os.makedirs(B3.OUT, exist_ok=True)
    L = [x.rstrip() for x in L]
    open(os.path.join(B3.OUT, f"{name}.txt"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(B3.OUT, f"{name}.json"), "w"), indent=1)
    print("\n".join(L))


def truths():
    return {B3.set_name(f): t for f in (None, *B3.FILMS) for t in (truth(f),) if t is not None}


def run_check(a):
    T = truths()
    for s, t in T.items():
        for k, c in t["check"].items():
            print(f"{s} {k}: M {c['M']:+.4f} e A, alpha {100 * c['alpha']:+.2f} %, field's sign "
                  f"{'right' if c['sign'] else 'WRONG'}: {'passes' if c['ok'] else 'FAILS'}")
        print(f"{s}: {len(t['ok'])} of {len(t['P'])} units to be read, {len(t['inplane'])} with a field along")


def run_read(a):
    sets, said = truths(), "" if B3.registration()["registered"] else ", not registered"
    L, res = report(f"The test on fresh surfaces and films (notes/phaseb-b3-registration.md){said}; our arm {a.ours}",
                    sets, load_runs(a.ours, sets, os.path.join(OC.OUT, "b3")), a.ours)
    write("read", L, res)


def now_runs(me):
    """(sets, {arm: [a run's answers by seed]}) of the units whose DFT is there, from the files film_read.py wrote
    (FILES), without b3_predict.py's; me: our arm."""
    sets, eps, runs, where = truths(), PR.load_truth()["eps_train"], {}, lambda s: os.path.join(OC.OUT, FILES[s][0])
    own = {s: np.load(os.path.join(where(s), "ours_both.npz"), allow_pickle=False) for s in sets}
    sets = {s: t for s, t in sets.items() if f"{FILES[s][1]}_E_{me}" in own[s].files}
    cells = np.load(os.path.join(OC.lr_dir("both", me), "cells.npz"), allow_pickle=False)
    for f in sorted(os.path.basename(p) for p in glob.glob(os.path.join(OC.OUT, "mace", "fs_both_*_stagetwo.npz"))):
        name, p = name_of(f), {s: os.path.join(where(s), f) for s in sets}
        short, arm = name.split("_")[2], re.sub(r"_s\d+$", "", name)
        if (short in OC.ARMS and short != me) or not all(os.path.exists(x) for x in p.values()):
            continue
        mine = short if short == me else None
        files = {s: np.load(x, allow_pickle=False) for s, x in p.items()}
        bulk = np.load(os.path.join(OC.OUT, "mace", f), allow_pickle=False)
        large = os.path.join(OC.OUT, "large_cell", f)
        large = np.load(large, allow_pickle=False) if os.path.exists(large) else None
        runs.setdefault(mine or arm, []).append(file_run(name, files, own, cells, sets, bulk, eps, mine, large))
    return sets, runs


def run_now(a):
    sets, runs = now_runs(a.ours)
    if a.zero:                                      # E(x) of a rival, -M(x).E - E.alpha(x).E / 2 of our electrostatics
        mine = {s: {k: runs[a.ours][0][s][k] for k in ("across", "along", "alpha")} for s in sets}
        runs[a.ours] = [{s: {**p[s], **mine[s]} for s in sets} for p in runs[f"fs_both_{a.zero}"]]
    n = ", ".join(f"{len(t['ok'])} {s}{'s' if s == 'slab' else ''}" for s, t in sets.items())
    L, res = report(f"Fresh surfaces and films of confined water, not registered: {n}; our arm {a.ours}"
                    + (f", its zero field from {a.zero}" if a.zero else ""), sets, runs, a.ours)
    write(f"now_{a.ours}" + (f"_zero_{a.zero}" if a.zero else ""), L, res)


def phase_a_runs(me):
    """now_runs() on Phase A's eight slabs of rigid water in the fresh slabs' place: one field, +0.1 V/A, the answers of
    slab_read.py and ours_c.py predict, the liquid's energy that of the ten cells the slabs were cut from.  Nothing
    along the surface and no films."""
    D, s = IR.slabs_truth(), np.load(OC.SLABS, allow_pickle=False)
    n = D["pos"].shape[1] // 3
    dmu = np.array([float(IR.unit(u)["f1_dipole_eA"][2] - IR.unit(u)["f0_dipole_eA"][2]) for u in range(8)])
    t = {"P": D["pos"], "X": D["X"], "V": float(D["V"][0]), "Lz": float(D["Lz"][0]), "area": D["area"], "gap": 15.0,
         "thick": float(D["Lz"][0]) - 15.0, "bulk": float(D["bulk_E"].mean()) / n, "E": D["E"] / n, "F": D["F"],
         "across": D["dM"], "alpha": dmu / IR.FIELD * IR.FOUR_PI_K / (4 * np.pi), "along": None, "alpha_xy": None,
         "ok": np.array([u for u in range(8) if abs(IR.dft_check(IR.unit(u))) <= IR.CHECK_EA]), "inplane": None}
    names = {"slab_E": "slab_E", "slab_F": "slab_F", "slab_dP": "slab_dP", "slab_q": "slab_q", "slab_u": "slab_u",
             "slab_alpha": "slab_alpha", "slab_wide_dP": "wide_dP", "slab_wide_q": "wide_q", "slab_wide_u": "wide_u"}
    runs, sets = {}, {"slab": t}
    l = np.load(os.path.join(OC.lr_dir("both", me), "slabs.npz"), allow_pickle=False)
    lr = View({k: l[k][:8] for k in ("slab_E", "slab_F", "slab_Mz", "slab_alpha_zz")})
    for f in sorted(glob.glob(os.path.join(OC.OUT, "slabs", "fs_both_*_stagetwo.npz"))):
        z, name = np.load(f, allow_pickle=False), name_of(f)
        short = name.split("_")[2]
        if short in OC.ARMS and short != me:
            continue
        v = View({k: z[q][:8] for k, q in names.items() if q in z.files})
        v.update({k: z[k] for k in ("wide_gap", "les_induced", "isolated") if k in z.files})
        bulk = View(cell_E=z["bulk_E"], cell_F=z["bulk_F"])
        if "bulk_alpha" in z.files:
            bulk.update(les_alpha_cell=z["bulk_alpha"], cell_volume=z["bulk_volume"])
        if short == me:
            runs.setdefault(me, []).append(ours(v, lr, {"E": l["bulk_E"]}, sets, bulk))
        else:
            if kind_of(name):
                v["slab_exact"] = np.zeros((8, 2) + D["pos"].shape[1:])
            runs.setdefault(re.sub(r"_s\d+$", "", name), []).append(rival(name, v, sets, bulk, IR.EPS_INF))
    return sets, runs


def run_rehearse(a):
    """the rule cannot say win here, without films; the numbers must be interface_read.py's."""
    L, res = report(f"A rehearsal on Phase A's slabs of rigid water, our arm {a.ours} (validation, not the test)",
                    *phase_a_runs(a.ours), a.ours)
    write(f"rehearsal_{a.ours}", L, res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    for name in ("read", "now", "rehearse"):
        p = sub.add_parser(name)
        p.add_argument("--ours", choices=tuple(OC.ARMS), required=True)
        if name == "now":
            p.add_argument("--zero", choices=tuple(x.removeprefix("fs_both_") for x in RIVALS), default=None)
    a = ap.parse_args()
    os.chdir(REPO)
    {"check": run_check, "read": run_read, "now": run_now, "rehearse": run_rehearse}[a.cmd](a)


if __name__ == "__main__":
    main()
