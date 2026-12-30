#!/usr/bin/env python
"""sc_read.py -- is solving the induced dipoles together what makes surfaces and the polarisability right?  (28 Dec
2026; notes/interface-comparison.md section 14.)  Neutral uiu, one step (uiun), against the same model with its dipoles
solved together (uiunsc, baselines/mace/les_sc.py), our arm beside.  Login node, env ec, a minute:

    python scripts/sc_read.py                               # results/fs/read/together.txt, together.json
    python scripts/sc_read.py --one uiunf --sc uiunscf      # the pair with LES's sum made finer (section 15), in
                                                            # together_uiunf_uiunscf.*; until uiunf is there --one uiun

Everything comes from files that are there: the models' readings (run_fs.sh uiunsc writes all of its own), DFT, and the
scores of b3_read.py and interface_read.py, whose numbers these are.  Means of the seeds.
SURFACE  rms error of the energy of making a surface, mJ/m^2, on Phase A's polar slabs, the fresh slabs and the films.
ALPHA    errors in %, signed: a cluster's polarisability at 6, 16 and 32 molecules, chi = eps_inf - 1 of the liquid, and
         the polarisability of slabs and films across.  Every model's is its atoms' answer as it comes.  uiu's
         authors multiply it by eps_e = eps_inf / (1 + its own chi) (b3_side.py has both): not done here, where the arms
         compared see clusters in vacuum too and are asked for physical quantities.
FIELD    the atoms' forces in a field across, told the field in the vacuum and nothing else: error over DFT's rms.  free
         O-H: the H atoms of the bonds that point out of the surface, along the normal (interface_read.hydrogens).  In
         the liquid the field inside is the applied one and every model has it (B2a's T5b).
FORCES   kcal/mol/A (torque kcal/mol): atomic in the liquid and in clusters of 32, net force and torque a molecule in
         the liquid and on the surfaces.
judge() is the note's reading, written before the training."""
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
import b3_read as B                                                                    # noqa: E402
import interface_read as IR                                                            # noqa: E402
import ours_c as OC                                                                    # noqa: E402
import phaseb_read as PR                                                               # noqa: E402

ONE, SC = "fs_both_uiun", f"fs_both_{IR.TOGETHER}"
SURFACE_YES, ALPHA_YES, HALF, KEPT = {"fresh slabs": 6.0, "films": 4.0}, 15.0, 0.5, 1.10


def free_oh(t, seeds):
    """told nothing: the error on the free O-H bonds' H atoms along the normal, over DFT's rms, the seeds' mean."""
    side = np.sqrt(t["area"])
    H = {u: IR.hydrogens(t["P"][u], np.diag([side, side, t["Lz"]]))[0] for u in t["ok"]}
    pick = lambda F: np.concatenate([F[u][h, 2] for u, h in H.items()])                 # noqa: E731
    return float(np.mean([IR.rel(pick(p["slab"]["across"]["vacuum"]) - pick(t["across"]), pick(t["across"]))
                          for p in seeds]))


def surfaces(me):
    """({arm: {"surface", "alpha", "field", "forces": {where: value}}} on the slabs and films, {arm: how many seeds were
    read on Phase A's slabs})."""
    out, first = {}, None
    for runs, where in ((B.phase_a_runs(me), {"slabs": "Phase A's slabs"}),
                        (B.now_runs(me), {"slabs": "fresh slabs", "films": "films"})):
        first = first or {a: len(x) for a, x in runs[1].items()}
        res, G = B.report("", *runs, me)[1], B.groups(runs[0])
        for arm, x in res["readings"].items():
            o = out.setdefault(arm, {k: {} for k in ("surface", "alpha", "field", "forces")})
            for g, name in where.items():
                if g not in x:
                    continue
                o["surface"][name] = x[g]["surface"]
                o["forces"].update({f"{name}, net": x[g]["net"], f"{name}, torque": x[g]["torque"]})
                v = [res["beside"].get(arm, {}).get(f"{s} across vacuum") for s in G[g]]
                if None not in v:
                    o["field"][name] = float(np.mean(v))
                    if g == "slabs":
                        o["field"][f"{name}, free O-H"] = free_oh(runs[0]["slab"], runs[1][arm])
                if arm in res["alpha"]:
                    o["alpha"][name] = 100 * float(np.mean([res["alpha"][arm][s] for s in G[g]]))
    return out, first


def inside(name, z, T, items, cells, large=None):
    """a run's clusters and liquid: {alpha, forces, field: {where: value}} from its phaseb_read.py file z; large: its
    large_cell.py file, for the liquid's field forces once more."""
    import transfer as TR
    short = name.split("_")[2]
    q = (TR.quantities(z, "ours", T["both"], PR.ours_quantities(OC.lr_dir("both", short))) if short in OC.ARMS
         else IR.quantities(name, z, T))
    if short == "maceles":                                             # B2a's reading left its Born charges out
        q["dF"], q["dF_field"] = IR.field_forces(PR.les_born(z, T["both"]["eps_train"])[0]), PR.FIELD_V_A
    r = PR.read_arm(q, T["both"], items, cells)
    al = {f"clusters of {n}": 100 * x["mean_signed"] for n, x in r["T2"]["by_size"].items()}
    if "les_alpha_cell" in z.files:                                    # the model's own, not the recipe's given eps_inf
        chi = np.trace(z["les_alpha_cell"], axis1=1, axis2=2) / 3 / float(z["cell_volume"]) / PR.EPS0_E_V_A
    else:
        chi = np.trace(np.asarray(q["eps"], float), axis1=1, axis2=2) / 3 - 1
    true = np.trace(np.asarray(T["both"]["eps_inf"], float), axis1=1, axis2=2) / 3 - 1
    al["liquid, chi"] = 100 * float(np.mean(chi / true) - 1)
    b = [IR.bodies(f - t, PR.whole(p, cells["cell"]))
         for f, t, p in zip(q["cell_F"], T["both"]["cell_F"], cells["positions"])]
    k = PR.KCAL_PER_EV * PR.EV_A_PER_HARTREE_BOHR
    net, torque = (float(np.sqrt(np.mean(np.stack([x[i] for x in b]) ** 2))) * k for i in (0, 1))
    f = {"liquid": r["T3b"]["atomic_force_rmse"], "clusters of 32": r["T8"]["test_32"]["atomic_force_rmse"]}
    field = {"liquid, field inside given": r["T5"]["T5b"]["rel"]} if "T5" in r and short != "mace" else {}
    if large is not None and "les_Z" in z.files:
        y = {k: z[k] for k in ("les_alpha_cell", "cell_volume")}
        dF = IR.field_forces(PR.les_born({**y, "les_Z": large["cell_Z"]}, T["both"]["eps_train"])[0])
        field["liquid, large cell"] = PR.read_t5(dF, PR.truth_field(T["both"]), cells["positions"][cells["eps"]],
                                                 cells["cell"])["T5b"]["rel"]
    return {"alpha": al, "chi": float(np.mean(chi)), "forces": {**f, "liquid, net": net, "liquid, torque": torque},
            "field": field}


def at_home(me):
    """{arm: [inside() by seed]} of every run trained on clusters and the liquid."""
    T, items, cells, out = IR.truths(), PR.test_items(), PR.test_cells(), {}
    for f in sorted(glob.glob(os.path.join(OC.OUT, "mace", "fs_both_*_stagetwo.npz"))):
        name = B.name_of(f)
        short, arm = name.split("_")[2], re.sub(r"_s\d+$", "", name)
        large = os.path.join(OC.OUT, "large_cell", os.path.basename(f))
        large = np.load(large, allow_pickle=False) if os.path.exists(large) else None
        if short not in OC.ARMS or short == me:
            out.setdefault(me if short == me else arm, []).append(
                inside(name, np.load(f, allow_pickle=False), T, items, cells, large))
    return out


def mean(xs):
    return {k: float(np.mean([x[k] for x in xs])) for k in xs[0] if all(k in x for x in xs)}


def judge(one, two):
    """{surface, alpha, forces: yes, partly or no} of the arm solved together against the one-step arm:
    surface: yes, at most SURFACE_YES on the fresh slabs and on the films; partly, at most half the one step's on both;
    alpha: yes, every error within ALPHA_YES %; partly, every one at most half the one step's;
    forces (do they survive?): yes, the liquid's and the net forces on fresh slabs and films at most KEPT times one
    step's."""
    f = lambda k, w: (two[k][w], one[k][w])                                            # noqa: E731
    s, a = [f("surface", w) for w in SURFACE_YES], [f("alpha", w) for w in two["alpha"]]
    k = [f("forces", w) for w in ("liquid", "fresh slabs, net", "films, net")]

    def say(yes, x):
        return "yes" if yes else "partly" if all(abs(t) <= HALF * abs(o) for t, o in x) else "no"
    return {"surface": say(all(t <= m for (t, _), m in zip(s, SURFACE_YES.values())), s),
            "alpha": say(all(abs(t) <= ALPHA_YES for t, _ in a), a),
            "forces": "yes" if all(t <= KEPT * o for t, o in k) else "no"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", choices=tuple(OC.ARMS), default="oursd")
    ap.add_argument("--one", default=ONE.removeprefix("fs_both_"), help="the arm that answers in one step")
    ap.add_argument("--sc", default=IR.TOGETHER, help="the arm whose dipoles are solved together")
    a = ap.parse_args()
    one, two = f"fs_both_{a.one}", f"fs_both_{a.sc}"
    os.chdir(REPO)
    (arms, first), home = surfaces(a.ours), at_home(a.ours)
    names = {one: "one step", two: "together", a.ours: f"ours, {a.ours}", "fs_both_uiu": "uiu",
             "fs_both_maceles": "MACE-LES"}
    show, n = [x for x in names if x in arms], {}
    for arm in show:
        n[arm] = len(home[arm])
        for k in ("alpha", "field", "forces"):
            arms[arm][k] = {**mean([x[k] for x in home[arm]]), **arms[arm][k]}

    def row(name, values, spec):
        return f"{name:34s}" + "".join(f"{'-' if x is None else format(x, spec):>14s}" for x in values)
    L = ["Neutral uiu: its induced dipoles in one step or solved together (scripts/sc_read.py says what is what)", "",
         row("", [names[x] for x in show], "s"), row("seeds", [n[x] for x in show], "d"),
         row("seeds on Phase A's slabs", [first.get(x) for x in show], "d")]
    for k, title, spec in (("surface", "surface energy, rms error, mJ/m^2", ".1f"),
                           ("alpha", "polarisability, %", "+.1f"), ("field", "forces in a field across", ".3f"),
                           ("forces", "plain forces, kcal/mol/A, and torques, kcal/mol", ".3f")):
        L += ["", title] + [row(f"  {w}", [arms[x][k].get(w) for x in show], spec) for w in arms[show[0]][k]]
    res = {"arms": {x: arms[x] for x in show}, "seeds": n}
    short = sorted({w for k in ("surface", "alpha") for w in arms[one][k] if two in show and w not in arms[two][k]})
    if short:
        L += ["", f"{two} is not read yet on: {', '.join(short)}"]
    elif two in show:
        res["outcome"] = o = judge(arms[one], arms[two])
        L += ["", f"does solving them together fix the surface energy?      {o['surface']}",
              f"does the polarisability come right without our labels?  {o['alpha']}",
              f"do the forces survive?                                  {o['forces']}"]
    else:
        L += ["", f"{two}: not read yet (bash run_fs.sh {a.sc} 0 both)"]
    IR.write("together" + ("" if (one, two) == (ONE, SC) else f"_{a.one}_{a.sc}"), L, res)


if __name__ == "__main__":
    main()
