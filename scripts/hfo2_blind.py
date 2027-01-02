#!/usr/bin/env python
"""hfo2_blind.py -- what does a model need to get the response of a surface right that it has never seen?  HfO2, eight
films nobody has looked at (31 Dec 2026; notes/hfo2-films.md section 14).  Login node, env ec:

    python scripts/hfo2_blind.py ours         # results/hfo2/pred/ours_{bulk,thin}.npz: ours on all films, 5 min
    python scripts/hfo2_blind.py predicted    # results/hfo2/blind_predicted.txt: what every arm there says, no DFT
    python scripts/hfo2_blind.py              # results/hfo2/blind.txt, blind.json: against DFT, whatever is there

THE ARMS.  Two things vary: whether the induced dipoles are solved together, and whether the training has seen an edge.
  one step            hf_{bulk,thin}_one_s*, neutral uiu trained on energies and forces (run_hf.sh)
  self-consistent     hf_{bulk,thin}_sc_s*, the same with its dipoles solved together
  ours                ours_{bulk,thin}, fixed charges, solved together (ions_c.py), calibrated on the Born charges and
                      eps_inf of 12 bulk cells, or of these and four films of two (111) layers (ions_width.py's "films")
  one number given    hf_{bulk,thin}_sce_s*, self-consistent with the bulk's eps_inf in its training (2 Jan 2027, the
                      note's section 15)
  our labels          hf_{bulk,thin}_{one,sc}r_s*, one step and self-consistent with the response labels of ours in
                      their training (section 16); one step's latent quantities are then physical, told: its own eps_inf
bulk: bulk cells alone; thin: films of two (111) layers too.  Beside them the published models (bulk, one step or none)
and a sheet of dielectric by hand: eps_inf = 5.365 given, the calibration cells' mean charges.
HOW THEY ARE READ.  Those solved together, as DFT: in DFT's periodic box (hfo2_film.answers).  Those in one step by
their authors' recipe, told nothing or handed the field inside (hfo2_score.py says how).  All with O negative: the
energy does not change when all latent charges change sign, so energies and forces do not fix it, and all 12 HfO2
trainings (one step and solved together) came out with O positive; the rule is a convention (the solved-together
arm's added 2 Jan 2027, as the water readers' charge_sign).
READINGS, over the films of a set.  alpha: the film's polarisability along and across, mean error in %, and how far
apart the two are.  field: every atom's force per unit field, rms error over DFT's rms; edge: across, on the atoms
that lack neighbours alone (Hf with 6 O or fewer, O with 2 Hf or fewer), over DFT's rms on them.  forces and surface,
of the trained and published models: at zero field, in the same periodic box as DFT's r run, eV/A, and the energy of
making the film out of its phase's unit cell, mJ/m^2 of both faces, rms and mean error.
THE RULE (rule()): "right" is alpha within 10 % both ways, field at most 0.15 both ways, and field below the sheet's
both ways.  Told nothing; the one-step arms are also judged with the field inside handed over, their authors' way.
GIVEN THE BULK'S eps_inf (given(); 2 Jan 2027, after the score, so exploratory; section 15).  Energies and forces fix
Z / sqrt(eps) alone (one_number.py).  The one-step arms' recipe has always had the second number, 5.365; here every
learned arm gets it, and nothing else, the charges and polarisabilities taken to it all alike: solved together, Z along
times s, across over s, the film's own eps times s^2, s^2 = eps_inf / the model's own in the bulk; one step, Z times
sqrt(eps_inf (1 - chi)) and its polarisabilities times (eps_inf - 1) / chi, which is what its energy means (its authors'
factor, sqrt(eps_inf / (1 + chi)), is 14 % more)."""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import hfo2_film as HF                                                                 # noqa: E402
import hfo2_score as S                                                                 # noqa: E402

OUT = "results/hfo2/blind"
SETS = {"new": [("new", k) for k in range(HF.SETS["new"])],                            # the test
        "thicker": [("film", k) for k in range(HF.FRAMES, HF.SETS["film"])]}           # (111), 3 and 4 layers: seen
GRID = (("one step", "bulk"), ("one step", "thin"), ("self-consistent", "bulk"), ("self-consistent", "thin"),
        ("ours", "bulk"), ("ours", "thin"))
ALPHA, FIELD, APART, WORSE = 10.0, 0.15, 50.0, 1.5


def face(i):
    return HF.FACES[i][0].replace("_", "") + " " + "".join(map(str, HF.FACES[i][1]))


def phase(u):
    """0 the polar phase, 1 the monoclinic."""
    return int(u[0] == "new" and HF.FACES[u[1] // 2][0] == "P2_1/c")


def area(u):
    c = HF.unit(*u)["cell"]
    return float(np.linalg.norm(np.cross(c[0], c[1])))


def edge(u):
    """which atoms lack neighbours."""
    f = HF.unit(*u)
    N = HF.neighbours(f["cell"], f["x"], f["hf"])
    return np.where(f["hf"], N <= 6, N <= 2)


# ------------------------------------------------------------------------------------- the arms: {unit: {along, ...}}
def together(z, u):
    """a film's answers from a file that holds its box's eps and Z, read with O negative as in recipe()."""
    n = f"{u[0]}{u[1]}"
    r = HF.answers({"cell": HF.unit(*u)["cell"], "eps": z[f"{n}_eps"], "Z": z[f"{n}_Z"]})
    Z, hf = r["Z"], HF.unit(*u)["hf"]
    Z = Z * (-1 if Z[[0, 1], :, [0, 1]][:, ~hf].mean() > 0 else 1)                                   # O negative
    return {"along": r["along"], "across": r["across"], "fields": {"told nothing": Z}}


def recipe(z, u):
    """the same by the recipe of uiu's authors: eps_inf given, eps_e = eps_inf / (1 + chi) of the phase's bulk; of a
    model trained on response labels, whose latent quantities are physical: eps_inf its own, eps_e 1."""
    n, p = f"{u[0]}{u[1]}", phase(u)
    own = 1 + 4 * np.pi * float(z[f"bulk{p}_alpha"]) / float(z[f"bulk{p}_V"])
    eps = own if "physical" in z and bool(z["physical"]) else float(z["eps_inf"])
    eps_e = eps / own
    a, out = eps_e * z[f"{n}_alphas"], {"fields": {}}
    if a.any():
        out.update(along=float(a[0]), across=float(a[1]), told=float(a[1]) / eps)
    if f"{n}_Z" in z.files:
        Z, hf = z[f"{n}_Z"] - z[f"{n}_Z"].mean(1, keepdims=True), HF.unit(*u)["hf"]
        Z = Z * (-1 if Z[[0, 1], :, [0, 1]][:, ~hf].mean() > 0 else 1) * np.sqrt(eps_e)                  # O negative
        out["fields"] = {"told nothing": Z[:3], "told": np.concatenate([Z[:2], Z[3:] / eps])}
    return out


def given(z, u):
    """a learned film's answers once the bulk's eps_inf is given (see the top)."""
    n, p, eps = f"{u[0]}{u[1]}", phase(u), float(z["eps_inf"])
    chi = 4 * np.pi * float(z[f"bulk{p}_alpha"]) / float(z[f"bulk{p}_V"])
    if not bool(z["together"]):
        x = recipe(z, u)
        a = z[f"{n}_alphas"] * (eps - 1) / chi
        s = np.sqrt(max(1 - chi ** 2, 0.0))                            # the recipe's charges have sqrt(eps / (1 + chi))
        return {"along": float(a[0]), "across": float(a[1]), "told": float(a[1]) / eps,
                "fields": {k: s * v for k, v in x["fields"].items()}}
    s2, V, c = eps / (1 + chi), HF.thick(*u) * area(u), HF.unit(*u)["cell"]
    part, e, Z = V / abs(np.linalg.det(c)), np.diag(z[f"{n}_eps"]), together(z, u)["fields"]["told nothing"]
    along, across = 1 + ((e[0] + e[1]) / 2 - 1) / part, 1 / (1 - (1 - 1 / e[2]) / part)          # the film's own eps
    return {"along": V * (s2 * along - 1) / (4 * np.pi), "across": V * (1 - 1 / (s2 * across)) / (4 * np.pi),
            "fields": {"told nothing": np.concatenate([Z[:2] * np.sqrt(s2), Z[2:] / np.sqrt(s2)])}}


def by_hand(u):
    c = np.load(HF.CELLS)
    m, f = int(c["n_cal"]), HF.unit(*u)
    z = np.trace(c["Z"][:m], axis1=1, axis2=3) / 3
    V = HF.thick(*u) * area(u)
    q = [float(z[c["hf"][:m] == s].mean()) for s in (True, False)]
    Z = np.where(f["hf"], *q)[None, :, None] * np.eye(3)[:, None]
    Z = Z - Z.mean(1, keepdims=True)
    Z[2] /= S.EPS_INF
    return {"along": V * (S.EPS_INF - 1) / (4 * np.pi), "across": V * (1 - 1 / S.EPS_INF) / (4 * np.pi),
            "fields": {"told nothing": Z}}


def arm(path, told_eps=False):
    """{unit: answers} of a prediction file, zero-field energies and forces where it has them; told_eps: given()'s."""
    z, out = np.load(path), {}
    for u in SETS["new"] + SETS["thicker"]:
        n = f"{u[0]}{u[1]}"
        if f"{n}_eps" not in z.files and f"{n}_alphas" not in z.files:
            continue
        out[u] = given(z, u) if told_eps else together(z, u) if bool(z["together"]) else recipe(z, u)
        if f"{n}_F" in z.files:
            out[u].update(F=z[f"{n}_F"], E=float(z[f"{n}_E"]), bulk=float(z[f"bulk{phase(u)}_E"]) / 4)
    return out


def arms(told_eps=False):
    """{(what, what it was trained on): [a seed's arm]}, whatever is there; told_eps: the learned ones, given()'s."""
    f = {("one step", s): f"hf_{s}_one_s?.npz" for s in ("bulk", "thin")}
    f.update({("self-consistent", s): f"hf_{s}_sc_s?.npz" for s in ("bulk", "thin")})
    if told_eps:
        out = {k: [arm(p, True) for p in sorted(glob.glob(os.path.join(HF.PRED, v)))] for k, v in f.items()}
        return {k: v for k, v in out.items() if v}
    f.update({("one number given", s): f"hf_{s}_sce_s?.npz" for s in ("bulk", "thin")})
    f.update({(f"{w}, our labels", s): f"hf_{s}_{a}r_s?.npz" for w, a in (("one step", "one"), (
        "self-consistent", "sc")) for s in ("bulk", "thin")})
    f.update({("ours", s): f"ours_{s}.npz" for s in ("bulk", "thin")})
    f.update({(f"published {p}", "bulk"): f"new_{p}.npz" for p in ("uiu", "maceles", "mace")})
    out = {k: [arm(p) for p in sorted(glob.glob(os.path.join(HF.PRED, v)))] for k, v in f.items()}
    return {**{k: v for k, v in out.items() if v},
            ("by hand", "-"): [{u: by_hand(u) for u in SETS["new"] + SETS["thicker"]}]}


# ----------------------------------------------------------------------------------------------------------- the scores
def truth():
    """({unit: DFT's answers, forces and energy in the periodic box}, {phase: the bulk's energy a formula unit})."""
    T, B = {}, {}
    for u in SETS["new"] + SETS["thicker"]:
        p = os.path.join(HF.DFT, f"{u[0]}_{u[1]}.npz")
        if os.path.exists(p):
            z = np.load(p)
            if np.abs(z["x"] - HF.unit(*u)["x"]).max() > 1e-6:
                raise SystemExit(f"{p}: not the film that was sampled")
            T[u] = {**HF.answers(z), "F": z["r_F"], "E": float(z["r_E"])}
    for i in range(HF.SETS["bulk"]):
        p = os.path.join(HF.DFT, f"bulk_{i}.npz")
        if os.path.exists(p):
            B[i] = float(np.load(p)["e_E"]) / 4
    return T, B


def score(T, B, x):
    """the readings of one arm x over the films both have."""
    U = [u for u in T if u in x]
    if not U:
        return {}
    r, one = {}, x[U[0]]

    def off(key, way):
        return 100 * float(np.mean([x[u][key] / T[u][way] - 1 for u in U]))
    if "along" in one:
        r.update({"alpha along": off("along", "along"), "alpha across": off("across", "across")})
        r["apart"] = r["alpha across"] - r["alpha along"]
    if "told" in one:
        r["alpha across, told"] = off("told", "across")
    for how in one["fields"]:
        for w, s in (("along", slice(0, 2)), ("across", slice(2, 3))):
            if w == "across" or how == "told nothing":
                D, F = (np.concatenate([v[u][s].ravel() for u in U]) for v in (
                    {u: T[u]["Z"] for u in U}, {u: x[u]["fields"][how] for u in U}))
                r[f"field {w}" + (", told" if how == "told" else "")] = S.rms(F - D) / S.rms(D)
    if one["fields"]:
        D, F = (np.concatenate([v[u][2][edge(u)].ravel() for u in U]) for v in (
            {u: T[u]["Z"] for u in U}, {u: x[u]["fields"]["told nothing"] for u in U}))
        r["edge"] = S.rms(F - D) / S.rms(D)
    if "F" in one:
        r["forces"] = S.rms(np.concatenate([(x[u]["F"] - T[u]["F"]).ravel() for u in U]))
        V = [u for u in U if phase(u) in B]
        if V:
            e = [HF.MJ_M2 / (2 * area(u)) * (x[u]["E"] - T[u]["E"] - int(HF.unit(*u)["hf"].sum())
                                             * (x[u]["bulk"] - B[phase(u)])) for u in V]
            r["surface"], r["surface, mean"] = S.rms(e), float(np.mean(e))
    return r


def mean_of(R):
    """the seeds' mean of every reading."""
    return {k: float(np.mean([r[k] for r in R])) for k in R[0]} if R and R[0] else {}


def right(r, sheet, told=False):
    a, f = (abs(r["alpha along"]), abs(r["alpha across" + (", told" if told else "")])), \
        (r["field along"], r["field across" + (", told" if told else "")])
    return bool(max(a) <= ALPHA and max(f) <= FIELD and f[0] < sheet["field along"] and f[1] < sheet["field across"])


def rule(R):
    """{claim: True, False or None (not read yet)} from {(what, trained on): readings} on the new films."""
    def have(*k):
        return all(R.get(q) for q in k)
    one, sc, us = ([(w, s) for s in ("bulk", "thin")] for w in ("one step", "self-consistent", "ours"))
    sheet = R[("by hand", "-")]
    return {
        "one step is wrong, with an edge and without": all(
            not right(R[q], sheet) and abs(R[q]["apart"]) > APART for q in one) if have(*one) else None,
        "and when told the field inside": all(not right(R[q], sheet, True) for q in one) if have(*one) else None,
        **{f"{w} needs the edge": (not right(R[q[0]], sheet)
                                   and R[q[0]]["field across"] >= WORSE * R[q[1]]["field across"])
           if have(*q) else None for w, q in (("the learned model", sc), ("ours", us))},
        **{f"{w} is right with it": right(R[q[1]], sheet) if have(q[1]) else None
           for w, q in (("the learned model", sc), ("ours", us))}}


COLUMNS = (("alpha along", "+.0f"), ("alpha across", "+.0f"), ("apart", "+.0f"), ("alpha across, told", "+.0f"),
           ("field along", ".3f"), ("field across", ".3f"), ("edge", ".3f"), ("field across, told", ".3f"),
           ("forces", ".3f"), ("surface", ".0f"), ("surface, mean", "+.0f"))


def table(R):
    L = [f"{'':34s}" + "".join(f"{c:>{max(len(c), 7) + 2}s}" for c, _ in COLUMNS)]
    for (what, on), r in R.items():
        if r:
            t = [(format(r[c], f) if c in r else "-", max(len(c), 7) + 2) for c, f in COLUMNS]
            L.append(f"{what + ', ' + on:34s}" + "".join(f"{v:>{w}s}" for v, w in t))
    return L


def run_score(a):
    T, B = truth()
    A, res = arms(), {}
    L = ["HfO2: what a surface's response takes (scripts/hfo2_blind.py says what is what)",
         "alpha: errors in %; field: error over DFT's rms; forces eV/A; surface mJ/m^2; means of the seeds"]
    for name, U in SETS.items():
        t = {u: T[u] for u in U if u in T}
        what = "new faces, the test" if name == "new" else "(111), 3 and 4 layers, which ours has seen"
        L += ["", f"{what}: {len(t)} of {len(U)} films"]
        if t:
            res[name] = {k: mean_of([score(t, B, x) for x in v]) for k, v in A.items()}
            L += table(res[name])
    G, told = arms(True), {}
    if G and res:
        L += ["", "the learned arms given the bulk's eps_inf, 5.365, and nothing else (section 15; exploratory)"]
        for name, U in SETS.items():
            t = {u: T[u] for u in U if u in T}
            if t:
                told[name] = {k: mean_of([score(t, B, x) for x in v]) for k, v in G.items()}
                L += ["", "new faces" if name == "new" else "(111), 3 and 4 layers", *table(told[name])]
        if "new" in told:
            for k, r in told["new"].items():
                way = [("told nothing", False)] + ([("told the field inside too", True)] if "told" in G[k][0][
                    next(iter(G[k][0]))] else [])
                L += [f"  right by the rule, {k[0]}, {k[1]}, {w}: "
                      + ("yes" if right(r, res["new"][("by hand", "-")], q) else "no") for w, q in way]
        res["given eps_inf"] = {f"{n}: {', '.join(k)}": r for n, x in told.items() for k, r in x.items()}
    if "new" in res:
        done = len([u for u in SETS["new"] if u in T]) == len(SETS["new"])
        L += ["", "the rule" + ("" if done else ", so far")]
        v = rule(res["new"])
        L += [f"  {k:48s}{'not read yet' if q is None else 'yes' if q else 'no'}" for k, q in v.items()]
        res["rule"] = v
        L += ["", "new faces one by one: field across",
              f"{'':34s}" + "".join(f"{face(i):>13s}" for i in range(len(HF.FACES)))]
        for k, v in A.items():
            c = [mean_of([score({u: T[u] for u in SETS["new"][2 * i:2 * i + 2] if u in T}, B, x) for x in v])
                 for i in range(len(HF.FACES))]
            L.append(f"{k[0] + ', ' + k[1]:34s}" + "".join(
                f"{format(r['field across'], '.3f') if r.get('field across') else '-':>13s}" for r in c))
    open(OUT + ".txt", "w").write("\n".join(L) + "\n")
    json.dump({k: ({", ".join(q): v for q, v in r.items()} if k in SETS else r) for k, r in res.items()},
              open(OUT + ".json", "w"), indent=1)
    print("\n".join(L))


def run_ours(a):
    import ions_c as I
    import ions_width as W
    P = {"bulk": I.params(), "thin": np.array(json.load(open(W.OUT + ".json"))["p"]["refit, films"])}
    for name, p in P.items():
        out = {"together": True, "p": p}
        for u in SETS["new"] + SETS["thicker"]:
            f = HF.unit(*u)
            Z, eps = I.bulk(I.jnp.asarray(p), *I.args_of(f))
            out.update({f"{u[0]}{u[1]}_Z": np.asarray(Z), f"{u[0]}{u[1]}_eps": np.asarray(eps),
                        f"{u[0]}{u[1]}_softest": I.softest(p, f["x"], f["cell"], f["hf"])})
        np.savez_compressed(os.path.join(HF.PRED, f"ours_{name}.npz"), **out)
        least = min(v for k, v in out.items() if k.endswith("_softest"))
        print(f"ours, {name}: read; the dipoles are safe while this is above 0: {least:.2f}", flush=True)


def run_predicted(a):
    L = ["What the arms say of the new films, no DFT (scripts/hfo2_blind.py predicted); two frames a face",
         "polarisability along and across, A^3 (told: the field inside); force across, e, on the Hf and O that lack",
         "neighbours and on the others", "",
         f"{'':34s}{'face':>13s}{'along':>8s}{'across':>8s}{'told':>7s}{'edge Hf':>9s}{'edge O':>8s}{'Hf':>7s}"
         f"{'O':>7s}"]
    for (what, on), seeds in arms().items():
        for i in range(len(HF.FACES)):
            r = []
            for x in seeds:
                for u in SETS["new"][2 * i:2 * i + 2]:
                    y, hf, e = x[u], HF.unit(*u)["hf"], edge(u)
                    q = {k: y[k] for k in ("along", "across", "told") if k in y}
                    if y["fields"]:
                        z = y["fields"]["told nothing"][2, :, 2]
                        q.update({n: z[m].mean() for n, m in (("eHf", hf & e), ("eO", ~hf & e), ("Hf", hf & ~e),
                                                              ("O", ~hf & ~e)) if m.any()})
                    r.append(q)
            t = f"{what + ', ' + on:34s}{face(i):>13s}"
            for c, w, f in (("along", 8, ".1f"), ("across", 8, ".1f"), ("told", 7, ".1f"), ("eHf", 9, "+.2f"),
                            ("eO", 8, "+.2f"), ("Hf", 7, "+.2f"), ("O", 7, "+.2f")):
                v = [q[c] for q in r if c in q]
                t += f"{format(np.mean(v), f) if v else '-':>{w}s}"
            L.append(t)
    open(OUT + "_predicted.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("score", "ours", "predicted"), default="score")
    a = ap.parse_args()
    os.chdir(REPO)
    {"score": run_score, "ours": run_ours, "predicted": run_predicted}[a.cmd](a)


if __name__ == "__main__":
    main()
