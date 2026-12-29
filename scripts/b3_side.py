#!/usr/bin/env python
"""b3_side.py -- what the test on fresh surfaces and films shows beside its rule (exploratory, 29 Dec 2026;
notes/phaseb-b3-registration.md, section 12).  Login node, env ec, a minute; again whenever more DFT is parsed:

    python scripts/b3_side.py          # results/phaseb_b3/side.txt, side.json

HOME AND AWAY.  Every arm's errors in the liquid, where it was trained (sc_read.py's numbers), beside those along and
across the films and across the fresh slabs.  Polarisability: the liquid's eps_inf - 1; a film's or slab's.  Forces in a
field: b3_read.py's answers, the field inside handed to the learned charges.  Net force and torque at zero field.
By hand: no model, a sheet of dielectric with the liquid's eps_inf and its volume a molecule.
A LARGE CELL.  LES's own Born charges depend on the cell (baselines/mace/large_cell.py).  They are what the readings in
the liquid and along the films above have, in 12.4 A cells; here beside the same arms' as in a large cell, where
large_cell.py has read them.  Across a surface they do not enter.
DIRECTIONS.  The polarisability of a film or slab for a field along it and for one across it, against DFT, how far apart
the two errors are, in points, and the first polarisability over the second: head to tail, dipoles help each other; side
by side, they hold each other down.  Over the units with a field along them.  A latent-charge model's is taken two ways:
  - its atoms' answer as it comes, to the applied field and nothing else;
  - by uiu's authors (their extract.py for the water surface): times eps_e = eps_inf / (1 + its own chi in the liquid).
    Told nothing it answers the field outside; told, across, the field inside, the outside one over eps_inf.
    (29 Dec 2026, evening: the first tables had the atoms' answer alone and called it the authors'.)
The points apart tell whether a model's dipoles see each other, however polarisable it is: a one-layer film's is about
s / (1 - 0.19 s) along and s / (1 + 0.43 s) across at s times the right polarisability of a molecule, which from s = 0.6
up keeps the two errors within 14 points.
THE LABEL ALONG.  VASP's Born charges have to sum to zero over a unit.  The miss, e an atom (the length of the vector,
rms over units and field directions); and every arm's error along, by b3_read.py's answer, with the miss left in, spread
over all atoms, or put on the O atoms.  Where the order of the arms depends on that, the label decides nothing.
FREE O-H.  The response of the bonds that point out of a surface (interface_read.hydrogens) to a field across: on their
H atoms along the normal, and per stretch of the bond (dM_z/dr with the molecule's centre of mass at rest), which is
what vibrational spectroscopy of a surface sees.  The films: all their O-H bonds, per stretch.  Told nothing: the field
in the vacuum alone; told: the field inside.
Errors over DFT's rms, means of the seeds.  Ours over a rival with the middle 90 % over the choice of units."""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import b3_read as B                                                                    # noqa: E402
import interface_read as IR                                                            # noqa: E402
import phaseb_read as PR                                                               # noqa: E402
import sc_read as SR                                                                   # noqa: E402

M_H = 1.008 / (1.008 + 15.999)
WAYS = (("told nothing", ("vacuum",)), ("told", ("recipe", "inside")))


def directions(t, runs):
    """{arm: {along, across: error; ratio: along over across}} over the units with a field along them; "dft": DFT's."""
    k = t["inplane"]
    a, c = t["alpha_xy"].mean(1), t["alpha"][k]
    out = {"dft": {"along": 0.0, "across": 0.0, "ratio": float(np.mean(a / c))}}
    for arm, seeds in runs.items():
        if any("alpha_xy" not in p or not np.any(p["alpha"]) for p in seeds):         # none, or MACE-LES's nothing
            continue
        x, z = np.stack([p["alpha_xy"][k].mean(1) for p in seeds]), np.stack([p["alpha"][k] for p in seeds])
        out[arm] = {"along": float(np.mean(x / a - 1)), "across": float(np.mean(z / c - 1)),
                    "ratio": float(np.mean(x / z))}
    return out


def authors(t, runs, home, eps_inf):
    """{arm: {eps_e, along, across, told: errors}} of the arms with a recipe: the atoms' answer times each seed's eps_e,
    and across once more with the field inside handed over."""
    out, k = {}, t["inplane"]
    a, c = t["alpha_xy"].mean(1), t["alpha"][k]
    for arm, seeds in runs.items():
        if not arm.startswith("fs_") or B.kind_of(arm) or any(not np.any(p.get("alpha", 0)) for p in seeds):
            continue
        e = np.array([eps_inf / (1 + x["chi"]) for x in home[arm]])
        along = float(np.mean([f * p["alpha_xy"][k].mean(1) / a for f, p in zip(e, seeds)]))
        across = float(np.mean([f * p["alpha"][k] / c for f, p in zip(e, seeds)]))
        out[arm] = {"eps_e": float(e.mean()), "along": along - 1, "across": across - 1, "told": across / eps_inf - 1}
    return out


def home_and_away(S, runs, home):
    """{quantity: {arm: {where: error, or None}}}; along the films: over those with a field along them."""
    films = [s for s in S if s != "slab"]
    flat, sc = [s for s in films if S[s]["along"] is not None], B.score(S, runs)
    D = [directions(S[s], {a: [p[s] for p in r] for a, r in runs.items()}) for s in flat]
    out = {k: {} for k in ("polarisability", "forces in a field", "net force", "torque")}

    def mean(v):
        return float(np.mean(v)) if v and None not in v else None
    for a, seeds in runs.items():
        def read(r, sets, a=a):
            v = B.reading(sc, a, sets, r) if sets else None
            return v if v != 1 else None                                               # 1: plain MACE has no answer

        def liquid(k, w, a=a):
            return mean([x[k].get(w) for x in home[a]])
        t = S["slab"]
        slab = [np.mean(p["slab"]["alpha"][t["ok"]] / t["alpha"][t["ok"]]) - 1 for p in seeds
                if np.any(p["slab"].get("alpha", 0))]
        x = {w: mean([d[a][w] if a in d else None for d in D]) for w in ("along", "across")}
        out["polarisability"][a] = {"liquid": liquid("alpha", "liquid, chi") / 100 if slab else None,
                                    "films along": x["along"], "films across": x["across"], "slabs across": mean(slab)}
        out["forces in a field"][a] = {"liquid": liquid("field", "liquid, field inside given"),
                                       "films along": read("along", flat), "films across": read("across", films),
                                       "slabs across": read("across", ["slab"])}
        for name, k in (("net force", "net"), ("torque", "torque")):
            out[name][a] = {"liquid": liquid("forces", f"liquid, {k}"), "films": read(k, films),
                            "slabs": read(k, ["slab"])}
    return out


def by_hand(S, eps_inf):
    """{where: the error of its polarisability} of a sheet of dielectric in place of every film and slab."""
    c = PR.test_cells()
    v = abs(np.linalg.det(c["cell"])) / (c["positions"].shape[1] // 3) / (4 * np.pi)            # per molecule
    n = {s: len(S[s]["X"][0]) for s in S}
    across = {s: float(np.mean(n[s] * v * (1 - 1 / eps_inf) / t["alpha"][t["ok"]])) - 1 for s, t in S.items()}
    along = [float(np.mean(n[s] * v * (eps_inf - 1) / t["alpha_xy"].mean(1))) - 1 for s, t in S.items()
             if t["along"] is not None]
    flat = [across[s] for s, t in S.items() if t["along"] is not None]
    return {"liquid": 0.0, "films along": float(np.mean(along)), "films across": float(np.mean(flat)),
            "slabs across": across["slab"], "each across": across}


def in_a_large_cell(S, runs, home):
    """{arm: {liquid, films along: (LES's own Born charges' error, that of the same as in a large cell)}}."""
    flat, out = [s for s in S if s != "slab" and S[s]["along"] is not None], {}
    for arm, seeds in runs.items():
        if arm not in home or not all("liquid, large cell" in x["field"] for x in home[arm]):
            continue
        r = out[arm] = {"liquid": tuple(float(np.mean([x["field"][k] for x in home[arm]]))
                                        for k in ("liquid, field inside given", "liquid, large cell"))}
        if all("large cell" in p[s]["along"] for p in seeds for s in flat):
            r["films along"] = tuple(float(np.mean([IR.rel(p[s]["along"][k][S[s]["inplane"]] - S[s]["along"],
                                                           S[s]["along"]) for p in seeds for s in flat]))
                                     for k in ("recipe", "large cell"))
    return out


def label_along(t, runs):
    """(the miss, {arm: {where the miss goes: error along}})."""
    T, n = t["along"], t["along"].shape[-2]
    miss, ox = T.sum(-2, keepdims=True) / n, (np.arange(n) % 3 == 0)[:, None]
    labels, out = {"left in": T, "over all": T - miss, "on the O": T - np.where(ox, 3 * miss, 0.0)}, {}
    for arm, seeds in runs.items():
        way = B.answers(arm, seeds[0])[1]
        if way:
            out[arm] = {k: float(np.mean([IR.rel(p["along"][way][t["inplane"]] - y, y) for p in seeds]))
                        for k, y in labels.items()}
    return float(np.sqrt(np.mean(np.sum(miss ** 2, -1)))), out


def bonds(t, slab=True):
    """({reading: f(F, u)}, [how many free, bonded]): F (3n, 3) on unit u's free or bonded H atoms, along the normal,
    and per stretch of the same bonds and of all."""
    side, every = np.sqrt(t["area"]), np.flatnonzero(np.arange(t["P"].shape[1]) % 3)
    H = [IR.hydrogens(p, np.diag([side, side, t["Lz"]])) for p in t["P"]]

    def stretch(F, u, i):
        f, X = F.reshape(-1, 3, 3), np.asarray(t["X"][u])
        d = X[:, 1:] - X[:, :1]
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        return (d * ((1 - M_H) * f[:, 1:] - M_H * f[:, :1])).sum(-1)[i // 3, i % 3 - 1]
    out = {}
    for j, kind in enumerate(("free", "bonded") if slab else ()):
        out[f"{kind} O-H, on H"] = lambda F, u, j=j: F[H[u][j], 2]
        out[f"{kind} O-H, per stretch"] = lambda F, u, j=j: stretch(F, u, H[u][j])
    out["all O-H, per stretch"] = lambda F, u: stretch(F, u, every)
    return out, [sum(len(H[u][j]) for u in t["ok"]) for j in (0, 1)]


def hydrogen(t, runs, me, slab=True, draws=None):
    """({reading: {arm: {told nothing, told: [error, ours over it, low, high]}}}, how many free and bonded)."""
    ok, (read, count) = t["ok"], bonds(t, slab)
    rng, n, out = np.random.default_rng(B.SEED), len(ok), {}
    w = np.stack([np.ones(n)] + [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(draws or B.DRAWS)])
    for name, f in read.items():
        T = [f(t["across"][u], u) for u in ok]
        den = np.array([np.sum(x ** 2) for x in T])

        def error(seeds, way):                                               # by draw, the first the units as they are
            num = [[np.sum((f(p["across"][way][u], u) - x) ** 2) for u, x in zip(ok, T)] for p in seeds]
            return np.mean([np.sqrt((w @ np.array(s)) / (w @ den)) for s in num], 0)
        mine = error(runs[me], "vacuum")
        out[name] = {me: {"told nothing": [float(mine[0])]}}
        for arm, seeds in runs.items():
            for said, ways in WAYS:
                way = [k for k in ways if k in seeds[0]["across"]]
                if arm != me and way:
                    x = error(seeds, way[0])
                    r = mine / np.where(x > 0, x, np.nan)
                    q = np.quantile(r, (0.05, 0.95))
                    out[name].setdefault(arm, {})[said] = [float(v) for v in (x[0], r[0], *q)]
    return out, count


def report(fresh, first, home, me):
    """(lines, results): fresh, first: (sets, runs) of b3_read.now_runs and phase_a_runs; home: sc_read.at_home's."""
    L, res = ["Beside the rule (scripts/b3_side.py says what is what)", "", "home (the liquid) and away"], {}
    res["home and away"] = H = home_and_away(*fresh, home)
    H["polarisability"]["by hand"] = by_hand(fresh[0], PR.load_truth()["eps_train"])
    for k, arms in H.items():
        cols = list(arms[me])
        L.append(f"  {k + (', %' if k == 'polarisability' else ''):22s}" + "".join(f"{c:>14s}" for c in cols))
        f = (lambda v: f"{100 * v:+.1f}") if k == "polarisability" else (lambda v: f"{v:.3f}")
        L += [f"    {a:20s}" + "".join(f"{'-' if x[c] is None else f(x[c]):>14s}" for c in cols)
              for a, x in arms.items()]

    res["large cell"] = in_a_large_cell(*fresh, home)
    if res["large cell"]:
        L += ["", "forces in a field: LES's own Born charges -> the same arms' as in a large cell"]
    L += [f"    {a:20s}" + "   ".join(f"{k} {x:.3f} -> {y:.3f}" for k, (x, y) in r.items())
          for a, r in res["large cell"].items()]

    def on(R, s):
        return {a: [p[s] for p in seeds] for a, seeds in R.items()}
    for s, t in fresh[0].items():
        if t["along"] is None:
            continue
        runs = on(fresh[1], s)
        d, (miss, e) = directions(t, runs), label_along(t, runs)
        w = authors(t, runs, home, PR.load_truth()["eps_train"])
        res[s] = {"units": t["inplane"].tolist(), "directions": d, "authors": w, "miss_e": miss, "along": e}
        L += ["", f"{s}, units {', '.join(map(str, t['inplane']))}: DFT {d['dft']['ratio']:.2f} times as polarisable "
              f"along as across; its Born charges miss their sum rule by {miss:.3f} e an atom",
              f"{'polarisability:':20s}{'along':>9s}{'across':>9s}{'apart':>7s}{'ratio':>7s} | error along, the miss "
              "left in, over all atoms, on the O"]
        for a in e:
            x = d.get(a)
            L.append(f"{a:20s}" + (f"{100 * x['along']:+7.1f} %{100 * x['across']:+7.1f} %"
                                   f"{100 * (x['across'] - x['along']):+7.0f}{x['ratio']:7.2f}" if x else " " * 32)
                     + " | " + "".join(f"{v:8.3f}" for v in e[a].values()))
        L += ["  the same by uiu's authors, times eps_e:"] + [
            f"{a:20s}{100 * x['along']:+7.1f} %{100 * x['across']:+7.1f} %{100 * (x['across'] - x['along']):+7.0f}"
            f"{'':7s} | eps_e {x['eps_e']:.3f}; told the field inside: across {100 * x['told']:+.1f} %"
            for a, x in w.items()]
    for title, (T, R), s in (("fresh slabs", fresh, "slab"), ("Phase A's slabs", first, "slab"),
                             *((s, fresh, s) for s in fresh[0] if s != "slab")):
        h, n = hydrogen(T[s], on(R, s), me, s == "slab")
        res.setdefault(title, {})["errors"] = h
        L += ["", title + (f": {n[0]} free O-H bonds, {n[1]} bonded" if s == "slab" else "")
              + "; error, and ours over it (90 % over the units)"]
        if s == "slab":
            res[title].update(free=n[0], bonded=n[1])
        for name, r in h.items():
            L.append(f"  {name}: ours {r[me]['told nothing'][0]:.3f}")
            L += [f"    {a:20s}" + "   ".join("{} {:.3f}, {:.2f} ({:.2f}-{:.2f})".format(k, *v) for k, v in x.items())
                  for a, x in r.items() if a != me]
    return L, res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", default="oursd")
    a = ap.parse_args()
    os.chdir(B.REPO)
    B.write("side", *report(B.now_runs(a.ours), B.phase_a_runs(a.ours), SR.at_home(a.ours), a.ours))


if __name__ == "__main__":
    main()
