#!/usr/bin/env python
"""hfo2_score.py -- every arm on HfO2's (111) films against DFT (29 Dec 2026; notes/hfo2-films.md).  Login node, env ec:

    python scripts/hfo2_score.py              # results/hfo2/score.txt, score.json: the films whose DFT is there
    python scripts/hfo2_score.py predicted    # results/hfo2/predicted.txt: what the arms say, before any DFT

THE ARMS.  ours: our electrostatics (scripts/ions_c.py), from positions alone.  by hand: a sheet of dielectric as thick
as its layers, eps_inf = 5.365 given, and the calibration cells' mean charge on every Hf and every O.  uiu, uQiu,
maceles_u, maceles, mace: the published models (baselines/mace/hfo2_read.py).

POLARISABILITY of a film for a field along it and for the field in the vacuum across it: mean error in %, and how many
points the two errors are apart.  uiu and uQiu as their authors take it: their atoms' own times eps_e = eps_inf / (1 +
chi), eps_inf = 5.365 given and chi their own in the bulk; told nothing, and told the field inside, which is the
vacuum's over eps_inf.
FIELD FORCES, every atom's force per unit field: rms error over DFT's rms.  The learned charges by their authors'
recipe, sqrt(eps_e) Z E, E the field in the vacuum (told nothing) or the field inside, handed over (told); Z as in a
large cell (large_cell.born).  outer Hf: across films of 3 and 4 layers, the force on the Hf of the two outer layers
over that on the others, which no overall number changes.
AT ZERO FIELD, the published models alone (ours needs MACE trained on the rest first): the atoms' forces, rms error; the
field that would mend a model's forces best, V/A in the vacuum, rms: how wrong it has the pull of the film's own field;
and the energy of making the film out of the bulk's unit cell, mJ/m^2 of both faces, rms and mean error.  The latent
charges do not add up to zero, so their energies hold for DFT's 20 A of vacuum alone; predicted says how fast they grow
with it."""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import hfo2_film as HF                                                                 # noqa: E402

PUBLISHED = ("uiu", "uQiu", "maceles_u", "maceles", "mace")
EPS_INF = 5.365
KINDS = tuple((n, tuple(range(i * HF.FRAMES, (i + 1) * HF.FRAMES))) for i, n in enumerate(HF.LAYERS))


def truth():
    """{film k: {along, across, Z, F, E}} of the films whose DFT is there, and the bulk's energy a formula unit."""
    out = {}
    for k in range(HF.SETS["film"]):
        p = os.path.join(HF.DFT, f"film_{k}.npz")
        if os.path.exists(p):
            z = np.load(p)
            if np.abs(z["x"] - HF.unit("film", k)["x"]).max() > 1e-6:
                raise SystemExit(f"{p}: not the film that was sampled")
            out[k] = {**HF.answers(z), "F": z["e_F"], "E": float(z["e_E"])}
    b = os.path.join(HF.DFT, "bulk_0.npz")
    return out, float(np.load(b)["e_E"]) / 4 if os.path.exists(b) else None


def area(k):
    c = HF.unit("film", k)["cell"]
    return float(np.linalg.norm(np.cross(c[0], c[1])))


# ------------------------------------------------------------------ the arms: {film k: {along, across, fields, ...}}
def ours():
    z, out = np.load(os.path.join(HF.PRED, "ours.npz")), {}
    for n, K in KINDS:
        for i, k in enumerate(K):
            r = HF.answers({"cell": HF.unit("film", k)["cell"], "eps": z[f"eps{n}"][i], "Z": z[f"Z{n}"][i]})
            out[k] = {"along": r["along"], "across": r["across"], "fields": {"told nothing": r["Z"]}}
    return out


def by_hand():
    c = np.load(HF.CELLS)
    m, layer, out = int(c["n_cal"]), float(np.load(HF.FILMS)["layer"]), {}
    z = np.trace(c["Z"][:m], axis1=1, axis2=3) / 3
    q = [float(z[c["hf"][:m] == s].mean()) for s in (True, False)]
    for n, K in KINDS:
        for k in K:
            V, hf = n * layer * area(k), HF.unit("film", k)["hf"]
            Z = np.where(hf, *q)[None, :, None] * np.eye(3)[:, None]
            Z = Z - Z.mean(1, keepdims=True)
            Z[2] /= EPS_INF
            out[k] = {"along": V * (EPS_INF - 1) / (4 * np.pi), "across": V * (1 - 1 / EPS_INF) / (4 * np.pi),
                      "fields": {"told nothing": Z}}
    return out


def published(arm):
    z, out = np.load(os.path.join(HF.PRED, f"{arm}.npz")), {}
    eps = float(z["eps_inf"])
    eps_e = eps / (1 + 4 * np.pi * float(z["bulk_alpha"]) / float(z["bulk_V"]))
    for n, K in KINDS:
        for i, k in enumerate(K):
            x = out[k] = {"F": z[f"F{n}"][i], "E": float(z[f"E{n}"][i]), "bulk": float(z["bulk_E"]) / 4, "fields": {},
                          "slope": float(z[f"slope{n}"][i]) if f"slope{n}" in z.files else 0.0}
            a = eps_e * float(z[f"alpha{n}"][i])
            if a:
                x.update(along=a, across=a, told=a / eps)
            if arm != "mace":
                Z, hf = z[f"Z{n}"][i] - z[f"Z{n}"][i].mean(1, keepdims=True), HF.unit("film", k)["hf"]
                Z = Z * (-1 if Z[[0, 1], :, [0, 1]][:, ~hf].mean() > 0 else 1) * np.sqrt(eps_e)     # O is negative
                x["fields"] = {"told nothing": Z[:3], "told": np.concatenate([Z[:2], Z[3:] / eps])}
    return out


def arms_there():
    there = lambda f: os.path.exists(os.path.join(HF.PRED, f"{f}.npz"))                    # noqa: E731
    return {**({"ours": ours()} if there("ours") else {}), "by hand": by_hand(),
            **{p: published(p) for p in PUBLISHED if there(p)}}


# ----------------------------------------------------------------------------------------------------------- the scores
def surface(k, E, bulk):
    """mJ/m^2 of both faces: the film's energy less as much of the bulk's unit cell."""
    return HF.MJ_M2 * (E - int(HF.unit("film", k)["hf"].sum()) * bulk) / (2 * area(k))


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def outer(K, Z):
    """{film k: its answers Z (3, n, 3)}: the outer Hf's force across over the inner's, the mean over the films that
    have inner ones; None without any."""
    r = []
    for k in K:
        u = HF.unit("film", k)
        z = Z[k][2, u["hf"], 2][np.argsort(u["x"][u["hf"], 2])]
        if len(z) > 8:                                                                # four Hf a layer
            r.append(np.concatenate([z[:4], z[-4:]]).mean() / z[4:-4].mean())
    return float(np.mean(r)) if r else None


def score(T, bulk, arms):
    """{arm: readings} over the films in T."""
    out = {}
    for name, x in arms.items():
        r, first = out.setdefault(name, {}), x[next(iter(T))]

        def off(key, direction):
            return 100 * float(np.mean([x[k][key] / T[k][direction] - 1 for k in T]))
        if "along" in first:
            r.update({"alpha along": off("along", "along"), "alpha across": off("across", "across")})
            r["alpha apart"] = r["alpha across"] - r["alpha along"]
        if "told" in first:
            r["alpha across, told"] = off("told", "across")
        for how, row in first["fields"].items():
            for w, s in (("along", slice(0, 2)), ("across", slice(2, 3))):
                if w == "across" or how == "told nothing":
                    D = np.concatenate([T[k]["Z"][s].ravel() for k in T])
                    F = np.concatenate([x[k]["fields"][how][s].ravel() for k in T])
                    r[f"field {w}" + (", told" if how == "told" else "")] = rms(F - D) / rms(D)
        if first["fields"] and outer(T, {k: x[k]["fields"]["told nothing"] for k in T}):
            r["outer Hf"] = outer(T, {k: x[k]["fields"]["told nothing"] for k in T})
        if "F" in first:
            d = {k: x[k]["F"] - T[k]["F"] for k in T}
            r["forces"] = rms(np.concatenate([v.ravel() for v in d.values()]))
            r["missing field"] = rms([(d[k] * T[k]["Z"][2]).sum() / (T[k]["Z"][2] ** 2).sum() for k in T])
            if bulk is not None:
                e = [surface(k, x[k]["E"], x[k]["bulk"]) - surface(k, T[k]["E"], bulk) for k in T]
                r["surface"], r["surface, mean"] = rms(e), float(np.mean(e))
    return out


COLUMNS = (("alpha along", "+.0f"), ("alpha across", "+.0f"), ("alpha apart", "+.0f"), ("alpha across, told", "+.0f"),
           ("field along", ".3f"), ("field across", ".3f"), ("field across, told", ".3f"), ("outer Hf", ".2f"),
           ("forces", ".3f"),
           ("missing field", ".3f"), ("surface", ".0f"), ("surface, mean", "+.0f"))


def table(rows):
    L = [f"{'':12s}" + "".join(f"{c:>{max(len(c), 7) + 2}s}" for c, _ in COLUMNS)]
    for name, r in rows.items():
        cells = [(format(r[c], f) if c in r else "-", max(len(c), 7) + 2) for c, f in COLUMNS]
        L.append(f"{name:12s}" + "".join(f"{t:>{w}s}" for t, w in cells))
    return L


def run_score(a):
    T, bulk = truth()
    if not T:
        raise SystemExit(f"no film's DFT in {HF.DFT} yet (run_hfo2_vasp.sh)")
    A = arms_there()
    res = {"films": sorted(T), "all": score(T, bulk, A)}
    L = [f"HfO2's (111) films against DFT (scripts/hfo2_score.py says what is what): {len(T)} of {HF.SETS['film']}",
         "alpha: errors in %; field: error over DFT's rms; forces eV/A; missing field V/A; surface mJ/m^2", "",
         *table(res["all"])]
    for n, K in KINDS:
        S = {k: T[k] for k in K if k in T}
        if S:
            res[f"{n} layers"] = score(S, bulk, A)
            r = [S[k]["along"] / S[k]["across"] for k in S]
            o = outer(S, {k: S[k]["Z"] for k in S})
            res[f"{n} layers"]["dft"] = {"ratio": float(np.mean(r)), "outer Hf": o}
            L += ["", f"{n} layers, {len(S)} films: DFT {np.mean(r):.2f} times as polarisable along as across"
                  + (f", outer Hf {o:.2f}" if o else ""), *table({a: res[f"{n} layers"][a] for a in A})]
    open(os.path.join(HF.OUT, "score.txt"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(HF.OUT, "score.json"), "w"), indent=1)
    print("\n".join(L))


def run_predicted(a):
    L = ["What the arms say of the films before any DFT (scripts/hfo2_score.py predicted); means of 4 frames",
         "polarisability along and across, A^3 (told: the field inside); energy of making the film, mJ/m^2; and by how",
         "much every A of vacuum more raises it", "",
         f"{'':12s}{'layers':>7s}{'along':>9s}{'across':>9s}{'told':>9s}{'ratio':>7s}{'outer Hf':>10s}{'surface':>9s}"
         f"{'per A':>7s}"]
    for name, x in arms_there().items():
        def cell(k, r):
            v = {**r, **({"ratio": r["along"] / r["across"]} if "along" in r else {})}
            if "E" in r:
                v.update(surface=surface(k, r["E"], r["bulk"]), slope=HF.MJ_M2 * r["slope"] / (2 * area(k)))
            if r["fields"] and outer([k], {k: r["fields"]["told nothing"]}):
                v["outer"] = outer([k], {k: r["fields"]["told nothing"]})
            return v
        for n, K in KINDS:
            t, rows = f"{name:12s}{n:7d}", [cell(k, x[k]) for k in K]
            for c, w, f in (("along", 9, ".1f"), ("across", 9, ".1f"), ("told", 9, ".1f"), ("ratio", 7, ".2f"),
                            ("outer", 10, ".2f"), ("surface", 9, ".0f"), ("slope", 7, ".0f")):
                t += f"{format(np.mean([r[c] for r in rows]), f) if c in rows[0] else '-':>{w}s}"
            L.append(t)
    open(os.path.join(HF.OUT, "predicted.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("score", "predicted"), default="score")
    a = ap.parse_args()
    os.chdir(REPO)
    {"score": run_score, "predicted": run_predicted}[a.cmd](a)


if __name__ == "__main__":
    main()
