#!/usr/bin/env python
"""ions_width.py -- one smearing width and a film's outermost layer (30 Dec 2026; notes/hfo2-films.md section 11).
EXPLORATORY: every number here was made after the films had been scored.  CPU, env ec:

    python scripts/ions_width.py scan       # 10 min: the charges' width turned, the nine charge numbers refitted
    python scripts/ions_width.py refit      # 45 min: every number refitted, two ways
    python scripts/ions_width.py            # results/hfo2/width.txt from width.json, 5 min

WHAT IS TURNED.  scripts/ions_c.py smears the charges' field at the dipoles with one width and the dipoles' field at
each other with another, and fits both, with 75 more numbers, on 12 bulk cells: 2.055 and 1.104 A.  In water both are
given (0.75 and 1.225 A).  The Niflheim session found on 30 Dec that the first at 1.85 A, with the charge numbers
refitted on the same cells, more than halves our error on the films' atoms across.
WHY IT MATTERS AT A SURFACE.  A charge smeared over 2 A at the outermost atoms hangs out of the film, where the field is
5.4 times what it is inside ("felt": the field on the smeared charges over that in the vacuum, along the normal).
refit asks what the bulk alone says of it, and whether the design or its calibration fails:
  held      the width kept at 1.85 A, the other 76 numbers refitted on the 12 cells;
  films     all 77 refitted on the 12 cells and the four films of two layers.  Films of 3 and 4 layers stay out."""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import hfo2_film as HF                                                                 # noqa: E402
import hfo2_score as S                                                                 # noqa: E402
import ions_c as I                                                                     # noqa: E402

OUT = "results/hfo2/width"
QD, DD = I.AT["widths"].start, I.AT["widths"].start + 1                            # the charges' width, the dipoles'
CHARGES = np.r_[I.AT["q"], I.AT["flux"]]
SCAN, HELD, LAM = (1.5, 1.6, 1.7, 1.75, 1.8, 1.85, 1.9, 2.0, 2.2), 1.85, 1e-3


def turned(p, C, width):
    """p with the charges' width at width and its charge numbers refitted on the cells C.  The Born charges are linear
    in them once all else is given, so one step does it."""
    p, nk = np.array(p, float), I.pad_to(C)
    p[QD], p[CHARGES] = width, 0.0
    H, g = np.diag(np.where(CHARGES == 0, 0.0, I.RIDGE)), np.zeros(len(CHARGES))
    for c in C:
        a, s = I.args_of(c, nk), 1 / I.W_Z / np.sqrt(9 * len(c["x"]))
        J = np.stack([s * np.asarray(I.bulk(I.jnp.asarray(p + e), *a)[0]).ravel() for e in np.eye(I.N_PAR)[CHARGES]])
        H, g = H + J @ J.T, g + J @ (s * c["Z"].ravel())
    p[CHARGES] = np.linalg.solve(H, g)
    return p


def labelled(frames):
    """the films as cells to calibrate on: DFT's own box, Born charges and eps.  Along and across count alike: each
    direction's Born charges by their own size over the bulk's, eps as if the box held no vacuum."""
    out, layer = [], float(np.load(I.FILMS)["layer"])
    size = S.rms(np.stack([c["Z"] for c in I.cells("fit")]))
    for k in frames:
        z, u = np.load(os.path.join(HF.DFT, f"film_{k}.npz")), HF.unit("film", k)
        full = S.area(k) * HF.LAYERS[k // HF.FRAMES] * layer
        out.append({**{v: u[v] for v in ("x", "cell", "hf")}, "Z": np.array(z["Z"], float), "eps": np.array(z["eps"]),
                    "wZ": np.array([size / S.rms(d) for d in z["Z"]])[:, None, None],
                    "we": abs(np.linalg.det(u["cell"])) / full})
    return out


def ways():
    """{name: (start, the directions that may move, what is fitted)}."""
    p, C = I.params(), I.cells("fit")
    held = p.copy()
    held[QD] = HELD
    return {"held": (held, np.delete(np.eye(I.N_PAR), QD, 1), C), "films": (p, None, C + labelled(range(HF.FRAMES)))}


def judge(p, T):
    """the held-out bulk cells and the films in T: hfo2_score.py's readings of the numbers p."""
    r, x, felt = I.errors(p, I.cells("held")), {}, {}
    bare = np.array(p, float)
    bare[CHARGES] = 0.0
    bare[0] = 1.0                                                                      # +1 on Hf, -1/2 on O, no flux
    for k in T:
        u = HF.unit("film", k)
        a = I.args_of(u)
        Z, e = (np.asarray(v) for v in I.bulk(I.jnp.asarray(p), *a))
        w = HF.answers({"cell": u["cell"], "eps": e, "Z": Z})
        x[k] = {"along": w["along"], "across": w["across"], "fields": {"told nothing": w["Z"]}}
        f = np.asarray(I.bulk(I.jnp.asarray(bare), *a)[0])[2, :, 2] / np.where(u["hf"], 1.0, -0.5) / e[2, 2]
        for n, i in S.kinds(k).items():
            felt.setdefault(n, []).extend(f[i])
    s = S.score(T, None, {"x": x})["x"]
    by = [S.score({k: T[k] for k in K if k in T}, None, {"x": x})["x"]["field across"] for _, K in S.KINDS
          if any(k in T for k in K)]
    return {"widths": [float(p[QD]), float(p[DD])], "Born": r["rms"], "eps": r["eps_mean"], "spread": r["eps_spread"],
            **{k: s.get(k) for k in ("alpha along", "alpha across", "field along", "field across", "outer Hf")},
            "faces": [(S.grows(x, T, w) or (0, np.nan))[1] for w in ("along", "across")], "by layers": by,
            "felt": {n: float(np.mean(v)) for n, v in felt.items() if v}}


def table(R, T):
    L = ["One smearing width and a film's outermost layer (scripts/ions_width.py says what is what); EXPLORATORY",
         "bulk: 40 held-out cells.  films: errors as in score.txt; the faces' share of the polarisability in A^3", "",
         f"{'':24s}{'widths, A':>13s}{'Born, e':>9s}{'eps_inf':>14s} | {'alpha along':>11s}{'across':>8s}"
         f"{'field along':>13s}{'across':>8s}{'by layers':>20s}{'outer Hf':>10s}{'faces along':>13s}{'across':>8s}"]
    for n, r in R.items():
        L.append(f"{n:24s}{r['widths'][0]:7.3f}{r['widths'][1]:6.3f}{r['Born']:9.3f}{r['eps']:+8.2f}{r['spread']:6.2f}"
                 f" | {r['alpha along']:+11.1f}{r['alpha across']:+8.1f}"
                 f"{r['field along']:13.3f}{r['field across']:8.3f}"
                 f"{'  ' + ' '.join(f'{v:.3f}' for v in r['by layers']):>20s}{r['outer Hf']:10.2f}"
                 f"{r['faces'][0]:+13.1f}{r['faces'][1]:+8.1f}")
    g = [S.grows(T, T, w)[1] for w in ("along", "across")]
    L += [f"{'DFT':24s}{'':84s}{S.outer(T, {k: T[k]['Z'] for k in T}):10.2f}{g[0]:+13.1f}{g[1]:+8.1f}", "",
          f"{'felt':24s}" + "".join(f"{w:>13s}" for w in S.kinds(0))]
    return L + [f"{n:24s}" + "".join(f"{r['felt'].get(w, np.nan):13.3f}" for w in S.kinds(0)) for n, r in R.items()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("scan", "refit", "table"), default="table")
    a = ap.parse_args()
    os.chdir(I.REPO)
    d = json.load(open(OUT + ".json"))["p"] if os.path.exists(OUT + ".json") else {}
    new = ((f"charges alone, {w} A", lambda w=w: turned(I.params(), I.cells("fit"), w)) for w in SCAN) \
        if a.cmd == "scan" else ((f"refit, {n}", lambda q=q: I.fit(q[2], q[0], S=q[1], lam=LAM))
                                 for n, q in ways().items()) if a.cmd == "refit" else ()
    for n, f in new:
        d[n] = [float(v) for v in f()]
        json.dump({"p": d}, open(OUT + ".json", "w"), indent=1)
        print(f"{n}: done", flush=True)
    T, _ = S.truth()
    R = {"as it was scored": judge(I.params(), T), **{n: judge(np.array(p), T) for n, p in sorted(d.items())}}
    L = table(R, T)
    json.dump({"p": d, "read": R}, open(OUT + ".json", "w"), indent=1)
    open(OUT + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
