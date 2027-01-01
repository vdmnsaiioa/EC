#!/usr/bin/env python
"""ions_coord.py -- would a polarisability that knows its coordination mend the films?  (Vadic's idea, 30 Dec 2026;
notes/hfo2-films.md section 13).  EXPLORATORY: every number here was made after the films had been scored.  CPU, env ec:

    python scripts/ions_coord.py fit bulk     # an hour: the variants, calibrated on the 12 bulk cells
    python scripts/ions_coord.py fit films    # 25 min: on these and the four films of two layers
    python scripts/ions_coord.py              # results/hfo2/coord.txt from coord.json, 10 min
    python scripts/ions_coord.py new          # results/hfo2/coord_new.txt: the same numbers on section 14's eight new
                                              # films, 2 min

THE TERMS, beside the 77 numbers of scripts/ions_c.py.  N counts an ion's unlike neighbours, each 1 below 2.6 A and 0
above 3.2 A, less the calibration cells' mean (7.28 on Hf, 3.64 on O); v is the sum of the unit vectors to them:
  vv       beta(Z) v v^T in C, 2 numbers
  gamma    gamma(Z) N^2 in C, 2
  w        N times a second set of C's radial functions, 64
  flux     N of either end times a second set of the charge transfer's radial functions, 16
"low": no new number, but the bulk's Hf with 6 O or fewer and O with 2 Hf or fewer count 16 times in the calibration.
THE FIT starts at the calibration as it is (bulk: ions_c.py's; films: ions_width.py's) with the new numbers at 0, held
there by the same weak ridge as C.  The slopes are taken once and shared by the variants (a chord fit); where the
conclusion rests on one, again at its answer (AGAIN).
new (1 Jan 2027).  The fits were committed on 31 Dec, before any DFT of the new films existed, so for them these numbers
are blind.  Which variant one then points at is not: there are twelve."""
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
import ions_width as W                                                                 # noqa: E402

jax, jnp, NR = I.jax, I.jnp, I.NR
OUT, REF, LOW = "results/hfo2/coord", (7.28, 3.64), 16
NEW, _n = {}, I.N_PAR
for _k, _s in (("vv", 2), ("gamma", 2), ("w", 8 * NR), ("flux", 2 * NR)):
    NEW[_k], _n = slice(_n, _n + _s), _n + _s
FULL = _n
VARIANTS = {"C as it is": (), "beta v v^T": ("vv",), "gamma N^2": ("gamma",), "N w(r)": ("w",),
            "N in the charge transfer": ("flux",), "all four": ("vv", "gamma", "w", "flux")}
AGAIN = {("bulk", "gamma N^2"): 2, ("bulk", "N w(r)"): 1}


def counted(r):
    """how much of a neighbour at r counts."""
    return 0.5 * (1 + jnp.cos(jnp.pi * (jnp.clip(r, 2.6, 3.2) - 2.6) / 0.6))


def local(p, x, cell, hf, T):
    """ions_c.local with the new terms; p has FULL numbers."""
    q0, _, _, D, a = _plain(p[:I.N_PAR], x, cell, hf, T)
    off = ~(jnp.eye(x.shape[0], dtype=bool) & jnp.all(T == 0, 1)[:, None, None])
    r = jnp.sqrt((D ** 2).sum(-1))
    u, z = D / r[..., None], (~hf).astype(int)
    cut = jnp.where(off & (r < I.R_CUT), 1 + jnp.cos(jnp.pi * jnp.clip(r / I.R_CUT, 0, 1)), 0.0)
    B = jnp.exp(-((r[..., None] - I.CENTRE) / I.WIDTH) ** 2) * cut[..., None]
    f = jnp.where(off & (hf[:, None] != hf[None]), counted(r), 0.0)
    N, v = f.sum((0, 2)) - jnp.asarray(REF)[z], -(f[..., None] * u).sum((0, 2))
    w = jnp.einsum("ijmn,sijn->sijm", p[NEW["w"]].reshape(2, 2, 2, NR)[z[:, None], z[None]], B) * N[None, :, None, None]
    a = a + (p[NEW["gamma"]][z] * N ** 2 + w[..., 0].sum((0, 2)))[:, None, None] * jnp.eye(3)
    a = a + jnp.einsum("sij,sija,sijb->iab", w[..., 1], u, u)
    a = a + p[NEW["vv"]][z][:, None, None] * v[:, :, None] * v[:, None]
    g = p[NEW["flux"]].reshape(2, NR)
    flux = (B @ p[I.AT["flux"]] + (B @ g[0]) * N[None, :, None] + (B @ g[1]) * N[None, None, :])
    flux = flux * (hf[:, None] & ~hf[None])
    return q0, q0 + flux.sum((0, 2)) - flux.sum((0, 1)), flux, D, a


_plain = I.local


def extend():
    """ions_c.py with these terms, in this process: its functions then take FULL numbers."""
    I.local = local
    jax.clear_caches()


def pad(p):
    return np.r_[p, np.zeros(FULL - len(p))]


def moves(terms):
    """which numbers a variant fits."""
    return np.r_[np.arange(I.N_PAR), *[np.arange(NEW[t].start, NEW[t].stop) for t in terms]].astype(int)


def coordination(c):
    """every ion's unlike neighbours in a cell or film c."""
    D = c["x"][:, None] - c["x"][None]
    D = D - np.round(D @ np.linalg.inv(c["cell"])) @ c["cell"] + (I.images(c["cell"]) @ c["cell"])[:, None, None]
    return (np.asarray(counted(np.linalg.norm(D, axis=-1))) * (c["hf"][:, None] != c["hf"][None])).sum((0, 2))


def lacking(c):
    return np.where(c["hf"], coordination(c) < 6.5, coordination(c) < 2.5)


class Calibration:
    """the cells of a way to calibrate, the residual over them and its slopes."""

    def __init__(self, way):
        C = I.cells("fit") + (W.labelled(range(HF.FRAMES)) if way == "films" else [])
        nk = I.pad_to(C)
        self.units, self.start = [(c, I.args_of(c, nk)) for c in C], pad(I.start())
        self.ridge = np.zeros(FULL)
        self.ridge[I.AT["C"]] = self.ridge[I.AT["flux"]] = self.ridge[I.N_PAR:] = I.RIDGE
        self.ridge[I.AT["node"]] = 0.1 * I.RIDGE
        self.weight = np.ones(sum(9 * len(c["x"]) + 9 for c in C))

    def low(self):
        """counts the ions that lack neighbours LOW times."""
        s = [np.sqrt(np.where(lacking(c), LOW, 1.0)) for c, _ in self.units]
        self.weight = np.concatenate([np.r_[np.broadcast_to(v[None, :, None], (3, len(v), 3)).ravel(), np.ones(9)]
                                      for v in s])

    def residual(self, p):
        return self.weight * np.concatenate([I.residual(*I.bulk(jnp.asarray(p), *a), c) for c, a in self.units])

    def slopes(self, p, which):
        """(FULL, m): the residual's by the numbers which, zero for the others."""
        J = np.zeros((FULL, len(self.weight)))
        V = jnp.eye(FULL)[which]
        J[which] = self.weight * np.concatenate(
            [I.scaled(*I._tangents(jnp.asarray(p), *a, V), c) for c, a in self.units], 1)
        return J

    def fit(self, p, J, free, steps=25, lam=1e-3, tol=3e-4):
        """Gauss-Newton over the numbers free with the slopes J held fixed."""
        def cost(q, r):
            return float(r @ r + self.ridge @ (q - self.start) ** 2)
        r = self.residual(p)
        best, H = cost(p, r), J[free] @ J[free].T + np.diag(self.ridge[free])
        for _ in range(steps):
            g = J[free] @ r + (self.ridge * (p - self.start))[free]
            for _ in range(6):
                q = p.copy()
                q[free] -= np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-7), g)
                if q[0] > 1 and np.all((q[I.AT["widths"]] > 0.8) & (q[I.AT["widths"]] < 3.2)):
                    rn = self.residual(q)
                    if np.isfinite(rn).all() and cost(q, rn) < best:
                        break
                lam *= 5
            else:
                return p
            done = best - cost(q, rn) < tol * best
            p, r, best, lam = q, rn, cost(q, rn), max(lam / 3, 1e-6)
            if done:
                break
        return p


def run_fit(a):
    d = json.load(open(OUT + ".json"))["p"] if os.path.exists(OUT + ".json") else {}
    base = I.params() if a.way == "bulk" else np.array(json.load(open(W.OUT + ".json"))["p"]["refit, films"])
    C, every = Calibration(a.way), np.arange(FULL)
    J = C.slopes(pad(base), every)
    todo = {n: t for n, t in VARIANTS.items()}
    if a.way == "bulk":
        todo["low"] = ()
    for n, terms in todo.items():
        if n == "low":
            C.low()
            J = J * C.weight
        p = C.fit(pad(base), J, moves(terms))
        for _ in range(AGAIN.get((a.way, n), 0)):
            p = C.fit(p, C.slopes(p, moves(terms)), moves(terms))
        d[f"{a.way}: {n}"] = [float(v) for v in p]
        json.dump({"p": d}, open(OUT + ".json", "w"), indent=1)
        print(f"{a.way}: {n}: done", flush=True)


def by_coordination(p, C):
    """rms error of the Born charges on the held-out cells' ions by what they lack, e."""
    nk = I.pad_to(C)
    d = np.concatenate([(np.asarray(I.bulk(jnp.asarray(p), *I.args_of(c, nk))[0]) - c["Z"]).transpose(1, 0, 2)
                        for c in C])
    N, hf = np.concatenate([coordination(c) for c in C]), np.concatenate([c["hf"] for c in C])
    k = {"Hf, 6 or fewer": hf & (N < 6.5), "Hf, 8 or more": hf & (N >= 7.5), "O, 2 or fewer": ~hf & (N < 2.5),
         "O, 4 or more": ~hf & (N >= 3.5)}
    return {n: S.rms(d[i]) for n, i in k.items()}


def run_table(a):
    d, (T, _), held = json.load(open(OUT + ".json"))["p"], S.truth(), I.cells("held")
    P = {"bulk: as it was scored": pad(I.params()), **{k: np.array(v) for k, v in d.items()}}
    L = ["A polarisability that knows its coordination (scripts/ions_coord.py says what is what); EXPLORATORY",
         "calibrated on: the variant.  films: errors as in score.txt.  bulk: 40 held-out cells, Born charges, e", "",
         f"{'':34s}{'alpha along':>12s}{'across':>8s}{'field along':>13s}{'across, by layers':>21s}{'bulk':>8s}"
         f"{'Hf <= 6':>9s}{'>= 8':>7s}{'O <= 2':>8s}{'>= 4':>7s}{'beta':>13s}{'gamma':>13s}"]
    R = {}
    for n, p in P.items():
        r = R[n] = {**W.judge(p, T), "by coordination": by_coordination(p, held)}
        L.append(f"{n:34s}{r['alpha along']:+12.1f}{r['alpha across']:+8.1f}{r['field along']:13.3f}"
                 f"{' '.join(f'{v:.3f}' for v in r['by layers']):>21s}{r['Born']:8.3f}"
                 + "".join(f"{v:{w}.3f}" for v, w in zip(r["by coordination"].values(), (9, 7, 8, 7)))
                 + "".join(f"{' '.join(f'{v:+.2f}' for v in p[NEW[t]]) if p[NEW[t]].any() else '-':>13s}"
                           for t in ("vv", "gamma")))
        print(L[-1], flush=True)
    two = [(HF.unit("film", k), k) for k in range(HF.SETS["film"])]
    out = np.concatenate([coordination(u)[S.kinds(k)["outermost O"]] for u, k in two])
    fit = np.concatenate([coordination(c)[~c["hf"]] for c in I.cells("fit")])
    L += ["", f"O with 2 Hf or fewer: {100 * np.mean(out < 2.5):.0f} % of the films' outermost, "
          f"{100 * np.mean(fit < 2.5):.0f} % in the calibration cells"]
    json.dump({"p": d, "read": R}, open(OUT + ".json", "w"), indent=1)
    open(OUT + ".txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def run_new(a):
    import hfo2_blind as BL
    (T, B), new = BL.truth(), BL.SETS["new"]
    T, d = {u: T[u] for u in new if u in T}, json.load(open(OUT + ".json"))["p"]
    P = {"bulk: as it was scored": pad(I.params()),
         "films: as it was scored": pad(np.array(json.load(open(W.OUT + ".json"))["p"]["refit, films"])),
         **{k: np.array(v) for k, v in d.items()}}
    X = {"sheet by hand": {u: BL.by_hand(u) for u in T}}
    for n, p in P.items():
        X[n] = {}
        for u in T:
            f = HF.unit(*u)
            Z, e = (np.asarray(v) for v in I.bulk(jnp.asarray(p), *I.args_of(f)))
            r = HF.answers({"cell": f["cell"], "eps": e, "Z": Z})
            X[n][u] = {"along": r["along"], "across": r["across"], "fields": {"told nothing": r["Z"]}}
    L = [f"The same numbers on section 14's new films, {len(T)} of {len(new)} (scripts/ions_coord.py new)",
         "errors as in blind.txt; the last four: field across, face by face", "",
         f"{'':34s}{'alpha along':>12s}{'across':>8s}{'field along':>13s}{'across':>8s}{'edge':>7s}"
         + "".join(f"{BL.face(i):>11s}" for i in range(len(HF.FACES)))]
    for n, x in X.items():
        r = BL.score(T, B, x)
        by = [BL.score({u: T[u] for u in new[2 * i:2 * i + 2]}, B, x)["field across"] for i in range(len(HF.FACES))]
        L.append(f"{n:34s}{r['alpha along']:+12.1f}{r['alpha across']:+8.1f}{r['field along']:13.3f}"
                 f"{r['field across']:8.3f}{r['edge']:7.3f}" + "".join(f"{v:11.3f}" for v in by))
    show = [n for n in ("films: as it was scored", "films: beta v v^T", "films: gamma N^2", "sheet by hand") if n in X]
    L += ["", "force across by the number of unlike neighbours, e: the mean, and the rms error",
          f"{'':9s}{'atoms':>6s}{'DFT':>7s}" + "".join(f"{n:>26s}" for n in show)]
    U = {u: HF.unit(*u) for u in T}
    N = {u: HF.neighbours(f["cell"], f["x"], f["hf"]) for u, f in U.items()}
    for hf, kinds in ((True, range(4, 9)), (False, range(2, 5))):
        for k in kinds:
            s = {u: (U[u]["hf"] == hf) & (N[u] == k) for u in T}
            t = np.concatenate([T[u]["Z"][2, s[u], 2] for u in T])
            if len(t):
                v = [np.concatenate([X[n][u]["fields"]["told nothing"][2, s[u], 2] for u in T]) for n in show]
                L.append(f"{'Hf' if hf else 'O':>3s}, {k} {'O' if hf else 'Hf':2s}{len(t):6d}{t.mean():+7.2f}"
                         + "".join(f"{w.mean():+18.2f}{S.rms(w - t):8.2f}" for w in v))
    open(OUT + "_new.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("fit", "table", "new"), default="table")
    ap.add_argument("way", nargs="?", choices=("bulk", "films"), default="bulk")
    a = ap.parse_args()
    os.chdir(I.REPO)
    extend()
    {"fit": run_fit, "table": run_table, "new": run_new}[a.cmd](a)


if __name__ == "__main__":
    main()
