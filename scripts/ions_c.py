#!/usr/bin/env python
"""ions_c.py -- our electrostatics for an ionic crystal, HfO2 (29 Dec 2026; notes/hfo2-films.md).  CPU, env ec:

    python scripts/ions_c.py data --public ~/extended_les_fit   # results/hfo2/cells.npz: 52 public bulk cells
    python scripts/ions_c.py fit                                # results/hfo2/fit.json: the calibration, 12 cells, 1 h
    python scripts/ions_c.py check                              # results/hfo2/check.txt: the 40 cells held out
    python scripts/ions_c.py films                              # results/hfo2/pred/ours.npz: the films, positions only

THE SAME DESIGN AS IN WATER (scripts/ours_c.py, lean_response.py), with ions for molecules:
  - every ion's charge is fixed: q on Hf, -q/2 on O;
  - a Hf-O bond moves charge between its ends by its length alone (8 numbers), as the hydrogen bond does in water;
  - C, how an atom's polarisability changes with its neighbours, is water's:
        C_i = a(Z_i) 1 + sum_j [w0(r_ij; Z_i, Z_j) 1 + w1(r_ij; Z_i, Z_j) n n^T],
    4 ordered pairs x 2 invariants x 8 radial functions and 2 node terms, 66 numbers;
  - the induced dipoles are solved together, mu = (1 - C T)^-1 C E, E the charges' field and T the dipoles' tensor, both
    smeared (2 widths).
77 numbers in all, calibrated on the Born charges and eps_inf of 12 bulk cells.  No energy, no force and no film enters.
Water's lone molecule keeps its own DFT polarisability whatever C is.  An O2- ion alone has none, so nothing is pinned.

THE LABELS are public (Park et al., arXiv:2605.05746; github.com/ChengUCB/extended_les_fit, CC BY-NC 4.0): PBEsol
DFPT on 276 bulk cells of six phases, their test set.  Used here: 239 cells of 96 atoms, shuffled with seed 0; the
first 12 calibrate, the next 40 are held out.

WHAT IT GIVES: M, the dipole of a cell under tin-foil; dM/dx, every atom's force per unit field (the Born charges);
eps_inf from dM/dE.  A film is read in DFT's box, as DFT is, and hfo2_film.answers makes both into the film's own
polarisabilities and its answers to the field in the vacuum.  A, e; polarisabilities in A^3."""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import jax                                                                             # noqa: E402
import jax.numpy as jnp                                                                # noqa: E402

jax.config.update("jax_enable_x64", True)

OUT = "results/hfo2"
CELLS, FIT, FILMS = (os.path.join(OUT, f) for f in ("cells.npz", "fit.json", "films.npz"))
NR, R_CUT, K_MAX = 8, 5.0, 5.6                            # C's and the flux's radial functions, their reach (A); 1/A
CENTRE, WIDTH = np.linspace(1.9, 4.7, NR), 0.42
SIZES = (("q", 1), ("widths", 2), ("node", 2), ("C", 8 * NR), ("flux", NR))
AT, _n = {}, 0
for _k, _s in SIZES:
    AT[_k], _n = slice(_n, _n + _s), _n + _s
N_PAR = _n
N_CAL, N_HELD = 12, 40
W_Z, W_EPS, RIDGE = 1.2, 3.0, 1e-2                        # the fit's scales: e; on eps_inf / 5; on C and the flux


def start():
    p = np.zeros(N_PAR)
    p[AT["q"]], p[AT["widths"]], p[AT["node"]] = 3.8, (1.8, 1.4), 2.0
    return p


# --------------------------------------------------------------------------------------------------- the electrostatics
def k_half(cell, kmax=K_MAX):
    """(K, 3) one of every pair +-k of the cell's reciprocal vectors with 0 < |k| <= kmax."""
    G = 2 * np.pi * np.linalg.inv(np.asarray(cell, float)).T
    n = [int(np.ceil(kmax * np.linalg.norm(a) / (2 * np.pi))) for a in np.asarray(cell, float)]
    g = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in n], indexing="ij"), -1).reshape(-1, 3)
    g = g[(g[:, 0] > 0) | ((g[:, 0] == 0) & ((g[:, 1] > 0) | ((g[:, 1] == 0) & (g[:, 2] > 0))))]
    k = g @ G
    return k[(k ** 2).sum(1) <= kmax ** 2]


def images(cell):
    """(S, 3) the lattice steps in which an atom can have a neighbour within R_CUT besides the nearest image: none in a
    cell at least 2 R_CUT across, less 0.2 A, in whose last 0.1 A of reach nothing is left to count."""
    across = 1 / np.linalg.norm(np.linalg.inv(np.asarray(cell, float)), axis=0)
    if across.min() < 2 * R_CUT / 3:
        raise ValueError(f"a cell {across.min():.1f} A across needs more than its first images")
    m = [(0,) if h > 2 * R_CUT - 0.2 else (-1, 0, 1) for h in across]
    return np.stack(np.meshgrid(*m, indexing="ij"), -1).reshape(-1, 3)


def local(p, x, cell, hf, T):
    """what every ion is by itself and by its neighbours, T being images(cell): (its fixed charge, its charge with the
    flux, the flux of every bond (S, n, n), the vectors x_i - x_j (S, n, n, 3), its polarisability (n, 3, 3))."""
    D = x[:, None] - x[None]
    D = D - jax.lax.stop_gradient(jnp.round(D @ jnp.linalg.inv(cell))) @ cell + (T @ cell)[:, None, None]
    off = ~(jnp.eye(x.shape[0], dtype=bool) & jnp.all(T == 0, 1)[:, None, None])
    D = jnp.where(off[..., None], D, 1.0)
    r = jnp.sqrt((D ** 2).sum(-1))
    u = D / r[..., None]
    cut = jnp.where(off & (r < R_CUT), 1 + jnp.cos(jnp.pi * jnp.clip(r / R_CUT, 0, 1)), 0.0)
    B = jnp.exp(-((r[..., None] - CENTRE) / WIDTH) ** 2) * cut[..., None]
    z = (~hf).astype(int)
    w = jnp.einsum("ijmn,sijn->sijm", p[AT["C"]].reshape(2, 2, 2, NR)[z[:, None], z[None]], B)
    a = (p[AT["node"]][z] + w[..., 0].sum((0, 2)))[:, None, None] * jnp.eye(3)
    a = a + jnp.einsum("sij,sija,sijb->iab", w[..., 1], u, u)
    flux = (B @ p[AT["flux"]]) * (hf[:, None] & ~hf[None])                      # from O onto Hf
    q0 = jnp.where(hf, p[0], -p[0] / 2)
    return q0, q0 + flux.sum((0, 2)) - flux.sum((0, 1)), flux, D, a


def tensor(x, cell, k, width):
    """(3n, 3n) A^-3: the field of a unit dipole on every atom at every atom, smeared, images in, itself out."""
    n, k2 = x.shape[0], (k ** 2).sum(1)
    g = jnp.sqrt(8 * jnp.pi / jnp.abs(jnp.linalg.det(cell)) / k2) * jnp.exp(-0.125 * k2 * width ** 2)
    A = jnp.concatenate([((g[:, None] * h(k @ x.T))[:, :, None] * k[:, None, :]).reshape(k.shape[0], -1)
                         for h in (jnp.cos, jnp.sin)])
    return -(A.T @ A) + 4 / (3 * jnp.sqrt(jnp.pi) * width ** 3) * jnp.eye(3 * n)


def dipole(p, x, cell, hf, k, T):
    """(M (3,) e A, the clamped-ion polarisability (3, 3) A^3)."""
    n, V = x.shape[0], jnp.abs(jnp.linalg.det(cell))
    q0, q, flux, D, a = local(p, x, cell, hf, T)
    M = (q0[:, None] * x).sum(0) + jnp.einsum("sij,sijk->k", flux, D)
    k2, ph = (k ** 2).sum(1), k @ x.T
    c, s = jnp.cos(ph), jnp.sin(ph)
    f = 8 * jnp.pi / V * jnp.exp(-0.25 * k2 * p[AT["widths"]][0] ** 2) / k2
    E = jnp.einsum("ki,ka->ia", (f * (c @ q))[:, None] * s - (f * (s @ q))[:, None] * c, k)
    G = tensor(x, cell, k, p[AT["widths"]][1])
    C = jnp.einsum("ij,iab->iajb", jnp.eye(n), a).reshape(3 * n, 3 * n)
    U = jnp.tile(jnp.eye(3), (n, 1))
    y = jnp.linalg.solve(jnp.eye(3 * n) - C @ G, C @ jnp.concatenate([E.reshape(-1, 1), U], 1))
    return M + U.T @ y[:, 0], U.T @ y[:, 1:]


@jax.jit
def bulk(p, x, cell, hf, k, T):
    """(the Born charges (3, n, 3) e, the dipole's component first; eps_inf (3, 3)) of a cell under tin-foil."""
    Z, a = jax.jacrev(lambda y: dipole(p, y, cell, hf, k, T), has_aux=True)(x)
    return Z, jnp.eye(3) + 4 * jnp.pi * a / jnp.abs(jnp.linalg.det(cell))


def softest(p, x, cell, hf):
    """the smallest eigenvalue of 1 - C^(1/2) T C^(1/2): at 0 the dipoles run away."""
    n, a = len(x), np.asarray(local(p, *(jnp.asarray(v) for v in (x, cell, hf, images(cell))))[4])
    w, U = np.linalg.eigh((a + a.transpose(0, 2, 1)) / 2)
    r = np.einsum("nab,nb,ncb->nac", U, np.sqrt(np.maximum(w, 0)), U)
    R = np.einsum("ij,iab->iajb", np.eye(n), r).reshape(3 * n, 3 * n)
    T = np.asarray(tensor(jnp.asarray(x), jnp.asarray(cell), jnp.asarray(k_half(cell)), p[AT["widths"]][1]))
    return float(np.linalg.eigvalsh(np.eye(3 * n) - R @ T @ R).min())


# ----------------------------------------------------------------------------------------------------------- the labels
def read_public(path):
    """the 96-atom cells of HfO2_becs.xyz, Hf first: [{x, cell, hf, Z (3, n, 3), eps}]."""
    out = []
    with open(path) as fh:
        while True:
            line = fh.readline()
            if not line.strip():
                return [c for c in out if len(c["x"]) == 96]
            n, head = int(line), fh.readline()
            rows = [fh.readline().split() for _ in range(n)]
            hf = np.array([r[0] == "Hf" for r in rows])
            o = np.argsort(~hf, kind="stable")
            v = np.array([[float(a) for a in r[1:13]] for r in rows])[o]
            out.append({"x": v[:, :3], "hf": hf[o], "Z": v[:, 3:].reshape(-1, 3, 3).transpose(1, 0, 2),
                        "cell": np.array(re.search(r'Lattice="([^"]+)"', head).group(1).split(), float).reshape(3, 3),
                        "eps": np.array(json.loads(re.search(r'eps_macro="_JSON (\[\[.*?\]\])"', head).group(1)))})


def run_data(a):
    C = read_public(os.path.join(os.path.expanduser(a.public), "data-sets", "HfO2_becs.xyz"))
    pick = np.random.default_rng(0).permutation(len(C))[:N_CAL + N_HELD]
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(CELLS, index=pick, n_cal=N_CAL, **{k: np.stack([C[i][k] for i in pick]) for k in C[0]})
    print(f"{CELLS}: {len(pick)} of {len(C)} cells of 96 atoms, the first {N_CAL} to calibrate on")


def cells(part=None):
    """[{x, cell, hf, Z, eps}]: part "fit", "held" or all."""
    z = np.load(CELLS)
    n = int(z["n_cal"])
    ix = {"fit": range(n), "held": range(n, len(z["x"])), None: range(len(z["x"]))}[part]
    return [{k: z[k][i] for k in ("x", "cell", "hf", "Z", "eps")} for i in ix]


def args_of(c, nk=None):
    k = k_half(c["cell"])
    if nk:                                                  # one shape for every cell: far k carry nothing
        k = np.concatenate([k, np.tile([[1e3, 0.0, 0.0]], (nk - len(k), 1))])
    return tuple(jnp.asarray(v) for v in (c["x"], c["cell"], c["hf"], k, images(c["cell"])))


def pad_to(C):
    return max(len(k_half(c["cell"])) for c in C)


def errors(p, C):
    """over the cells C: the Born charges' rms and mean absolute error (e), the rms over DFT's rms; eps_inf's (its trace
    over 3) mean error and the errors' spread; the pull of a film's own field on its ions over DFT's, in the long-wave
    limit, (Z / Z_DFT)^2 eps_DFT / eps."""
    nk, r = pad_to(C), []
    for c in C:
        Z, e = (np.asarray(v) for v in bulk(jnp.asarray(p), *args_of(c, nk)))
        d, s = Z - c["Z"], (Z * c["Z"]).sum() / (Z ** 2).sum()
        t, m = np.trace(c["eps"]) / 3, np.trace(e) / 3
        r.append([np.mean(d ** 2), np.abs(d).mean(), np.mean(c["Z"] ** 2), m - t, t / m / s ** 2])
    r = np.array(r)
    return {"rms": float(np.sqrt(r[:, 0].mean())), "mean_abs": float(r[:, 1].mean()),
            "rel": float(np.sqrt(r[:, 0].mean() / r[:, 2].mean())), "eps_mean": float(r[:, 3].mean()),
            "eps_spread": float(r[:, 3].std()), "pull": float(r[:, 4].mean())}


# ------------------------------------------------------------------------------------------------------------- the fit
def scaled(dZ, de, c):
    """(..., 9 n + 9) differences in Z (..., 3, n, 3) and in eps (..., 3, 3) as the fit counts them.  A film among the
    cells (ions_width.py) brings weights of its own for the field's three directions, "wZ", and for eps, "we"."""
    dZ, de = np.asarray(dZ) * c.get("wZ", 1.0), np.asarray(de) * c.get("we", 1.0)
    return np.concatenate([dZ.reshape(*dZ.shape[:-3], -1) / W_Z / np.sqrt(9 * len(c["x"])),
                           W_EPS * de.reshape(*de.shape[:-2], -1) / 15], -1)


def residual(Z, e, c):
    return scaled(np.asarray(Z) - c["Z"], np.asarray(e) - c["eps"], c)


@jax.jit
def _tangents(p, x, cell, hf, k, T, V):
    return jax.lax.map(lambda v: jax.jvp(lambda q: bulk(q, x, cell, hf, k, T), (p,), (v,))[1], V)


def fit(C, p=None, steps=12, tol=2e-3, say=print, S=None, lam=1e-2):
    """Levenberg-Marquardt from start(); C and the flux are pulled to zero (RIDGE), the node terms weakly to 2 A^3.
    S (77, m): the directions in which the numbers may move, None for all."""
    p0 = start()
    p, w, nk = (p0 if p is None else p).copy(), np.zeros(N_PAR), pad_to(C)
    w[AT["C"]] = w[AT["flux"]] = RIDGE
    w[AT["node"]] = 0.1 * RIDGE
    A, eye, t0 = [args_of(c, nk) for c in C], jnp.eye(N_PAR), time.time()
    S = np.eye(N_PAR) if S is None else S

    def res(q):
        return np.concatenate([residual(*bulk(jnp.asarray(q), *a), c) for a, c in zip(A, C)])

    def cost(q, r):
        return float(r @ r + w @ (q - p0) ** 2)
    r = res(p)
    best = cost(p, r)
    for i in range(steps):
        H, g, at = np.diag(w), w * (p - p0), 0
        for a, c in zip(A, C):
            J = scaled(*_tangents(jnp.asarray(p), *a, eye), c)
            H, g, at = H + J @ J.T, g + J @ r[at:at + J.shape[1]], at + J.shape[1]
        H, g = S.T @ H @ S, S.T @ g
        for _ in range(7):
            q = p - S @ np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-7), g)
            if q[0] > 1 and np.all((q[AT["widths"]] > 0.9) & (q[AT["widths"]] < 3.2)):
                rn = res(q)
                if np.isfinite(rn).all() and cost(q, rn) < best:
                    break
            lam *= 4
        else:
            return p
        new = cost(q, rn)
        done, p, r, best, lam = best - new < tol * best, q, rn, new, max(lam / 5, 1e-6)
        say(f"step {i + 1}: cost {best:.4f}  [{time.time() - t0:.0f} s]", flush=True)
        if done:
            break
    return p


def run_fit(a):
    C = cells("fit")
    p = fit(C)
    json.dump({"p": p.tolist(), "names": {k: [v.start, v.stop] for k, v in AT.items()}, "cells": len(C),
               "errors_fit": errors(p, C)}, open(FIT, "w"), indent=1)
    print(f"{FIT}: q {p[0]:.3f} e, widths {p[1]:.2f} and {p[2]:.2f} A")
    run_check(a)


def params():
    return np.array(json.load(open(FIT))["p"])


def of_uiu(z, C, ix, key):
    """errors() for uiu's published model by its authors' recipe, sqrt(eps_e) times its Born charges, over the cells ix
    baselines/mace/hfo2_read.py has read; and with one number fitted to DFT a cell in its place (best_scale)."""
    r, eps = [], np.array([np.trace(C[i]["eps"]) / 3 for i in ix])
    for i, e in zip(ix, eps):
        Z, T = z[key][i] - z[key][i].mean(1, keepdims=True), C[i]["Z"]
        s = (Z * T).sum() / (Z ** 2).sum()
        g = np.sign(s) * np.sqrt(float(z["eps_inf"]) / (1 + z["chi"][i]))
        r.append([np.mean((g * Z - T) ** 2), np.abs(g * Z - T).mean(), np.mean(T ** 2), np.mean((s * Z - T) ** 2),
                  (1 - z["chi"][i]) / s ** 2 * e])
    r, off = np.array(r).mean(0), float(z["eps_inf"]) - eps
    return {"rms": float(np.sqrt(r[0])), "mean_abs": float(r[1]), "rel": float(np.sqrt(r[0] / r[2])),
            "eps_mean": float(off.mean()), "eps_spread": float(off.std()), "pull": float(r[4]),
            "best_scale": float(np.sqrt(r[3]))}


def run_check(a):
    """the held-out bulk cells: ours, and uiu's published model where baselines/mace/hfo2_read.py cells has read it."""
    p, C = params(), cells("held")
    res = {"fit": errors(p, cells("fit")), "held": errors(p, C)}

    def row(name, e):
        return (f"{name:40s}{e['rms']:7.3f}{e['mean_abs']:10.3f}{e['rel']:8.3f}{e['eps_mean']:+12.3f}"
                f"{e['eps_spread']:8.3f}{e['pull']:7.2f}" + (f"{e['best_scale']:8.3f}" if "best_scale" in e else ""))
    L = ["Our electrostatics on HfO2's bulk (scripts/ions_c.py says what is what)", "",
         f"{'':40s}{'Born charges, e':>17s}{'/ DFT':>8s}{'eps_inf: mean':>14s}{'spread':>7s}{'pull':>6s}   scaled",
         row(f"ours, the {len(cells('fit'))} cells it was calibrated on", res["fit"]),
         row(f"ours, {len(C)} cells held out", res["held"])]
    q = os.path.join(OUT, "pred", "cells_uiu.npz")
    if os.path.exists(q):
        z = np.load(q)
        ix = [i for i, c in enumerate(C) if np.isfinite(z["chi"][i]) and len(images(c["cell"])) == 1]
        res.update({"ours, same": errors(p, [C[i] for i in ix]), "uiu": of_uiu(z, C, ix, "Z"),
                    "uiu, LES's routine": of_uiu(z, C, ix, "Z_les")})
        L += ["", f"on {len(ix)} of these at least 9.8 A across:", *(row(k, res[v]) for k, v in (
            ("ours", "ours, same"), ("uiu, LES's Born charges in these cells", "uiu, LES's routine"),
            ("uiu, as in a large cell", "uiu"))),
            f"uiu's eps_inf is given, {float(z['eps_inf'])}; scaled: its Born charges with one number fitted to DFT"]
    res["softest"] = min(softest(p, c["x"], c["cell"], c["hf"]) for c in C)
    L += ["", f"the dipoles are safe while this is above 0: {res['softest']:.2f} at least over the held-out cells"]
    open(os.path.join(OUT, "check.txt"), "w").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(OUT, "check.json"), "w"), indent=1)
    print("\n".join(L))


def run_films(a):
    """ours on the films (scripts/hfo2_film.py) in DFT's boxes, from positions alone."""
    p, d, out = params(), np.load(FILMS), {}
    for n in d["layers"]:
        X, L, hf = d[f"x{n}"], d[f"cell{n}"], d[f"hf{n}"]
        r = [bulk(jnp.asarray(p), *args_of({"x": x, "cell": L, "hf": hf})) for x in X]
        out[f"Z{n}"], out[f"eps{n}"] = (np.stack([np.asarray(v[i]) for v in r]) for i in (0, 1))
        out[f"softest{n}"] = np.array([softest(p, x, L, hf) for x in X])
        print(f"{n} layers: read; the dipoles' softest {out[f'softest{n}'].min():.2f}", flush=True)
    os.makedirs(os.path.join(OUT, "pred"), exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "pred", "ours.npz"), **out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data").add_argument("--public", required=True, help="a clone of ChengUCB/extended_les_fit")
    for c in ("fit", "check", "films"):
        sub.add_parser(c)
    a = ap.parse_args()
    os.chdir(REPO)
    {"data": run_data, "fit": run_fit, "check": run_check, "films": run_films}[a.cmd](a)


if __name__ == "__main__":
    main()
