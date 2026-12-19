#!/usr/bin/env python
"""phaseb_diag.py -- exploratory, after B2a's first reading (19 Dec 2026): two diagnoses of ours' failures, on the
committed truth and predictions (results/phaseb_read/), NumPy and JAX on CPU. No reading or verdict changes.

    python scripts/phaseb_diag.py [--out results/phaseb_read/diag.json]

1. The force residual (model - DFT) per molecule, fitted by -sum_q c_q dq/dx over q = (r1, r2, theta) and c regressed
   on the displacement from the rigid geometry: a monomer-shape (E1) mismatch between the labels' codes shows as a
   constant or a slope, on the VASP cells and not on the PySCF clusters.
2. The Born charges on the 10 LCALCEPS cells in each molecule's frame (H along its O-H, perpendicular, out of plane;
   O likewise), model against VASP, and what sets H's stretch component: its hydrogen bond (r(H...O), minimum image).
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
BOHR = 0.529177210903
HK = 627.5094740631
EVH = 27.211386245988
EVA = EVH / BOHR
FIELD = 0.03
R0, TH0 = 0.9572 / BOHR, np.radians(104.52)


def q_of(x):
    import jax.numpy as jnp
    d1, d2 = x[1] - x[0], x[2] - x[0]
    r1, r2 = jnp.linalg.norm(d1), jnp.linalg.norm(d2)
    return jnp.stack([r1, r2, jnp.arccos(jnp.dot(d1, d2) / (r1 * r2))])


def whole(P, cell):
    X = np.asarray(P, float).reshape(-1, 3, 3).copy()
    if cell is not None:
        d = X[:, 1:] - X[:, :1]
        d -= np.round(d @ np.linalg.inv(cell)) @ cell
        X[:, 1:] = X[:, :1] + d
    return X


def internal_fit(X_bohr, Fres):
    """X (n, 3, 3) bohr, Fres (n, 3, 3) hartree/bohr: the residual's internal-coordinate share and its linear fit."""
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    x = jnp.asarray(X_bohr.reshape(-1, 9))
    B = np.asarray(jax.vmap(jax.jacfwd(lambda y: q_of(y.reshape(3, 3))))(x))           # (n, 3, 9)
    q = np.asarray(jax.vmap(lambda y: q_of(y.reshape(3, 3)))(x))
    f = Fres.reshape(-1, 9)
    c = -np.einsum("nij,njk,nk->ni", np.linalg.inv(np.einsum("nik,njk->nij", B, B)), B, f)
    fit = -np.einsum("nij,ni->nj", B, c)
    dr = np.concatenate([q[:, 0] - R0, q[:, 1] - R0])
    cr = np.concatenate([c[:, 0], c[:, 1]])
    dth = q[:, 2] - TH0
    kr, kt = np.polyfit(dr, cr, 1), np.polyfit(dth, c[:, 2], 1)
    lin = -np.einsum("nij,ni->nj", B, np.stack([np.polyval(kr, q[:, 0] - R0), np.polyval(kr, q[:, 1] - R0),
                                                 np.polyval(kt, dth)], 1))
    return {"internal_share": float(np.sum(fit ** 2) / np.sum(f ** 2)),
            "stretch_offset_hartree_bohr": float(kr[1]), "stretch_slope_hartree_bohr2": float(kr[0]),
            "bend_offset_hartree_rad": float(kt[1]), "bend_slope_hartree_rad2": float(kt[0]),
            "F_rms_kcal_A": float(np.sqrt(np.mean(f ** 2)) * HK / BOHR),
            "F_rms_less_linear_internal_kcal_A": float(np.sqrt(np.mean((f - lin) ** 2)) * HK / BOHR)}


def run_e1(d, T):
    out = {}
    cells = [np.load(os.path.join(REPO, "results/flex_data/test_cells", f"cell_{k}.npz")) for k in range(len(T["cell_E"]))]
    X = np.concatenate([whole(c["positions"], c["cell"]) for c in cells]) / BOHR
    for tag, path in (("ours", "ours/ours_seed0/cells.npz"), ("maceles", "mace/maceles_s0_stagetwo.npz"),
                      ("polarmace", "mace/polarmace_s0_stagetwo.npz")):
        z = np.load(os.path.join(d, path))
        Fm = z["F"] if "F" in z.files else z["cell_F"] / EVA + T["cell_gE1"]
        out[f"cells_{tag}"] = internal_fit(X, (Fm - T["cell_F"]).reshape(-1, 3, 3))
    L = np.load(os.path.join(REPO, "results/flex_data/labels_test_a1.npz"))
    off, idx, sets = L["offsets"], L["index"], L["set"]
    pos = {int(i): L["positions_bohr"][off[j]:off[j + 1]] for j, i in enumerate(idx)}
    items = [int(i) for j, i in enumerate(idx) if str(sets[j]) in ("test_6", "test_16", "test_32")]
    to = T["item_offsets"]
    Xc = np.concatenate([pos[i].reshape(-1, 3, 3) for i in items])
    for tag, path in (("ours", "ours/ours_seed0/clusters.npz"), ("maceles", "mace/maceles_s0_stagetwo.npz")):
        z = np.load(os.path.join(d, path))
        if "F" in z.files:
            o = z["offsets"]
            Fm = {i: z["F"][o[i]:o[i + 1]] for i in items}
        else:
            o = z["item_offsets"]
            Fm = {i: z["item_F"][o[i]:o[i + 1]] / EVA + T["item_gE1"][to[i]:to[i + 1]] for i in items}
        out[f"clusters_{tag}"] = internal_fit(Xc, np.concatenate(
            [(Fm[i] - T["item_F"][to[i]:to[i + 1]]).reshape(-1, 3, 3) for i in items]))
    return out


def frame_parts(Z, X):
    """per molecule, the Born charges (atoms, field, force) in its frame: H along its O-H, perpendicular in the plane,
    out of the plane; O along the bisector, perpendicular in the plane, out of the plane; the molecule's net iso."""
    C, n = X.shape[:2]
    Zm = Z.reshape(C, n, 3, 3, 3)
    out = {k: [] for k in ("H_OH", "H_perp", "H_out", "O_bis", "O_perp", "O_out", "net_iso")}
    for c in range(C):
        for m in range(n):
            x = X[c, m]
            u1, u2 = (x[1] - x[0]) / np.linalg.norm(x[1] - x[0]), (x[2] - x[0]) / np.linalg.norm(x[2] - x[0])
            nrm = np.cross(u1, u2)
            nrm /= np.linalg.norm(nrm)
            b = (u1 + u2) / np.linalg.norm(u1 + u2)
            p = np.cross(nrm, b)
            for h, u in ((1, u1), (2, u2)):
                w = np.cross(nrm, u)
                z = Zm[c, m, h]
                out["H_OH"].append(u @ z @ u); out["H_perp"].append(w @ z @ w); out["H_out"].append(nrm @ z @ nrm)
            z = Zm[c, m, 0]
            out["O_bis"].append(b @ z @ b); out["O_perp"].append(p @ z @ p); out["O_out"].append(nrm @ z @ nrm)
            out["net_iso"].append(np.trace(Zm[c, m].sum(0)) / 3)
    return {k: np.array(v) for k, v in out.items()}


def run_born(d, T):
    cells = {k: np.load(os.path.join(REPO, "results/flex_data/test_cells", f"cell_{k}.npz")) for k in T["eps_index"]}
    X = np.stack([whole(cells[k]["positions"], cells[k]["cell"]) for k in T["eps_index"]])
    truth = frame_parts(T["born"], X)
    out = {"truth": {k: {"mean": float(v.mean()), "sd": float(v.std())} for k, v in truth.items()}, "arms": {}}
    for tag, path in (("ours", "ours/ours_seed0/field.npz"), ("rigid", "ours/rigid_seed0/field.npz"),
                      ("polarmace_s0", "mace/polarmace_s0_stagetwo.npz"), ("polarmace_s1", "mace/polarmace_s1_stagetwo.npz")):
        z = np.load(os.path.join(d, path))
        dF = z["field_dF"] if "field_dF" in z.files else z["dF"] * EVA
        m = frame_parts(np.transpose(dF, (0, 2, 1, 3)) / FIELD, X)
        out["arms"][tag] = {k: {"mean": float(m[k].mean()), "corr": float(np.corrcoef(m[k], truth[k])[0, 1])}
                            for k in m}
    H, r = [], []
    for ci, k in enumerate(T["eps_index"]):
        L, Xc = cells[k]["cell"], X[ci]
        Zm = T["born"][ci].reshape(-1, 3, 3, 3)
        for m in range(len(Xc)):
            for h in (1, 2):
                dv = Xc[:, 0] - Xc[m, h]
                dv -= np.round(dv @ np.linalg.inv(L)) @ L
                rr = np.linalg.norm(dv, axis=1)
                rr[m] = np.inf
                u = (Xc[m, h] - Xc[m, 0]) / np.linalg.norm(Xc[m, h] - Xc[m, 0])
                H.append(u @ Zm[m, h] @ u); r.append(rr.min())
    H, r = np.array(H), np.array(r)
    out["H_OH_by_hbond"] = {"corr_with_1_over_r2": float(np.corrcoef(H, r ** -2)[0, 1]), "bins": []}
    for lo, hi in ((1.4, 1.8), (1.8, 2.0), (2.0, 2.3), (2.3, 3.0), (3.0, 9.0)):
        s = (r >= lo) & (r < hi)
        out["H_OH_by_hbond"]["bins"].append({"r_HO_A": [lo, hi], "n": int(s.sum()), "mean": float(H[s].mean()),
                                              "sd": float(H[s].std())})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=os.path.join(REPO, "results/phaseb_read"))
    ap.add_argument("--out", default=os.path.join(REPO, "results/phaseb_read/diag.json"))
    a = ap.parse_args()
    T = np.load(os.path.join(a.dir, "truth.npz"))
    rec = {"exploratory": True, "note": "after B2a's first reading; no reading or verdict changes",
           "e1_shape": run_e1(a.dir, T), "born": run_born(a.dir, T)}
    json.dump(rec, open(a.out, "w"), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
