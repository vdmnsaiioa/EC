#!/usr/bin/env python
"""phaseb_uiu_diag.py -- why MACELES-uiu fails B2a's far field, and what its field forces owe to the given eps_inf
(notes/phaseb-uiu-registration.md section 8; 24 Dec 2026, exploratory, after the reading).

    python scripts/phaseb_uiu_diag.py            # any machine, seconds; results/phaseb_read/uiu_diag.json

From the committed files alone (truth.npz, mace/*.npz, ours/ours_v3_seed0): no positions, no model.
  - T1 split.  The test pairs' interaction at gaps 12, 20, 30 A is written, pair by pair, as K Q_A Q_B / R + b / R^2 +
    c / R^3.  Q_A Q_B is measured, from the same pairs at 1000 A (T0a), not fitted; b and c are fitted to the three gaps.
    R is the gap plus an offset for the clusters' size, 5.5 A (what DFT's own decay with the gap gives) and 7.5 A beside:
    the positions are on Niflheim only.  The offset puts some of 1/R^3 into b, for DFT too, so only the comparison with
    DFT under the same split means anything.  c is the dipole-dipole part.
  - T5b with eps_e = eps_inf / (1 + chi) as registered, and with eps_e = 1, which uses no eps_inf.
  - The latent polarisability per molecule, in the cells and in the clusters.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phaseb_read as PR                                 # noqa: E402

GAPS = np.array([12.0, 20.0, 30.0])
K = 332.0637                                             # kcal A / (mol e^2)
FIRST, PER_PAIR, N_PAIRS = 48, 5, 8                      # flex_data.py cut-test's order: 48 clusters, then A B AB AB AB
ARMS = {"maceles_uiu_r45_s0": "maceles_uiu_r45_s0", "maceles_uiu_r6_s0": "maceles_uiu_r6_s0", "maceles_s0": "maceles_z_s0",
        "maceles_s1": "maceles_z_s1", "maceles_s2": "maceles_z_s2"}


def pairs(E):
    i = FIRST + PER_PAIR * np.arange(N_PAIRS)
    return (E[i[:, None] + 2 + np.arange(3)] - E[i][:, None] - E[i + 1][:, None]) * PR.HARTREE_KCAL


def rms(x, axis=None):
    return np.sqrt(np.mean(np.asarray(x) ** 2, axis=axis))


def split(m, qq, offset, w):
    """(charge-charge (P, 3), b / R^2 (P, 3), c (P,)) of interactions m (P, 3)."""
    R = GAPS + offset
    cc = K * qq[:, None] / R
    A = np.stack([R ** -2, R ** -3], 1) * w[:, None]
    bc = np.linalg.lstsq(A, ((m - cc) * w).T, rcond=None)[0]
    return cc, bc[0][:, None] / R ** 2, bc[1]


def main():
    T = PR.load_truth()
    n = np.diff(T["item_offsets"]) // 3
    want = [8, 8, 16, 16, 16] * N_PAIRS
    if n[FIRST:].tolist() != want:
        raise SystemExit("the test structures are not in cut-test's order")
    t = pairs(T["item_E"])
    w = 1 / rms(t, 0)
    ours = np.load(os.path.join(PR.OUT, "ours", "ours_v3_seed0", "clusters.npz"))
    M = {"dft": (t, np.zeros(N_PAIRS)), "ours_v3_s0": (pairs(ours["E"]), np.zeros(N_PAIRS))}
    out = {"offsets_A": [5.5, 7.5], "arms": {}}
    alT = np.trace(T["item_alpha"], axis1=1, axis2=2) / 3
    for a, f in ARMS.items():
        z = np.load(os.path.join(PR.OUT, "mace", f"{f}_stagetwo.npz"))
        qq = (z["t0_E_AB"] - z["t0_E_A"] - z["t0_E_B"]) * PR.KCAL_PER_EV * float(z["t0_gap"]) / K
        M[a] = (pairs(z["item_E"] / PR.EV_PER_HARTREE), qq)
        r = out["arms"].setdefault(a, {})
        r["net_charge_e"] = {"pairs": np.sqrt(np.abs(qq)).tolist(), "rms": float(np.sqrt(np.mean(np.abs(qq))))}
        chi = np.trace(z["les_alpha_cell"], axis1=1, axis2=2) / 3 / float(z["cell_volume"]) / PR.EPS0_E_V_A
        B = T["born"]
        for name, e in (("registered", float(T["eps_train"])), ("no_eps_inf", None)):
            Z, ee = PR.les_born(z, e if e else 1.0)
            if e is None:
                Z = Z / np.sqrt(ee)[:, None, None, None]
            r[f"T5b_{name}"] = {"rel": float(rms(Z - B) / rms(B)), "slope": float(np.sum(Z * B) / np.sum(B * B))}
        i = z["alpha_index"]
        r["alpha"] = {"clusters_over_dft": float(np.mean(np.trace(z["alpha"], axis1=1, axis2=2) / 3 / alT[i])),
                      "cells_per_molecule_A3": float(chi.mean() * float(z["cell_volume"]) / (4 * np.pi)
                                                     / (B.shape[1] / 3)),
                      "dft_clusters_per_molecule_A3": float(alT[i].sum() / n[i].sum()), "chi_les": float(chi.mean())}
    for off in out["offsets_A"]:
        c0 = split(*M["dft"], off, w)[2]
        for a, (m, qq) in M.items():
            cc, cd, c = split(m, qq, off, w)
            x = {"rel": (rms(m - t, 0) / rms(t, 0)).tolist(), "less_charge_charge": (rms(m - cc - t, 0) / rms(t, 0)).tolist(),
                 "dipole_dipole_rel": float(rms(c - c0) / rms(c0)), "dipole_dipole_slope": float(c @ c0 / (c0 @ c0))}
            out["arms"].setdefault(a, {})[f"T1_offset_{off:g}"] = x
            if a != "dft":
                print(f"offset {off:g} A, {a:19s} T1 " + " / ".join(f"{v:.3f}" for v in x["rel"]) + "; less the charges' "
                      "own interaction " + " / ".join(f"{v:.3f}" for v in x["less_charge_charge"])
                      + f"; the 1/R^3 part against DFT's {x['dipole_dipole_rel']:.3f} (slope {x['dipole_dipole_slope']:.3f})")
    for a in ARMS:
        r = out["arms"][a]
        print(f"{a:19s} a cluster of 8 carries {r['net_charge_e']['rms']:.4f} e; T5b {r['T5b_registered']['rel']:.3f}, "
              f"without eps_inf {r['T5b_no_eps_inf']['rel']:.3f}; alpha in clusters {r['alpha']['clusters_over_dft']:.3f} "
              f"of DFT's, per molecule in the cells {r['alpha']['cells_per_molecule_A3']:.3f} A^3 (clusters, DFT "
              f"{r['alpha']['dft_clusters_per_molecule_A3']:.3f})")
    p = os.path.join(PR.OUT, "uiu_diag.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"written {p}")


if __name__ == "__main__":
    main()
