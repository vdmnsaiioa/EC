"""
Exploratory (15 Dec 2026, after A3's reading; notes/e4-a3-t5-diagnosis.md): where T5's torque error comes from.

    python scripts/e4_a3_t5_diag.py [--write results/e4_a3_read/t5_diag.json]

NumPy only; reads committed files: the T5 labels (results/e4_a3/a3_t5.npz), our arms' predictions under the field
(results/e4_a3_read/ours/<arm>_seed0/field.npz: our arms' T5 does not depend on the seed, the response is matched and
held and E_0 never sees the field) and PolarMACE's (results/e4_a3_read/mace/periodic). Changes no verdict.

- each arm's error split into a slope (least squares through the origin, over every molecule's torque vector) and the
  scatter about it: rel^2 = (1 - slope)^2 + scatter^2;
- the torque beyond the pins (truth less the dagger, which has the same pins and no response) against the response
  arms' (model less the dagger): how much of it the response carries;
- the torque in each molecule's frame: about its dipole axis b (the bisector), the in-plane axis p (H to H) and the
  normal n;
- the error by H-bond count (R_OO < 3.5 A, O-H...O within 30 degrees) and its concentration;
- PolarMACE with its torques reversed: an estimate of its T5 once the field goes in with the right sign (exact for a
  linear response; the run with a3_periodic.py --redo_field is the reading).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
MASS = np.array([15.999, 1.008, 1.008])
EV_A_PER_HARTREE_BOHR = 27.211386245988 / 0.529177210903


def torques(dF, X):
    n = len(X) // 3
    F, X = np.asarray(dF, float).reshape(n, 3, 3), np.asarray(X, float).reshape(n, 3, 3)
    com = (MASS[None, :, None] * X).sum(1) / MASS.sum()
    return np.cross(X - com[:, None, :], F).sum(1)


def rms(x):
    return float(np.sqrt(np.mean(np.sum(np.atleast_2d(x) ** 2, -1))))


def split(t, tt):
    s = float(np.sum(t * tt) / np.sum(tt * tt))
    return {"rel": rms(t - tt) / rms(tt), "ratio": rms(t) / rms(tt), "slope": s, "scatter": rms(t - s * tt) / rms(tt)}


def hbonds(P, cell):
    """donors + acceptors per molecule (R_OO < 3.5 A, the O-H...O angle within 30 degrees), minimum image."""
    X = P.reshape(-1, 3, 3)
    O, inv = X[:, 0], np.linalg.inv(cell)
    cnt = np.zeros(len(O), int)
    for i in range(len(O)):
        d = O - O[i]
        d -= np.round(d @ inv) @ cell
        r = np.linalg.norm(d, axis=1)
        for h in (1, 2):
            v = X[i, h] - O[i]
            for j in np.flatnonzero((r > 0.1) & (r < 3.5)):
                if v @ d[j] / np.linalg.norm(v) / r[j] > np.cos(np.radians(30)):
                    cnt[i] += 1
                    cnt[j] += 1
    return cnt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", default=None)
    a = ap.parse_args()
    os.chdir(REPO)
    z = np.load("results/e4_a3/a3_t5.npz", allow_pickle=False)
    P, cell, frames = z["positions"], z["cell"], [int(f) for f in z["frame"]]
    tt = np.concatenate([torques(z["forces"][i] - z["forces_zero_std"][i], P[i]) for i in range(len(P))])
    T = {}
    for arm in ("dagger", "learned_q", "ours", "ours_calibrated"):
        q = np.load(f"results/e4_a3_read/ours/{arm}_seed0/field.npz", allow_pickle=False)
        assert [int(f) for f in q["frame"]] == frames
        T[arm] = np.concatenate([torques(q["forces_E"][i] - q["forces_0"][i], P[i]) for i in range(len(P))])
    out = {"truth_torque_rms_hartree": rms(tt), "arms": {k: split(v, tt) for k, v in T.items()}}

    bt = tt - T["dagger"]
    out["beyond_pins"] = {"truth_rms_over_torque": rms(bt) / rms(tt)}
    for arm in ("ours", "ours_calibrated"):
        bm = T[arm] - T["dagger"]
        out["beyond_pins"][arm] = {"model_rms_over_torque": rms(bm) / rms(tt),
                                   "slope": float(np.sum(bm * bt) / np.sum(bt * bt)),
                                   "variance_captured": 1.0 - rms(bt - bm) ** 2 / rms(bt) ** 2}

    X = P.reshape(-1, 3, 3)
    b = (X[:, 1] + X[:, 2]) / 2 - X[:, 0]
    b /= np.linalg.norm(b, axis=1)[:, None]
    p = X[:, 1] - X[:, 2]
    p /= np.linalg.norm(p, axis=1)[:, None]
    axes = {"b (dipole axis)": b, "p (in plane, H to H)": p, "n (normal)": np.cross(b, p)}
    out["frame"] = {}
    for name, ax in axes.items():
        ct = np.sum(tt * ax, 1)
        row = {"truth": float(np.sqrt(np.mean(ct ** 2))) / rms(tt)}
        for arm in ("dagger", "ours_calibrated"):
            ca = np.sum(T[arm] * ax, 1)
            row[arm] = {"model": float(np.sqrt(np.mean(ca ** 2))) / rms(tt),
                        "error": float(np.sqrt(np.mean((ca - ct) ** 2))) / rms(tt)}
        out["frame"][name] = row

    hb = np.concatenate([hbonds(P[i], cell) for i in range(len(P))])
    out["by_hbonds"] = {}
    for k in sorted(set(hb.tolist())):
        s = hb == k
        if s.sum() >= 5:
            out["by_hbonds"][str(k)] = {"molecules": int(s.sum()), "truth": rms(tt[s]) / rms(tt),
                                        **{arm: rms(T[arm][s] - tt[s]) / rms(tt) for arm in ("dagger", "ours_calibrated")}}
    out["worst_tenth_share"] = {}
    for arm in ("dagger", "ours_calibrated"):
        e = np.sort(np.sum((T[arm] - tt) ** 2, 1))[::-1]
        out["worst_tenth_share"][arm] = float(e[: len(e) // 10].sum() / e.sum())

    pm = {}
    for f in sorted(glob.glob("results/e4_a3_read/mace/periodic/polarmace_s*_stagetwo.npz")):
        q = np.load(f, allow_pickle=False)
        if "field_sign" in q.files:
            continue                                       # written after the fix: the reading itself, not an estimate
        assert [int(x) for x in q["field_frame"]] == frames
        tm = np.concatenate([torques((q["field_FE"][i] - q["field_F0"][i]) / EV_A_PER_HARTREE_BOHR, P[i])
                             for i in range(len(P))])
        pm[os.path.basename(f)] = {"as_read": split(tm, tt), "reversed": split(-tm, tt)}
    if pm:
        r = [v["reversed"]["rel"] for v in pm.values()]
        out["polarmace_reversed_estimate"] = {"seeds": pm, "rel_mean": float(np.mean(r)),
                                              "rel_se": float(np.std(r, ddof=1) / np.sqrt(len(r))) if len(r) > 1 else None}

    print(json.dumps(out, indent=1))
    if a.write:
        with open(a.write, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    sys.exit(main())
