#!/usr/bin/env python
"""e4_a3_born.py -- Phase A, A3, exploratory (15 Dec 2026, written after T5 was read; Vadic: "start the born charge
comparison").  T5 failed for our response arms molecule by molecule: the calibrated arm has the torques' overall size
right but 13 % of error per molecule (results/e4_a3_read/SUMMARY.md).  This asks whether the same holds on structures
that are not test structures, with a yardstick that never touches the test labels: VASP's Born effective charges
(revPBE0, LCALCEPS) on A1's 20 WP5 cells (train_n64 and valid_n64 frames; ~/EC-a1/results/e4_a1/eps/cell_K).  It
changes no reading and no verdict.

A uniform field E puts the force Z*_a . E on atom a (T5's dry run and A3's T5 cells: F(E) - F(0) against Z*.E, slope
1.01, correlation 0.9998), so each molecule's torque under a field along x, y or z follows from VASP's Z* alone.  Each
of our arms gives the same from its forces at zero field and under the field (Rung.field_on_permanent, as T5 reads).

    python scripts/e4_a3_born.py predict --arm ours_calibrated --seed 0     (env ec, CPU: run_e4_a3_born.sh)
        the arm's forces (hartree/bohr) at zero field and at 0.03 V/A along x, y and z on the 20 cells
        -> results/e4_a3_born/<arm>_seed<S>.npz
    python scripts/e4_a3_born.py compare [--write results/e4_a3_born/compare.json]     (NumPy, login node)
        per arm: the torques per molecule (all three field directions pooled, and by direction), T5's measures (rms
        relative error, rms ratio, slope), the error split into direction and length, the torque about the field's
        own axis; the atoms' Z* (O, H, each molecule's sum).  T5's 10 cells read the same way against T3a's Z*, as a
        check that this reproduces T5's numbers.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

OUT = "results/e4_a3_born"
A1_EPS = os.path.expanduser("~/EC-a1/results/e4_a1/eps")
FIELD = 0.03                                            # V/A, T5's
ARMS = ("ours", "ours_calibrated", "dagger", "learned_q")
EV_A_PER_HARTREE_BOHR = 51.42208619083232
N_CELLS = 20


def wp5_cells():
    """[(cell K, split, positions (192, 3) A in our order, frame file, frame)] of A1's WP5 cells, each POSCAR checked
    against its frame (POSCAR row r is our atom vasp_order[r])."""
    import e4_a0 as A0
    out = []
    for k in range(N_CELLS):
        d = os.path.join(A1_EPS, f"cell_{k}")
        rec = json.load(open(os.path.join(d, "eps.json")))
        F = np.load(os.path.join(REPO, rec["file"]))
        P = np.asarray(F["positions"][int(rec["frame"])], float)
        L = open(os.path.join(d, "POSCAR")).read().splitlines()
        n = sum(int(x) for x in L[6].split())
        X = np.array([[float(x) for x in L[8 + r].split()[:3]] for r in range(n)])
        o = A0.vasp_order(len(P))
        dev = np.abs(X - P[o]).max()
        if dev > 1e-6:
            raise SystemExit(f"cell {k}: POSCAR is not {rec['file']} frame {rec['frame']} ({dev:.2e} A)")
        out.append((k, rec["split"], P, rec["file"], int(rec["frame"])))
    return out


def run_predict(a):
    from dataclasses import replace
    import e4_a3_read as R
    import e4_water as E4
    from sseft import water as W
    cells = wp5_cells()
    os.makedirs(a.out, exist_ok=True)
    dest = os.path.join(a.out, f"{a.arm}_seed{a.seed}.npz")
    if os.path.exists(dest):
        print(f"{dest}: written already")
        return
    t0 = time.time()
    m = R.load_ours(a.arm, a.seed, a.config)
    cell = np.asarray(np.load(os.path.join(REPO, cells[0][3]))["cell"], float)
    rung = E4.in_cell(replace(m["rung_cell"], field_on_permanent=True), W.ang_to_bohr(cell))
    sts = m["pin"]([c[2] for c in cells], cell)
    ef = R._cell_fns(m["params"], rung)
    F0, FE = [], []
    for k, st in enumerate(sts):
        b = R._one(st, rung.K)
        _, f0 = ef({**b, "E_ext": np.zeros(3)})
        F0.append(np.asarray(f0)[:st.n_atoms])
        fe = []
        for i in range(3):
            E = np.zeros(3)
            E[i] = FIELD / R.V_A_PER_AU
            fe.append(np.asarray(ef({**b, "E_ext": E})[1])[:st.n_atoms])
        FE.append(np.stack(fe))
        print(f"  cell {k + 1} of {len(sts)}  [{time.time() - t0:.0f} s]", flush=True)
    np.savez(dest, cell=np.array([c[0] for c in cells]), split=np.array([c[1] for c in cells]),
             frame=np.array([c[4] for c in cells]), field_V_A=np.array(FIELD), forces_0=np.stack(F0),
             forces_E=np.stack(FE), arm=np.array(a.arm), seed=np.array(a.seed), seconds=np.array(time.time() - t0))
    print(f"written {dest}  [{time.time() - t0:.0f} s]")


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def torque_measures(tm, tt, axis=None):
    """T5's measures of model torques tm against the truth's tt (n, 3), plus the error split into the torques'
    direction (the model's turned to the truth's length) and length, the median angle, and, given the field's axis,
    the torque about it (absent for a rigid dipole: mu x E has no component along E)."""
    s = float(np.sum(tm * tt) / np.sum(tt * tt))
    nt, nm = np.linalg.norm(tt, axis=1), np.linalg.norm(tm, axis=1)
    ok = (nt > 0) & (nm > 0)
    cosang = np.clip(np.sum(tt[ok] * tm[ok], 1) / nt[ok] / nm[ok], -1, 1)
    tdir = np.where(ok[:, None], tm / np.where(nm > 0, nm, 1)[:, None] * nt[:, None], 0.0)
    r = {"rel_rms": _rms(tm - tt) / _rms(tt), "rms_ratio": _rms(tm) / _rms(tt), "slope": s,
         "corr": float(np.sum(tm * tt) / np.sqrt(np.sum(tm * tm) * np.sum(tt * tt))),
         "err_direction": _rms(tdir - tt) / _rms(tt), "err_length": _rms(tm - tdir) / _rms(tt),
         "angle_median_deg": float(np.degrees(np.median(np.arccos(cosang)))),
         "angle_p90_deg": float(np.degrees(np.percentile(np.arccos(cosang), 90)))}
    if axis is not None:
        r.update(truth_along_field_share=_rms(tt[:, axis]) / _rms(tt),
                 model_along_field_share=_rms(tm[:, axis]) / _rms(tt),
                 err_along_field=_rms(tm[:, axis] - tt[:, axis]) / _rms(tt[:, axis]))
    return r


def z_measures(Zm, Zv):
    """the atoms' Z* (n_atoms, 3 field, 3 force), model against VASP: the rms relative error by species, the mean
    isotropic Z* by species, and each molecule's sum (its net dynamic charge: zero for a neutral molecule with fixed
    charges; charge flowing between molecules makes it nonzero)."""
    n = len(Zv) // 3
    sp = np.tile(np.array([0, 1, 1]), n)
    out = {}
    for name, sel in (("O", sp == 0), ("H", sp == 1)):
        out[name] = {"rel_rms": _rms(Zm[sel] - Zv[sel]) / _rms(Zv[sel]),
                     "iso_model": float(np.mean(np.trace(Zm[sel], axis1=1, axis2=2)) / 3),
                     "iso_vasp": float(np.mean(np.trace(Zv[sel], axis1=1, axis2=2)) / 3)}
    Sm, Sv = Zm.reshape(n, 3, 3, 3).sum(1), Zv.reshape(n, 3, 3, 3).sum(1)
    out["molecule_sum"] = {"rms_model": _rms(Sm), "rms_vasp": _rms(Sv), "rms_vasp_over_rms_Z": _rms(Sv) / _rms(Zv),
                           "rel_rms": _rms(Sm - Sv) / _rms(Sv)}
    return out


def run_compare(a):
    import e4_a2 as A2
    import e4_a3_read as R
    import e4_a0 as A0
    cells = wp5_cells()
    Zv = []
    for k, _, P, _, _ in cells:
        Z = A2.born_charges(os.path.join(A1_EPS, f"cell_{k}", "OUTCAR"), A0.vasp_order(len(P)))
        if Z is None:
            raise SystemExit(f"cell {k}: no Born charges")
        Zv.append(Z)
    Zv = np.stack(Zv)                                                       # (20, 192, field i, force j)
    res = {"note": "exploratory, after T5 was read; no reading or verdict changes", "cells": [c[0] for c in cells],
           "frames": [f"{c[3]}:{c[4]}" for c in cells], "field_V_A": FIELD, "arms": {}}
    lines = ["A3 exploratory: each molecule's torque under a uniform field, our arms against VASP's Born charges",
             f"(revPBE0, LCALCEPS) on A1's 20 WP5 cells ({sum(c[1] == 'train' for c in cells)} train, "
             f"{sum(c[1] == 'valid' for c in cells)} valid); T5's measures, the three field directions pooled", ""]
    for arm in ARMS:
        for seed in (0, 1, 2):
            p = os.path.join(a.out, f"{arm}_seed{seed}.npz")
            if not os.path.exists(p):
                continue
            z = np.load(p)
            assert list(z["cell"]) == [c[0] for c in cells]
            dF = (np.asarray(z["forces_E"]) - np.asarray(z["forces_0"])[:, None]) * EV_A_PER_HARTREE_BOHR  # eV/A
            Zm = np.transpose(dF, (0, 2, 1, 3)) / FIELD                    # (20, 192, field i, force j), e
            tt = {i: np.concatenate([R.torques(FIELD * Zv[c, :, i, :], cells[c][2]) for c in range(N_CELLS)])
                  for i in range(3)}
            tm = {i: np.concatenate([R.torques(dF[c, i], cells[c][2]) for c in range(N_CELLS)]) for i in range(3)}
            pooled = torque_measures(np.concatenate([tm[i] for i in range(3)]), np.concatenate([tt[i] for i in range(3)]))
            by_dir = {"xyz"[i]: torque_measures(tm[i], tt[i], axis=i) for i in range(3)}
            per_cell = [torque_measures(np.concatenate([R.torques(dF[c, i], cells[c][2]) for i in range(3)]),
                                        np.concatenate([R.torques(FIELD * Zv[c, :, i, :], cells[c][2])
                                                        for i in range(3)]))["rel_rms"] for c in range(N_CELLS)]
            zm = z_measures(Zm.reshape(-1, 3, 3), Zv.reshape(-1, 3, 3))
            res["arms"].setdefault(arm, {})[str(seed)] = {"torques": pooled, "by_field_direction": by_dir,
                                                          "rel_rms_by_cell": per_cell, "born": zm}
            lines.append(f"{arm} seed {seed}: rel rms {pooled['rel_rms']:.3f}, rms ratio {pooled['rms_ratio']:.3f}, "
                         f"slope {pooled['slope']:.3f}; from direction {pooled['err_direction']:.3f} (median "
                         f"{pooled['angle_median_deg']:.1f} deg, 90th {pooled['angle_p90_deg']:.1f}), from length "
                         f"{pooled['err_length']:.3f}; by cell {min(per_cell):.3f}-{max(per_cell):.3f}")
            lines.append("    torque about the field's axis (truth's share / model's share / model's error on it): "
                         + ", ".join(f"{d} {v['truth_along_field_share']:.2f}/{v['model_along_field_share']:.2f}/"
                                     f"{v['err_along_field']:.2f}" for d, v in by_dir.items()))
            lines.append(f"    Z*: O rel rms {zm['O']['rel_rms']:.3f} (iso {zm['O']['iso_model']:+.3f} vs "
                         f"{zm['O']['iso_vasp']:+.3f}), H {zm['H']['rel_rms']:.3f} (iso {zm['H']['iso_model']:+.3f} "
                         f"vs {zm['H']['iso_vasp']:+.3f}); each molecule's sum, rms {zm['molecule_sum']['rms_model']:.3f}"
                         f" vs VASP's {zm['molecule_sum']['rms_vasp']:.3f} e")
    # the check: T5's 10 cells read the same way (z only) against T3a's Z*, from the reading's own files
    t5 = check_t5(a)
    if t5:
        res["t5_check"] = t5
        lines += ["", "Check, T5's cells against T3a's Z* (field along z, the reading's model files): "
                  + "; ".join(f"{arm} {v['rel_rms']:.3f}" for arm, v in t5.items())]
    print("\n".join(lines))
    os.makedirs(os.path.dirname(a.write) or ".", exist_ok=True)
    with open(a.write, "w") as fh:
        json.dump(res, fh, indent=1)
    with open(os.path.splitext(a.write)[0] + ".txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"written {a.write}")


def check_t5(a):
    """T5's cells: the model's forces under 0.03 V/A along z (results/e4_a3_read/ours/<arm>_seed0/field.npz) against
    T3a's Z* on the same frames; should reproduce T5's rel rms with VASP's field run replaced by Z*.E."""
    import e4_a2 as A2
    import e4_a3_read as R
    d = os.path.join(REPO, "results/e4_a3/vasp/t3a")
    if not os.path.isdir(d):
        return None
    P = np.load(os.path.join(REPO, "data/e4/test_n64.npz"))["positions"]
    units = [json.load(open(os.path.join(d, f"unit_{k}", "unit.json"))) for k in range(10)]
    out = {}
    for arm in ARMS:
        p = os.path.join(REPO, f"results/e4_a3_read/ours/{arm}_seed0/field.npz")
        if not os.path.exists(p):
            continue
        q = np.load(p)
        dF = np.asarray(q["forces_E"]) - np.asarray(q["forces_0"])
        tt, tm = [], []
        for f in [int(x) for x in q["frame"]]:
            u = next(k for k in range(10) if int(units[k]["frame"]) == f)
            Z = A2.born_charges(os.path.join(d, f"unit_{u}", "OUTCAR.eps"), units[u]["order"])
            tt.append(R.torques(float(q["field_V_A"]) * Z[:, 2, :] / EV_A_PER_HARTREE_BOHR, P[f]))
            tm.append(R.torques(dF[list(q["frame"]).index(f)], P[f]))
        out[arm] = torque_measures(np.concatenate(tm), np.concatenate(tt), axis=2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("predict")
    pr.add_argument("--arm", required=True, choices=ARMS)
    pr.add_argument("--seed", type=int, default=0)
    pr.add_argument("--config", default=None)
    pr.add_argument("--out", default=OUT)
    cp = sub.add_parser("compare")
    cp.add_argument("--out", default=OUT)
    cp.add_argument("--write", default=os.path.join(OUT, "compare.json"))
    a = ap.parse_args()
    os.chdir(REPO)
    {"predict": run_predict, "compare": run_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
