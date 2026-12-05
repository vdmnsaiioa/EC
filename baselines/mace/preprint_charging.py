"""The label-free preprint's check of the class statement (v0.0.51; the Project's paper plan, Proposition 1 and Fig. 3):
is the plateau at 1000 A entirely the charge moved between the two fragments?

    python baselines/mace/preprint_charging.py [--models polar-1-s,polar-1-m,polar-1-l] [--device cpu] \
        [--out results/preprint/charging.json]

Runs in the mace-polar env; a minute or two a model on a CPU.  Beyond the receptive field the two fragments' graphs are
disconnected; what couples them is the long-range part, whose Coulomb term between their net charges falls as
Q_A Q_B / R.  If nothing else couples them, the interaction at large R is each fragment's own energy at the charge it
was left with, less its energy neutral:

    E(AB) - E(A) - E(B)  ->  [E_A(Q_A) - E_A(0)] + [E_B(-Q_A) - E_B(0)],

where Q_A is the net charge on A in AB (the model's own charges) and E_F(Q) is fragment F alone at total charge Q (the
model accepts fractional total charges).  For every hetero pair and orientation of job 17R at 1000 A, and for the
identical-molecule controls, this script reads the interaction and Q_A from AB, then evaluates both fragments alone at
Q_A and -Q_A: the measured plateau against the prediction.  For NaCl and LiF (singlet, 1000 A) the same with the
atoms' reference the neutral doublets (multiplicity 2) and the charged atoms at multiplicity 1, as the singlet pair's
alpha and beta channels split the charge.

Beside: each molecule's charging curve near Q = 0 (Q = 0, +-0.002, +-0.005, +-0.01, +-0.02, +-0.05; multiplicity 1),
its slope and curvature at 0 -- the electronegativity and hardness of Proposition 1's quadratic picture -- and that
picture's predicted Q_A* = (chi_B - chi_A) / (eta_A + eta_B).  MACE-POLAR-1 does not minimise a charge functional: it
adds the structure's missing charge to every atom with learned Fukui weights normalised over the whole structure
(mace/modules/extensions.py, the SCF fixed point), so Q_A* need not hold; the plateau's identity above must.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, HERE)
import e4_job17r as R17                                       # noqa: E402
import preprint_common as P                                   # noqa: E402

GAP = 1000.0
CURVE_Q = (-0.05, -0.02, -0.01, -0.005, -0.002, 0.0, 0.002, 0.005, 0.01, 0.02, 0.05)
DOUBLET = 2


def curve(calc, symbols, pos, mult=1):
    """E(Q) - E(0) in kcal/mol on CURVE_Q; the slope and curvature at 0 (eV/e, eV/e^2) from Q = +-0.005."""
    E = np.array([P.raw_energy(calc, symbols, pos, q, mult)[0] for q in CURVE_Q])
    i0, ip, im = CURVE_Q.index(0.0), CURVE_Q.index(0.005), CURVE_Q.index(-0.005)
    chi = (E[ip] - E[im]) / 0.01
    eta = (E[ip] + E[im] - 2 * E[i0]) / 0.005 ** 2
    return (E - E[i0]) * P.KCAL_PER_EV, float(chi), float(eta)


def pair_rows(calc, a, b):
    _, s = R17.pair_system(a, b)
    g = int(np.argmin(np.abs(s["gaps"] - GAP)))
    nA = len(s["symbols_A"])
    rows = []
    for k in range(len(s["A"])):
        A, B = s["A"][k], s["B"][k, g]
        eA = P.raw_energy(calc, s["symbols_A"], A)[0]
        eB = P.raw_energy(calc, s["symbols_B"], B)[0]
        eAB, _, q, sp = P.raw_energy(calc, s["symbols_A"] + s["symbols_B"], np.concatenate([A, B]))
        QA = float(q[:nA].sum())
        eAq = P.raw_energy(calc, s["symbols_A"], A, QA, 1)[0]
        eBq = P.raw_energy(calc, s["symbols_B"], B, -QA, 1)[0]
        _, cA, hA = curve(calc, s["symbols_A"], A)
        _, cB, hB = curve(calc, s["symbols_B"], B)
        rows.append({"pair": f"{a}-{b}", "orientation": k, "Q_A": QA,
                     "spin_A": float(sp[:nA].sum()) if sp is not None else None,
                     "measured": (eAB - eA - eB) * P.KCAL_PER_EV,
                     "predicted": ((eAq - eA) + (eBq - eB)) * P.KCAL_PER_EV,
                     "chi_A": cA, "eta_A": hA, "chi_B": cB, "eta_B": hB,
                     "Q_A_quadratic": (cB - cA) / (hA + hB)})
    return rows


def ion_row(calc, name):
    s = R17.ion_system(name)
    sM, sX = s["symbols"]
    g = int(np.argmin(np.abs(s["R"] - GAP)))
    z = np.zeros((1, 3))
    eM, eX = P.raw_energy(calc, [sM], z, 0, DOUBLET)[0], P.raw_energy(calc, [sX], z, 0, DOUBLET)[0]
    e, _, q, sp = P.raw_energy(calc, s["symbols"], s["positions"][g], 0, 1)
    qM = float(q[0])
    eMq, eXq = P.raw_energy(calc, [sM], z, qM, 1)[0], P.raw_energy(calc, [sX], z, -qM, 1)[0]
    return {"pair": name, "Q_A": qM, "spin_A": float(sp[0]) if sp is not None else None,
            "measured": (e - eM - eX) * P.KCAL_PER_EV, "predicted": ((eMq - eM) + (eXq - eX)) * P.KCAL_PER_EV}


def run(a):
    report = {"environment": P.environment(), "gap": GAP, "models": {}}
    for model in a.models.split(","):
        t0 = time.time()
        calc = P.load(model, a.device)
        rows = []
        for x, y in R17.CONTROLS + R17.HETERO:
            rows += pair_rows(calc, x, y)
        ions = [ion_row(calc, n) for n in R17.IONS]
        curves = {}
        for mol in sorted({m for p in R17.HETERO + R17.CONTROLS for m in p}):
            sym, pos = R17.geometry(mol)
            c, chi, eta = curve(calc, sym, pos)
            curves[mol] = {"Q": list(CURVE_Q), "dE_kcal": c.tolist(), "chi_eV": chi, "eta_eV": eta}
        het = [r for r in rows if r["pair"].split("-")[0] != r["pair"].split("-")[1]]
        m_, p_ = np.array([r["measured"] for r in het]), np.array([r["predicted"] for r in het])
        resid = float(np.sqrt(np.mean((m_ - p_) ** 2)) / np.sqrt(np.mean(m_ ** 2)))
        qa, qq = np.array([r["Q_A"] for r in het]), np.array([r["Q_A_quadratic"] for r in het])
        summary = {"hetero_measured_rms": float(np.sqrt(np.mean(m_ ** 2))), "hetero_rel_rms_residual": resid,
                   "hetero_corr": float(np.corrcoef(m_, p_)[0, 1]) if len(m_) > 2 else None,
                   "Q_quadratic_corr": float(np.corrcoef(qa, qq)[0, 1]) if len(qa) > 2 else None,
                   "Q_quadratic_ratio_median": float(np.median(qq / qa))}
        report["models"][model] = {"pairs": rows, "ions": ions, "curves": curves, "summary": summary,
                                   "seconds": time.time() - t0}
        print(f"\n{model}: the plateau at {GAP:g} A against the fragments' own charging at the charge moved "
              f"(kcal/mol; Q_A in e)", flush=True)
        print(f"  {'pair':22s} {'Q_A':>10s} {'measured':>11s} {'predicted':>11s} {'Q_A quadratic':>14s}")
        for r in rows:
            print(f"  {r['pair'] + ' #' + str(r['orientation']):22s} {r['Q_A']:+10.5f} {r['measured']:+11.6f} "
                  f"{r['predicted']:+11.6f} {r['Q_A_quadratic']:+14.5f}")
        for r in ions:
            print(f"  {r['pair']:22s} {r['Q_A']:+10.5f} {r['measured']:+11.4f} {r['predicted']:+11.4f}")
        print(f"  hetero pairs: measured rms {summary['hetero_measured_rms']:.5f}; prediction's residual "
              f"{100 * resid:.1f} % of it; correlation {summary['hetero_corr']:.4f}.  The quadratic picture's Q_A*: "
              f"correlation {summary['Q_quadratic_corr']:.3f} with the charge moved, median ratio "
              f"{summary['Q_quadratic_ratio_median']:.2f}   [{report['models'][model]['seconds']:.0f} s]", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    print(f"written {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="polar-1-s,polar-1-m,polar-1-l")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/preprint/charging.json")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
