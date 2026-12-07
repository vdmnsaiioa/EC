"""Exploratory (6 Dec 2026; outputs in results/preprint/charge_spin.json): Proposition 1's Eq. (1) with the whole net share, charge and spin.

preprint_charging.py charges each fragment alone to the net charge Q_A it carries in the pair, at multiplicity 1, so
each fragment alone has zero net spin. In the singlet pair the model leaves each fragment a net spin s_A (fukui.json).
Here each fragment alone gets both, through the model's total charge and spin inputs (a fractional multiplicity
1 + t; the sign of t that reproduces s_A is found and checked), and the sum of the two fragments' energy changes is
compared with the plateau at 1000 A:

    measured  = E(AB) - E(A) - E(B)
    charge    = [E_A(Q_A, 1) - E_A] + [E_B(-Q_A, 1) - E_B]                 (preprint_charging.py's prediction)
    full      = [E_A(Q_A, s_A) - E_A] + [E_B(-Q_A, s_B) - E_B]

    ~/anaconda3/envs/mace-polar/bin/python preprint/charge_spin_check.py [--out results/preprint/charge_spin.json]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

EC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EC, "scripts"))
sys.path.insert(0, os.path.join(EC, "baselines/mace"))
import e4_job17r as R17                                       # noqa: E402
import preprint_common as P                                   # noqa: E402

GAP = 1000.0


def stats(m, p):
    m, p = np.asarray(m), np.asarray(p)
    return {"corr": float(np.corrcoef(m, p)[0, 1]), "rel_rms_residual": float(np.sqrt(np.mean((m - p) ** 2)) /
                                                                              np.sqrt(np.mean(m ** 2)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(EC, "results/preprint/charge_spin.json"))
    a = ap.parse_args()
    report = {"environment": P.environment(), "gap": GAP, "models": {}}
    for model in P.FOUNDATION:
        t0 = time.time()
        calc = P.load(model, "cpu", documented=True)
        # the sign convention of the spin input, from one probe: water alone with multiplicity 1 + 0.01
        sym, pos = R17.geometry("H2O")
        _, _, _, sp = P.raw_energy(calc, sym, pos, 0.0, 1.01)
        sign = float(np.sign(sp.sum()))
        rows, worst = [], 0.0
        for x, y in R17.HETERO:
            _, s = R17.pair_system(x, y)
            g = int(np.argmin(np.abs(s["gaps"] - GAP)))
            nA = len(s["symbols_A"])
            for k in range(len(s["A"])):
                A, B = s["A"][k], s["B"][k, g]
                eA, pA, _, _ = P.raw_energy(calc, s["symbols_A"], A)
                eB, pB, _, _ = P.raw_energy(calc, s["symbols_B"], B)
                eAB, pAB, q, sp = P.raw_energy(calc, s["symbols_A"] + s["symbols_B"], np.concatenate([A, B]))
                QA, sA, sB = float(q[:nA].sum()), float(sp[:nA].sum()), float(sp[nA:].sum())
                eAq = P.raw_energy(calc, s["symbols_A"], A, QA, 1)[0]
                eBq = P.raw_energy(calc, s["symbols_B"], B, -QA, 1)[0]
                eAs, pAs, qa, spa = P.raw_energy(calc, s["symbols_A"], A, QA, 1 + sign * sA)
                eBs, pBs, qb, spb = P.raw_energy(calc, s["symbols_B"], B, -QA, 1 + sign * sB)
                worst = max(worst, abs(qa.sum() - QA), abs(qb.sum() + QA), abs(spa.sum() - sA), abs(spb.sum() - sB))
                rows.append({"pair": f"{x}-{y}", "orientation": k, "Q_A": QA, "spin_A": sA, "spin_B": sB,
                             "measured": (eAB - eA - eB) * P.KCAL_PER_EV,
                             "charge": ((eAq - eA) + (eBq - eB)) * P.KCAL_PER_EV,
                             "full": ((eAs - eA) + (eBs - eB)) * P.KCAL_PER_EV,
                             "measured_parts": {t: (pAB[t] - pA[t] - pB[t]) * P.KCAL_PER_EV for t in pAB},
                             "full_parts": {t: (pAs[t] - pA[t] + pBs[t] - pB[t]) * P.KCAL_PER_EV for t in pAB},
                             "spins_pair": sp.tolist(), "spins_alone_spun": np.concatenate([spa, spb]).tolist(),
                             "charges_pair": q.tolist(), "charges_alone_spun": np.concatenate([qa, qb]).tolist()})
        m = [r["measured"] for r in rows]
        def misfit(kp, ka):
            y = np.concatenate([r[kp] for r in rows]); x = np.concatenate([r[ka] for r in rows])
            return float(np.sqrt(np.mean((y - x) ** 2)) / np.sqrt(np.mean(y ** 2)))
        rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
        by_part = {t: {"measured_rms": rms([r["measured_parts"][t] for r in rows]),
                       "full_rms": rms([r["full_parts"][t] for r in rows]),
                       "diff_rms": rms([r["measured_parts"][t] - r["full_parts"][t] for r in rows])}
                   for t in rows[0]["measured_parts"]}
        summ = {"by_part": by_part, "atom_misfit_spins_full": misfit("spins_pair", "spins_alone_spun"),
                "atom_misfit_charges_full": misfit("charges_pair", "charges_alone_spun"),
                "measured_rms": float(np.sqrt(np.mean(np.square(m)))),
                "charge": stats(m, [r["charge"] for r in rows]), "full": stats(m, [r["full"] for r in rows]),
                "worst_share_mismatch": worst, "spin_input_sign": sign}
        report["models"][model] = {"rows": rows, "summary": summ, "seconds": time.time() - t0}
        print(model, json.dumps(summ), f"[{time.time() - t0:.0f} s]", flush=True)
    json.dump(report, open(a.out, "w"), indent=1)
    print("written", a.out)


if __name__ == "__main__":
    main()
