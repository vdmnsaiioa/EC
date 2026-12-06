"""The label-free preprint's Fig. 3 run (exploratory; preprint/fig3_spec.md): Proposition 1's first sharing step against
the charge MACE-POLAR-1 finally puts on each fragment.

    python baselines/mace/preprint_fukui.py [--models polar-1-s,polar-1-m,polar-1-l] [--device cpu] \
        [--out results/preprint/fukui.json]

Runs in the mace-polar env, double precision, about a minute on one CPU core.  For every pair of job 17R (hetero and
the identical-molecule controls) at the gap nearest 1000 A, each orientation, and each model, the run captures with
forward hooks (no edits to mace; mace/modules/extensions.py, PolarMACE.forward):

    lr_source_maps[i]                 summed over the layers: q0, the density before step 0 (per atom, alpha/beta, l <= 1)
    fukui_source_map                  step 0's raw weights f (per atom, alpha/beta), normalised over the structure
    field_dependent_charges_maps[i]   step i+1's added density ([:, :-2]) and raw weights ([:, -2:])

and rebuilds the three sharing steps in NumPy,  q_i,c += F_i,c (X_c - sum_j q_j,c),  X_alpha/beta = (Q +- (2S+1) - 1)/2.
The rebuilt final l = 0 charges and spins must equal the model's 'charges' and 'spins', and the rebuilt last weights
its 'fukui_functions', to <= 1e-10 (VALIDATE); otherwise the bookkeeping is wrong and the script stops.

Per frame: Q_A^(1) per channel, the charge the first step leaves on A (= F_B q0_A - F_A q0_B for a neutral singlet,
Eq. eq:share), Q_A after every step, the final Q_A and spin on A; the same raw step-0 quantities for each molecule
alone (neutral singlet, at the frame's own coordinates), and Q_A^(1) rebuilt from the two molecules alone; per-atom
charges and spins in the pair, alone neutral, and alone at the charge the pair left it with (+-Q_A, multiplicity 1).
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
VALIDATE = 1e-10                                              # e: rebuilt against the model's own output


def call(calc, symbols, pos, charge=0.0, mult=1):
    """one model call with the sharing modules hooked: (outputs as NumPy, captured raw quantities)."""
    import torch
    from mace.tools import torch_tools
    m = calc.models[0]
    lr, fk, fd = [], [], []
    hooks = [x.register_forward_hook(lambda mod, i, o: lr.append(o.detach().cpu().numpy())) for x in m.lr_source_maps]
    hooks.append(m.fukui_source_map.register_forward_hook(lambda mod, i, o: fk.append(o.detach().cpu().numpy())))
    hooks += [x.register_forward_hook(lambda mod, i, o, k=k: fd.append((k, o.detach().cpu().numpy())))
              for k, x in enumerate(m.field_dependent_charges_maps)]
    try:
        batch = calc._atoms_to_batch(P.atoms_of(symbols, pos, charge, mult))
        with torch_tools.default_dtype("float64"):
            out = m(batch.to_dict(), compute_force=False, compute_stress=False)
    finally:
        for h in hooks:
            h.remove()
    n = len(symbols)
    assert len(lr) == len(m.lr_source_maps) and len(fk) == 1, (len(lr), len(fk))
    assert [k for k, _ in fd] == list(range(m.num_recursion_steps)), [k for k, _ in fd]
    g = {k: out[k].detach().cpu().numpy() for k in ("charges", "spins", "fukui_functions", "total_charge", "energy")}
    q0 = sum(x.squeeze(-2) for x in lr).reshape(n, 2, -1)
    return g, {"q0": q0, "f0": fk[0], "steps": [o for _, o in fd]}


def rebuild(cap, charge, mult):
    """the sharing steps in NumPy: (density after each step [n, 2, 4], normalised weights of each step [n, 2])."""
    X = np.array([(charge + mult - 1) / 2, (charge - mult + 1) / 2])
    d = cap["q0"].copy()
    dens, weights = [], []
    for k, raw in enumerate([cap["f0"]] + [o[:, -2:] for o in cap["steps"]]):
        if k > 0:
            d = d + cap["steps"][k - 1][:, :-2].reshape(d.shape)
        s = raw.sum(axis=0)
        F = raw / np.where(s == 0, 1.0, s)
        d = d.copy()
        d[:, :, 0] += F * (X - d[:, :, 0].sum(axis=0))
        dens.append(d)
        weights.append(F)
    return dens, weights


def validate(g, cap, charge, mult):
    dens, weights = rebuild(cap, charge, mult)
    d = dens[-1]
    err = max(np.abs(d[:, 0, 0] + d[:, 1, 0] - g["charges"]).max(),
              np.abs(d[:, 0, 0] - d[:, 1, 0] - g["spins"]).max(),
              np.abs(weights[-1] - g["fukui_functions"]).max())
    return dens, weights, float(err)


def frame(calc, sA, sB, A, B):
    nA = len(sA)
    g, cap = call(calc, sA + sB, np.concatenate([A, B]))
    dens, weights, err = validate(g, cap, 0.0, 1)
    gA, cA = call(calc, sA, A)
    gB, cB = call(calc, sB, B)
    err = max(err, validate(gA, cA, 0.0, 1)[2], validate(gB, cB, 0.0, 1)[2])
    F0 = weights[0]
    q0A, q0B = cap["q0"][:nA, :, 0].sum(axis=0), cap["q0"][nA:, :, 0].sum(axis=0)
    FA, FB = F0[:nA].sum(axis=0), F0[nA:].sum(axis=0)
    Q1 = dens[0][:nA, :, 0].sum(axis=0)                       # per channel, after step 0
    eq_share = FB * q0A - FA * q0B
    # locality: the raw step-0 quantities of each molecule's atoms, pair against alone
    loc = max(np.abs(cap["q0"][:nA] - cA["q0"]).max(), np.abs(cap["q0"][nA:] - cB["q0"]).max(),
              np.abs(cap["f0"][:nA] - cA["f0"]).max(), np.abs(cap["f0"][nA:] - cB["f0"]).max())
    fA, fB = cA["f0"].sum(axis=0), cB["f0"].sum(axis=0)
    qa, qb = cA["q0"][:, :, 0].sum(axis=0), cB["q0"][:, :, 0].sum(axis=0)
    Q1_alone = (fB * qa - fA * qb) / (fA + fB)
    QA = float(g["charges"][:nA].sum())
    gAq, cAq = call(calc, sA, A, QA, 1)
    gBq, cBq = call(calc, sB, B, -QA, 1)
    err = max(err, validate(gAq, cAq, QA, 1)[2], validate(gBq, cBq, -QA, 1)[2])
    return {
        "Q1_A_channels": Q1.tolist(), "Q1_A": float(Q1.sum()), "Q1_A_spin": float(Q1[0] - Q1[1]),
        "eq_share_residual": float(np.abs(Q1 - eq_share).max()),
        "Q1_A_from_alone": float(Q1_alone.sum()), "Q1_A_from_alone_channels": Q1_alone.tolist(),
        "Q_A_after_step": [float(x[:nA, :, 0].sum()) for x in dens],
        "Q_A": QA, "spin_A": float(g["spins"][:nA].sum()), "total_charge": float(np.sum(g["total_charge"])),
        "F0_A_channels": FA.tolist(), "q0_A_channels": q0A.tolist(), "q0_B_channels": q0B.tolist(),
        "f0_raw_A_channels": fA.tolist(), "f0_raw_B_channels": fB.tolist(),
        "q0_atoms": cap["q0"][:, :, 0].tolist(), "f0_raw_atoms": cap["f0"].tolist(), "F0_atoms": F0.tolist(),
        "charges_pair": g["charges"].tolist(), "spins_pair": g["spins"].tolist(),
        "charges_alone": np.concatenate([gA["charges"], gB["charges"]]).tolist(),
        "spins_alone": np.concatenate([gA["spins"], gB["spins"]]).tolist(),
        "charges_alone_charged": np.concatenate([gAq["charges"], gBq["charges"]]).tolist(),
        "spins_alone_charged": np.concatenate([gAq["spins"], gBq["spins"]]).tolist(),
        "n_A": nA, "validation_error": err, "locality_error": float(loc),
    }


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else None


def summarise(rows):
    het = [r for r in rows if r["kind"] == "hetero"]
    ctl = [r for r in rows if r["kind"] == "control"]
    x, y = np.array([r["Q1_A"] for r in het]), np.array([r["Q_A"] for r in het])
    return {
        "hetero_corr_Q1_final": corr(x, y),
        "hetero_slope_through_origin": float(x @ y / (x @ x)),
        "hetero_rms_Q1": float(np.sqrt(np.mean(x ** 2))), "hetero_rms_final": float(np.sqrt(np.mean(y ** 2))),
        "hetero_rel_rms_final_minus_Q1": float(np.sqrt(np.mean((y - x) ** 2)) / np.sqrt(np.mean(y ** 2))),
        "hetero_sign_agreement": float(np.mean(np.sign(x) == np.sign(y))),
        "controls_max_abs_Q1": max(abs(r["Q1_A"]) for r in ctl),
        "controls_max_abs_final": max(abs(r["Q_A"]) for r in ctl),
        "worst_validation_error": max(r["validation_error"] for r in rows),
        "worst_locality_error": max(r["locality_error"] for r in rows),
        "worst_eq_share_residual": max(r["eq_share_residual"] for r in rows),
        "worst_Q1_from_alone_minus_pair": max(abs(r["Q1_A_from_alone"] - r["Q1_A"]) for r in rows),
        "worst_total_charge": max(abs(r["total_charge"]) for r in rows),
    }


def run(a):
    report = {"environment": P.environment(), "gap": GAP, "validate": VALIDATE, "models": {}}
    for model in a.models.split(","):
        t0 = time.time()
        calc = P.load(model, a.device)
        rows = []
        for x, y in R17.CONTROLS + R17.HETERO:
            _, s = R17.pair_system(x, y)
            g = int(np.argmin(np.abs(s["gaps"] - GAP)))
            for k in range(len(s["A"])):
                r = frame(calc, s["symbols_A"], s["symbols_B"], s["A"][k], s["B"][k, g])
                rows.append({"pair": f"{x}-{y}", "kind": s["kind"], "orientation": k, "gap": float(s["gaps"][g]),
                             "symbols": s["symbols_A"] + s["symbols_B"], **r})
        summary = summarise(rows)
        report["models"][model] = {"checkpoint_sha256": P.sha256(P.checkpoint_path(model)), "frames": rows,
                                   "summary": summary, "seconds": time.time() - t0}
        print(f"\n{model}: the first sharing step's Q_A^(1) against the final Q_A at {GAP:g} A (e)", flush=True)
        print(f"  {'frame':24s} {'Q_A^(1)':>11s} {'after 1':>11s} {'final':>11s} {'valid.':>8s} {'local':>8s}")
        for r in rows:
            st = r["Q_A_after_step"]
            print(f"  {r['pair'] + ' #' + str(r['orientation']):24s} {r['Q1_A']:+11.6f} {st[1]:+11.6f} "
                  f"{r['Q_A']:+11.6f} {r['validation_error']:8.1e} {r['locality_error']:8.1e}")
        print("  " + "; ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in summary.items())
              + f"   [{time.time() - t0:.0f} s]", flush=True)
        if summary["worst_validation_error"] > VALIDATE:
            sys.exit(f"{model}: the rebuilt sharing steps miss the model's output by "
                     f"{summary['worst_validation_error']:.2e} e > {VALIDATE:g}: the bookkeeping is wrong; nothing written")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    print(f"written {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="polar-1-s,polar-1-m,polar-1-l")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/preprint/fukui.json")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
