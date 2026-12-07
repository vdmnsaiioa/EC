"""Exploratory (6 Dec 2026): the direct test of Proposition 1's Eq. (prop1) in MACE-POLAR-1.

Proposition 1: as R -> infinity, E(AB) - E(A) - E(B) -> [E_A(x_A^pair) - E_A(x_A^alone)] + [E_B(x_B^pair) - E_B(x_B^alone)],
where x_F is fragment F's share: the charges and spins of its atoms at every sharing step. preprint_charging.py and
charge_spin_check.py approximated E_F(x_F^pair) by charging F alone through the total charge (and spin) input, which
gives F its final totals already at the first step. Here F alone gets exactly its pair share at every step.

How. PolarMACE.forward (mace-torch 0.3.18, mace/modules/extensions.py) shares the alpha and beta charge three times,
q_i,c += F_i,c (X_c - sum_j q_j,c) with F normalised over the structure and X_c = (Q +- (2S+1) - 1)/2 fixed. If the
sources and raw weights of F's atoms are the same alone as in the pair (local; checked to 2e-13 in fukui.json), then
F alone with the target X_c^(u) = sum_{i in F} x_i,c^(u,pair) at step u gets x_i,c^(u) = x_i,c^(u,pair) atom by atom:
alone, atom i receives f_i (X^(u) - q0_F)/f_F; in the pair, f_i (X - q0_A - q0_B)/(f_A + f_B), and X^(u) - q0_F equals
f_F (X - q0_A - q0_B)/(f_A + f_B) by the definition of X^(u). Later steps' sources and weights also depend on the field
features, which differ from the pair's only by the other fragment's field (vanishing as R grows), so the reproduction
is checked, not assumed (share_mismatch).

The override is made by copying PolarMACE.forward's source with five textual replacements (each asserted to occur
once) and binding the copy to the loaded model: the targets of each step may be overridden, and the density after each
step is recorded. Nothing in mace is edited. With no override the copy reproduces the model's energy exactly (checked
on every structure: patch_check).

Systems: job 17R's eight different and three identical closed-shell pairs, four orientations, at 1000 A and with B
moved further along the line of centres to 10^4 A; preprint_radicals.py's radical pairs in the triplet at 10^3 and
10^4 A. Output results/preprint/prop1.json.

    ~/anaconda3/envs/mace-polar/bin/python baselines/mace/preprint_prop1.py [--models ...] [--out ...]
"""
import argparse
import inspect
import json
import os
import sys
import textwrap
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, HERE)
import e4_job17r as R17                                       # noqa: E402
import preprint_common as P                                   # noqa: E402
import preprint_radicals as RAD                               # noqa: E402

GAPS = (1000.0, 10000.0)
RAD_DIST = (1000.0, 10000.0)


# ---------------------------------------------------------------------------------------------------------- the patch
def _tgt(model, step, ch, default):
    o = getattr(model, "_override", None)
    if o is None:
        return default
    import torch
    return torch.full_like(default, float(o[step][ch]))


def _rec(model, d):
    r = getattr(model, "_record", None)
    if r is not None:
        r.append(d.detach().cpu().numpy().copy())


def patched_forward(model):
    import mace.modules.extensions as ext
    src = textwrap.dedent(inspect.getsource(type(model).forward))
    reps = [
        ("* ((Q_p_S / 2) - pred_total_charges_0[:, 0])", "* (_tgt(self, 0, 0, Q_p_S / 2) - pred_total_charges_0[:, 0])"),
        ("* ((Q_m_S / 2) - pred_total_charges_0[:, 1])", "* (_tgt(self, 0, 1, Q_m_S / 2) - pred_total_charges_0[:, 1])"),
        ('# print("spin_charge_density", spin_charge_density)', "_rec(self, spin_charge_density)"),
        ("current_fukui_sources[:, 0] * ((Q_p_S / 2) - pred_total_charges[:, 0])",
         "current_fukui_sources[:, 0] * (_tgt(self, i + 1, 0, Q_p_S / 2) - pred_total_charges[:, 0])"),
        ("current_fukui_sources[:, 1] * ((Q_m_S / 2) - pred_total_charges[:, 1])\n",
         "current_fukui_sources[:, 1] * (_tgt(self, i + 1, 1, Q_m_S / 2) - pred_total_charges[:, 1])\n"
         "        _rec(self, spin_charge_density)\n"),
    ]
    for old, new in reps:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    # the recording line after step 0 must sit at the method body's indentation, the one in the loop at the loop's
    assert "\n    _rec(self, spin_charge_density)\n" in src and "\n        _rec(self, spin_charge_density)\n" in src
    ns = dict(vars(ext))
    ns.update(_tgt=_tgt, _rec=_rec)
    exec(compile(src, "<patched PolarMACE.forward>", "exec"), ns)
    return types.MethodType(ns["forward"], model)


# ------------------------------------------------------------------------------------------------------------ calls
def call(calc, symbols, pos, charge=0, mult=1, override=None):
    """(energy eV, {part: eV}, density after each step [steps][n, 2, 4])"""
    import torch
    from mace.tools import torch_tools
    m = calc.models[0]
    m._override, m._record = override, []
    batch = calc._atoms_to_batch(P.atoms_of(symbols, pos, charge, mult))
    try:
        with torch_tools.default_dtype("float64"):
            out = m(batch.to_dict(), compute_force=False, compute_stress=False)
    finally:
        rec, m._override, m._record = m._record, None, None
    assert len(rec) == 1 + m.num_recursion_steps, len(rec)
    e = float(out["energy"].detach().cpu()[0])
    parts = {k: float(out[k].detach().cpu()[0]) for k in P.PARTS if isinstance(out.get(k), torch.Tensor)}
    return e, parts, rec


def check_patch(calc, symbols, pos, charge, mult, e_patched):
    """the unpatched model's energy on the same structure (eV difference)"""
    m = calc.models[0]
    f = m.__dict__.pop("forward")
    try:
        e = P.raw_energy(calc, symbols, pos, charge, mult)[0]
    finally:
        m.forward = f
    return abs(e - e_patched)


def frame(calc, sA, sB, A, B, mult_pair, mult_frag, check=False):
    """measured and predicted residual (kcal/mol) for one pair geometry"""
    nA = len(sA)
    eAB, pAB, rAB = call(calc, sA + sB, np.concatenate([A, B]), 0, mult_pair)
    out = {"patch_check": check_patch(calc, sA + sB, np.concatenate([A, B]), 0, mult_pair, eAB) if check else None}
    pred, parts_pred, parts_meas, mism, mism_full, totals = 0.0, {}, {}, 0.0, 0.0, {}
    e_alone = 0.0
    for name, sym, X, sl in (("A", sA, A, slice(0, nA)), ("B", sB, B, slice(nA, None))):
        e0, p0, _ = call(calc, sym, X, 0, mult_frag)
        tgt = [d[sl, :, 0].sum(axis=0) for d in rAB]                    # [step][channel]
        e1, p1, r1 = call(calc, sym, X, 0, mult_frag, override=tgt)
        mism = max(mism, max(np.abs(a[:, :, 0] - b[sl, :, 0]).max() for a, b in zip(r1, rAB)))
        mism_full = max(mism_full, max(np.abs(a - b[sl]).max() for a, b in zip(r1, rAB)))
        pred += e1 - e0
        e_alone += e0
        for k in p1:
            parts_pred[k] = parts_pred.get(k, 0.0) + (p1[k] - p0[k]) * P.KCAL_PER_EV
            parts_meas[k] = parts_meas.get(k, 0.0) - p0[k] * P.KCAL_PER_EV
        totals[name] = {"charge_per_step": [float(t.sum()) for t in tgt], "spin_per_step": [float(t[0] - t[1]) for t in tgt]}
    for k in parts_meas:
        parts_meas[k] += pAB[k] * P.KCAL_PER_EV
    out.update(measured=(eAB - e_alone) * P.KCAL_PER_EV, predicted=pred * P.KCAL_PER_EV, share_mismatch=float(mism),
               density_mismatch=float(mism_full), parts_measured=parts_meas, parts_predicted=parts_pred, totals=totals)
    return out


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else None


def summarise(rows):
    out = {}
    for kind in ("hetero", "control"):
        sel = [r for r in rows if r["kind"] == kind]
        if not sel:
            continue
        m, p = np.array([r["measured"] for r in sel]), np.array([r["predicted"] for r in sel])
        out[kind] = {"n": len(sel), "measured_rms": float(np.sqrt(np.mean(m ** 2))),
                     "predicted_rms": float(np.sqrt(np.mean(p ** 2))),
                     "max_abs_difference": float(np.abs(m - p).max()),
                     "rel_rms_difference": float(np.sqrt(np.mean((m - p) ** 2)) / max(np.sqrt(np.mean(m ** 2)), 1e-300)),
                     "corr": corr(m, p), "worst_share_mismatch": max(r["share_mismatch"] for r in sel),
                     "worst_density_mismatch": max(r["density_mismatch"] for r in sel)}
    return out


def run(a):
    report = {"environment": P.environment(), "gaps": list(GAPS), "radical_distances": list(RAD_DIST), "models": {}}
    for model in a.models.split(","):
        t0 = time.time()
        calc = P.load(model, a.device)
        calc.models[0].forward = patched_forward(calc.models[0])
        res = {"molecules": {}, "radicals": {}}
        worst_patch = 0.0
        for gap in GAPS:
            rows = []
            for x, y in R17.CONTROLS + R17.HETERO:
                _, s = R17.pair_system(x, y)
                g = int(np.argmin(np.abs(s["gaps"] - 1000.0)))
                for k in range(len(s["A"])):
                    A, B = s["A"][k], s["B"][k, g]
                    if gap != 1000.0:                                  # B further along the line of centres
                        u = B.mean(axis=0) - A.mean(axis=0)
                        B = B + (gap - float(s["gaps"][g])) * u / np.linalg.norm(u)
                    r = frame(calc, s["symbols_A"], s["symbols_B"], A, B, 1, 1, check=(gap == 1000.0 and k == 0))
                    worst_patch = max(worst_patch, r["patch_check"] or 0.0)
                    rows.append({"pair": f"{x}-{y}", "kind": s["kind"], "orientation": k, **r})
            res["molecules"][str(gap)] = {"frames": rows, "summary": summarise(rows)}
        for d in RAD_DIST:
            rows = []
            for x, y in RAD.CONTROLS + RAD.HETERO:
                sa, pa = RAD.RADICALS[x]
                sb, pb = RAD.RADICALS[y]
                A, B = np.array(pa, float), np.array(pb, float) + [0.0, 0.0, d]
                r = frame(calc, sa, sb, A, B, 3, 2, check=(d == RAD_DIST[0]))
                worst_patch = max(worst_patch, r["patch_check"] or 0.0)
                rows.append({"pair": f"{x}+{y}", "kind": "control" if x == y else "hetero", **r})
            res["radicals"][str(d)] = {"frames": rows, "summary": summarise(rows)}
        res["worst_patch_check_eV"] = worst_patch
        res["checkpoint_sha256"] = P.sha256(P.checkpoint_path(model))
        res["seconds"] = time.time() - t0
        report["models"][model] = res
        print(f"\n{model}  [patch check {worst_patch:.1e} eV; {time.time() - t0:.0f} s]", flush=True)
        for sysname, by in (("molecules", res["molecules"]), ("radicals", res["radicals"])):
            for d, v in by.items():
                for kind, s in v["summary"].items():
                    print(f"  {sysname:9s} {float(d):>7g} A {kind:7s} n={s['n']:2d}  measured rms {s['measured_rms']:.4g}  "
                          f"predicted rms {s['predicted_rms']:.4g}  max|m-p| {s['max_abs_difference']:.2e}  "
                          f"rel {s['rel_rms_difference']:.2e}  share mismatch {s['worst_share_mismatch']:.1e}  "
                          f"density {s['worst_density_mismatch']:.1e}", flush=True)
        if worst_patch > 1e-10:
            sys.exit(f"{model}: the patched forward misses the model by {worst_patch:.2e} eV; nothing written")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    print(f"written {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="polar-1-s,polar-1-m,polar-1-l")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=os.path.join(REPO, "results/preprint/prop1.json"))
    run(ap.parse_args())


if __name__ == "__main__":
    main()
