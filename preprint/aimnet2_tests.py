"""Exploratory (6 Dec 2026; outputs in results/preprint/aimnet2.json): the label-free tests on AIMNet2.

AIMNet2 (aimnet 0.2.6, MIT) shares each structure's total charge over all of its atoms with learned weights normalised
over the whole structure (aimnet/ops.py, nse: q_i = q_i' + f_i (Q - sum q') / sum f, after every charge update), the
form of Proposition 1; the NSE model does it separately for the alpha and beta channels, with targets
(Q +- (mult - 1)) / 2. Coulomb between the final charges is summed over all pairs for an open structure
(LRCoulomb, method "simple"); D3 is cut at 15 A.

Models: aimnet2-wb97m-d3_{0..3} (closed shells; no spin input) and aimnet2-nse_{0..3} (charge and multiplicity), each
ensemble member read on its own, like seeds. Run in float64: the model, its Coulomb and D3 modules and the inputs are
cast (the calculator's default is float32; on H2O-NH3 at 1000 A the two agree to 3e-5 kcal/mol).

FLOOR: aimnet's geometry is partly single precision whatever the model's dtype: one water molecule's energy changes
by 1.5e-4 kcal/mol when it is translated by 1000 A (2.5e-3 at 1e4 A). Each fragment alone is therefore evaluated at the
coordinates it has in the pair, so that this error cancels in E_int (the exact E(B) does not depend on where B is).

Tests, on the same structures as MACE-POLAR-1:
  separability: job 17's water clusters (8 + 8, 16 + 16) and job 17R's eight different and three identical pairs
                (4 orientations), at 30 and 1000 A;
  rotation:     job 17R's eight molecules alone, 8 orientations;
  triplet:      preprint_radicals.py's pairs without Na or Li (not in AIMNet2), NSE models only.

    ~/anaconda3/envs/aimnet/bin/python -s preprint/aimnet2_tests.py
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

EC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EC, "scripts"))
sys.path.insert(0, os.path.join(EC, "baselines/mace"))
import e4_job17 as J17                                       # noqa: E402  (NumPy only)
import e4_job17r as R17                                      # noqa: E402  (NumPy only)
import separability as SEP                                   # noqa: E402  (frames: NumPy only)
import preprint_radicals as RAD                              # noqa: E402  (RADICALS, pairs, DIST, limit)

KCAL_PER_EV = 23.060547830619026
GAPS = (30.0, 1000.0)
ROT_MOLS = ("H2O", "NH3", "HF", "CH4", "CH3OH", "CH3CN", "CH3COCH3", "C6H6")
NO_ELEMENT = {"Na", "Li"}
MODELS = [f"aimnet2-wb97m-d3_{i}" for i in range(4)] + [f"aimnet2-nse_{i}" for i in range(4)]


def load(name):
    from aimnet.calculators import AIMNet2Calculator
    c = AIMNet2Calculator(name, device="cpu")
    c.model = c.model.double()
    for m in (c.external_coulomb, c.external_dftd3):
        if m is not None:
            m.double()
    c.keys_in = {k: (torch.float64 if v == torch.float else v) for k, v in c.keys_in.items()}
    c.keys_in_optional = {k: (torch.float64 if v == torch.float else v) for k, v in c.keys_in_optional.items()}
    return c


def call(c, numbers, pos, nse, charge=0.0, mult=1.0):
    d = {"coord": np.asarray(pos, float), "numbers": np.asarray(numbers), "charge": charge}
    if nse:
        d["mult"] = mult
    o = c(d)
    e = float(np.ravel(o["energy"].detach().double().numpy())[0]) * KCAL_PER_EV
    q = np.ravel(o["charges"].detach().double().numpy())
    s = np.ravel(o["spin_charges"].detach().double().numpy()) if "spin_charges" in o else None
    return e, q, s


def Z(symbols):
    from ase.data import atomic_numbers
    return [atomic_numbers[x] for x in symbols]


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def run_model(name):
    nse = "nse" in name
    c = load(name)
    out = {}
    # separability, different and identical molecules
    mol = {}
    for a, b in R17.HETERO + R17.CONTROLS:
        _, s = R17.pair_system(a, b)
        zA, zB, nA = Z(s["symbols_A"]), Z(s["symbols_B"]), len(s["symbols_A"])
        rows = []
        for k in range(len(s["A"])):
            A = s["A"][k]
            eA = call(c, zA, A, nse)[0]
            r = {}
            for d in GAPS:
                g = int(np.argmin(np.abs(s["gaps"] - d)))
                eB = call(c, zB, s["B"][k, g], nse)[0]          # B alone where it sits in the pair (see FLOOR)
                e, q, sp = call(c, zA + zB, np.concatenate([A, s["B"][k, g]]), nse)
                r[str(d)] = {"E": e - eA - eB, "q_A": float(q[:nA].sum()),
                             "s_A": float(sp[:nA].sum()) if sp is not None else None}
            rows.append(r)
        mol[f"{a}-{b}"] = {"kind": "control" if a == b else "hetero", "frames": rows}
    out["molecules"] = mol
    # separability, water clusters
    F = SEP.frames(J17.TRUTH, [1000.0], [8, 16])
    cl = {}
    for n, (A, Bs, gaps, _) in F.items():
        E = {str(d): [] for d in GAPS}
        Q = {str(d): [] for d in GAPS}
        for p in range(len(A)):
            z = Z("OHH" * (len(A[p]) // 3))
            eA = call(c, z, A[p], nse)[0]
            for d in GAPS:
                g = int(np.argmin(np.abs(gaps - d)))
                eB = call(c, z, Bs[p, g], nse)[0]
                e, q, _ = call(c, z + z, np.concatenate([A[p], Bs[p, g]]), nse)
                E[str(d)].append(e - eA - eB)
                Q[str(d)].append(float(q[:len(A[p])].sum()))
        cl[str(n)] = {"E": E, "q_A": Q}
    out["clusters"] = cl
    # rotation
    rot = {}
    for m in ROT_MOLS:
        sym, Pos = R17.rotated(m, 8)
        E = [call(c, Z(sym), p, nse)[0] for p in Pos]
        rot[m] = float(np.ptp(E))
    out["rotation"] = rot
    # triplet (NSE only)
    if nse:
        e1 = {k: call(c, Z(s), p, True, 0.0, 2.0)[0] for k, (s, p) in RAD.RADICALS.items() if not set(s) & NO_ELEMENT}
        trip = {}
        for x, y in RAD.CONTROLS + RAD.HETERO:
            if x not in e1 or y not in e1:
                continue
            sa, pa = RAD.RADICALS[x]
            sb, pb = RAD.RADICALS[y]
            Es, qs, ss = [], [], []
            for d in RAD.DIST:
                pos = np.concatenate([np.array(pa), np.array(pb) + [0.0, 0.0, d]])
                e, q, sp = call(c, Z(sa + sb), pos, True, 0.0, 3.0)
                eb = call(c, Z(sb), np.array(pb) + [0.0, 0.0, d], True, 0.0, 2.0)[0]
                Es.append(e - e1[x] - eb); qs.append(float(q[:len(sa)].sum())); ss.append(float(sp[:len(sa)].sum()))
            c0, c1 = RAD.limit(Es)
            trip[f"{x}+{y}"] = {"kind": "control" if x == y else "hetero", "E": Es, "q_A": qs, "s_A": ss,
                                "limit_kcal": c0, "inverse_R_kcal_A": c1}
        out["triplet"] = trip
    # summary
    het = [f for v in mol.values() if v["kind"] == "hetero" for f in v["frames"]]
    E1000 = [f["1000.0"]["E"] for f in het]
    per_pair = {k: rms([f["1000.0"]["E"] for f in v["frames"]]) for k, v in mol.items()}
    summ = {"hetero_rms_1000": rms(E1000),
            "hetero_pairs_above_1e-3": int(sum(per_pair[k] > 1e-3 for k, v in mol.items() if v["kind"] == "hetero")),
            "controls_rms_1000": {k: per_pair[k] for k, v in mol.items() if v["kind"] == "control"},
            "hetero_max_abs_q_A": float(max(abs(f["1000.0"]["q_A"]) for f in het)),
            "clusters_rms_1000": rms(cl["8"]["E"]["1000.0"] + cl["16"]["E"]["1000.0"]),
            "clusters_rms_1000_by_size": {n: rms(cl[n]["E"]["1000.0"]) for n in cl},
            "rotation_H2O": rot["H2O"], "rotation_max": max(rot.values())}
    if nse:
        summ["hetero_max_abs_s_A"] = float(max(abs(f["1000.0"]["s_A"]) for f in het))
        summ["triplet_hetero_limits"] = {k: v["limit_kcal"] for k, v in out["triplet"].items() if v["kind"] == "hetero"}
        summ["triplet_controls_limits"] = {k: v["limit_kcal"] for k, v in out["triplet"].items() if v["kind"] == "control"}
    out["summary"] = summ
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--out", default=os.path.join(EC, "results/preprint/aimnet2.json"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    import aimnet
    from importlib.metadata import version
    rep = {"environment": {"aimnet": version("aimnet"), "torch": torch.__version__}, "gaps": list(GAPS), "models": {}}
    for name in a.models.split(","):
        t0 = time.time()
        rep["models"][name] = run_model(name)
        rep["models"][name]["seconds"] = time.time() - t0
        print(name, json.dumps(rep["models"][name]["summary"]), f"[{time.time() - t0:.0f} s]", flush=True)
        json.dump(rep, open(a.out, "w"), indent=1)
    print("written", a.out)


if __name__ == "__main__":
    main()
