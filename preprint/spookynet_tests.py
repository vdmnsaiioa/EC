"""The label-free tests on SpookyNet (registered in preprint/more_models_prereg.md before any run on these systems).

SpookyNet (Unke et al., Nat. Commun. 12, 7273 (2021); github.com/OUnke/SpookyNet at d57b1fc, the released
parameters.pth, sha256 604026ed...) normalises three things over every atom of the structure (read in its source):
  - the electronic embedding (modules/electronic_embedding.py): the total charge Q and the number of unpaired electrons
    S enter each atom's features with softplus attention weights divided by their sum over the whole structure;
  - the nonlocal interaction (modules/attention.py): self-attention over all atoms, each row divided by its sum over
    the whole structure (FAVOR+ random features in the released model, fixed at initialisation);
  - the partial charges (spookynet.py, Eq. 24 of the paper): the leftover charge Q - sum q_i is spread evenly, 1/N per
    atom, over all atoms; the Coulomb term between them has no cutoff (lr_cutoff None).
So, by Proposition 1's argument, two different fragments far apart should not separate, and identical fragments should
(equal shares by symmetry). The 1/N correction also leaves each fragment a net charge that depends on the other
fragment, so a Coulomb 1/R tail between neutral fragments is expected beside any offset.

Units: the model's energies are eV (its ZBL and Coulomb use k_e = 14.3996 eV A), lengths A; reported in kcal/mol.
Float64 throughout (the calculator's default is float32), all pairs in the neighbour list (as the calculator does for
an open structure with lr_cutoff None), each fragment alone evaluated where it sits in the pair.

Tests, on the systems that MACE-POLAR-1 and AIMNet2 ran:
  separability: job 17R's eight different and three identical pairs (4 orientations) and job 17's water clusters
                (8 + 8, 16 + 16), at 30, 100, 1000 and 10^4 A (smallest atom-atom distance); per pair the interaction,
                its parts (network atomic energies, Coulomb, D4, ZBL), the net charge on A, and the limit c0 and 1/R
                coefficient c1 through 10^3 and 10^4 A;
  rotation:     job 17R's eight molecules alone, 8 orientations;
  triplet:      preprint_radicals.py's 5 identical and 8 different radical pairs, triplet (S = 2) against two doublets
                (S = 1), at its distances to 10^4 A; S is SpookyNet's input, the number of unpaired electrons (the
                model gives no atomic spins, so only the energy and the charge on A are read).

    PYTHONPATH=~/src/SpookyNet ~/envs/spookynet/bin/python -s preprint/spookynet_tests.py [--smoke]
"""
import argparse
import hashlib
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
GAPS = (30.0, 100.0, 1000.0, 10000.0)
ROT_MOLS = ("H2O", "NH3", "HF", "CH4", "CH3OH", "CH3CN", "CH3COCH3", "C6H6")
CKPT = os.path.expanduser("~/src/SpookyNet/parameters.pth")
PARTS = ("network", "coulomb", "d4", "zbl")


def load(path=CKPT):
    from spookynet import SpookyNet
    m = SpookyNet(load_from=path)
    m.to(torch.float64)
    m.eval()                                                 # SpookyNet's eval/train return None, so not chained
    return m


def call(m, numbers, pos, Q=0.0, S=0.0):
    """(E kcal/mol, parts kcal/mol, atomic charges e) for one open structure."""
    n = len(numbers)
    idx = torch.arange(n)
    ii, jj = idx.repeat_interleave(n), idx.repeat(n)
    keep = ii != jj
    with torch.no_grad():
        out = m.energy(Z=torch.as_tensor(np.asarray(numbers), dtype=torch.int64),
                       Q=torch.tensor([float(Q)], dtype=torch.float64), S=torch.tensor([float(S)], dtype=torch.float64),
                       R=torch.as_tensor(np.asarray(pos, float), dtype=torch.float64),
                       idx_i=ii[keep], idx_j=jj[keep])
    energy, f, ea, qa, ea_rep, ea_ele, ea_vdw, pa, c6 = out
    parts = {"network": float(ea.sum()), "coulomb": float(ea_ele.sum()), "d4": float(ea_vdw.sum()),
             "zbl": float(ea_rep.sum())}
    return float(energy[0]) * KCAL_PER_EV, {k: v * KCAL_PER_EV for k, v in parts.items()}, qa.numpy().copy()


def Z(symbols):
    from ase.data import atomic_numbers
    return [atomic_numbers[x] for x in symbols]


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def interaction(m, zA, A, zB, B, Q=0.0, SA=0.0, SB=0.0, S=0.0):
    eA, pA, _ = call(m, zA, A, 0.0, SA)
    eB, pB, _ = call(m, zB, B, 0.0, SB)
    e, p, q = call(m, zA + zB, np.concatenate([A, B]), Q, S)
    return {"E": e - eA - eB, "parts": {k: p[k] - pA[k] - pB[k] for k in PARTS}, "q_A": float(q[:len(zA)].sum())}


def limit(E, R):
    return RAD.limit(list(E), R=tuple(R))


def separability(m, pairs, gaps=GAPS):
    mol = {}
    for a, b in pairs:
        _, s = R17.pair_system(a, b, gaps=gaps)
        zA, zB = Z(s["symbols_A"]), Z(s["symbols_B"])
        rows = []
        for k in range(len(s["A"])):
            r = {str(d): interaction(m, zA, s["A"][k], zB, s["B"][k, g]) for g, d in enumerate(gaps)}
            c0, c1 = limit([r[str(d)]["E"] for d in gaps], gaps)
            r["limit_kcal"], r["inverse_R_kcal_A"] = c0, c1
            rows.append(r)
        mol[f"{a}-{b}"] = {"kind": "control" if a == b else "hetero", "frames": rows}
    return mol


def clusters(m, sizes=(8, 16), gaps=GAPS):
    F = SEP.frames(J17.TRUTH, list(gaps), list(sizes))
    out = {}
    for n, (A, Bs, g_all, _) in F.items():
        rows = []
        for p in range(len(A)):
            z = Z("OHH" * (len(A[p]) // 3))
            r = {}
            for d in gaps:
                g = int(np.argmin(np.abs(g_all - d)))
                r[str(d)] = interaction(m, z, A[p], z, Bs[p, g])
            c0, c1 = limit([r[str(d)]["E"] for d in gaps], gaps)
            r["limit_kcal"], r["inverse_R_kcal_A"] = c0, c1
            rows.append(r)
        out[str(n)] = rows
    return out


def triplet(m, pairs):
    e1 = {k: call(m, Z(s), p, 0.0, 1.0)[0] for k, (s, p) in RAD.RADICALS.items()}
    trip = {}
    for x, y in pairs:
        sa, pa = RAD.RADICALS[x]
        sb, pb = RAD.RADICALS[y]
        Es, qs = [], []
        for d in RAD.DIST:
            pos = np.concatenate([np.array(pa), np.array(pb) + [0.0, 0.0, d]])
            e, _, q = call(m, Z(sa + sb), pos, 0.0, 2.0)
            eb = call(m, Z(sb), np.array(pb) + [0.0, 0.0, d], 0.0, 1.0)[0]
            Es.append(e - e1[x] - eb)
            qs.append(float(q[:len(sa)].sum()))
        c0, c1 = RAD.limit(Es)
        trip[f"{x}+{y}"] = {"kind": "control" if x == y else "hetero", "E": Es, "q_A": qs,
                            "limit_kcal": c0, "inverse_R_kcal_A": c1}
    return trip


def rotation(m, mols=ROT_MOLS):
    out = {}
    for name in mols:
        sym, Pos = R17.rotated(name, 8)
        out[name] = float(np.ptp([call(m, Z(sym), p)[0] for p in Pos]))
    return out


def summary(res):
    mol = res["molecules"]
    het = [f for v in mol.values() if v["kind"] == "hetero" for f in v["frames"]]
    per_pair = {k: rms([f["1000.0"]["E"] for f in v["frames"]]) for k, v in mol.items()}
    cl = res["clusters"]
    s = {"hetero_rms_1000": rms([f["1000.0"]["E"] for f in het]),
         "hetero_rms_limit": rms([f["limit_kcal"] for f in het]),
         "hetero_pairs_above_1e-3": int(sum(per_pair[k] > 1e-3 for k, v in mol.items() if v["kind"] == "hetero")),
         "controls_rms_1000": {k: per_pair[k] for k, v in mol.items() if v["kind"] == "control"},
         "hetero_max_abs_q_A_1000": float(max(abs(f["1000.0"]["q_A"]) for f in het)),
         "hetero_rms_1000_by_part": {p: rms([f["1000.0"]["parts"][p] for f in het]) for p in PARTS},
         "clusters_rms_1000": rms([r["1000.0"]["E"] for n in cl for r in cl[n]]),
         "clusters_rms_1000_by_size": {n: rms([r["1000.0"]["E"] for r in cl[n]]) for n in cl},
         "clusters_rms_limit": rms([r["limit_kcal"] for n in cl for r in cl[n]]),
         "rotation_H2O": res["rotation"]["H2O"], "rotation_max": max(res["rotation"].values()),
         "triplet_hetero_limits": {k: v["limit_kcal"] for k, v in res["triplet"].items() if v["kind"] == "hetero"},
         "triplet_controls_limits": {k: v["limit_kcal"] for k, v in res["triplet"].items() if v["kind"] == "control"}}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(EC, "results/preprint/spookynet.json"))
    ap.add_argument("--smoke", action="store_true",
                    help="unregistered systems only (CH4-NH3, CH3 + F): checks that the code runs")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    m = load()
    sha = hashlib.sha256(open(CKPT, "rb").read()).hexdigest()
    t0 = time.time()
    if a.smoke:
        res = {"molecules": separability(m, [("CH4", "NH3")]), "triplet": triplet(m, [("CH3", "F")]),
               "rotation": rotation(m, ("CH4",))}
        print(json.dumps(res, indent=1)[:4000])
        print(f"[{time.time() - t0:.1f} s]")
        return
    res = {"environment": {"torch": torch.__version__, "checkpoint_sha256": sha, "spookynet_commit": "d57b1fc"},
           "gaps": list(GAPS)}
    res["molecules"] = separability(m, list(R17.HETERO) + list(R17.CONTROLS))
    print(f"pairs [{time.time() - t0:.0f} s]", flush=True)
    res["clusters"] = clusters(m)
    print(f"clusters [{time.time() - t0:.0f} s]", flush=True)
    res["rotation"] = rotation(m)
    res["triplet"] = triplet(m, list(RAD.CONTROLS) + list(RAD.HETERO))
    res["summary"] = summary(res)
    res["seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res["summary"], indent=1))
    print("written", a.out, f"[{res['seconds']:.0f} s]")


if __name__ == "__main__":
    main()
