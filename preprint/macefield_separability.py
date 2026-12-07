"""MACE-Field on the separability and rotation tests of Table 2 (exploratory, 7 Dec 2026; not registered).

Asked for after the registered LO-TO test (preprint/more_models_prereg.md), so that Table 2 has a MACE-Field row.
Expected before the run: at zero field MACE-Field's energy is a sum of local atomic energies (r_max 6 A, two
interactions, so a 12 A receptive field) with no charges and no Coulomb term; two fragments more than 12 A apart then
interact by exactly zero (to rounding, like "MACE, local only" in Table 2), identical or not, and the energy of a
molecule alone does not depend on its orientation (the registered rotation control held at 9e-12 eV). MACE-Field was
trained on inorganic crystals, so the molecules and water clusters are outside its training data; that does not
matter for these two tests, which a local model passes by construction.

Systems: those of spookynet_tests.py (job 17R's eight different and three identical pairs in 4 orientations; job 17's
water clusters, 8 + 8 and 16 + 16, 12 pairs each), at 30, 100 and 1000 A; job 17R's eight molecules alone in
8 orientations. Models and heads: the three of the LO-TO test. Open structures, zero field, float64, each fragment
alone evaluated where it sits in the pair. Energies in kcal/mol.

    PYTHONNOUSERSITE=1 ~/anaconda3/envs/mace-field/bin/python -s preprint/macefield_separability.py [--smoke]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

_jit_load = torch.jit.load                                   # the checkpoints were saved on a GPU: e3nn's compiled
torch.jit.load = lambda f, map_location=None, *a, **k: _jit_load(f, map_location=map_location or "cpu", *a, **k)

EC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EC, "scripts"))
sys.path.insert(0, os.path.join(EC, "baselines/mace"))
import e4_job17 as J17                                       # noqa: E402  (NumPy only)
import e4_job17r as R17                                      # noqa: E402  (NumPy only)
import separability as SEP                                   # noqa: E402  (frames: NumPy only)

MODELS = os.path.expanduser("~/models/mace-field")
RUNS = [("MACEField-MH-1.model", "Pheasy-MP-Phonon-v1.1"), ("MACEField-MH-1.model", "MP-Dielectric"),
        ("MACEField-MH-0-omat-dielectric.model", "mp-dielectric")]
KCAL_PER_EV = 23.060547830619026
GAPS = (30.0, 100.0, 1000.0)
ROT_MOLS = ("H2O", "NH3", "HF", "CH4", "CH3OH", "CH3CN", "CH3COCH3", "C6H6")


def make_calc(model, head):
    from mace.calculators import MACECalculator
    return MACECalculator(model_paths=[os.path.join(MODELS, model)], model_type="MACEField", head=head,
                          electric_field=(0.0, 0.0, 0.0), device="cpu", default_dtype="float64")


def energy(calc, symbols, pos):
    from ase import Atoms
    at = Atoms(symbols=list(symbols), positions=np.asarray(pos, float), pbc=False)
    at.calc = calc
    return at.get_potential_energy() * KCAL_PER_EV


def interaction(calc, sA, A, sB, B):
    return energy(calc, list(sA) + list(sB), np.concatenate([A, B])) - energy(calc, sA, A) - energy(calc, sB, B)


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def molecules(calc, pairs, gaps=GAPS, frames=None):
    out = {}
    for a, b in pairs:
        _, s = R17.pair_system(a, b, gaps=gaps)
        ks = range(len(s["A"])) if frames is None else range(frames)
        rows = [{str(d): interaction(calc, s["symbols_A"], s["A"][k], s["symbols_B"], s["B"][k, g])
                 for g, d in enumerate(gaps)} for k in ks]
        out[f"{a}-{b}"] = {"kind": "control" if a == b else "hetero", "frames": rows}
    return out


def clusters(calc, sizes=(8, 16), gaps=GAPS, pairs=None):
    F = SEP.frames(J17.TRUTH, list(gaps), list(sizes))
    out = {}
    for n, (A, Bs, g_all, _) in F.items():
        rows = []
        for p in range(len(A) if pairs is None else pairs):
            sym = "OHH" * (len(A[p]) // 3)
            rows.append({str(d): interaction(calc, sym, A[p], sym, Bs[p, int(np.argmin(np.abs(g_all - d)))])
                         for d in gaps})
        out[str(n)] = rows
    return out


def rotation(calc, mols=ROT_MOLS):
    out = {}
    for name in mols:
        sym, Pos = R17.rotated(name, 8)
        out[name] = float(np.ptp([energy(calc, sym, p) for p in Pos]))
    return out


def summary(r):
    mol, cl = r["molecules"], r["clusters"]
    het = [f for v in mol.values() if v["kind"] == "hetero" for f in v["frames"]]
    s = {"hetero_rms": {d: rms([f[d] for f in het]) for d in map(str, GAPS)},
         "controls_rms_1000": {k: rms([f["1000.0"] for f in v["frames"]])
                               for k, v in mol.items() if v["kind"] == "control"},
         "clusters_rms": {d: rms([x[d] for n in cl for x in cl[n]]) for d in map(str, GAPS)},
         "clusters_rms_1000_by_size": {n: rms([x["1000.0"] for x in cl[n]]) for n in cl},
         "rotation_H2O": r["rotation"]["H2O"], "rotation_max": max(r["rotation"].values())}
    s["passes"] = {"hetero_1000_le_1e-3": s["hetero_rms"]["1000.0"] <= 1e-3,
                   "controls_le_1e-4": all(x <= 1e-4 for x in s["controls_rms_1000"].values()),
                   "clusters_1000_le_1e-3": s["clusters_rms"]["1000.0"] <= 1e-3,
                   "rotation_H2O_le_1e-6": s["rotation_H2O"] <= 1e-6}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(EC, "results/preprint/macefield_separability.json"))
    ap.add_argument("--smoke", action="store_true", help="the code check only: one run, one pair, one cluster pair")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    t0 = time.time()
    if a.smoke:
        calc = make_calc(*RUNS[0])
        res = {"molecules": molecules(calc, [("H2O", "NH3")], frames=1),
               "clusters": clusters(calc, sizes=(8,), pairs=1), "rotation": rotation(calc, ("H2O",))}
        print(json.dumps(res, indent=1), f"[{time.time() - t0:.1f} s]")
        return
    from importlib.metadata import version
    rep = {"environment": {"mace-field-torch": version("mace-field-torch"), "torch": torch.__version__},
           "gaps": list(GAPS), "runs": {}}
    for model, head in RUNS:
        calc = make_calc(model, head)
        r = {"molecules": molecules(calc, list(R17.HETERO) + list(R17.CONTROLS)), "clusters": clusters(calc),
             "rotation": rotation(calc)}
        r["summary"] = summary(r)
        key = f"{model.replace('.model', '')}/{head}"
        rep["runs"][key] = r
        print(key, json.dumps(r["summary"]), f"[{time.time() - t0:.0f} s]", flush=True)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(rep, open(a.out, "w"), indent=1)
    rep["seconds"] = time.time() - t0
    json.dump(rep, open(a.out, "w"), indent=1)
    print("written", a.out)


if __name__ == "__main__":
    main()
