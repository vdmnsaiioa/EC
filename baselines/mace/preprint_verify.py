"""The label-free preprint's verification (v0.0.51; the Project's paper plan): MACE-POLAR-1 run exactly as its guide
says, against the numbers of jobs 17Q/17R.

    python baselines/mace/preprint_verify.py [--models polar-1-s,polar-1-m,polar-1-l] [--device cpu] \
        [--out results/preprint/verify.json]

Runs in the mace-polar env; minutes a model on a CPU.  For each model:
  0. the environment (mace-torch, torch, e3nn, ase, graph_longrange), the checkpoint's path and sha256;
  1. the guide's loader (mace_polar, pbc_handling "auto") against jobs 17Q/17R's (MACECalculator without model_type) on
     the same structures, and the guide's through ASE's get_potential_energy against one raw call: all must agree;
  2. charge and spin are read: water at (charge, spin) (0, 1), (+1, 2), (-1, 2), (0, 3), and with the keys absent;
  3. the core numbers with the guide's loader: the eight hetero pairs (job 17R's, 4 orientations) at 30 and 1000 A
     (pooled rms of the interaction, the net charge on A); NaCl and LiF, a singlet at 20 and 1000 A against two neutral
     doublet atoms, and the metal's charge; the triplet at 1000 A; water alone in 8 orientations (the spread).  Each is
     printed beside job 17R's value (REFERENCE) with PASS or CHECK.
A CHECK is not a failure of the paper: it says the number changed with the version or the loader and must be taken
from this run.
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
import e4_job17r as R17                                       # noqa: E402  (NumPy only: the structures)
import preprint_common as P                                   # noqa: E402

# job 17R's readings (e4-job17r-results.md, mace-torch 0.3.18, MACECalculator without model_type), kcal/mol and e
REFERENCE = {
    "polar-1-s": {"hetero_1000": 0.043, "NaCl_20": -1.4, "NaCl_1000": 11.6, "qNa_1000": 0.90, "LiF_1000": 15.6,
                  "qLi_1000": 0.84, "rot_H2O": 1.6e-7},
    "polar-1-m": {"hetero_1000": 0.0073, "NaCl_20": 19.0, "NaCl_1000": 32.0, "qNa_1000": 0.94, "LiF_1000": 29.4,
                  "qLi_1000": 0.86, "rot_H2O": 6.0e-3, "NaCl_triplet_1000": -10.0},
    "polar-1-l": {"hetero_1000": 0.0043, "NaCl_20": 10.5, "NaCl_1000": 24.7, "qNa_1000": 0.94, "LiF_1000": 37.5,
                  "qLi_1000": 0.92, "rot_H2O": 5.7e-3, "NaCl_triplet_1000": -10.0},
}
TOL = {"hetero_1000": (0.05, 2e-4), "NaCl_20": (0.02, 0.3), "NaCl_1000": (0.02, 0.3), "qNa_1000": (0.0, 0.02),
       "LiF_1000": (0.02, 0.3), "qLi_1000": (0.0, 0.02), "rot_H2O": (0.3, 1e-6), "NaCl_triplet_1000": (0.0, 2.0)}
DOUBLET = 2


def _idx(values, x):
    i = int(np.argmin(np.abs(np.asarray(values) - x)))
    assert abs(values[i] - x) < 1e-6, (values, x)
    return i


def verdict(key, got, ref):
    if ref is None or got is None or not np.isfinite(got):
        return "-"
    rel, ab = TOL[key]
    return "PASS" if abs(got - ref) <= max(rel * abs(ref), ab) else "CHECK"


def loaders_agree(doc, old, structures):
    """the largest |E_doc - E_old| (eV) over the structures, and the largest |E_ase - E_raw| of the guide's loader."""
    d_old, d_ase = 0.0, 0.0
    for sym, pos, q, s in structures:
        e_doc = P.raw_energy(doc, sym, pos, q, s)[0]
        e_old = P.raw_energy(old, sym, pos, q, s)[0]
        e_ase = P.ase_energy(doc, sym, pos, q, s)[0]
        d_old, d_ase = max(d_old, abs(e_doc - e_old)), max(d_ase, abs(e_doc - e_ase))
    return d_old, d_ase


def charge_spin(calc):
    sym, pos = R17.geometry("H2O")
    e = {f"{q:+d},{s}": P.raw_energy(calc, sym, pos, q, s)[0] for q, s in ((0, 1), (1, 2), (-1, 2), (0, 3))}
    e["keys absent"] = P.ase_energy(calc, sym, pos, keys=False)[0]
    e["0,1 via ASE"] = P.ase_energy(calc, sym, pos, 0, 1)[0]
    ok = (abs(e["+1,2"] - e["+0,1"]) > 1.0 and abs(e["-1,2"] - e["+0,1"]) > 1e-3
          and abs(e["+0,3"] - e["+0,1"]) > 1e-3 and abs(e["keys absent"] - e["0,1 via ASE"]) < 1e-8)
    return e, ok


def pair_numbers(calc):
    """the eight hetero pairs at 30 and 1000 A: {gap: (pooled rms kcal/mol, mean |net charge on A| e)}."""
    out = {}
    for a, b in R17.HETERO:
        _, s = R17.pair_system(a, b)
        for gap in (30.0, 1000.0):
            g = _idx(s["gaps"], gap)
            for k in range(len(s["A"])):
                eA = P.raw_energy(calc, s["symbols_A"], s["A"][k])[0]
                eB = P.raw_energy(calc, s["symbols_B"], s["B"][k, 0])[0]
                eAB, _, q, _ = P.raw_energy(calc, s["symbols_A"] + s["symbols_B"], np.concatenate([s["A"][k],
                                                                                                    s["B"][k, g]]))
                inter = (eAB - eA - eB) * P.KCAL_PER_EV
                net = float(q[:len(s["symbols_A"])].sum()) if q is not None else np.nan
                out.setdefault(gap, []).append((f"{a}-{b}", k, inter, net))
    return {gap: (float(np.sqrt(np.mean([r[2] ** 2 for r in rows]))), float(np.mean([abs(r[3]) for r in rows])), rows)
            for gap, rows in out.items()}


def ion_numbers(calc, name):
    """{R: (interaction kcal/mol, metal's charge e)} for the singlet at 20 and 1000 A, and the triplet at 1000 A."""
    s = R17.ion_system(name)
    sM, sX = s["symbols"]
    eM = P.raw_energy(calc, [sM], np.zeros((1, 3)), 0, DOUBLET)[0]
    eX = P.raw_energy(calc, [sX], np.zeros((1, 3)), 0, DOUBLET)[0]
    out = {}
    for R, mult in ((20.0, 1), (1000.0, 1), (1000.0, 3)):
        g = _idx(s["R"], R)
        e, _, q, _ = P.raw_energy(calc, s["symbols"], s["positions"][g], 0, mult)
        out[(R, mult)] = ((e - eM - eX) * P.KCAL_PER_EV, float(q[0]) if q is not None else np.nan)
    return out


def rotation_spread(calc):
    sym, Pos = R17.rotated("H2O", 8)
    E = [P.raw_energy(calc, sym, p)[0] * P.KCAL_PER_EV for p in Pos]
    return float(np.ptp(E))


def run(a):
    env = P.environment()
    print("environment: " + ", ".join(f"{k} {v}" for k, v in env.items()), flush=True)
    report = {"environment": env, "models": {}}
    for model in a.models.split(","):
        t0 = time.time()
        path = P.checkpoint_path(model)
        info = {"checkpoint": path, "bytes": os.path.getsize(path), "sha256_16": P.sha256(path)}
        doc = P.load(model, a.device, documented=True)
        old = P.load(model, a.device, documented=False)
        m = doc.models[0]
        info["pbc_handling"] = {"guide": str(getattr(m, "pbc_handling", None)),
                                "jobs 17Q/17R": str(getattr(old.models[0], "pbc_handling", None))}
        print(f"\n{model}: {path} ({info['bytes']} bytes, sha256 {info['sha256_16']}); electrostatics: guide "
              f"{info['pbc_handling']['guide']}, jobs 17Q/17R {info['pbc_handling']['jobs 17Q/17R']}", flush=True)
        # 1. the loaders
        sym_w, pos_w = R17.geometry("H2O")
        _, s = R17.pair_system("H2O", "CH3COCH3")
        ion = R17.ion_system("NaCl")
        structs = [(sym_w, pos_w, 0, 1),
                   (s["symbols_A"] + s["symbols_B"], np.concatenate([s["A"][0], s["B"][0, _idx(s["gaps"], 1000.0)]]),
                    0, 1),
                   (ion["symbols"], ion["positions"][_idx(ion["R"], 1000.0)], 0, 1)]
        d_old, d_ase = loaders_agree(doc, old, structs)
        info["loaders"] = {"max |E_guide - E_jobs17QR| eV": d_old, "max |E_ase - E_raw| eV": d_ase}
        print(f"  1. the guide's loader against jobs 17Q/17R's: max |dE| {d_old:.2e} eV "
              f"[{'PASS' if d_old < 1e-6 else 'DIFFERS: take every number from the guide loader'}]; "
              f"ASE against one raw call: {d_ase:.2e} eV [{'PASS' if d_ase < 1e-6 else 'CHECK'}]", flush=True)
        # 2. charge and spin
        e, ok = charge_spin(doc)
        info["charge_spin_eV"], info["charge_spin_read"] = e, bool(ok)
        print("  2. water's energy by (charge, spin), eV: " + ", ".join(f"{k} {v:.6f}" for k, v in e.items())
              + f"  [{'PASS: both read, defaults 0 and 1' if ok else 'CHECK'}]", flush=True)
        # 3. the core numbers
        ref = REFERENCE.get(model, {})
        got = {}
        pr = pair_numbers(doc)
        got["hetero_30"], got["hetero_1000"] = pr[30.0][0], pr[1000.0][0]
        got["net_A_1000"] = pr[1000.0][1]
        for name, mkey, qkey in (("NaCl", "NaCl", "qNa"), ("LiF", "LiF", "qLi")):
            r = ion_numbers(doc, name)
            got[f"{mkey}_20"], got[f"{mkey}_1000"] = r[(20.0, 1)][0], r[(1000.0, 1)][0]
            got[f"{qkey}_1000"] = r[(1000.0, 1)][1]
            got[f"{mkey}_triplet_1000"] = r[(1000.0, 3)][0]
        got["rot_H2O"] = rotation_spread(doc)
        info["numbers"] = got
        info["pairs_1000"] = [list(x) for x in pr[1000.0][2]]
        print("  3. the core numbers (guide's loader) against job 17R's:", flush=True)
        for key, val in got.items():
            r = ref.get(key)
            print(f"     {key:20s} {val:+.6g}" + (f"   job 17R {r:+.6g}   [{verdict(key, val, r)}]" if r is not None
                                                  else ""), flush=True)
        info["verdicts"] = {k: verdict(k, got.get(k), r) for k, r in ref.items()}
        info["seconds"] = time.time() - t0
        report["models"][model] = info
        print(f"  [{info['seconds']:.0f} s]", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    bad = {m: [k for k, v in i["verdicts"].items() if v == "CHECK"] for m, i in report["models"].items()}
    print("\nsummary: " + "; ".join(f"{m}: " + ("all PASS" if not v else "CHECK " + ", ".join(v))
                                    for m, v in bad.items()) + f"\nwritten {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="polar-1-s,polar-1-m,polar-1-l")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/preprint/verify.json")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
