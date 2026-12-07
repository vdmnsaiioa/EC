"""The label-free preprint, spectator test (EXPLORATORY, added 7 Dec 2026 after the registered run): how MACE-POLAR-1's
spectator shifts approach their separated limit.

The registered read (results/preprint/spectator/summary.json) failed the plateau check in all three MACE-POLAR-1 models:
delta_rxn still moves by more than 0.05 kcal/mol between 1e3 and 1e4 A (most for the spectator H; L, R1 + H: -17.66 ->
-18.86).  This takes the same fixed paths, spectators and multiplicities as test A of preprint_spectator.py and runs
d = 25 A to 1e6 A, recording for images 0, the highest and 8 the model's energy parts (preprint_common.PARTS) and the
charge and spin on the spectator, so that the drift can be traced to the share or to the electrostatics.  Nothing in
the registration (preprint/spectator_prereg.md) changes; this is not one of its readings.

    ~/anaconda3/envs/mace-polar/bin/python baselines/mace/preprint_spectator_distance.py run
    python baselines/mace/preprint_spectator_distance.py read
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preprint_spectator as S                                # noqa: E402  (NumPy only at import)

OUT = os.path.join(S.REPO, "results/preprint/spectator_distance")
DIST = (25.0, 50.0, 100.0, 250.0, 1e3, 2.5e3, 1e4, 2.5e4, 1e5, 1e6)


def run_stage(a):
    import preprint_common as P
    paths, meta = S.load_paths()
    os.makedirs(OUT, exist_ok=True)
    for model in a.models.split(","):
        t0 = time.time()
        calc = P.load(model, a.device)

        def call(sym, pos, mult):
            e, parts, q, s = P.raw_energy(calc, list(sym), np.asarray(pos, float), 0, mult)
            return (e * S.KCAL_PER_EV, {k: v * S.KCAL_PER_EV for k, v in parts.items()}, np.asarray(q),
                    None if s is None else np.asarray(s))

        rep = {"model": model, "checkpoint_sha256": P.sha256(P.checkpoint_path(model)), "environment": P.environment(),
               "distances_A": list(DIST), "A": {}}
        print(f"\n{model}", flush=True)
        for name, (sym, X) in paths.items():
            n = len(sym)
            alone = [call(sym, X[k], 2) for k in range(S.N_IMAGES)]
            rel = [r[0] - alone[0][0] for r in alone]
            kts = int(np.argmax(rel))
            frames = (0, kts, S.N_IMAGES - 1)
            res = {"k_ts": kts, "barrier": rel[kts], "reaction_energy": rel[-1],
                   "alone_parts": {str(k): alone[k][1] for k in frames}, "spectators": {}}
            for x in S.SPECTATORS:
                sx, px = S.species(x)
                m_tot = 3 if S.mult_of(x) == 2 else 2
                byd = {}
                for d in DIST:
                    pos_x = np.array(px, float) - np.array(px[0], float) + d * S.U
                    f = {k: call(list(sym) + list(sx), np.concatenate([X[k], pos_x]), m_tot) for k in frames}
                    e = {k: f[k][0] - alone[k][0] for k in frames}            # each frame's energy with X minus alone
                    byd[str(d)] = {
                        "delta_rxn": e[S.N_IMAGES - 1] - e[0], "delta_ts": e[kts] - e[0],
                        "frame_minus_alone": {str(k): e[k] for k in frames},
                        "parts_minus_alone": {str(k): {p: f[k][1][p] - alone[k][1][p] for p in f[k][1]} for k in frames},
                        "spectator_charge": {str(k): S.frag_sum(f[k][2], slice(n, None)) for k in frames},
                        "spectator_spin": {str(k): S.frag_sum(f[k][3], slice(n, None)) for k in frames}}
                res["spectators"][x] = byd
                print(f"  {name} + {x:3s} d_rxn: " + " ".join(f"{byd[str(d)]['delta_rxn']:+.3f}" for d in DIST),
                      flush=True)
            rep["A"][name] = res
        rep["seconds"] = time.time() - t0
        with open(os.path.join(OUT, f"{model}.json"), "w") as fh:
            json.dump(rep, fh, indent=1, default=float)
        print(f"written {OUT}/{model}.json  [{rep['seconds']:.0f} s]", flush=True)


def read_stage(a):
    for model in a.models.split(","):
        fn = os.path.join(OUT, f"{model}.json")
        if not os.path.exists(fn):
            continue
        rep = json.load(open(fn))
        print(f"\n=== {model} (exploratory): delta_rxn and delta_TS (kcal/mol) against d (A)")
        print("            " + " ".join(f"{d:>8g}" for d in DIST))
        for name, res in rep["A"].items():
            k8, kts = str(S.N_IMAGES - 1), str(res["k_ts"])
            for x, byd in res["spectators"].items():
                for q in ("rxn", "ts"):
                    print(f"  {name}+{x:3s} {q:3s}" + " ".join(f"{byd[str(d)]['delta_' + q]:+8.3f}" for d in DIST))
                sp = [byd[str(d)]["spectator_spin"][k8] for d in DIST]
                if sp[0] is not None:
                    print(f"  {name}+{x:3s} s_X8" + " ".join(f"{v:+8.4f}" for v in sp))
                el = [byd[str(d)]["parts_minus_alone"][k8].get("electrostatic_energy", np.nan)
                      - byd[str(d)]["parts_minus_alone"]["0"].get("electrostatic_energy", np.nan) for d in DIST]
                print(f"  {name}+{x:3s} elec" + " ".join(f"{v:+8.3f}" for v in el))
            print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("run", "read"))
    ap.add_argument("--models", default=S.MACE_MODELS)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    {"run": run_stage, "read": read_stage}[a.stage](a)


if __name__ == "__main__":
    main()
