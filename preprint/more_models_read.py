"""Read the registered tests of preprint/more_models_prereg.md (Sec. 3 criteria, Sec. 4 predictions) from
results/preprint/spookynet.json and results/preprint/macefield.json. NumPy only.

    python preprint/more_models_read.py [--out results/preprint/more_models_read.json]
"""
import argparse
import json
import os

import numpy as np

EC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def spooky(S):
    mol, cl, trip, rot = S["molecules"], S["clusters"], S["triplet"], S["rotation"]
    het = {k: v for k, v in mol.items() if v["kind"] == "hetero"}
    con = {k: v for k, v in mol.items() if v["kind"] == "control"}
    het_rms = {k: rms([f["1000.0"]["E"] for f in v["frames"]]) for k, v in het.items()}
    con_rms = {k: rms([f["1000.0"]["E"] for f in v["frames"]]) for k, v in con.items()}
    pooled = rms([f["1000.0"]["E"] for v in het.values() for f in v["frames"]])
    cl_rms = rms([r["1000.0"]["E"] for n in cl for r in cl[n]])
    offset = {k: rms([f["limit_kcal"] for f in v["frames"]]) / het_rms[k] for k, v in het.items()}
    t_het = {k: v["limit_kcal"] for k, v in trip.items() if v["kind"] == "hetero"}
    t_con = {k: v["limit_kcal"] for k, v in trip.items() if v["kind"] == "control"}
    parts = {p: rms([f["1000.0"]["parts"][p] for v in het.values() for f in v["frames"]])
             for p in ("network", "coulomb", "d4", "zbl")}
    return {
        "readings": {"hetero_rms_1000_pooled": pooled, "hetero_rms_1000": het_rms, "controls_rms_1000": con_rms,
                     "clusters_rms_1000_pooled": cl_rms,
                     "clusters_rms_1000_by_size": {n: rms([r["1000.0"]["E"] for r in cl[n]]) for n in cl},
                     "hetero_offset_share": offset, "hetero_rms_1000_by_part": parts,
                     "hetero_max_abs_q_A_1000": max(abs(f["1000.0"]["q_A"]) for v in het.values() for f in v["frames"]),
                     "triplet_hetero_limits": t_het, "triplet_controls_limits": t_con, "rotation": rot},
        "verdicts": {"S1_fails_pooled": pooled > 1e-3,
                     "S1_every_pair_above": all(x > 1e-3 for x in het_rms.values()),
                     "S2_controls_pass": all(x <= 1e-4 for x in con_rms.values()),
                     "S3_clusters_fail": cl_rms > 1e-3,
                     "S4_offset_every_pair": all(x >= 0.5 for x in offset.values()),
                     "S5_hetero_6_of_8": sum(abs(x) > 0.05 for x in t_het.values()) >= 6,
                     "S5_hetero_count": int(sum(abs(x) > 0.05 for x in t_het.values())),
                     "S5_controls_pass": all(abs(x) <= 0.05 for x in t_con.values()),
                     "S6_rotation_pass": all(x <= 1e-6 for x in rot.values())}}


def macefield(M):
    ratios, ctrl, table = {}, {}, {}
    for run, crystals in M["runs"].items():
        for name, v in crystals.items():
            ratios[f"{run}/{name}"] = v["ratio_at_largest_N"]
            c = v["rotation_control"]
            ctrl[f"{run}/{name}"] = abs(c["dE"]) <= 1e-8 and c["dF_max"] <= 1e-6
            table[f"{run}/{name}"] = {"Z*": v["response"]["Z_cation"], "eps_inf": v["response"]["eps_inf"],
                                      "ratio_by_N": {n: r["diff"] / v["exact_diff_q0"] for n, r in v["rows"].items()},
                                      "w_TO": v["w_TO_cm1"], "w_LO_model": v["w_LO_model_cm1"],
                                      "w_LO_own": v["w_LO_from_own_Zstar_eps_cm1"]}
    return {"readings": table,
            "verdicts": {"F1_every_ratio_below_0.5": all(r < 0.5 for r in ratios.values()),
                         "F2_every_ratio_below_0.1": all(r < 0.1 for r in ratios.values()),
                         "F3_rotation_control": all(ctrl.values()),
                         "any_pass_0.9_1.1": any(0.9 <= r <= 1.1 for r in ratios.values())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(EC, "results/preprint/more_models_read.json"))
    a = ap.parse_args()
    out = {"spookynet": spooky(json.load(open(os.path.join(EC, "results/preprint/spookynet.json")))),
           "macefield": macefield(json.load(open(os.path.join(EC, "results/preprint/macefield.json"))))}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
