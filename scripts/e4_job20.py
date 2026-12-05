"""E4 job 20 (v0.0.51; notes/e4-job20-preregistration.md): the range-separated response, read.

    python scripts/e4_job20.py read          # NumPy only, on the login node, after run_e4_job20_train.sbatch and
                                             # run_e4_job20_read.sbatch; writes results/e4_job20/readings.json

E4's model's rung with its energy less the read-out's response to the near sources alone (sseft.model.Rung.bf_near_on /
bf_near_off: the molecules E_0's field term reads, 5-6 A, whole), its read-out held from job 19's runs (e4_job18.py
train's job18.readout_from): "rs" holds ours' (results/e4_job19, matched on the probes), "rs_calibrated" the calibrated
arm's (results/e4_job19c).  Read on job 19's files with job 19's reader (e4_job19.load_arms: T0, T1, T2, T8 and the
terms), and on one set no reading has used: job 17's single clusters of 8 and 16 molecules, each one's interaction
energy per molecule against the reference's (T8b).  The readings K20.0-K20.6 and their bands are the registration's.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e4_job19 as J19                                    # noqa: E402  (NumPy only at import)

RS_RUNG = "M_16C2pm_us_d20_rs"                            # scripts/e4_water.py's RS_RUNG (not imported: JAX)
ARMS20 = {"rs": ("results/e4_job20", RS_RUNG, "ours"),     # arm: (directory, rung, the job 19 arm whose read-out it holds)
          "rs_calibrated": ("results/e4_job20c", RS_RUNG, "calibrated")}
OUT = "results/e4_job20/readings.json"
T8_SIZE = 32                                              # K20.2, K20.3, K20.6: job 18's test clusters of 32
T8B_SIZE = 16                                             # K20.4: job 17's single clusters of 16
K20_SEP, K20_ROT = J19.T0_SEP, J19.T0_ROT                 # K20.0: K19.0's bands (kcal/mol)
K20_FIT = 0.022                                           # K20.1: training energy rmse per molecule (kcal/mol)
K20_LEFT = 0.5                                            # K20.2: the leftover over the dagger, at most this share of
#                                                           the held arm's (job 19's decomposition, same seeds)
K20_T8 = 0.5                                              # K20.3: rs's T8 rms at 32, at most this share of ours'
K20_T8B = 0.6                                             # K20.4: rs's T8b rms at 16, at most this share of ours'
K20_SAME = 1e-6                                           # K20.5: T1 and T2, the relative errors' difference from the
#                                                           held arm's, seed by seed
K20_MACE = 0.15                                           # K20.6: the better RS arm's T8 rms at 32 (kcal/mol)
KCAL = J19.HARTREE_KCAL


def t8b_single(model, ref, n):
    """(rms, mean) of the error per molecule (kcal/mol) of single clusters' interaction energies (hartree), n each."""
    e = (np.asarray(model, float) - np.asarray(ref, float)) * KCAL / n
    e = e[np.isfinite(e)]
    return (float(np.sqrt(np.mean(e ** 2))), float(np.mean(e))) if len(e) else None


def t8b_arms(a, T, roles, tt=None):
    """{arm: {seed: {n: (rms, mean)}}}: job 17's single clusters (A and B of every pair, each once), the model's
    interaction energy per molecule against the reference's.  Ours from the pairs' harness files (the interaction:
    energy_single subtracts every molecule alone), the MACE family from baselines/mace/job19_read.py's files (eV), less
    n times the model's own molecule alone (job 18's test clusters' test_E_alone over their sizes, in the same file), as
    T8 takes it.  5 Dec: the first read used the files' E_A, E_B as they are -- MACE-POLAR-1's are total energies
    (foundation references), so its T8b read ~48 000 kcal/mol per molecule; the trained MACE family's shift by their
    molecule's energy alone.  A molecule's energy alone is the same in every cluster up to its rotation spread (K19.0b:
    at most ~10^-2 kcal/mol for MACE-POLAR-1)."""
    sys.path.insert(0, HERE)
    import e4_job17 as J17
    ref = {n: np.concatenate([c["E_A"], c["E_B"]]) for n, c in T["clusters"].items()}
    out = {}
    for role, (d, rung) in roles.items():
        for js in sorted(glob.glob(os.path.join(d, f"{rung}_seed*.json"))):
            m = re.search(r"_seed(\d+)\.json$", js)
            if m is None:
                continue
            hp = os.path.join(a.harness_dir, J17.harness_tag(js[:-len(".json")]) + ".json")
            if not os.path.exists(hp):
                continue
            h = json.load(open(hp))
            if h["truth_hash"] != T["hash"]:
                continue
            out.setdefault(role, {})[int(m.group(1))] = {
                int(n): t8b_single(np.concatenate([c["E_A"], c["E_B"]]), ref[int(n)], int(n))
                for n, c in h["clusters"].items() if int(n) in ref}
    kc = 1.0 / J19.EV_PER_HARTREE                                       # eV -> hartree
    for pattern in a.mace:
        for path in sorted(glob.glob(pattern)):
            z = np.load(path, allow_pickle=False)
            tag = str(z["tag"])
            m = re.match(r"^(.*)_job19_s(\d+)", tag)
            group, seed = (m.group(1), int(m.group(2))) if m else (tag, 0)
            r = {}
            if tt is None or "test_E_alone" not in z.files or not np.array_equal(np.asarray(z["test_index"]),
                                                                                np.asarray(tt["test_index"])):
                continue                                                # no molecule alone to subtract: not read
            e1 = float(np.mean(np.asarray(z["test_E_alone"], float) / np.asarray(tt["test_size"], float)))   # eV
            for n in ref:
                if f"n{n}_E_A" in z.files and len(z[f"n{n}_E_A"]) == len(T["clusters"][n]["E_A"]):
                    r[n] = t8b_single((np.concatenate([z[f"n{n}_E_A"], z[f"n{n}_E_B"]]) - n * e1) * kc, ref[n], n)
            out.setdefault(group, {})[seed] = r
    return out


def training_fit(roles):
    """{arm: {seed: training energy rmse per molecule (kcal/mol)}} from the runs' json (e4_job18.py train)."""
    out = {}
    for role, (d, rung) in roles.items():
        for js in sorted(glob.glob(os.path.join(d, f"{rung}_seed*.json"))):
            m = re.search(r"_seed(\d+)\.json$", js)
            if m is None:
                continue
            v = json.load(open(js))["readings"].get("train_energy_rmse_per_molecule")
            if v is not None:
                out.setdefault(role, {})[int(m.group(1))] = float(v)
    return out


def leftover(arm, dagger, sizes):
    """{n: per molecule, kcal/mol}: the arm's interaction energy less the dagger's on job 18's test clusters (both from
    e4_job19.py decompose: the same pins, so the difference is what the response and E_0's answer to it leave), seed
    by seed against the dagger's same seed, then averaged over the seeds both have."""
    vals = {}
    for s, r in arm.items():
        dr = dagger.get(s, {}).get("decomp")
        if "decomp" not in r or dr is None:
            continue
        for t, td, n in zip(r["decomp"], dr, sizes):
            vals.setdefault(int(n), []).append((t["total"] - td["total"]) * KCAL / n)
    return {n: float(np.mean(v)) for n, v in vals.items()}


def _seed_mean(by, f):
    v = [f(r) for r in by.values()]
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


def max_diff(a_by, b_by, key):
    """the largest |difference| of the relative errors (T1 by gap, T2's alpha_rel_rms by group), seed by seed."""
    worst = None
    for s, r in a_by.items():
        o = b_by.get(s)
        if o is None or key not in r or key not in o:
            continue
        if key == "t1":
            d = [abs(r["t1"][g] - o["t1"][g]) for g in r["t1"] if g in o["t1"] and np.isfinite(r["t1"][g])]
        else:
            d = [abs(r["t2"][g]["alpha_rel_rms"] - o["t2"][g]["alpha_rel_rms"]) for g in r["t2"] if g in o["t2"]]
        if d:
            worst = max(d) if worst is None else max(worst, max(d))
    return worst


def verdicts(arms, fit, t8b, left, left_held):
    """the registered readings K20.0-K20.6: {key: (verdict, detail)}; "pending" where a file is missing."""
    K = {}
    fmt = lambda v: "-" if v is None else f"{v:.4g}"
    rs = list(ARMS20)
    # K20.0: T0
    t0 = {k: [r["t0"] for r in arms.get(k, {}).values() if "t0" in r] for k in rs}
    if all(t0[k] for k in rs):
        ok = all(t["sep"] <= K20_SEP and t["rot"] <= K20_ROT for k in rs for t in t0[k])
        K["K20.0"] = ("holds" if ok else "fails", "; ".join(
            f"{k}: sep {max(t['sep'] for t in t0[k]):.1e}, rotation {max(t['rot'] for t in t0[k]):.1e}" for k in rs))
    else:
        K["K20.0"] = ("pending", "T0 missing")
    # K20.1: the training fit
    f = {k: _seed_mean({s: {"v": v} for s, v in fit.get(k, {}).items()}, lambda r: r["v"]) for k in rs}
    K["K20.1"] = (("holds" if all(f[k] <= K20_FIT for k in rs) else "fails") if all(f[k] is not None for k in rs)
                  else "pending", ", ".join(f"{k} {fmt(f[k])}" for k in rs) + f" (band {K20_FIT})")
    # K20.2: what the response leaves over the dagger at 32, against the held arm's
    rows, ok, pend = [], True, False
    for k in rs:
        held = ARMS20[k][2]
        x, y = left.get(k, {}).get(T8_SIZE), left_held.get(held, {}).get(T8_SIZE)
        if x is None or y is None:
            pend = True
            continue
        rows.append(f"{k} {x:+.3f} against {held}'s {y:+.3f}")
        ok = ok and abs(x) <= K20_LEFT * abs(y)
    K["K20.2"] = ("pending" if pend else ("holds" if ok else "fails"), "; ".join(rows) + f" (band: |left| <= "
                  f"{K20_LEFT} x the held arm's, at {T8_SIZE})")
    # K20.3: rs's T8 at 32 against ours'
    t8 = lambda k: _seed_mean(arms.get(k, {}), lambda r: r.get("t8", {}).get(T8_SIZE, (None,))[0])
    x, y = t8("rs"), t8("ours")
    K["K20.3"] = ("pending" if x is None or y is None else ("holds" if x <= K20_T8 * y else "fails"),
                  f"rs {fmt(x)} against ours' {fmt(y)} (band {K20_T8} x)")
    # K20.4: rs's T8b at 16 against ours'
    t8b_m = lambda k: _seed_mean(t8b.get(k, {}), lambda r: (r.get(T8B_SIZE) or (None,))[0])
    x, y = t8b_m("rs"), t8b_m("ours")
    K["K20.4"] = ("pending" if x is None or y is None else ("holds" if x <= K20_T8B * y else "fails"),
                  f"rs {fmt(x)} against ours' {fmt(y)} (band {K20_T8B} x)")
    # K20.5: T1 and T2 the held arm's
    rows, ok, pend = [], True, False
    for k in rs:
        held = ARMS20[k][2]
        d1, d2 = max_diff(arms.get(k, {}), arms.get(held, {}), "t1"), max_diff(arms.get(k, {}), arms.get(held, {}), "t2")
        if d1 is None or d2 is None:
            pend = True
            continue
        rows.append(f"{k}: T1 {d1:.1e}, T2 {d2:.1e}")
        ok = ok and d1 <= K20_SAME and d2 <= K20_SAME
    K["K20.5"] = ("pending" if pend else ("holds" if ok else "fails"), "; ".join(rows) + f" (band {K20_SAME})")
    # K20.6: the better RS arm against the MACE family's
    v = [t8(k) for k in rs if t8(k) is not None]
    K["K20.6"] = ("pending" if len(v) < len(rs) else ("holds" if min(v) <= K20_MACE else "fails"),
                  ", ".join(f"{k} {fmt(t8(k))}" for k in rs) + f" (band {K20_MACE})")
    return K


def run_read(a):
    """job 19's readings for every arm there and job 20's two, T8b, the training fit, the leftover; K20.0-K20.6."""
    import e4_job17 as J17
    import e4_job17p as J17P
    T = J17.load_truth(a.pairs19)
    tt = np.load(a.truth, allow_pickle=False)
    R = J17P.load_response(a.resp)
    roles = {**J19.OURS, **{k: v[:2] for k, v in ARMS20.items()}}
    old = J19.OURS
    J19.OURS = roles
    try:
        arms, notes = J19.load_arms(a, T, tt, R)
    finally:
        J19.OURS = old
    fit = training_fit(roles)
    t8b = t8b_arms(a, T, roles, tt)
    sizes = np.asarray(tt["test_size"])
    left = {k: leftover(arms.get(k, {}), arms.get("dagger", {}), sizes) for k in roles if k != "dagger"}
    K = verdicts(arms, fit, t8b, left, left)
    fmt = lambda v, f=".3f": "-" if v is None else format(v, f)
    print(f"E4 job 20, read against {T['meta'].get('truth')} (pairs hash {T['hash']}); arms: "
          + ", ".join(f"{k} ({len(v)})" for k, v in arms.items()))
    for n in notes:
        print("  note:", n)
    print("\nThe training fit: energy rmse per molecule (kcal/mol), seed mean [seeds]")
    for k, by in fit.items():
        print(f"  {k:14s} {fmt(float(np.mean(list(by.values()))), '.4f')} [{', '.join(f'{v:.4f}' for v in by.values())}]")
    print("\nT8, job 18's test clusters: error per molecule, rms (mean), kcal/mol, seed mean")
    for k, by in arms.items():
        if any("t8" in r for r in by.values()):
            cells = [f"{n}: {fmt(_seed_mean(by, lambda r: r.get('t8', {}).get(n, (None,))[0]))} "
                     f"({fmt(_seed_mean(by, lambda r: r.get('t8', {}).get(n, (None, None))[1]), '+.3f')})"
                     for n in J19.TEST19_SIZES]
            print(f"  {k:14s} " + "; ".join(cells))
    print("\nT8b, job 17's single clusters (24 a size, A and B): error per molecule, rms (mean), kcal/mol, seed mean")
    for k, by in t8b.items():
        ns = sorted({n for r in by.values() for n in r})
        cells = [f"{n}: {fmt(_seed_mean(by, lambda r: (r.get(n) or (None,))[0]))} "
                 f"({fmt(_seed_mean(by, lambda r: (r.get(n) or (None, None))[1]), '+.3f')})" for n in ns]
        print(f"  {k:14s} " + "; ".join(cells))
    print("\nWhat the response leaves over the dagger (interaction energy per molecule, kcal/mol, by size)")
    for k, v in left.items():
        if v:
            print(f"  {k:14s} " + ", ".join(f"{n}: {x:+.3f}" for n, x in sorted(v.items())))
    print("\nThe terms of the RS arms (job 18's test clusters, per molecule, kcal/mol, seed mean): the response, the near "
          "part taken off, E_0 with its field term")
    for k in ARMS20:
        ds = [r["decomp"] for r in arms.get(k, {}).values() if "decomp" in r]
        if not ds:
            continue
        row = []
        for n in J19.TEST19_SIZES:
            sel = sizes == n
            pm = lambda key: float(np.mean([np.mean([t.get(key, 0.0) * KCAL / n for t, s in zip(d, sel) if s])
                                            for d in ds]))
            row.append(f"{n}: {pm('E_bf'):+.3f} / {pm('E_bf_near'):+.3f} / {pm('e0') + pm('E_field'):+.3f}")
        print(f"  {k:14s} " + "; ".join(row))
    print("\nThe registered readings")
    for k, (v, d) in K.items():
        print(f"  {k}: {v:8s} {d}")
    out = {"arms": {k: {str(s): v for s, v in by.items()} for k, by in arms.items()}, "notes": notes,
           "fit": {k: {str(s): v for s, v in by.items()} for k, by in fit.items()},
           "t8b": {k: {str(s): {str(n): x for n, x in r.items()} for s, r in by.items()} for k, by in t8b.items()},
           "leftover": {k: {str(n): x for n, x in v.items()} for k, v in left.items()}, "K": K}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(f"\nwritten {a.out}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    rd = sub.add_parser("read", help="the readings (NumPy)")
    rd.add_argument("--pairs19", default=J19.PAIRS19)
    rd.add_argument("--truth", default=J19.TEST_TRUTH)
    rd.add_argument("--resp", default=J19.RESP19)
    rd.add_argument("--harness_dir", default=J19.HARNESS_DIR)
    rd.add_argument("--mace", nargs="*", default=[J19.MACE_READ])
    rd.add_argument("--mace_t0", nargs="*", default=[J19.MACE_T0])
    rd.add_argument("--out", default=OUT)
    a = ap.parse_args()
    return {"read": run_read}[a.cmd](a)


if __name__ == "__main__":
    main()
