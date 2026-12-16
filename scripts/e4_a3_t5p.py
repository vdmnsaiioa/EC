"""
e4_a3_t5p.py -- Phase A, A3: T5′'s reading (notes/e4-a3-t5p-registration.md, registered 16 Dec 2026 in ce2d045).

    python scripts/e4_a3_t5p.py predict --model recipe --seed 0                 # the headline model
    python scripts/e4_a3_t5p.py predict --model recipe_w0.1 --seed 0            # beside
    python scripts/e4_a3_t5p.py predict --model a3:ours_calibrated --seed 0     # A3's registered arms, beside
    python baselines/mace/a3_t5p.py <PolarMACE model> --seed K                  # PolarMACE, beside (env mace-polar)
    python scripts/e4_a3_t5p.py read                                            # against results/e4_a3/a3_t5p.npz

predict needs no label. It loads one of our runs and writes its forces at zero field and at 0.03 V/A along z, with the
field on the permanent sources too (Rung.field_on_permanent, as T5), on test_n64 frames 10-19 (positions only) into
results/e4_a3_t5p/pred_<model>_seed<k>.npz, in hartree/bohr. The recipe's Born read-out file is checked against the
sha256 the registration fixed, and the run's held read-out against that file, before anything is computed.

read compares every prediction with DFT's F(E) - F(0) from the assembled labels (forces less forces_zero, the
registration's F(0)), as T5 (scripts/e4_a3_read.py): each molecule's torque about its centre of mass; over the 640
molecules the rms relative error (band 0.10) and the rms ratio (qualitative failure: no field dependence, or outside
0.5-2x); the slope through the origin and the scatter about it beside, and the same against T3b's vasp_gam F(0). A
model's seeds must agree to 1e-6 of the truth's rms; the headline's verdict is on seed 0. Writes
results/e4_a3_t5p/read.json.
"""
import argparse
import glob
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import e4_a3 as A3                                       # noqa: E402  (NumPy only at import)

OUT = "results/e4_a3_t5p"
LABELS = os.path.join(A3.OUT, "a3_t5p.npz")
FRAMES = A3.T5P_FRAMES
FIELD = 0.03                                             # V/A along z, T5's (A3_FIELD=0.03)
BAND, QUAL = 0.10, (0.5, 2.0)
SEED_TOL = 1e-6                                          # a model's seeds, relative to the truth's torque rms
HEADLINE = "recipe"
# the registration's models (section 3): bulk runs (variant, arm) with the sha256 of their Born read-out, fixed
# before any label
BULK = {"recipe": ("adam30kew1w3", "ours_born", "a05ce0fe8106cac9"),
        "recipe_w0.1": ("ew1", "ours_born", "c5294e8e6b852dda")}
A3_ARMS = ("ours_calibrated", "ours", "dagger", "learned_q")


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, float) ** 2)))


def _field_au():
    import e4_a3_read as R
    return np.array([0.0, 0.0, FIELD / R.V_A_PER_AU])


def _cells(rung_cell, pin):
    """the 10 cells as harness structures, and the rung in their box with the field on the permanent sources."""
    from dataclasses import replace
    import e4_water as E4
    from sseft import water as W
    F = A3.load_frames("test_n64")
    rung = E4.in_cell(replace(rung_cell, field_on_permanent=True), W.ang_to_bohr(F["cell"]))
    return rung, pin([F["positions"][f] for f in FRAMES], F["cell"])


def _forces(params, rung, sts):
    """F(0) and F(E) (hartree/bohr) and the energies (hartree) on each cell."""
    import jax
    import e4_a3_read as R
    from sseft import model as M
    ef = jax.jit(lambda b, E: M.energy_forces_single(params, rung, {**b, "E_ext": E}))
    Ez = _field_au()
    F0, FE, E0, EE, t0 = [], [], [], [], time.time()
    for k, st in enumerate(sts):
        b = R._one(st, rung.K)
        e0, f0 = ef(b, np.zeros(3))
        e1, f1 = ef(b, Ez)
        F0.append(np.asarray(f0, np.float64)[:st.n_atoms]); FE.append(np.asarray(f1, np.float64)[:st.n_atoms])
        E0.append(float(e0)); EE.append(float(e1))
        print(f"  cell {FRAMES[k]} ({k + 1} of {len(sts)})  [{time.time() - t0:.0f} s]", flush=True)
    return {"forces_0": np.stack(F0), "forces_E": np.stack(FE), "energy_0": np.array(E0), "energy_E": np.array(EE)}


def _same_tree(a, b):
    import jax
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.shape(x) == np.shape(y) and np.array_equal(np.asarray(x), np.asarray(y))
                                      for x, y in zip(la, lb))


def predict_bulk(name, seed):
    import json as _json
    import e4_a3_bulk as B
    import e4_a3_train as TR
    variant, arm, sha = BULK[name]
    cfg, j18, a3, setup, params, rec = B.load_run(variant, arm, seed)
    ro_path = B.born_paths(B.born_source(a3), arm)[0]
    got = _sha(ro_path)
    if not got.startswith(sha):
        raise SystemExit(f"{name}: {ro_path} has sha256 {got[:16]}, not the registered {sha}: not the registered model")
    with open(ro_path, "rb") as fh:
        held = pickle.load(fh)
    if not _same_tree(params["readout"], held):
        raise SystemExit(f"{name} seed {seed}: the run's read-out is not the Born step's ({ro_path})")
    K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
    d3 = _json.load(open(a3["pins"]))["d3"]
    X = TR.cell_arrays(a3["cells"], a3["d3"])
    rung, sts = _cells(setup["rung_cell"], B.wp5_pin(X, d3, K, om))
    out = _forces(params, rung, sts)
    meta = {"model": name, "variant": variant, "arm": arm, "seed": seed, "readout": ro_path, "readout_sha256": got,
            "params_sha256": _sha(os.path.join(a3["out"], f"{arm}_seed{seed}.params.pkl")),
            "rung": repr(rung)[:3000]}
    return out, meta


def predict_a3(arm, seed):
    import e4_a3_read as R
    m = R.load_ours(arm, seed)
    rung, sts = _cells(m["rung_cell"], m["pin"])
    out = _forces(m["params"], rung, sts)
    return out, {"model": f"a3:{arm}", "arm": arm, "seed": seed, "rung": repr(rung)[:3000]}


def pred_path(model, seed):
    return os.path.join(OUT, f"pred_{model.replace(':', '_')}_seed{seed}.npz")


def run_predict(a):
    import jax
    import sseft
    dest = pred_path(a.model, a.seed)
    if os.path.exists(dest):
        print(f"{dest}: written already")
        return
    t0 = time.time()
    if a.model in BULK:
        out, meta = predict_bulk(a.model, a.seed)
    elif a.model.startswith("a3:") and a.model[3:] in A3_ARMS:
        out, meta = predict_a3(a.model[3:], a.seed)
    else:
        raise SystemExit(f"no model {a.model!r} ({', '.join(BULK)}, " + ", ".join(f"a3:{x}" for x in A3_ARMS) + ")")
    meta.update(frames=list(FRAMES), field_V_A=FIELD, units="forces hartree/bohr, energies hartree",
                sseft=sseft.__version__, jax=jax.__version__, device=str(jax.devices()[0]),
                seconds=time.time() - t0, written=time.strftime("%Y-%m-%d %H:%M"), exploratory=False,
                registration="notes/e4-a3-t5p-registration.md")
    os.makedirs(OUT, exist_ok=True)
    np.savez(dest + ".tmp.npz", frame=np.array(FRAMES), field_V_A=np.array(FIELD), meta=np.array(json.dumps(meta)),
             **out)
    os.replace(dest + ".tmp.npz", dest)
    print(f"{a.model} seed {a.seed}: written {dest}  [{time.time() - t0:.0f} s]")


# ---------------------------------------------------------------------------------------------------- the reading
def measures(tm, tt):
    slope = float(np.sum(tm * tt) / np.sum(tt * tt))
    return {"rel_rms": _rms(tm - tt) / _rms(tt), "rms_ratio": _rms(tm) / _rms(tt), "slope": slope,
            "scatter": _rms(tm - slope * tt) / _rms(tt)}


def verdict(r):
    if r["rms_ratio"] == 0 or not QUAL[0] <= r["rms_ratio"] <= QUAL[1]:
        return "qualitative failure"
    return "pass" if r["rel_rms"] <= BAND else "fail"


def run_read(a):
    import e4_a3_read as R
    A3.require_set("t5p", what="read t5p")
    if not os.path.exists(a.labels):
        raise SystemExit(f"no {a.labels}: scripts/e4_a3.py assemble t5p first")
    L = np.load(a.labels)
    fr = [int(f) for f in L["frame"]]
    if fr != list(FRAMES):
        raise SystemExit(f"{a.labels}: frames {fr}, not T5′'s {list(FRAMES)} (all ten are read; section 2)")
    if np.any(np.abs(np.asarray(L["field"], float) - FIELD) > 1e-9):
        raise SystemExit(f"{a.labels}: the labels' field {L['field']} V/A is not {FIELD}")
    P = A3.load_frames("test_n64")["positions"]
    tor = lambda dF: np.concatenate([R.torques(dF[i], P[f]) for i, f in enumerate(fr)])      # noqa: E731
    tt = tor(np.asarray(L["forces"]) - np.asarray(L["forces_zero"]))
    gam = np.asarray(L["forces_zero_gam"])
    tg = tor(np.asarray(L["forces"]) - gam) if np.all(np.isfinite(gam)) else None
    res = {"labels": a.labels, "frames": fr, "field_V_A": FIELD, "band": BAND, "qualitative": QUAL,
           "truth_torque_rms_hartree": _rms(tt), "molecules": int(len(tt)), "models": {},
           "truth_zero_std_against_gam": None if tg is None else measures(tg, tt)}
    for path in sorted(glob.glob(os.path.join(OUT, "pred_*_seed*.npz"))):
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        if [int(f) for f in z["frame"]] != fr or abs(float(z["field_V_A"]) - FIELD) > 1e-12:
            raise SystemExit(f"{path}: frames or field differ from the labels'")
        tm = tor(np.asarray(z["forces_E"]) - np.asarray(z["forces_0"]))
        r = measures(tm, tt)
        if tg is not None:
            r["against_gam_F0"] = measures(tm, tg)
        r["verdict"] = verdict(r)
        r["_tm"] = tm
        res["models"].setdefault(meta["model"], {})[str(meta["seed"])] = r
    for model, seeds in res["models"].items():
        ks = sorted(seeds, key=int)
        dev = max(_rms(seeds[k]["_tm"] - seeds[ks[0]]["_tm"]) for k in ks) / _rms(tt)
        for k in ks:
            seeds[k].pop("_tm")
        seeds["seeds_agree"] = {"max_rms_dev_rel": dev, "within": dev <= SEED_TOL, "tolerance": SEED_TOL}
    h = res["models"].get(HEADLINE, {})
    res["headline"] = ({"model": HEADLINE, "seed": "0", **{k: h["0"][k] for k in ("rel_rms", "rms_ratio", "verdict")}}
                       if "0" in h else {"model": HEADLINE, "missing": "no seed-0 prediction"})
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "read.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(f"T5′ on test_n64 frames {fr[0]}-{fr[-1]} ({len(tt)} molecules), band {BAND}:")
    for model, seeds in res["models"].items():
        for k in sorted((s for s in seeds if s.isdigit()), key=int):
            r = seeds[k]
            print(f"  {model:22s} seed {k}: rel {r['rel_rms']:.4f}  ratio {r['rms_ratio']:.3f}  slope "
                  f"{r['slope']:.3f}  scatter {r['scatter']:.4f}  -> {r['verdict']}")
        sa = seeds["seeds_agree"]
        print(f"  {'':22s} seeds agree to {sa['max_rms_dev_rel']:.1e} ({'within' if sa['within'] else 'OUTSIDE'} "
              f"{SEED_TOL:g})")
    print(f"headline: {res['headline']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("read")
    r.add_argument("--labels", default=LABELS)
    a = ap.parse_args()
    os.chdir(REPO)
    {"predict": run_predict, "read": run_read}[a.cmd](a)


if __name__ == "__main__":
    main()
