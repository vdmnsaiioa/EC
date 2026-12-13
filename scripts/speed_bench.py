"""
speed_bench.py -- can the model run at the size Phase C needs?  (The GPU week of 13 Dec; notes/target-systems.md: "measure
the model's speed at 10^4 atoms before committing to C".)  Exploratory: training-side structures only, no label read.

One MD step's cost is one energy-and-forces evaluation.  It is timed for:
  ours    A3's headline form, M_16C2pm_us_d20_rs with D3's pins (configs/e4_a3.yaml's model), job 20's trained
          parameters if given (--params), else parameters with the response switched on (every atom's order-0
          polarisability 5 bohr^3, as tests/test_periodic.switched_on), so that the self-consistent solve does real work
  dagger  the same pins and long-range sums without the response or the band field (M_16pm_us_d20)
  e0      E_0 alone (M_inf): the local part, the floor
  mace    (the mace env, --model) a trained MACE or MACE-LES model on the same boxes, through ASE's calculator
on A1's first training cell (64 molecules, 12.42 A) replicated a x b x c times (64 to 4096 molecules, liquid density,
real structure), and as a slab (--slab GAP: the box lengthened along z, the slab's dipole correction on).

What is recorded (results/speed_bench/<arm>_n<N>[_slab][_x32].json): the compile time, the median of --repeats timed
steps (synchronised), the device's peak memory, the reciprocal grid (the integer cube periodic.ksum walks and the
vectors inside k_max), and for ours the number of dipole-field products per step (GMRES's iterations, forward and
transposed, counted in a separate untimed call).  An out-of-memory or other error is recorded and the run ends.

    python scripts/speed_bench.py run --arm ours --rep 2,2,2 [--slab 15] [--params P] [--x32]
    python scripts/speed_bench.py mace --model M --name maceles --rep 2,2,2
    python scripts/speed_bench.py report          # the table, the scaling exponents, the projection to 10^4 atoms
"""
import argparse
import glob
import json
import math
import os
import pickle
import socket
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

OUT = "results/speed_bench"
CELLS = "results/e4_a1/a1_cells_n64.npz"
ARMS = {"ours": "M_16C2pm_us_d20_rs", "dagger": "M_16pm_us_d20", "e0": "M_inf"}
JOB20_PARAMS = "results/e4_job20/M_16C2pm_us_d20_rs_seed0.params.pkl"
STEP_FS = 2.0                                      # rigid water, as E4's MD (sseft/rigidmd.py)
TARGET_ATOMS = 10_000


def supercell(rep, slab=0.0, path=CELLS):
    """(positions A (3n, 3), cell A (3, 3), site_q, gamma): A1's first training cell replicated rep = (a, b, c) times;
    with slab > 0 the box lengthened along z by slab and the molecules moved up by half of it (A0's construction)."""
    d = np.load(path, allow_pickle=False)
    f = int(np.flatnonzero(np.asarray(d["split"]).astype(str) == "train")[0])
    P0, L = np.asarray(d["positions"][f], float), np.diag(np.asarray(d["cell"], float))
    a, b, c = rep
    P = np.concatenate([P0 + np.array([i, j, k]) * L for i in range(a) for j in range(b) for k in range(c)])
    cell = np.diag(L * np.array([a, b, c], float))
    if slab > 0:
        cell[2, 2] += slab
        P = P + np.array([0.0, 0.0, slab / 2])
    return P, cell, np.asarray(d["site_q"], float), float(d["site_gamma"])


def grid_counts(cell_bohr, l, b_max, n_max):
    """(the half cube periodic.ksum evaluates, the vectors inside k_max in a half space)."""
    V = abs(np.linalg.det(cell_bohr))
    kmax = 2.0 * b_max / l
    cube = ((2 * n_max + 1) ** 3 - 1) // 2
    sphere = int(4.0 / 3.0 * math.pi * kmax ** 3 * V / (2 * math.pi) ** 3 / 2)
    return cube, sphere


def switched_on(params, C=5.0):
    """parameters whose response does real work: the read-out's isotropic order-0 polarisability set to C bohr^3 on
    every atom (the last layer's bias), as tests/test_periodic.switched_on; the rest as initialised."""
    import jax.numpy as jnp
    p = dict(params)
    ro = dict(p["readout"])
    iso = list(ro["iso"])
    last = dict(iso[-1])
    last["w"], last["b"] = jnp.zeros_like(last["w"]), jnp.full_like(last["b"], C / 10.0)
    iso[-1] = last
    ro["iso"] = iso
    p["readout"] = ro
    return p


def device_record():
    import jax
    dev = jax.devices()[0]
    rec = {"device": str(dev), "platform": dev.platform, "jax": jax.__version__}
    try:
        ms = dev.memory_stats() or {}
        rec["peak_gib"] = ms["peak_bytes_in_use"] / 2 ** 30 if "peak_bytes_in_use" in ms else None
        rec["limit_gib"] = ms["bytes_limit"] / 2 ** 30 if "bytes_limit" in ms else None
    except Exception:                                   # noqa: BLE001
        pass
    return rec


def tag(arm, n, slab, x32):
    return f"{arm}_n{n}" + ("_slab" if slab > 0 else "") + ("_x32" if x32 else "")


def save(rec):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, rec["tag"] + ".json")
    json.dump(rec, open(path + ".tmp", "w"), indent=1, default=str)
    os.replace(path + ".tmp", path)
    return path


def run(a):
    import jax
    if a.x32:
        jax.config.update("jax_enable_x64", False)
    from dataclasses import replace
    import sseft  # noqa: F401
    if a.x32:
        jax.config.update("jax_enable_x64", False)          # sseft turns x64 on at import
    import e4_a3_train as A
    import e4_water as E4
    from sseft import model as M, structure as S, water as W, periodic as PB
    rep = tuple(int(x) for x in a.rep.split(","))
    P, cell, sq, g = supercell(rep, a.slab)
    n = len(P) // 3
    rec = {"tag": tag(a.arm, n, a.slab, a.x32), "arm": a.arm, "rung": ARMS[a.arm], "n_mol": n, "atoms": 3 * n,
           "rep": rep, "slab_gap_A": a.slab, "cell_A": np.diag(cell).tolist(), "x32": bool(a.x32),
           "node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(), "written": time.strftime("%Y-%m-%d %H:%M")}
    try:
        cfg, _, a3 = A.load_config(a.config)
        K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
        st = W.water_structure(P, pinned_q=False)
        st.cell, st.pbc = W.ang_to_bohr(cell), True
        W.pin_rigid_site_model([st], sq, g, K, om)
        W.pin_d3_dispersion([st], json.load(open(a3["pins"]))["d3"], K, om)
        rung, _ = E4.rungs_for(ARMS[a.arm], cfg, np.asarray(st.cell))
        rung = A.with_d3(rung)
        if a.chunk:
            rung = replace(rung, ewald_chunk=int(a.chunk))
        if a.slab > 0:
            rung = replace(rung, slab_dipole_correction=True)
        params = M.init_params(jax.random.PRNGKey(0), rung)
        src = "initialised"
        if a.arm == "ours":
            if a.params and os.path.exists(a.params):
                with open(a.params, "rb") as fh:
                    got = pickle.load(fh)
                if jax.tree_util.tree_structure(got) == jax.tree_util.tree_structure(params):
                    params, src = jax.tree_util.tree_map(jax.numpy.asarray, got), a.params
            if src == "initialised":
                params, src = switched_on(params), "initialised, the response switched on (5 bohr^3 an atom)"
        cube, sphere = grid_counts(np.asarray(st.cell), rung.l1, rung.ewald_b_max, rung.ewald_n_max)
        rec.update(params=src, ewald_n_max=int(rung.ewald_n_max), k_cube_evaluated=cube, k_inside_kmax=sphere,
                   sources=int(3 * n + (n if rung.msites else 0)), solver=rung.bf_solver if rung.bf_mutual else None)
        b = S.pad_batch([st], n_freq=K)
        f = jax.jit(lambda p, bb: M.energy_forces(p, rung, bb))
        t0 = time.time()
        E, F = f(params, b)
        F.block_until_ready()
        rec["compile_and_first_s"] = time.time() - t0
        rec["energy_hartree"] = float(np.asarray(E)[0])
        rec["finite"] = bool(np.all(np.isfinite(np.asarray(F))))
        ts = []
        for _ in range(int(a.repeats)):
            t = time.time()
            E, F = f(params, b)
            F.block_until_ready()
            ts.append(time.time() - t)
        rec.update(step_s=float(np.median(ts)), step_s_all=ts, **device_record())
        rec["ns_per_day"] = 86400.0 / rec["step_s"] * STEP_FS * 1e-6
        print(f"{rec['tag']}: {rec['step_s']:.3f} s a step ({rec['ns_per_day']:.4f} ns/day), compile "
              f"{rec['compile_and_first_s']:.0f} s, peak {rec.get('peak_gib')} GiB, n_max {rung.ewald_n_max} "
              f"({cube} k evaluated)", flush=True)
        save(rec)
        if a.arm == "ours" and rung.bf_mutual and rung.bf_solver == "gmres" and not a.no_count:
            rec["dipole_products_per_step"] = count_products(rung, params, b, PB)
            save(rec)
    except Exception as e:                              # noqa: BLE001 -- out of memory and the like: recorded
        rec.update(error=f"{type(e).__name__}: {str(e)[:2000]}", traceback=traceback.format_exc()[-4000:],
                   **device_record())
        print(f"{rec['tag']}: FAILED {rec['error'][:300]}", flush=True)
        save(rec)
        sys.exit(2)
    print(save(rec))


def count_products(rung, params, b, PB):
    """the dipole-field products (periodic.dipole_matvec_pbc) one energy-and-forces evaluation makes: GMRES's
    iterations, the forward solve and the transposed one of the gradient.  An untimed call with a host counter."""
    import jax
    from sseft import model as M
    calls = [0]
    orig = PB.dipole_matvec_pbc

    def counted(*args, **kw):
        out = orig(*args, **kw)
        jax.debug.callback(lambda: calls.__setitem__(0, calls[0] + 1))
        return out
    PB.dipole_matvec_pbc = counted
    try:
        E, F = jax.jit(lambda p, bb: M.energy_forces(p, rung, bb))(params, b)
        F.block_until_ready()
        jax.effects_barrier()
    finally:
        PB.dipole_matvec_pbc = orig
    return int(calls[0])


def mace(a):
    """a trained MACE-family model on the same boxes (the mace env): ASE's calculator, energy and forces a step."""
    import torch
    from ase import Atoms
    from mace.calculators import MACECalculator
    rep = tuple(int(x) for x in a.rep.split(","))
    P, cell, _, _ = supercell(rep, a.slab)
    n = len(P) // 3
    rec = {"tag": tag(a.name, n, a.slab, False), "arm": a.name, "model": a.model, "n_mol": n, "atoms": 3 * n, "rep": rep,
           "slab_gap_A": a.slab, "node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
           "written": time.strftime("%Y-%m-%d %H:%M"), "dtype": a.dtype}
    try:
        calc = MACECalculator(model_paths=a.model, device="cuda", default_dtype=a.dtype)
        at = Atoms(np.tile(["O", "H", "H"], n), positions=P, cell=cell, pbc=True)
        at.calc = calc
        t0 = time.time()
        at.get_forces()
        torch.cuda.synchronize()
        rec["compile_and_first_s"] = time.time() - t0
        ts = []
        for k in range(int(a.repeats)):
            at.positions = at.positions + 1e-4 * (k + 1)       # a new geometry: no cached result
            t = time.time()
            at.get_forces()
            torch.cuda.synchronize()
            ts.append(time.time() - t)
        rec.update(step_s=float(np.median(ts)), step_s_all=ts, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                   device=torch.cuda.get_device_name(0))
        rec["ns_per_day"] = 86400.0 / rec["step_s"] * STEP_FS * 1e-6
        print(f"{rec['tag']}: {rec['step_s']:.3f} s a step, peak {rec['peak_gib']:.2f} GiB", flush=True)
    except Exception as e:                              # noqa: BLE001
        rec.update(error=f"{type(e).__name__}: {str(e)[:2000]}")
        print(f"{rec['tag']}: FAILED {rec['error'][:300]}", flush=True)
        save(rec)
        sys.exit(2)
    print(save(rec))


def report(a):
    """every record: a table by arm, the log-log slope of the step time over each arm's three largest bulk sizes, and
    the projection to 10^4 atoms (and its ns/day; with 32 path-integral beads, 32 times the cost before ring-polymer
    contraction)."""
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT, "*.json")))]
    if not recs:
        raise SystemExit(f"no records in {OUT}")
    by = {}
    for r in recs:
        key = r["arm"] + ("_x32" if r.get("x32") else "")
        by.setdefault(key, []).append(r)
    lines, summary = [], {}
    for arm, rs in sorted(by.items()):
        rs.sort(key=lambda r: (r.get("slab_gap_A", 0) > 0, r["n_mol"]))
        lines.append(f"{arm}:")
        for r in rs:
            if "error" in r:
                lines.append(f"  {r['n_mol']:5d} mol{' slab' if r.get('slab_gap_A') else '     '}  FAILED "
                             f"{r['error'][:80]}")
                continue
            lines.append(f"  {r['n_mol']:5d} mol{' slab' if r.get('slab_gap_A') else '     '}  {r['step_s']:9.3f} s/step  "
                         f"{r['ns_per_day']:9.4f} ns/day  peak {r.get('peak_gib') or float('nan'):6.2f} GiB  "
                         f"k {r.get('k_cube_evaluated', '-')}  products {r.get('dipole_products_per_step', '-')}"
                         + ("" if r.get("finite", True) else "  NON-FINITE FORCES: the timing only"))
        bulk = [r for r in rs if "error" not in r and not r.get("slab_gap_A") and r.get("finite", True)]
        if len(bulk) >= 2:
            top = bulk[-3:]
            x, y = np.log([r["atoms"] for r in top]), np.log([r["step_s"] for r in top])
            slope = float(np.polyfit(x, y, 1)[0])
            t10k = float(top[-1]["step_s"] * (TARGET_ATOMS / top[-1]["atoms"]) ** slope)
            summary[arm] = {"slope": slope, "step_s_at_1e4_atoms": t10k, "ns_per_day_at_1e4": 86400 / t10k * STEP_FS * 1e-6,
                            "largest_atoms_run": top[-1]["atoms"]}
            lines.append(f"  slope {slope:.2f} (time ~ atoms^slope over {', '.join(str(r['atoms']) for r in top)} atoms); "
                         f"at 10^4 atoms about {t10k:.2f} s a step, {summary[arm]['ns_per_day_at_1e4']:.4f} ns/day "
                         f"({summary[arm]['ns_per_day_at_1e4'] / 32:.5f} with 32 beads)")
    print("\n".join(lines))
    json.dump({"summary": summary, "written": time.strftime("%Y-%m-%d %H:%M")},
              open(os.path.join(OUT, "summary.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=sorted(ARMS), required=True)
    r.add_argument("--rep", default="1,1,1", help="replicas of the 64-molecule cell along a, b, c")
    r.add_argument("--slab", type=float, default=0.0, help="A of vacuum along z (0: bulk)")
    r.add_argument("--params", default=JOB20_PARAMS, help="ours: trained parameters (pickle), if there")
    r.add_argument("--repeats", type=int, default=5)
    r.add_argument("--chunk", type=int, default=0, help="k-vectors a chunk of the reciprocal sums (0: the default)")
    r.add_argument("--x32", action="store_true", help="single precision (exploratory: the harness is written for x64)")
    r.add_argument("--no_count", action="store_true", help="skip counting the dipole-field products")
    r.add_argument("--config", default="configs/e4_a3.yaml")
    m = sub.add_parser("mace")
    m.add_argument("--model", required=True)
    m.add_argument("--name", default="mace")
    m.add_argument("--rep", default="1,1,1")
    m.add_argument("--slab", type=float, default=0.0)
    m.add_argument("--repeats", type=int, default=5)
    m.add_argument("--dtype", default="float64")
    sub.add_parser("report")
    a = ap.parse_args()
    os.chdir(REPO)
    {"run": run, "mace": mace, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
