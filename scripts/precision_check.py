"""
precision_check.py -- exploratory (16 Dec 2026, for the second GPU week on 10 RTX 3090s): can a trained run's forces be
computed in single precision?  A 3090 does double precision at about 1/64 of its single-precision rate, and the harness
runs in double (sseft turns JAX's x64 on at import).

    python scripts/precision_check.py --variant adam30kew1 --arm ours_born --seed 0 [--cells 4] [--repeats 3]
    python scripts/precision_check.py --variant a3 --arm ours_calibrated --seed 0        # a registered run

It evaluates the run on the first --cells of A1's validation cells (training data, never a test structure) twice, in a
fresh process each: double precision and single (x64 off after sseft's import), from the same parameters; then compares
energies, atomic forces and each molecule's net force and torque, and times a force call in each (after compilation).
Writes results/precision/<variant>_<arm>_seed<k>.json and prints the verdict against:
  single precision is fit for MD if the forces' rms relative difference is at most 1e-4 and the largest atomic
  difference at most 1e-3 of the largest force (the models' own errors against DFT are 2-10 %).

Why it needed a fix (16 Dec): two pair distances were sqrt(d^2 + 1e-300); in single precision 1e-300 is 0, so the
diagonal's gradient was infinite and every force NaN.  The epsilon is now the dtype's smallest normal number
(jnp.finfo(dtype).tiny), which leaves double precision unchanged to the bit.  On a 64-molecule cell with a
physical-size polarisability (3 bohr^3 an atom) single precision then matches double to 6e-6 in the forces, whether the
response is solved by GMRES (at 1e-10 or 1e-5) or directly.  The single-precision side raises GMRES's tolerance to
1e-6, as the MD driver does (1e-10 is out of single precision's reach).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

OUT = "results/precision"
BANDS = {"force_rms_rel": 1e-4, "force_max_rel": 1e-3}


def evaluate(a):
    """the child: the run's energies (hartree) and forces (hartree/bohr) on the cells, and a force call's seconds."""
    import jax
    import e4_a3_bulk as B
    import e4_a3_train as TR
    import e4_water as E4
    import e4_job17 as J17
    from sseft import model as M, water as W
    from sseft.structure import pad_batch
    J17.no_gpu_autotune()
    if a.precision == "f32":
        jax.config.update("jax_enable_x64", False)
    cfg, j18, a3, setup, params, rec = B.load_run(a.variant, a.arm, a.seed, a.bulk)
    params = jax.tree_util.tree_map(jax.numpy.asarray, params)      # float32 where x64 is off
    K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
    d3 = json.load(open(a3["pins"]))["d3"]
    X = TR.cell_arrays(a3["cells"], a3["d3"])
    rung = E4.in_cell(setup["rung_cell"], W.ang_to_bohr(X["cell"]))
    if a.precision == "f32" and rung.bf_mutual:          # the MD driver's single precision (scripts/e4_a3_md.py)
        from dataclasses import replace
        rung = replace(rung, bf_tol=max(float(rung.bf_tol), 1e-6))
    frames = np.flatnonzero(X["split"] == "valid")[:a.cells]
    sts = B.wp5_pin(X, d3, K, om)([X["positions"][f] for f in frames], X["cell"])
    ef = jax.jit(lambda p, b: M.energy_forces_single(p, rung, b))
    E, F, secs = [], [], []
    for st in sts:
        b = {k: v[0] for k, v in pad_batch([st], n_freq=K).items()}
        e, f = ef(params, b)
        jax.block_until_ready(f)
        for _ in range(a.repeats):
            t0 = time.time()
            jax.block_until_ready(ef(params, b))
            secs.append(time.time() - t0)
        E.append(float(e)); F.append(np.asarray(f, np.float64)[:st.n_atoms])
    np.savez(a.child_out, energy=np.array(E), forces=np.stack(F), frames=frames, seconds=np.array(secs),
             positions=np.stack([X["positions"][f] for f in frames]), cell=X["cell"],
             dtype=np.array(str(jax.numpy.asarray(F[0]).dtype)), device=np.array(str(jax.devices()[0])))


def compare(a):
    import e4_a3_bulk as B
    os.makedirs(OUT, exist_ok=True)
    tag = f"{a.variant}_{a.arm}_seed{a.seed}"
    paths = {}
    for prec in ("f64", "f32"):
        paths[prec] = os.path.join(OUT, f"{tag}_{prec}.npz")
        cmd = [sys.executable, "-u", os.path.abspath(__file__), "--variant", a.variant, "--arm", a.arm, "--seed",
               str(a.seed), "--cells", str(a.cells), "--repeats", str(a.repeats), "--bulk", a.bulk, "--precision", prec,
               "--child_out", paths[prec]]
        print(f"  {prec}: {' '.join(cmd[2:])}", flush=True)
        subprocess.run(cmd, check=True)
    d, s = (np.load(paths[p]) for p in ("f64", "f32"))
    dF = s["forces"] - d["forces"]
    rel_rms = float(np.sqrt(np.mean(dF ** 2)) / np.sqrt(np.mean(d["forces"] ** 2)))
    rel_max = float(np.abs(dF).max() / np.abs(d["forces"]).max())
    kcal_a = B.KCAL_A
    net_d, tau_d, net_s, tau_s = [], [], [], []
    for k in range(len(d["frames"])):
        n1, t1 = B.rigid_terms(d["forces"][k] * kcal_a, d["positions"][k], d["cell"])
        n2, t2 = B.rigid_terms(s["forces"][k] * kcal_a, d["positions"][k], d["cell"])
        net_d.append(n1); tau_d.append(t1); net_s.append(n2); tau_s.append(t2)
    nd, ns, td, ts = (np.concatenate(x) for x in (net_d, net_s, tau_d, tau_s))
    rec = {"variant": a.variant, "arm": a.arm, "seed": a.seed, "cells": [int(f) for f in d["frames"]],
           "device": str(d["device"]), "dtypes": [str(d["dtype"]), str(s["dtype"])],
           "energy_abs_diff_kcal_per_mol": float(np.abs(s["energy"] - d["energy"]).max() * B.KCAL / (d["forces"].shape[1] // 3)),
           "force_rms_rel": rel_rms, "force_max_rel": rel_max,
           "net_force_rms_rel": float(np.sqrt(np.mean((ns - nd) ** 2)) / np.sqrt(np.mean(nd ** 2))),
           "torque_rms_rel": float(np.sqrt(np.mean((ts - td) ** 2)) / np.sqrt(np.mean(td ** 2))),
           "seconds_f64": float(np.median(d["seconds"])), "seconds_f32": float(np.median(s["seconds"])),
           "bands": BANDS, "written": time.strftime("%Y-%m-%d %H:%M"), "exploratory": True}
    rec["speedup"] = rec["seconds_f64"] / rec["seconds_f32"]
    rec["fit_for_md"] = bool(rel_rms <= BANDS["force_rms_rel"] and rel_max <= BANDS["force_max_rel"])
    json.dump(rec, open(os.path.join(OUT, f"{tag}.json"), "w"), indent=1)
    print(f"{tag} on {rec['device']}: forces' rms relative difference {rel_rms:.2e}, largest {rel_max:.2e}; energy per "
          f"molecule {rec['energy_abs_diff_kcal_per_mol']:.2e} kcal/mol; a force call {rec['seconds_f64']:.3f} s (double) "
          f"against {rec['seconds_f32']:.3f} s (single), {rec['speedup']:.1f}x -> "
          + ("single precision fit for MD" if rec["fit_for_md"] else "NOT fit for MD"), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cells", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--bulk", default="configs/e4_a3_bulk.yaml")
    ap.add_argument("--precision", choices=("f64", "f32"), default=None, help=argparse.SUPPRESS)
    ap.add_argument("--child_out", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    os.chdir(REPO)
    if a.precision is None:
        compare(a)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
