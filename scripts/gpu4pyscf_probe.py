"""
gpu4pyscf_probe.py -- exploratory: can a GPU of this node label at A1's settings, and how fast?  (Phase A, the GPU week
of 13 Dec.)  An RTX 3090's double precision is 1/64 of its single, so the A100 was the planned GPU for PySCF (job 19);
this reads what a 3090 (or any GPU it runs on) actually does, on training-side structures only:

  - A1's training clusters (data/e4/a1_clusters.npz): the first --n_small of 6 molecules and of 3, labelled with job 19's
    labeller (scripts/e4_job19.py label_one: energy, forces, dipole) at A1's settings (revPBE0, def2-QZVPPD,
    def2-universal-jkfit, grid 4, conv_tol 1e-9), the monomer too; the interaction energy, forces and dipole against
    A1's own CPU labels -- the same calculation, so the differences are the code's;
  - one compact cluster of --n_large molecules (default 16) cut from A1's first training cell (its molecules nearest
    the cell's first O, made whole), energy only: the time at test_medium's size, against A0's 748 s on 12 threads.

No test structure is touched; no label is kept beyond this probe's record, results/gpu_probe/gpu4pyscf_<node>.json.

    python scripts/gpu4pyscf_probe.py [--backend gpu] [--n_small 2] [--n_large 16]
"""
import argparse
import json
import os
import socket
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

KCAL = 627.5094740631
CPU_REF = {"a0_16_molecules_qzvppd_s": 748.0, "a1_wp1_clusters": 2020, "a1_wp1_hours_12_threads": 23.6}


def compact(pos, cell, n):
    """the n molecules nearest the first O by the minimum image, each whole, centred: a training-side cluster."""
    L = np.diag(np.asarray(cell, float))
    X = np.asarray(pos, float).reshape(-1, 3, 3)
    O0 = X[0, 0]
    d = X[:, 0] - O0
    d -= L * np.round(d / L)
    keep = np.argsort(np.linalg.norm(d, axis=1))[:n]
    out = []
    for m in keep:
        mol = X[m] - X[m, 0]
        mol -= L * np.round(mol / L)                           # the molecule whole about its O
        out.append(mol + O0 + d[m])
    P = np.concatenate(out)
    return P - P.mean(axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clusters", default="data/e4/a1_clusters.npz")
    ap.add_argument("--cells", default="results/e4_a1/a1_cells_n64.npz")
    ap.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--n_small", type=int, default=2, help="training clusters of 6 and of 3 molecules each")
    ap.add_argument("--n_large", type=int, default=16, help="molecules of the cut cluster (0: none)")
    ap.add_argument("--max_memory", type=int, default=40000, help="MB of host memory for PySCF")
    ap.add_argument("--out", default="results/gpu_probe")
    a = ap.parse_args()
    os.chdir(REPO)
    import e4_a0 as A0
    import e4_job19 as J
    s = argparse.Namespace(backend=a.backend, xc=A0.XC, basis="def2-qzvppd", auxbasis="def2-universal-jkfit",
                           direct=False, grid=4, nlc_level=None, conv_tol=1e-9, max_memory=a.max_memory,
                           grid_response=False)
    d = np.load(a.clusters, allow_pickle=False)
    off = np.asarray(d["train_offsets"], int)
    P = [np.asarray(d["train_positions"][off[i]:off[i + 1]], float) for i in range(len(off) - 1)]
    F = [np.asarray(d["train_forces"][off[i]:off[i + 1]], float) for i in range(len(off) - 1)]
    n = np.array([len(p) // 3 for p in P])
    pick = [int(k) for size in (6, 3) for k in np.flatnonzero(n == size)[:a.n_small]]
    rec = {"node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(), "backend": a.backend,
           "settings": {k: getattr(s, k) for k in ("xc", "basis", "auxbasis", "grid", "conv_tol", "grid_response")},
           "cpu_reference": CPU_REF, "structures": [], "started": time.strftime("%Y-%m-%d %H:%M")}
    if a.backend == "gpu":
        import cupy
        import gpu4pyscf
        rec.update(gpu=cupy.cuda.runtime.getDeviceProperties(0)["name"].decode(), gpu4pyscf=gpu4pyscf.__version__)
    import pyscf
    rec["pyscf"] = pyscf.__version__
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"gpu4pyscf_{rec['node']}_{a.backend}.json")

    def save():
        json.dump(rec, open(path + ".tmp", "w"), indent=1)
        os.replace(path + ".tmp", path)

    t = time.time()
    mono = J.label_one(np.array([[0.0, 0.0, 0.0], [0.7572, 0.0, 0.5865], [-0.7572, 0.0, 0.5865]]), ("E",), s)
    rec["monomer"] = {"energy": mono["energy"], "seconds": time.time() - t,
                      "note": "the rigid E4 monomer, as A1's reference; first call carries the start-up"}
    save()
    for k in pick:
        t = time.time()
        r = J.label_one(P[k], ("E", "F", "mu"), s)
        dt = time.time() - t
        e_int = (r["energy"] - n[k] * mono["energy"]) * KCAL
        e_ref = float(d["train_energy"][k]) * KCAL
        rec["structures"].append({
            "index": k, "n_mol": int(n[k]), "seconds": dt,
            "interaction_kcal": e_int, "a1_interaction_kcal": e_ref,
            "interaction_diff_per_molecule_kcal": (e_int - e_ref) / n[k],
            "force_max_abs_diff_hartree_bohr": float(np.abs(r["forces"] - F[k]).max()),
            "force_rms_a1": float(np.sqrt(np.mean(F[k] ** 2))),
            "dipole_diff_e_A": float(np.linalg.norm(np.asarray(r["dipole"]) * A0.BOHR - d["train_dipole"][k]))})
        print(f"cluster {k} ({n[k]} molecules): {dt:.0f} s; interaction {e_int:.5f} vs A1 {e_ref:.5f} kcal/mol; forces "
              f"max diff {rec['structures'][-1]['force_max_abs_diff_hartree_bohr']:.1e}", flush=True)
        save()
    if a.n_large > 0:
        c = np.load(a.cells, allow_pickle=False)
        first = int(np.flatnonzero(np.asarray(c["split"]).astype(str) == "train")[0])
        Pl = compact(c["positions"][first], c["cell"], a.n_large)
        t = time.time()
        r = J.label_one(Pl, ("E",), s)
        dt = time.time() - t
        rec["large"] = {"n_mol": a.n_large, "seconds": dt, "energy": r["energy"], "from": f"A1 training cell {first}",
                        "speedup_vs_a0_12_threads": CPU_REF["a0_16_molecules_qzvppd_s"] / dt if a.n_large == 16 else None}
        print(f"{a.n_large} molecules: {dt:.0f} s (A0 on 12 threads: 748 s at 16)", flush=True)
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M")
    save()
    print(path)


if __name__ == "__main__":
    main()
