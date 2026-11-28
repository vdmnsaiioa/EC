"""
e4_job19.py -- E4 job 19 (notes/e4-job19-plan.md; v0.0.48): the fair comparison, against a reference our model cannot
represent exactly (wB97M-V, PySCF), on gas-phase clusters.  Stage 0, before anything is registered: the dry run.

    python scripts/e4_job19.py dryrun --backend cpu        # PySCF on a CPU node (epyc96el9)
    python scripts/e4_job19.py dryrun --backend gpu        # gpu4pyscf on an A100 / H200

The dry run computes, at the reference level and on the real structures job 19 would use, one of each kind of
calculation the full job needs, and records its time, memory and basis size:

  monomer      the rigid E4 monomer: energy, gradient (with and without the grids' response), dipole, and its
               polarisability by finite fields (six more SCFs): what our model's pins would be matched to
  dimer_far    two monomers 10 A apart: the reference's long-range interaction (VV10 attracts)
  nlc_check    the closest two molecules of cluster6: their interaction with VV10 on the run's grid and on level 3
  cluster6     a 6-molecule training cluster (job 18's): energy and gradient, the training set's unit
  polar6       its polarisability by finite fields: the calibration set's unit
  test<n>      the first test cluster of n molecules (job 18's, n = 16, 32, 64): energy and dipole
  pair<n>      a pair of n-molecule clusters 12 A apart (job 17's): energy

Every calculation is tried on its own; one that fails (out of memory, say) is recorded and the rest go on.  They run
from the smallest to the largest, and each is written to the json as started before it runs, so one the scheduler kills
(time, memory) leaves its trace and everything before it.  Before each, the size of the density-fitting tensors is
estimated (two of them for a range-separated hybrid in PySCF): PySCF keeps them in memory below --max_memory and on
disk (PYSCF_TMPDIR) above.  The geometries come from data/e4/job18_clusters.npz and data/e4/job17_mbpol.npz (positions
only: the labels are the reference's).  Writes results/e4_job19/dryrun_<backend>.json.

VV10 (the functional's nonlocal correlation) is a double sum over its grid, quadratic in the atoms, and on the CPU it
dominates the SCF (here, def2-SVP on two threads: 87 s an evaluation for 18 atoms, against 3 s for the rest of the
exchange-correlation).  --nlc_level sets its grid: 1 by default (PySCF 2.15's is 3), a third of the points and a
tenth of the time, the same monomer energy to 2e-7 hartree and its interaction at 10 A to 1e-6 kcal/mol there.
nlc_check reads the grid's error on a hydrogen-bonded pair in the reference's own basis.  Each calculation records its
points and, on the CPU, one evaluation's time.
"""
import argparse
import json
import os
import resource
import sys
import time
import traceback

import numpy as np

BOHR = 0.529177210903                                  # A
AU_TO_A3 = BOHR ** 3                                   # polarisability, bohr^3 -> A^3
HARTREE_KCAL = 627.5094740631
CLUSTERS = "data/e4/job18_clusters.npz"
PAIRS = "data/e4/job17_mbpol.npz"
OUT_DIR = "results/e4_job19"
FIELD = 1e-3                                           # au, the finite field's step


def unragged(a, off):
    return [a[off[k]:off[k + 1]] for k in range(len(off) - 1)]


def structures(clusters=CLUSTERS, pairs=PAIRS, sizes=(16, 32, 64), pair_size=16, pair_gap=12.0):
    """{name: (3n, 3) positions in A, O H H per molecule} for the dry run's calculations."""
    d = np.load(clusters, allow_pickle=False)
    P = unragged(np.asarray(d["train_positions"]), np.asarray(d["train_offsets"]))
    out = {}
    mono = next(p for p in P if len(p) == 3)
    out["monomer"] = mono
    out["dimer_far"] = np.concatenate([mono, mono + np.array([10.0, 0.0, 0.0])])
    six = next(p for p in P if len(p) == 18)
    out["cluster6"] = out["polar6"] = six
    O = six[0::3]
    D = np.linalg.norm(O[:, None] - O[None], axis=-1) + np.eye(len(O)) * 1e9
    i, j = np.unravel_index(np.argmin(D), D.shape)
    out["nlc_check"] = np.concatenate([six[3 * i:3 * i + 3], six[3 * j:3 * j + 3]])
    T = unragged(np.asarray(d["test_positions"]), np.asarray(d["test_offsets"]))
    size = np.asarray(d["test_size"], int)
    for n in sizes:
        k = np.flatnonzero(size == n)
        if len(k):
            out[f"test{n}"] = T[k[0]]
    if pairs and os.path.exists(pairs):
        q = np.load(pairs, allow_pickle=False)
        gaps = list(np.asarray(q["gaps"], float))
        if f"c{pair_size}_A" in q.files and pair_gap in gaps:
            g = gaps.index(pair_gap)
            out[f"pair{pair_size}"] = np.concatenate([q[f"c{pair_size}_A"][0], q[f"c{pair_size}_B"][0, g]])
    return out


def molecule(pos, basis, max_memory):
    from pyscf import gto
    atoms = [(s, tuple(p)) for s, p in zip(np.tile(["O", "H", "H"], len(pos) // 3), np.asarray(pos, float))]
    return gto.M(atom=atoms, basis=basis, unit="Angstrom", verbose=0, max_memory=max_memory)


def scf(mol, a, field=None):
    """an RKS of the reference functional on mol, density fitted unless --direct, with a uniform field (au) added to the
    one-electron Hamiltonian; returns the converged object."""
    if a.backend == "gpu":
        from gpu4pyscf.dft import rks
        import cupy
        mf = rks.RKS(mol, xc=a.xc)
        xp = cupy
    else:
        from pyscf import dft
        mf = dft.RKS(mol, xc=a.xc)
        xp = np
    if not a.direct:
        mf = mf.density_fit(auxbasis=a.auxbasis)
    mf.grids.level = a.grid
    if a.nlc_level is not None and hasattr(mf, "nlcgrids"):
        mf.nlcgrids.level = a.nlc_level
    mf.conv_tol = a.conv_tol
    mf.max_cycle = 100
    if field is not None:
        h0 = mf.get_hcore()
        with mol.with_common_orig(np.zeros(3)):
            r = mol.intor_symmetric("int1e_r", comp=3)
        h = h0 + xp.asarray(np.einsum("x,xij->ij", np.asarray(field, float), r))
        mf.get_hcore = lambda *args, **kw: h
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF not converged")
    return mf


def host(x):
    """a NumPy array from NumPy or CuPy (gpu4pyscf returns either)."""
    return np.asarray(x.get() if hasattr(x, "get") else x, float)


def dipole_au(mf):
    return host(mf.dip_moment(unit="AU", verbose=0)).reshape(3)


def polarisability(mol, a):
    """alpha_ij = d mu_i / d F_j by central differences (au)."""
    al = np.zeros((3, 3))
    for j in range(3):
        F = np.zeros(3); F[j] = FIELD
        al[:, j] = (dipole_au(scf(mol, a, F)) - dipole_au(scf(mol, a, -F))) / (2 * FIELD)
    return al


def memory_gb(a):
    if a.backend == "gpu":
        import cupy
        pool = cupy.get_default_memory_pool()
        return {"gpu_pool_total_gb": pool.total_bytes() / 1e9,
                "host_max_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
    return {"host_max_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}


def df_estimate_gb(mol, a):
    """the density-fitting tensors' size, dense and packed, GB: two for a range-separated hybrid (PySCF)."""
    if a.direct:
        return 0.0
    from pyscf import df
    from pyscf.dft import libxc
    naux = df.make_auxmol(mol, a.auxbasis).nao
    nao = mol.nao
    rsh = 2 if libxc.rsh_coeff(a.xc)[0] else 1
    return rsh * naux * nao * (nao + 1) / 2 * 8 / 1e9


def nlc_eval_seconds(mf):
    """one VV10 evaluation on the converged density (CPU), s; None where not available."""
    try:
        if not mf._numint.libxc.is_nlc(mf.xc) and not getattr(mf, "nlc", ""):
            return None
        t = time.time()
        mf._numint.nr_nlc_vxc(mf.mol, mf.nlcgrids, mf.xc, mf.make_rdm1())
        return time.time() - t
    except Exception:                                   # noqa: BLE001
        return None


def interaction_kcal(pos, a):
    """E(AB) - E(A) - E(B) of two molecules, kcal/mol."""
    E = [scf(molecule(p, a.basis, a.max_memory), a).e_tot for p in (pos, pos[:3], pos[3:])]
    return (E[0] - E[1] - E[2]) * HARTREE_KCAL


def run_one(name, pos, a):
    mol = molecule(pos, a.basis, a.max_memory)
    rec = {"atoms": mol.natm, "molecules": mol.natm // 3, "basis_functions": int(mol.nao)}
    t0 = time.time()
    if name == "nlc_check":
        b = argparse.Namespace(**{**vars(a), "nlc_level": 3})
        rec["oo_distance_A"] = float(np.linalg.norm(pos[0] - pos[3]))
        rec["interaction_kcal"] = interaction_kcal(pos, a)
        rec["interaction_kcal_nlc3"] = interaction_kcal(pos, b)
        rec["nlc_grid_error_kcal"] = rec["interaction_kcal"] - rec["interaction_kcal_nlc3"]
        rec["scf_count"] = 6
        rec["seconds"] = time.time() - t0
        rec.update(memory_gb(a))
        return rec
    if name == "polar6":
        al = polarisability(mol, a)
        rec["alpha_A3"] = (al * AU_TO_A3).tolist()
        rec["alpha_iso_A3"] = float(np.trace(al) / 3 * AU_TO_A3)
        rec["scf_count"] = 6
    else:
        mf = scf(mol, a)
        rec["energy_hartree"] = float(mf.e_tot)
        rec["dipole_au"] = dipole_au(mf).tolist()
        rec["scf_seconds"] = time.time() - t0
        rec["scf_cycles"] = int(getattr(mf, "cycles", -1))
        rec["grid_points"] = int(len(mf.grids.weights))
        if hasattr(mf, "nlcgrids") and mf.nlcgrids.weights is not None:
            rec["nlc_grid_points"] = int(len(mf.nlcgrids.weights))
            rec["nlc_level"] = int(mf.nlcgrids.level)
        if a.backend == "cpu":
            rec["nlc_eval_seconds"] = nlc_eval_seconds(mf)
        if name in ("monomer", "cluster6"):
            t1 = time.time()
            g = mf.nuc_grad_method()
            G = host(g.kernel())
            rec["gradient_seconds"] = time.time() - t1
            rec["gradient_net_force"] = float(np.abs(G.sum(axis=0)).max())
            if name == "monomer":
                try:
                    g2 = mf.nuc_grad_method()
                    g2.grid_response = True
                    rec["gradient_grid_response_change"] = float(np.abs(host(g2.kernel()) - G).max())
                except Exception as e:                  # noqa: BLE001
                    rec["gradient_grid_response_change"] = f"not available: {type(e).__name__}"
        if name == "monomer":
            al = polarisability(mol, a)
            rec["alpha_A3"] = (al * AU_TO_A3).tolist()
            rec["alpha_iso_A3"] = float(np.trace(al) / 3 * AU_TO_A3)
            rec["dipole_debye"] = float(np.linalg.norm(rec["dipole_au"]) * 2.541746473)
            try:                                        # VV10 is in the functional's own code (wb97m_v), not mf.nlc
                rec["vv10"] = bool(mf._numint.libxc.is_nlc(mf.xc) or getattr(mf, "nlc", ""))
            except Exception:                           # noqa: BLE001
                rec["vv10"] = None
    rec["seconds"] = time.time() - t0
    rec.update(memory_gb(a))
    return rec


def run_dryrun(a):
    os.makedirs(a.out_dir, exist_ok=True)
    try:
        from pyscf import lib
        lib.num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
        threads = lib.num_threads()
    except Exception:                                   # noqa: BLE001
        threads = None
    S = structures(a.clusters, a.pairs, tuple(int(x) for x in a.sizes.split(",")) if a.sizes else (),
                   pair_size=a.pair_size, pair_gap=a.pair_gap)
    names = [n for n in S if not a.only or n in a.only.split(",")]
    names = sorted(names, key=lambda n: len(S[n]))      # stable: the smallest first, the largest last
    import pyscf
    info = {"backend": a.backend, "xc": a.xc, "basis": a.basis, "auxbasis": None if a.direct else a.auxbasis,
            "grid": a.grid, "nlc_level": a.nlc_level, "max_memory_mb": a.max_memory, "pyscf": pyscf.__version__,
            "threads": threads, "tmpdir": pyscf.lib.param.TMPDIR, "results": {}}
    if a.backend == "gpu":
        import cupy
        import gpu4pyscf
        info["gpu4pyscf"] = gpu4pyscf.__version__
        info["gpu"] = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()
    path = os.path.join(a.out_dir, f"dryrun_{a.backend}{a.tag}.json")
    print(f"job 19 dry run: {a.xc}/{a.basis}, {'direct' if a.direct else 'density fitted'}, grid {a.grid}, backend "
          f"{a.backend} ({info.get('gpu', f'{threads} threads')}); {', '.join(names)}", flush=True)
    for name in names:
        t0 = time.time()
        try:
            est = df_estimate_gb(molecule(S[name], a.basis, a.max_memory), a)
        except Exception:                               # noqa: BLE001
            est = None
        info["results"][name] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "df_estimate_gb": est}
        with open(path, "w") as fh:
            json.dump(info, fh, indent=1)
        if est is not None:
            print(f"  {name}: {len(S[name])} atoms, density-fitting tensors ~{est:.0f} GB"
                  + (" (on disk)" if est * 1e3 > 0.9 * a.max_memory else ""), flush=True)
        try:
            rec = run_one(name, S[name], a)
            rec["ok"] = True
        except Exception as e:                          # noqa: BLE001 -- every failure recorded, the rest go on
            rec = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:500]}", "seconds": time.time() - t0,
                   "traceback": traceback.format_exc()[-2000:]}
        rec["df_estimate_gb"] = est
        info["results"][name] = rec
        with open(path, "w") as fh:
            json.dump(info, fh, indent=1)
        line = f"  {name}: " + ("ok" if rec["ok"] else "FAILED " + rec["error"][:200])
        if rec["ok"]:
            line += f", {rec['atoms']} atoms, {rec['basis_functions']} basis functions, {rec['seconds']:.0f} s"
            for k in ("scf_seconds", "gradient_seconds"):
                if k in rec:
                    line += f", {k.split('_')[0]} {rec[k]:.0f} s"
            line += ", " + ", ".join(f"{k} {v:.1f}" for k, v in rec.items() if k.endswith("_gb"))
            if "alpha_iso_A3" in rec:
                line += f"; alpha {rec['alpha_iso_A3']:.3f} A^3"
            if "dipole_debye" in rec:
                line += f"; dipole {rec['dipole_debye']:.3f} D"
            if "nlc_grid_error_kcal" in rec:
                line += (f"; O-O {rec['oo_distance_A']:.2f} A, interaction {rec['interaction_kcal']:+.4f} kcal/mol, "
                         f"VV10 grid error {rec['nlc_grid_error_kcal']:+.5f}")
        print(line, flush=True)
    E = {k: v.get("energy_hartree") for k, v in info["results"].items() if v.get("ok")}
    if E.get("dimer_far") is not None and E.get("monomer") is not None:
        info["dimer_far_interaction_kcal"] = (E["dimer_far"] - 2 * E["monomer"]) * HARTREE_KCAL
        print(f"  the monomers' interaction at 10 A: {info['dimer_far_interaction_kcal']:+.5f} kcal/mol", flush=True)
    with open(path, "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"written {path}", flush=True)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dryrun")
    d.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    d.add_argument("--xc", default="wb97m_v")
    d.add_argument("--basis", default="def2-tzvppd")
    d.add_argument("--auxbasis", default="def2-universal-jkfit")
    d.add_argument("--direct", action="store_true", help="direct SCF instead of density fitting")
    d.add_argument("--grid", type=int, default=3)
    d.add_argument("--nlc_level", type=int, default=1, help="VV10's grid level (PySCF 2.15's default: 3)")
    d.add_argument("--conv_tol", type=float, default=1e-9)
    d.add_argument("--sizes", default="16,32,64")
    d.add_argument("--only", default=None, help="comma-separated calculation names")
    d.add_argument("--clusters", default=CLUSTERS)
    d.add_argument("--pairs", default=PAIRS)
    d.add_argument("--pair_size", type=int, default=16, help="molecules a cluster of job 17's pair")
    d.add_argument("--pair_gap", type=float, default=12.0, help="A, one of job 17's gaps")
    d.add_argument("--max_memory", type=int, default=600000, help="MB for PySCF's host memory")
    d.add_argument("--out_dir", default=OUT_DIR)
    d.add_argument("--tag", default="")
    a = ap.parse_args()
    return run_dryrun(a)


if __name__ == "__main__":
    main()
