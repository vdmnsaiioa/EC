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


def scf(mol, a, field=None, dm0=None):
    """an RKS of the reference functional on mol, density fitted unless --direct, with a uniform field (au) added to the
    one-electron Hamiltonian, from the density dm0 if given; returns the converged object."""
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
    mf.kernel(dm0=dm0)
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


# ---------------------------------------------------------------- stage 1: the labels (v0.0.49) -------------------
# Before job 19 is registered, only the sets no test reads: what every arm trains on, and what our model is matched on.
# The test set (job 18's test clusters to 32 molecules, their polarisability, job 17's pairs, the far probes' test
# split and trimers) is labelled after the registration.
PROBES = "data/e4/probes_mbpol.npz"
LABEL_DIR = "results/e4_job19/labels"
DIMER_OO = (6.0, 8.0, 10.0, 12.0, 15.0, 20.0)          # A, the O-O distance of the matching dimers
VDW = {"O": 1.52, "H": 1.20}                            # A, Bondi: the electrostatic-potential points' shells
ESP_SCALES = (1.4, 1.6, 1.8, 2.0)
ESP_DENSITY = 5.0                                       # points per A^2


TEST19_SIZES = (6, 16, 32)                             # job 18's test clusters labelled (64: 1.3 TB of tensors)
TEST19_POL = {6: 16, 16: 16, 32: 8}                    # how many of each size get their polarisability
PAIR19_FROM = {8: 7.0, 16: 9.0}                        # job 17's pairs labelled from this gap (A); 16 + 16 from 9
TEST_SETS = ("test_small", "test_medium", "test_large")


def test_items(which, d, pairs=PAIRS, probes=PROBES):
    """job 19's test set, after the registration (notes/e4-job19-preregistration.md), split by the memory a calculation
    needs on the CPU (PySCF's dense density fitting):
      test_small   (<= 8 molecules, a few GB) job 18's test clusters of 6 (E, mu, alpha1); job 17's single clusters of 8
                   (E, mu); the far probes' test split: each probe, its core, the probe molecule with each core
                   molecule; the far trimers and their pairs (E)
      test_medium  (16 molecules, ~31 GB) the test clusters of 16 (E, mu, alpha1); job 17's single clusters of 16
                   (E, mu) and its 8 + 8 pairs (E)
      test_large   (32 molecules, ~240 GB) the test clusters of 32 (E, mu; alpha1 for the first 8); job 17's 16 + 16
                   pairs from 9 A (E)
    Keys: test/<k> (k into the clusters file's test arrays), pairA/<n>/<p>, pairB/<n>/<p> (B at its first gap: an
    energy does not depend on where the cluster is), pair/<n>/<p>/<g>, tprobe/<i>, tcore/<core id>, tpair/<i>/<j>,
    trimer/<t>, trimerpair/<t>/<ij>."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import e4_job17 as J17
    T = unragged(np.asarray(d["test_positions"]), np.asarray(d["test_offsets"]))
    size = np.asarray(d["test_size"], int)
    out = {s: [] for s in TEST_SETS}
    for n in TEST19_SIZES:
        idx = np.flatnonzero(size == n)
        tier = {6: "test_small", 16: "test_medium", 32: "test_large"}[n]
        out[tier] += [(f"test/{k}", T[k], ("E", "mu", "alpha1") if r < TEST19_POL[n] else ("E", "mu"))
                      for r, k in enumerate(idx)]
    Tp = J17.load_truth(pairs)
    gaps = np.asarray(Tp["gaps"], float)
    for n in sorted(Tp["clusters"]):
        c = Tp["clusters"][n]
        one = {8: "test_small", 16: "test_medium"}[n]
        two = {8: "test_medium", 16: "test_large"}[n]
        for p in range(len(c["A"])):
            out[one] += [(f"pairA/{n}/{p}", c["A"][p], ("E", "mu")), (f"pairB/{n}/{p}", c["B"][p, 0], ("E", "mu"))]
            out[two] += [(f"pair/{n}/{p}/{g}", np.concatenate([c["A"][p], c["B"][p, g]]), ("E",))
                         for g in range(len(gaps)) if gaps[g] >= PAIR19_FROM[n] - 1e-9]
    q = np.load(probes, allow_pickle=False)
    Pp = unragged(np.asarray(q["test_positions"]), np.asarray(q["test_offsets"]))
    ids = np.asarray(q["test_core_id"])
    seen = set()
    for i, pp in enumerate(Pp):
        out["test_small"].append((f"tprobe/{i}", pp, ("E",)))
        if int(ids[i]) not in seen:
            seen.add(int(ids[i]))
            out["test_small"].append((f"tcore/{int(ids[i])}", pp[:-3], ("E",)))
        out["test_small"] += [(f"tpair/{i}/{j}", np.concatenate([pp[3 * j:3 * j + 3], pp[-3:]]), ("E",))
                              for j in range(len(pp) // 3 - 1)]
    for t, tp in enumerate(np.asarray(q["trimer_positions"]) if "trimer_positions" in q.files else []):
        out["test_small"].append((f"trimer/{t}", tp, ("E",)))
        out["test_small"] += [(f"trimerpair/{t}/{i}{j}", np.concatenate([tp[3 * i:3 * i + 3], tp[3 * j:3 * j + 3]]),
                               ("E",)) for i, j in ((0, 1), (0, 2), (1, 2))]
    return out[which]


def label_items(which, clusters=CLUSTERS, probes=PROBES, pairs=PAIRS):
    """[(key, positions in A (O H H a molecule), what)] in a fixed order; what is a subset of E (energy), F (forces),
    mu (dipole), alpha (polarisability by finite fields).
      train  job 18's 2020 clusters of 1-6 molecules (training and validation): E, F, mu
      match  the monomer and a turned copy; two monomers at DIMER_OO, parallel and turned (E); the far probes'
             training split and its cores (E, F, mu)
      calibration  job 18's 60 calibration clusters' polarisability (E, mu, alpha1): for the arm calibrated on it
      test_small, test_medium, test_large  the test set (test_items), after the registration"""
    d = np.load(clusters, allow_pickle=False)
    P = unragged(np.asarray(d["train_positions"]), np.asarray(d["train_offsets"]))
    if which == "train":
        return [(f"train/{k}", p, ("E", "F", "mu")) for k, p in enumerate(P)]
    if which == "calibration":
        return [(f"calibration/{k}", P[k], ("E", "mu", "alpha1")) for k in np.asarray(d["calibration_index"], int)]
    if which.startswith("test_"):
        return test_items(which, d, pairs, probes)
    if which != "match":
        raise ValueError(f"no set {which!r}")
    mono = next(p for p in P if len(p) == 3)
    c = mono.mean(axis=0)
    th = 1.1                                            # a fixed turn about (1, 2, 3), so the copy is not parallel
    k = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    Rm = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    turned = (mono - c) @ Rm.T + c
    items = [("monomer", mono, ("E", "F", "mu")), ("monomer_turned", turned, ("E",))]
    for name, B in (("parallel", mono), ("turned", turned)):
        for r in DIMER_OO:
            shift = np.array([r, 0.0, 0.0]) + mono[0] - B[0]          # O-O along x
            items.append((f"dimer/{name}/{r:g}", np.concatenate([mono, B + shift]), ("E",)))
    q = np.load(probes, allow_pickle=False)
    Pp = unragged(np.asarray(q["train_positions"]), np.asarray(q["train_offsets"]))
    cores = {}
    for i, pp in enumerate(Pp):
        items.append((f"probe/{i}", pp, ("E", "F", "mu")))
        cores.setdefault(int(q["train_core_id"][i]), pp[:-3])
    items += [(f"core/{cid}", cp, ("E", "F", "mu")) for cid, cp in sorted(cores.items())]
    return items


def gradient(mf, a):
    """(the energy's gradient, hartree/bohr; whether it includes the grids' response).  The response is asked for and
    dropped only if the backend has none."""
    if a.grid_response:
        try:
            g = mf.nuc_grad_method()
            g.grid_response = True
            return host(g.kernel()), True
        except Exception:                               # noqa: BLE001 -- not available on this backend
            pass
    return host(mf.nuc_grad_method().kernel()), False


def label_one(pos, what, a):
    mol = molecule(pos, a.basis, a.max_memory)
    mf = scf(mol, a)
    out = {"energy": float(mf.e_tot)}
    if "mu" in what:
        out["dipole"] = dipole_au(mf)
    if "F" in what:
        G, out["grid_response"] = gradient(mf, a)
        out["forces"] = -G
    if "alpha" in what:
        out["alpha"] = polarisability(mol, a)
    if "alpha1" in what:                                # one-sided: three SCFs, each from the field-free density
        mu0, dm = dipole_au(mf), mf.make_rdm1()
        al = np.zeros((3, 3))
        for j in range(3):
            F = np.zeros(3)
            F[j] = FIELD
            al[:, j] = (dipole_au(scf(mol, a, F, dm0=dm)) - mu0) / FIELD
        out["alpha"], out["dipole"] = al, mu0
    return out


def mk_points(pos):
    """Merz-Kollman points (A): shells at 1.4-2.0 times each atom's van der Waals radius, Fibonacci-spaced, those
    inside another atom's shell of the same scale left out."""
    sym = np.tile(["O", "H", "H"], len(pos) // 3)
    out = []
    for s in ESP_SCALES:
        for i, (z, c) in enumerate(zip(sym, pos)):
            r = s * VDW[z]
            n = max(int(4 * np.pi * r * r * ESP_DENSITY), 8)
            j = np.arange(n) + 0.5
            phi, cz = np.pi * (1 + 5 ** 0.5) * j, 1 - 2 * j / n
            sp = np.stack([np.sqrt(1 - cz ** 2) * np.cos(phi), np.sqrt(1 - cz ** 2) * np.sin(phi), cz], 1) * r + c
            keep = np.ones(n, bool)
            for k, (zk, ck) in enumerate(zip(sym, pos)):
                if k != i:
                    keep &= np.linalg.norm(sp - ck, axis=1) >= s * VDW[zk] - 1e-9
            out.append(sp[keep])
    return np.concatenate(out)


def vv10_atomic(mol, dm, xc, level=4, nodes=48, u0=0.5):
    """VV10's own dispersion, atom by atom (exact for the functional at long range).  VV10's local polarisability is
    n / (omega_0^2 + u^2), omega_0^2 = C |grad n / n|^4 + 4 pi n / 3 (Vydrov and Van Voorhis 2010), so an atom's
    alpha_a(iu) is its integral over the atom's Becke cell, and two atoms' C6 = (3/pi) int alpha_a alpha_b du.  Returns
    (u nodes, their weights for int_0^inf du, alpha (natm, nodes) au, C6 between atoms (natm, natm) au)."""
    from pyscf.dft import gen_grid, libxc, numint
    (b, C), _ = libxc.nlc_coeff(xc)[0]
    g = gen_grid.Grids(mol)
    g.level = level
    tab = g.gen_atomic_grids(mol, g.atom_grid, g.radi_method, g.level, g.prune)
    coords, weights = gen_grid.get_partition(mol, tab, g.radii_adjust, g.atomic_radii, g.becke_scheme, concat=False)
    t, w = np.polynomial.legendre.leggauss(nodes)
    t, w = (t + 1) / 2, w / 2
    u, wu = u0 * t / (1 - t), u0 * w / (1 - t) ** 2
    A = np.zeros((mol.natm, nodes))
    for i, (c, wt) in enumerate(zip(coords, weights)):
        rho = numint.eval_rho(mol, numint.eval_ao(mol, c, deriv=1), dm, xctype="GGA")
        n = rho[0]
        ok = n > 1e-12
        w0sq = C * (np.sum(rho[1:4, ok] ** 2, axis=0) / n[ok] ** 2) ** 2 + 4 * np.pi * n[ok] / 3
        A[i] = ((wt[ok] * n[ok])[:, None] / (w0sq[:, None] + u[None, :] ** 2)).sum(axis=0)
    C6 = 3 / np.pi * np.einsum("k,ak,bk->ab", wu, A, A)
    return u, wu, A, C6


def monomer_properties(pos, a):
    """the monomer at the reference, everything our model's pins are fitted to (PySCF on the CPU: the electrostatic
    potential and VV10's integrals need the density on a grid): energy, dipole, second moments about the centre of mass,
    polarisability (finite fields), the electrostatic potential at Merz-Kollman points, VV10's atomic polarisabilities
    at imaginary frequencies and C6."""
    from pyscf import df, gto
    b = argparse.Namespace(**{**vars(a), "backend": "cpu"})
    mol = molecule(pos, a.basis, a.max_memory)
    mf = scf(mol, b)
    dm = np.asarray(mf.make_rdm1())
    m = mol.atom_mass_list()
    R = mol.atom_coords()                                   # bohr
    com = (m[:, None] * R).sum(0) / m.sum()
    with mol.with_common_orig(com):
        rr = mol.intor_symmetric("int1e_rr", comp=9).reshape(3, 3, mol.nao, mol.nao)
    Z = mol.atom_charges()
    second = -np.einsum("xyij,ji->xy", rr, dm) + np.einsum("a,ax,ay->xy", Z, R - com, R - com)
    pts = mk_points(pos)
    pb = pts / BOHR
    v_el = -np.einsum("ijp,ij->p", df.incore.aux_e2(mol, gto.fakemol_for_charges(pb)), dm)
    v_nuc = (Z[None, :] / np.linalg.norm(pb[:, None, :] - R[None, :, :], axis=-1)).sum(1)
    out = {"positions": np.asarray(pos, float), "energy_cpu": float(mf.e_tot), "dipole": dipole_au(mf),
           "second_moments": second, "com_bohr": com, "alpha": polarisability(mol, b),
           "esp_points": pts, "esp": v_el + v_nuc}
    from pyscf.dft import libxc
    if libxc.is_nlc(a.xc):                                  # VV10's own C6 (wB97M-V); a functional without VV10
        u, wu, A, C6 = vv10_atomic(mol, dm, a.xc)            # (revPBE0, Phase A) has none: its pins' C6 come from D3
        out.update({"vv10_u": u, "vv10_wu": wu, "vv10_alpha": A, "vv10_c6": C6, "vv10_c6_molecule": np.array(C6.sum())})
    else:
        out["vv10_c6"] = None
    return out


def run_label(a):
    """one set's labels, in chunks: <out_dir>/<set>/chunk_<k>.npz, each written when done, one already there skipped
    (a run that stops is finished by running it again).  A calculation that fails is recorded (NaN, its error) and the
    rest go on."""
    try:
        from pyscf import lib
        lib.num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    except Exception:                                   # noqa: BLE001
        pass
    items = label_items(a.set, a.clusters, a.probes, getattr(a, "pairs", PAIRS))
    out = os.path.join(a.out_dir, a.set)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    shard, n_shards = (int(x) for x in getattr(a, "shard", "0/1").split("/"))
    print(f"job 19 labels, {a.set}: {len(items)} structures; {a.xc}/{a.basis}, grid {a.grid}, VV10 grid {a.nlc_level}, "
          f"backend {a.backend}" + (f"; shard {shard} of {n_shards}" if n_shards > 1 else ""), flush=True)
    if a.set == "match" and shard == 0 and not os.path.exists(os.path.join(out, "monomer.npz")):
        mp = monomer_properties(items[0][1], a)
        np.savez(os.path.join(out, "monomer.npz"), **{k: v for k, v in mp.items() if v is not None})  # no VV10: none
        al = np.trace(mp["alpha"]) / 3 * AU_TO_A3
        c6 = (f"VV10 C6 {float(mp['vv10_c6_molecule']):.2f} au" if mp.get("vv10_c6") is not None else
              "no VV10 in the functional")
        print(f"  the monomer (CPU): dipole {np.linalg.norm(mp['dipole']) * 2.541746473:.4f} D, alpha {al:.4f} A^3, "
              f"{len(mp['esp'])} potential points, {c6}  [{time.time() - t0:.0f} s]", flush=True)
    first = next((x for x in items if "F" in x[2] and len(x[1]) >= 6), None)
    if first is not None and shard == 0 and not any(f.startswith("chunk_") for f in os.listdir(out)):
        # the grids' response, measured once on the first cluster for the record, used only with --grid_response:
        # at grid 3 it moves the forces by about 5e-6 hartree/bohr, forty times below a learned model's force error
        mf = scf(molecule(first[1], a.basis, a.max_memory), a)
        g0 = host(mf.nuc_grad_method().kernel())
        want, a.grid_response = a.grid_response, True
        g1, on = gradient(mf, a)
        diff = float(np.abs(g1 - g0).max())
        a.grid_response = want and on and diff > 0.0
        print(f"  the grids' response ({first[0]}): " + (f"moves the forces by up to {diff:.2e} hartree/bohr"
              if on and diff > 0 else "not available on this backend")
              + ("; used" if a.grid_response else "; not used"), flush=True)
    chunks = [items[i:i + a.chunk] for i in range(0, len(items), a.chunk)]
    manifest = {"set": a.set, "chunk": a.chunk, "keys": [k for k, _, _ in items],
                "what": [list(w) for _, _, w in items]}
    mpath = os.path.join(out, "manifest.json")
    if os.path.exists(mpath):
        with open(mpath) as fh:
            old = json.load(fh)
        if old != manifest:
            raise SystemExit(f"{out} holds labels of a different list or chunk size ({old.get('chunk')} a chunk, "
                             f"{len(old.get('keys', []))} structures): move it aside, or run with "
                             f"--chunk {old.get('chunk')}")
    else:
        with open(mpath + f".{os.getpid()}", "w") as fh:
            json.dump(manifest, fh)
        os.replace(mpath + f".{os.getpid()}", mpath)
    failed = 0
    for ci, chunk in enumerate(chunks):
        path = os.path.join(out, f"chunk_{ci:04d}.npz")
        if ci % n_shards != shard or os.path.exists(path):
            continue
        rec = {"keys": [], "energy": [], "dipole": [], "alpha": [], "forces": [], "offsets": [0], "grid_response": [],
               "error": [], "seconds": []}
        for key, pos, what in chunk:
            t1 = time.time()
            try:
                r = label_one(pos, what, a)
                err = ""
            except Exception as e:                      # noqa: BLE001 -- recorded, the rest go on
                r, err = {}, f"{type(e).__name__}: {str(e)[:300]}"
                failed += 1
                print(f"  {key}: FAILED {err}", flush=True)
            rec["keys"].append(key)
            rec["energy"].append(r.get("energy", np.nan))
            rec["dipole"].append(r.get("dipole", np.full(3, np.nan)))
            rec["alpha"].append(r.get("alpha", np.full((3, 3), np.nan)))
            f = r.get("forces", np.full((len(pos), 3), np.nan) if "F" in what else np.zeros((0, 3)))
            rec["forces"].append(np.asarray(f, float))
            rec["offsets"].append(rec["offsets"][-1] + len(f))
            rec["grid_response"].append(bool(r.get("grid_response", False)))
            rec["error"].append(err)
            rec["seconds"].append(time.time() - t1)
        arrays = {k: np.asarray(v) for k, v in rec.items() if k != "forces"}
        arrays["forces"] = np.concatenate(rec["forces"]) if rec["forces"] else np.zeros((0, 3))
        np.savez(path + ".tmp.npz", **arrays)
        os.replace(path + ".tmp.npz", path)
        print(f"  chunk {ci + 1} of {len(chunks)} ({chunk[0][0]} ...): {np.mean(rec['seconds']):.1f} s a structure  "
              f"[{time.time() - t0:.0f} s]", flush=True)
    summary = label_summary(a.set, a.out_dir, a.clusters)
    print(("  (every shard's chunks so far)\n" if n_shards > 1 else "") + summary, flush=True)
    mine = sum(len(c) for ci, c in enumerate(chunks) if ci % n_shards == shard)
    print(f"done: {mine} structures" + (f" (shard {shard} of {n_shards})" if n_shards > 1 else "")
          + f", {failed} failed in this run  [{time.time() - t0:.0f} s]", flush=True)


def load_labels(which, out_dir=LABEL_DIR):
    """{key: {"energy", "dipole", "alpha", "forces", "grid_response", "error"}} from a set's chunks."""
    out = {}
    folder = os.path.join(out_dir, which)
    for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if not (f.startswith("chunk_") and f.endswith(".npz")) or f.endswith(".tmp.npz"):
            continue
        d = np.load(os.path.join(folder, f), allow_pickle=False)
        off = np.asarray(d["offsets"])
        for i, key in enumerate(d["keys"]):
            out[str(key)] = {"energy": float(d["energy"][i]), "dipole": np.asarray(d["dipole"][i]),
                             "alpha": np.asarray(d["alpha"][i]), "forces": np.asarray(d["forces"][off[i]:off[i + 1]]),
                             "grid_response": bool(d["grid_response"][i]), "error": str(d["error"][i])}
    return out


def label_summary(which, out_dir=LABEL_DIR, clusters=CLUSTERS):
    """a short check of a set's labels: how many, how many failed, and for the training clusters the interaction per
    molecule by size against MB-pol's (job 18's labels), both relative to their own monomer."""
    L = load_labels(which, out_dir)
    bad = [k for k, v in L.items() if not np.isfinite(v["energy"])]
    lines = [f"  {which}: {len(L)} labelled, {len(bad)} failed" + (f" ({', '.join(bad[:5])} ...)" if bad else "")]
    gr = [v["grid_response"] for v in L.values() if len(v["forces"])]
    if gr:
        lines.append(f"  forces with the grids' response: {sum(gr)} of {len(gr)}")
    if which == "train" and L:
        d = np.load(clusters, allow_pickle=False)
        P = unragged(np.asarray(d["train_positions"]), np.asarray(d["train_offsets"]))
        n = np.array([len(p) // 3 for p in P])
        E = np.array([L.get(f"train/{k}", {"energy": np.nan})["energy"] for k in range(len(P))])
        Em = np.asarray(d["train_energy"], float)
        mono = np.flatnonzero((n == 1) & np.isfinite(E))
        if len(mono):
            e1, m1 = np.median(E[mono]), np.median(Em[n == 1])
            lines.append(f"  monomers: {len(mono)}, energy spread {np.ptp(E[mono]) * HARTREE_KCAL:.2e} kcal/mol "
                         "(the grid's turn dependence)")
            for size in sorted(set(n[n > 1].tolist())):
                s = (n == size) & np.isfinite(E)
                if s.any():
                    ed = (E[s] - size * e1) / size * HARTREE_KCAL
                    em = (Em[s] - size * m1) / size * HARTREE_KCAL
                    rd = np.sqrt(np.mean((ed - em) ** 2))
                    lines.append(f"  {size} molecules ({int(s.sum())}): interaction per molecule {ed.mean():+.3f} "
                                 f"kcal/mol (MB-pol {em.mean():+.3f}), rms difference {rd:.3f}")
    if which in ("match", "calibration"):
        al = [v["alpha"] for k, v in L.items() if k.startswith("calibration/") and np.all(np.isfinite(v["alpha"]))]
        if al:
            lines.append(f"  calibration clusters: {len(al)} polarisabilities, mean isotropic "
                         f"{np.mean([np.trace(x) / 3 for x in al]) * AU_TO_A3:.3f} A^3 a cluster")
        mono = L.get("monomer", {}).get("energy")
        if mono is not None:
            for name in ("parallel", "turned"):
                ds = [(r, L.get(f"dimer/{name}/{r:g}", {}).get("energy")) for r in DIMER_OO]
                ref = mono + (L.get("monomer_turned", {}).get("energy", mono) if name == "turned" else mono)
                lines.append(f"  two monomers, {name}: " + ", ".join(
                    f"{r:g} A {(e - ref) * HARTREE_KCAL:+.4f}" for r, e in ds if e is not None) + " kcal/mol")
    return "\n".join(lines)


# ---------------------------------------------------------------- stage 1: the pins and the files (v0.0.50) ----------
EV_PER_HARTREE = 27.211386245988
EV_ANG_PER_HARTREE_BOHR = EV_PER_HARTREE / BOHR
MBPOL_SITES = (0.0, 0.5777, 0.4267)                    # MB-pol at E4's rigid geometry: q_O, q_H, gamma (water.py)
DATA = "data/e4"


def site_model(P_bohr, qO, qH, g):
    """the rigid TTM-type site model: charges on O, H, H and the M-site at r_O + g/2 (r_H1 + r_H2 - 2 r_O); (sites
    (4, 3) bohr, charges (4,))."""
    rM = P_bohr[0] + 0.5 * g * (P_bohr[1] + P_bohr[2] - 2 * P_bohr[0])
    return np.array([P_bohr[0], P_bohr[1], P_bohr[2], rM]), np.array([qO, qH, qH, -qO - 2 * qH])


def quadrupole(sites, q, com):
    """Buckingham's traceless quadrupole of point charges about com (au)."""
    S = np.einsum("i,ia,ib->ab", q, sites - com, sites - com)
    return 1.5 * S - 0.5 * np.trace(S) * np.eye(3)


def fit_pins(mono):
    """our model's pins from the reference's monomer (monomer_properties' record):
      charges  MB-pol's form (TTM: none on O, q_H on each H, -2 q_H on the M-site), the dipole exact, gamma (the
               M-site's place) minimising the electrostatic potential's rms error at the Merz-Kollman points.  Freeing
               q_O lowers that error from 6.3 to 5.9 % with +0.9 e on O and -2.1 e on the M-site, and matching the
               quadrupole exactly needs +1.2 e and -2.4 e: neither is kept (E4 job 19, 2 Dec);
      dispersion  VV10's atomic polarisabilities at imaginary frequencies (O, and the two H's averaged), the table the
               harness interpolates onto its own grid (sseft.water.table_dispersion_pins).
    Returns {site_q (4,), site_gamma, disp_u, disp_alpha_O, disp_alpha_H} and a record of the fit."""
    from scipy.optimize import minimize_scalar
    P = np.asarray(mono["positions"], float) / BOHR
    mu = np.asarray(mono["dipole"], float)
    L = np.linalg.norm(P[1] + P[2] - 2 * P[0])
    X, V = np.asarray(mono["esp_points"], float) / BOHR, np.asarray(mono["esp"], float)
    qH_of = lambda g: np.linalg.norm(mu) / ((1 - g) * L)              # the dipole (q_O = 0) is q_H (1 - g) L

    def esp(qO, qH, g):
        R, q = site_model(P, qO, qH, g)
        return (q[None, :] / np.linalg.norm(X[:, None] - R[None], axis=-1)).sum(1)
    res = minimize_scalar(lambda g: np.mean((esp(0.0, qH_of(g), g) - V) ** 2), bounds=(0.05, 0.9), method="bounded",
                          options={"xatol": 1e-8})
    g = float(res.x)
    qH = float(qH_of(g))
    com = np.asarray(mono["com_bohr"], float)
    S = np.asarray(mono["second_moments"], float)
    Q_ref = 1.5 * S - 0.5 * np.trace(S) * np.eye(3)
    ez = (P[1] + P[2] - 2 * P[0]) / L
    ex = P[1] - P[0] - ((P[1] - P[0]) @ ez) * ez
    ex /= np.linalg.norm(ex)
    Rf = np.stack([ex, np.cross(ez, ex), ez])                         # the molecule's frame: x in plane, z bisector
    rec = {"reference": {"dipole_au": float(np.linalg.norm(mu)),
                         "quadrupole_frame_au": np.diag(Rf @ Q_ref @ Rf.T).tolist(),
                         "esp_rms_kcal_per_e": float(np.sqrt(np.mean(V ** 2)) * HARTREE_KCAL), "esp_points": len(V)}}
    for name, (qO, qh, gg) in (("fit", (0.0, qH, g)), ("mbpol", MBPOL_SITES)):
        R, q = site_model(P, qO, qh, gg)
        e = esp(qO, qh, gg) - V
        rec[name] = {"q_O": qO, "q_H": qh, "q_M": -qO - 2 * qh, "gamma": gg,
                     "dipole_au": float(np.linalg.norm((q[:, None] * R).sum(0))),
                     "quadrupole_frame_au": np.diag(Rf @ quadrupole(R, q, com) @ Rf.T).tolist(),
                     "esp_rms_kcal_per_e": float(np.sqrt(np.mean(e ** 2)) * HARTREE_KCAL),
                     "esp_rel_rms": float(np.sqrt(np.mean(e ** 2)) / np.sqrt(np.mean(V ** 2)))}
    pins = {"site_q": np.array([0.0, qH, qH, -2 * qH]), "site_gamma": np.array(g)}
    if "vv10_alpha" not in mono:              # a functional without VV10 (revPBE0, Phase A): the C6 come from D3
        rec["dispersion"] = None
        return pins, rec
    A = np.asarray(mono["vv10_alpha"], float)
    C6 = np.asarray(mono["vv10_c6"], float)
    rec["dispersion"] = {"c6_OO_au": float(C6[0, 0]), "c6_OH_au": float(C6[0, 1]), "c6_HH_au": float(C6[1, 1]),
                         "c6_molecule_au": float(C6.sum()),
                         "h_asymmetry": float(np.abs(A[1] - A[2]).max() / A[1].max())}
    pins.update({"disp_u": np.asarray(mono["vv10_u"], float), "disp_alpha_O": A[0],
                 "disp_alpha_H": 0.5 * (A[1] + A[2])})
    return pins, rec


def _write_xyz(path, frames):
    """open frames for MACE (e4_job17p.write_xyz's format): [(positions A, energy eV, forces eV/A, dipole e A,
    tags)]."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        for pos, E, F, mu, tags in frames:
            head = (f'Properties=species:S:1:pos:R:3:REF_forces:R:3 REF_dipole="{mu[0]:.10f} {mu[1]:.10f} {mu[2]:.10f}"'
                    f' pbc="F F F" REF_energy={E:.12f}' + "".join(f" {k}={v}" for k, v in tags.items()))
            fh.write(f"{len(pos)}\n{head}\n")
            for s_, (x, y, z), f in zip(np.tile(["O", "H", "H"], len(pos) // 3), pos, F):
                fh.write(f"{s_} {x:.10f} {y:.10f} {z:.10f} {f[0]:.10f} {f[1]:.10f} {f[2]:.10f}\n")
    os.replace(tmp, path)


def run_assemble(a):
    """the labels into the files the training code reads, every energy relative to the reference's own monomer:
      <data>/job19_clusters.npz  job 18's format: the training clusters' energy, forces and dipole; the test clusters'
                                 positions (their labels after the registration); the pins
      <data>/probes_wb97mv.npz   the probes' format: the training split labelled, the test split and trimers not yet
      <data>/job19_{train,valid}.extxyz   for MACE: the training clusters and probes (with each core once), the
                                 validation clusters; energy, forces, dipole (REF_dipole, e A)
      results/e4_job19/pins.json  the fit's record
    With --tag T (Phase A, A1: --tag a1) the same, to <data>/T_clusters.npz, <data>/T_probes.npz,
    <data>/T_{train,valid}.extxyz and results/e4_T/pins.json, never over an existing file; without it, as above."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import e4_job17 as J17
    t0 = time.time()
    tag = getattr(a, "tag", "") or ""
    out_c, out_p, xyz_t, xyz_v = (os.path.join(a.data, f) for f in (
        (f"{tag}_clusters.npz", f"{tag}_probes.npz", f"{tag}_train.extxyz", f"{tag}_valid.extxyz") if tag else
        ("job19_clusters.npz", "probes_wb97mv.npz", "job19_train.extxyz", "job19_valid.extxyz")))
    record = os.path.join(os.path.dirname(os.path.dirname(a.record)), f"e4_{tag}", "pins.json") if tag else a.record
    pins_only = bool(getattr(a, "pins_only", False))
    if pins_only and not tag:
        raise SystemExit("--pins_only needs --tag (job 19's record is never rewritten)")
    old = None
    if tag:
        there = [f for f in ((record,) if pins_only else (out_c, out_p, xyz_t, xyz_v)) if os.path.exists(f)]
        if not pins_only and os.path.exists(record):
            old = json.load(open(record))
            if not old.get("pins_only"):                    # only a pins-only record of this tag is completed
                there.append(record)
        if there:
            raise SystemExit(f"--tag {tag}: {', '.join(there)} already exist(s); nothing is overwritten")
    Lm = load_labels("match", a.labels)
    E1 = Lm["monomer"]["energy"]
    mono = np.load(os.path.join(a.labels, "match", "monomer.npz"), allow_pickle=False)
    pins, rec = fit_pins(mono)
    rec["monomer_energy_hartree"] = E1
    if tag:
        al = np.asarray(mono["alpha"], float) * AU_TO_A3
        rec["polarisability"] = {"alpha_A3": al.tolist(), "alpha_iso_A3": float(np.trace(al) / 3)}
    if pins_only:                                           # Phase A's WP4: the pins from the match set alone
        rec.update(pins_only=True, xc=a.xc, basis=a.basis, seconds=time.time() - t0)
        os.makedirs(os.path.dirname(record), exist_ok=True)
        with open(record, "w") as fh:
            json.dump(rec, fh, indent=1)
        print(f"pins ({tag}, the match set's monomer): q_H {rec['fit']['q_H']:.4f} e, gamma {rec['fit']['gamma']:.4f}, "
              f"potential rms error {100 * rec['fit']['esp_rel_rms']:.1f} %; written {record}", flush=True)
        return rec
    if old is not None:                                     # the full run must reproduce the pins-only fit exactly
        same = all(json.loads(json.dumps(rec[k])) == old.get(k) for k in ("fit", "mbpol", "reference",
                                                                           "monomer_energy_hartree", "polarisability"))
        if not same:
            raise SystemExit(f"STOP: {record}'s pins (--pins_only) are not identical to this run's fit; nothing is "
                             "overwritten (report it)")
        rec = {**old, **rec, "pins_only": False}            # the pins-only record completed, its additions kept
    Lt = load_labels("train", a.labels)
    d = np.load(a.clusters, allow_pickle=False)
    meta18 = json.loads(str(d["meta"]))
    P = unragged(np.asarray(d["train_positions"]), np.asarray(d["train_offsets"]))
    n = np.array([len(p) // 3 for p in P])
    get = lambda L, key: L[key] if key in L else None
    miss = [k for k in range(len(P)) if get(Lt, f"train/{k}") is None or not np.isfinite(Lt[f"train/{k}"]["energy"])]
    if miss:
        raise SystemExit(f"{len(miss)} training clusters have no label (train/{miss[0]} ...): finish the labels first")
    E = np.array([Lt[f"train/{k}"]["energy"] for k in range(len(P))]) - n * E1
    F = [Lt[f"train/{k}"]["forces"] for k in range(len(P))]
    MU = np.array([Lt[f"train/{k}"]["dipole"] for k in range(len(P))]) * BOHR          # e A
    nan = lambda *shape: np.full(shape, np.nan)
    arrays = {k: np.asarray(d[k]) for k in ("train_positions", "train_offsets", "train_valid", "train_kind",
                                            "train_source", "calibration_index", "test_positions", "test_offsets",
                                            "test_size", "test_source")}
    ncal, nte = len(arrays["calibration_index"]), len(arrays["test_size"])
    # the calibration clusters' whole polarisability, once labelled (label --set calibration): R in A^3; their M (the
    # induced dipole at zero field) is not defined for the reference, so the calibrated arm matches R alone
    Lc = load_labels("calibration", a.labels)
    calR = nan(ncal, 3, 3)
    if Lc:
        got = [Lc.get(f"calibration/{k}") for k in arrays["calibration_index"]]
        if any(g is None or not np.all(np.isfinite(g["alpha"])) for g in got):
            raise SystemExit("the calibration labels are incomplete: finish them, or move them aside")
        calR = np.array([g["alpha"] for g in got]) * AU_TO_A3
    arrays.update(train_energy=E, train_forces=np.concatenate(F), train_dipole=MU,
                  calibration_M=nan(ncal, 3), calibration_R=calR, test_energy=nan(nte),
                  test_pair_sum=nan(nte), **{f"test_{t}": nan(nte) for t in J17.TERMS}, **pins)
    digest = J17.arrays_hash({k: v for k, v in arrays.items() if k.endswith(("positions", "energy"))})
    meta = {**meta18, "hash": digest, "truth": f"{a.xc}/{a.basis} " + (f"(E4 {tag})" if tag else "(E4 job 19, stage 1)"),
            "job18_hash": meta18["hash"],
            "energies": "relative to the reference's monomer",
            "calibration": "the whole polarisability R alone (M undefined)" if Lc else "not labelled",
            "test": "positions only, labelled after the registration"}
    os.makedirs(a.data, exist_ok=True)
    np.savez(out_c + ".tmp.npz", meta=np.array(json.dumps(meta)), **arrays)
    os.replace(out_c + ".tmp.npz", out_c)
    # the probes
    q = np.load(a.probes, allow_pickle=False)
    pm = {k: np.asarray(q[k]) for k in q.files}
    off = np.asarray(q["train_offsets"], int)
    ids = np.asarray(q["train_core_id"])
    Ep, Ec, Fp, Fc = [], [], [], []
    for i in range(len(off) - 1):
        lab, core = get(Lm, f"probe/{i}"), get(Lm, f"core/{int(ids[i])}")
        if lab is None or core is None:
            raise SystemExit(f"probe/{i} or its core has no label: finish the labels first")
        m_ = (off[i + 1] - off[i]) // 3
        Ep.append(lab["energy"] - m_ * E1)
        Ec.append(core["energy"] - (m_ - 1) * E1)
        Fp.append(lab["forces"])
        Fc.append(core["forces"])
    pm.update(train_energy=np.array(Ep), train_E_core=np.array(Ec), train_forces=np.concatenate(Fp),
              train_F_core=np.concatenate(Fc), test_energy=nan(len(pm["test_energy"])),
              test_E_core=nan(len(pm["test_E_core"])), test_forces=nan(*pm["test_forces"].shape),
              test_F_core=nan(*pm["test_F_core"].shape), test_pair_energy=nan(len(pm["test_pair_energy"])), **pins)
    for k in ("trimer_pairs", "trimer_three_body"):
        if k in pm:
            pm[k] = nan(*pm[k].shape)
    pmeta = json.loads(str(q["meta"]))
    pm["meta"] = np.array(json.dumps({**pmeta, "truth": meta["truth"], "mbpol_meta_hash": pmeta.get("hash"),
                                      "energies": "relative to the reference's monomer",
                                      "test": "positions only, labelled after the registration"}))
    np.savez(out_p + ".tmp.npz", **pm)
    os.replace(out_p + ".tmp.npz", out_p)
    # MACE's files: energies in eV relative to the monomer (E0s zero, as for jobs 17P and 18)
    valid = np.asarray(d["train_valid"], bool)
    kinds = np.asarray(d["train_kind"]).astype(str)
    fr = lambda k: (P[k], E[k] * EV_PER_HARTREE, F[k] * EV_ANG_PER_HARTREE_BOHR, MU[k], {"n_mol": int(n[k]),
                                                                                        "kind": kinds[k]})
    train_frames = [fr(k) for k in range(len(P)) if not valid[k]]
    seen = set()
    for i in range(len(off) - 1):
        pos = np.asarray(q["train_positions"][off[i]:off[i + 1]], float)
        lab = Lm[f"probe/{i}"]
        train_frames.append((pos, Ep[i] * EV_PER_HARTREE, lab["forces"] * EV_ANG_PER_HARTREE_BOHR,
                             lab["dipole"] * BOHR, {"n_mol": len(pos) // 3, "kind": "probe"}))
        if int(ids[i]) not in seen:
            seen.add(int(ids[i]))
            core = Lm[f"core/{int(ids[i])}"]
            train_frames.append((pos[:-3], Ec[i] * EV_PER_HARTREE, core["forces"] * EV_ANG_PER_HARTREE_BOHR,
                                 core["dipole"] * BOHR, {"n_mol": len(pos) // 3 - 1, "kind": "probe_core"}))
    _write_xyz(xyz_t, train_frames)
    _write_xyz(xyz_v, [fr(k) for k in range(len(P)) if valid[k]])
    rec.update(clusters=out_c, clusters_hash=digest, probes=out_p, train_frames=len(train_frames),
               valid_frames=int(valid.sum()), seconds=time.time() - t0)
    os.makedirs(os.path.dirname(record), exist_ok=True)
    with open(record, "w") as fh:
        json.dump(rec, fh, indent=1)
    f, m_ = rec["fit"], rec["mbpol"]
    r = rec["reference"]
    print(f"job 19 assembled  [{time.time() - t0:.0f} s]\n"
          f"  charges (fit, MB-pol's): q_H {f['q_H']:.4f} / {m_['q_H']:.4f} e, gamma {f['gamma']:.4f} / "
          f"{m_['gamma']:.4f}; "
          f"dipole {f['dipole_au']:.4f} / {m_['dipole_au']:.4f} au (reference {r['dipole_au']:.4f})\n"
          f"  quadrupole xx yy zz (reference, fit, MB-pol's): {np.round(r['quadrupole_frame_au'], 3)}, "
          f"{np.round(f['quadrupole_frame_au'], 3)}, {np.round(m_['quadrupole_frame_au'], 3)} au\n"
          f"  potential at {r['esp_points']} points: rms error {100 * f['esp_rel_rms']:.1f} % (MB-pol's charges "
          f"{100 * m_['esp_rel_rms']:.1f} %)\n"
          + (f"  VV10 C6 (au): O-O {rec['dispersion']['c6_OO_au']:.3f}, O-H {rec['dispersion']['c6_OH_au']:.3f}, "
             f"H-H {rec['dispersion']['c6_HH_au']:.3f}, the molecule {rec['dispersion']['c6_molecule_au']:.3f}\n"
             if rec["dispersion"] else "  no VV10 in the functional: the dispersion pins come from D3\n") +
          f"  {out_c} (hash {digest}): {len(P)} clusters ({int(valid.sum())} validation), {nte} test positions\n"
          f"  {out_p}: {len(Ep)} training probes on {len(seen)} cores\n"
          f"  MACE: {len(train_frames)} training frames, {int(valid.sum())} validation frames\n"
          f"  written {record}", flush=True)


# ---------------------------------------------------------------- the test set's files and the readings (v0.0.50) --
PAIRS19 = "data/e4/job17_wb97mv.npz"                   # job 17's pairs, the reference's labels, job 17's format
TEST_TRUTH = "data/e4/job19_test_truth.npz"            # the test clusters, probes and trimers, the reference's labels
RESP19 = "data/e4/job19_response.npz"                  # the response set (job 17P's format): monomer, test clusters
RESP19_XYZ = "data/e4/job19_response.extxyz"
HARNESS_DIR = "results/e4_job19_harness"               # our runs on the pairs (e4_job17.py harness) and the response
MACE_READ = "results/e4_job19_mace/read/*.npz"         # baselines/mace/job19_read.py
OURS = {"ours": ("results/e4_job19", "M_16C2pm_us_d20"), "calibrated": ("results/e4_job19c", "M_16C2pm_us_d20"),
        "dagger": ("results/e4_job19", "M_16pm_us_d20"), "learned": ("results/e4_job19", "M_1w100"),
        "E0": ("results/e4_job19", "M_inf")}
LEARNED = ("maceles", "lesdip", "polarmace", "polarmace1", "polar-1-m", "polar-1-m_ft", "learned")
T1_FROM = 9.0                                          # A: the registered gaps (9-30)
MACE_T0 = "results/e4_job19_mace/t0/*.npz"             # baselines/mace/job19_read.py --t0
T0_GAP = 1000.0                                        # A: K19.0a, job 17's pairs moved apart (job 17Q's construction)
T0_SEP, T0_ROT = 1e-3, 1e-6                            # kcal/mol: K19.0a's band (pooled rms), K19.0b's (spread)
TERMS19 = ("E_coul", "E_disp", "E_disp8", "E_A", "E_G", "E_bf", "E_bf_near", "E_field")   # sseft.model's terms, in
# its aux (v0.0.51: E_bf_near, the range-separated response's near part taken off, E4 job 20)
KCAL = HARTREE_KCAL


def rotated_monomers(pos, n=8, seed=19):
    """K19.0b's structures: the monomer turned about its centroid into n random orientations, the same for every arm."""
    rng = np.random.default_rng(seed)
    pos = np.asarray(pos, float)
    c = pos.mean(axis=0)
    out = []
    for _ in range(n):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q * np.sign(np.diag(r))[None, :]
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        out.append((pos - c) @ q.T + c)
    return out


def t0_frames(pairs=None, gap=T0_GAP):
    """{n: (A (P, 3n, 3), B moved to `gap` along its pair's direction (P, 3n, 3))}: job 17's pairs as job 17Q moved
    them (baselines/mace/separability.py's frames)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "baselines", "mace"))
    from separability import frames
    return {n: (A, Bs[:, -1]) for n, (A, Bs, _, _) in frames(pairs or PAIRS19, [gap]).items()}


def t0_ours(params, rung, pin, F, mono):
    """K19.0 for one of our runs: ({n: the interaction of each pair at T0_GAP (P,)}, the lone molecule's whole energy
    in each orientation (8,)), kcal/mol."""
    import jax
    from sseft import model as M, structure as S, train as T_
    inter = {}
    for n, (A, B) in F.items():
        EA = T_.predict_energies(params, rung, pin(A), chunk=4)
        EB = T_.predict_energies(params, rung, pin(B), chunk=4)
        EAB = T_.predict_energies(params, rung, pin([np.concatenate([x, y]) for x, y in zip(A, B)]), chunk=4)
        inter[n] = (EAB - EA - EB) * KCAL
    whole = jax.jit(lambda b: M.whole_energy(params, rung, b))
    rot = [float(whole({k: v[0] for k, v in S.pad_batch([st], n_freq=rung.K).items()}))
           for st in pin(rotated_monomers(mono))]
    return inter, np.array(rot) * KCAL


def decompose_terms(params, rung, structs):
    """[{term: hartree}]: each structure's interaction energy split into the model's terms (TERMS19 there), each the
    whole structure's less every molecule's alone, as energy_single takes the total; "e0" the rest (E_0, the atoms'
    references cancelling); and, for a rung with a mutual response, "E_bf_first": the response at first order
    (bf_mutual 0, the same parameters), so that E_bf - E_bf_first is the induced dipoles' mutual (cooperative) part."""
    import jax
    import jax.numpy as jnp
    from dataclasses import replace
    from sseft import model as M, structure as S

    def split(rg, b):
        E_all, aux = M._total_energy(params, rg, b, b["mask"], subtract_atoms=False)

        def one(fm):
            E, ax = M._total_energy(params, rg, b, fm, subtract_atoms=False)
            return E, {k: ax[k] for k in TERMS19 if k in ax}
        E_f, ax_f = jax.vmap(one)(b["frag_mask"])
        valid = jnp.any(b["frag_mask"], axis=1)
        out = {"total": E_all - jnp.sum(jnp.where(valid, E_f, 0.0))}
        for k in TERMS19:
            if k in aux:
                out[k] = aux[k] - jnp.sum(jnp.where(valid, ax_f[k], 0.0))
        if "pin_eself" in b:
            out["E_self"] = jnp.sum(b["pin_eself"] * b["mask"])
            out["total"] = out["total"] + out["E_self"]
        return out
    f = jax.jit(lambda b: split(rung, b))
    g = jax.jit(lambda b: split(replace(rung, bf_mutual=0), b)) if rung.bf_mutual != 0 else None
    res = []
    for st in structs:
        b = {k: v[0] for k, v in S.pad_batch([st], n_freq=rung.K).items()}
        o = {k: float(v) for k, v in f(b).items()}
        o["e0"] = o["total"] - sum(o[k] for k in o if k != "total")
        if g is not None:
            o["E_bf_first"] = float(g(b)["E_bf"])
        res.append(o)
    return res


NEAR_RADII = (6.0, 12.0)                               # A, O-O: E_0's field term's reach (r_cut), E_0's own (2 r_cut)


def near_far(params, rung, structs, radii=NEAR_RADII):
    """[{key: (n_mol,)}] for each structure: each molecule's first-order response energy (the read-out with bf_mutual 0:
    the sum of its atoms' eps_bf, hartree) with every other molecule's sources ("all"), with only those whose O lies
    within R of its own O ("near<R>"), and alone ("alone"); and its coordination (other O within 3.3 A).  The response
    of a molecule reads only the other fragments' sources, so masking the far ones' charges isolates what the far field
    adds to it: all - near<R> is the near-far cross term and the far field's own part."""
    import jax
    from dataclasses import replace
    from sseft import model as M, structure as S
    first = replace(rung, bf_mutual=0)
    f = jax.jit(lambda b: M._total_energy(params, first, b, b["mask"], subtract_atoms=False)[1]["eps_bf"])
    out = []
    for st in structs:
        b = {k: v[0] for k, v in S.pad_batch([st], n_freq=rung.K).items()}
        fm = np.asarray(b["frag_mask"], bool)                           # (F, N)
        vfm = np.asarray(b["vs_frag_mask"], bool)                       # (F, V)
        Z = np.asarray(b["numbers"])
        real = [k for k in range(fm.shape[0]) if fm[k].any()]
        O = np.array([np.asarray(b["positions"])[np.flatnonzero(fm[k] & (Z == 8))[0]] for k in real]) * BOHR
        D = np.linalg.norm(O[:, None] - O[None], axis=-1)
        qa, qv = np.asarray(b["pin_q_site"]), np.asarray(b["vs_q"])

        def eps_with(keep):                                             # keep: (n_mol,) bool, the sources kept
            kf = np.zeros(fm.shape[0], bool)
            kf[real] = keep
            e = np.asarray(f({**b, "pin_q_site": qa * (kf @ fm), "vs_q": qv * (kf @ vfm)}))
            return np.array([e[fm[k]].sum() for k in real])
        allv = eps_with(np.ones(len(real), bool))
        rec = {"all": allv, "coordination": (D < 3.3).sum(axis=1) - 1,
               "alone": np.array([eps_with(np.arange(len(real)) == m)[m] for m in range(len(real))])}
        for R in radii:
            rec[f"near{R:g}"] = np.array([eps_with(D[m] <= R)[m] for m in range(len(real))])
        out.append(rec)
    return out


def run_diagnose(a):
    """the over-binding's two checks (notes/e4-job19-results, section 7), one of our runs, CPU: (1) its test clusters,
    molecule by molecule: the first-order response with every source, with only the sources within 6 and 12 A, alone
    (near_far; a run with a response); (2) its training clusters by term (decompose_terms): the range of the response
    E_0 learned to cancel (the dagger's run: E_0 without one to cancel).  Writes <out_dir>/diag__<run tag>.json."""
    import e4_job17 as J17
    t0 = time.time()
    params, rung, pin, C, name, seed = _load_ours(a)
    d = np.load(a.clusters18, allow_pickle=False)
    T = unragged(np.asarray(d["test_positions"]), np.asarray(d["test_offsets"]))
    size = np.asarray(d["test_size"], int)
    idx = np.flatnonzero(np.isin(size, TEST19_SIZES))
    nf = near_far(params, rung, pin([T[k] for k in idx])) if rung.band_fields >= 0 else []
    print(f"  near and far: {len(nf)} test clusters  [{time.time() - t0:.0f} s]", flush=True)
    c = np.load(a.clusters, allow_pickle=False)
    P = unragged(np.asarray(c["train_positions"]), np.asarray(c["train_offsets"]))
    tr = decompose_terms(params, rung, pin(P))
    print(f"  {len(P)} training clusters by term  [{time.time() - t0:.0f} s]", flush=True)
    out = {"run": a.run, "rung": name, "seed": seed, "radii": list(NEAR_RADII), "test_index": idx.tolist(),
           "test_size": size[idx].tolist(), "near_far": [{k: np.asarray(v).tolist() for k, v in r.items()} for r in nf],
           "train_size": [len(p) // 3 for p in P], "train_valid": np.asarray(c["train_valid"]).tolist(),
           "train_terms": tr, "units": "hartree", "seconds": time.time() - t0}
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, "diag__" + J17.harness_tag(a.run) + ".json")
    with open(path, "w") as fh:
        json.dump(out, fh)
    print(f"{a.run}: {name} seed {seed}: written {path}  [{out['seconds']:.0f} s]", flush=True)


def run_read_diag(a):
    """the over-binding's checks, read (NumPy): per molecule, kcal/mol.  (1) the training clusters' response and E_0's
    cancellation of it (against the dagger's E_0) by size, beside the test clusters'; (2) the test clusters' first-order
    response split into the near (6, 12 A) and far sources, and by coordination."""
    import glob
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import e4_job17 as J17
    paths = [p for p in sorted(glob.glob(os.path.join(a.harness_dir, "diag__*.json"))) if "M_16pm_us_d20" not in p]
    if not paths:
        raise SystemExit(f"no diag__*.json in {a.harness_dir}: run e4_job19.py diagnose first")
    for p in paths:
        r = json.load(open(p))
        dp = os.path.join(a.harness_dir, f"diag__e4_job19__M_16pm_us_d20__seed{r['seed']}.json")
        dag = json.load(open(dp)) if os.path.exists(dp) else {}
        print(f"\n{os.path.basename(p)}: {r['rung']} seed {r['seed']}")
        n = np.array(r["train_size"])
        resp = np.array([t.get("E_bf", 0.0) for t in r["train_terms"]]) * KCAL / n
        sr = np.array([t["e0"] + t.get("E_field", 0.0) for t in r["train_terms"]]) * KCAL / n
        print("  (1) the training clusters' response per molecule, mean (sd) [most negative]: " + ", ".join(
            f"{m}: {resp[n == m].mean():+.3f} ({resp[n == m].std():.3f}) [{resp[n == m].min():+.3f}]"
            for m in sorted(set(n.tolist())) if m > 1))
        if dag and len(dag.get("train_terms", [])) == len(n):
            srd = np.array([t["e0"] + t.get("E_field", 0.0) for t in dag["train_terms"]]) * KCAL / n
            share = [f"{m}: {(srd - sr)[n == m].mean() / resp[n == m].mean():.3f}" for m in sorted(set(n.tolist()))
                     if m > 1]
            print("      the share of the response cancelled by E_0's extra short range over the dagger's: "
                  + ", ".join(share))
        ts = np.array(r["test_size"])
        nf = r["near_far"]
        print("  (2) the test clusters, first-order response per molecule (the interaction: less each alone):")
        for m in TEST19_SIZES:
            sel = [i for i in range(len(ts)) if ts[i] == m]
            get = lambda key: np.concatenate([np.array(nf[i][key]) - np.array(nf[i]["alone"]) for i in sel]) * KCAL
            allv = get("all")
            cells = [f"all {allv.mean():+.3f} (sd {allv.std():.3f})"]
            for R in r["radii"]:
                near = get(f"near{R:g}")
                cells.append(f"within {R:g} A {near.mean():+.3f}, beyond {(allv - near).mean():+.3f}")
            print(f"      {m:2d}: " + "; ".join(cells))
        allm = np.concatenate([(np.array(x["all"]) - np.array(x["alone"])) * KCAL for x in nf])
        co = np.concatenate([np.array(x["coordination"]) for x in nf])
        print("      by coordination (every test molecule): " + ", ".join(
            f"{c}: {allm[co == c].mean():+.3f} ({int((co == c).sum())})" for c in sorted(set(co.tolist()))))


def _load_ours(a):
    """(params, rung, pin, C, name, seed) of one of our runs (scripts/e4_job17p.py's load_run), the reference's pins."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import e4_job17 as J17
    import e4_job17p as J17P
    J17.no_gpu_autotune()
    from sseft import water as W
    params, rung, C, name, seed = J17P.load_run(a.run, a.clusters)
    pin = lambda P: W.pin_rigid_site_model([W.water_structure(p, pinned_q=False) for p in P], C["site_q"],
                                           C["site_gamma"], int(rung.K), float(rung.omega0),
                                           dispersion=C.get("dispersion"))
    return params, rung, pin, C, name, seed


def run_t0(a):
    """K19.0 for one of our runs: job 17's pairs at T0_GAP and the lone molecule in 8 orientations, written to
    <out_dir>/t0__<run tag>.json."""
    import e4_job17 as J17
    t0 = time.time()
    params, rung, pin, C, name, seed = _load_ours(a)
    inter, rot = t0_ours(params, rung, pin, t0_frames(a.pairs, a.gap), np.load(a.truth)["monomer_positions"])
    allv = np.concatenate(list(inter.values()))
    out = {"run": a.run, "rung": name, "seed": seed, "gap": a.gap, "interaction": {str(n): v.tolist() for n, v in
                                                                                   inter.items()},
           "sep_rms": float(np.sqrt(np.mean(allv ** 2))), "rotation_energies": rot.tolist(),
           "rot_spread": float(np.ptp(rot)), "seconds": time.time() - t0}
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, "t0__" + J17.harness_tag(a.run) + ".json")
    with open(path, "w") as fh:
        json.dump(out, fh)
    print(f"{a.run}: {name} seed {seed}: at {a.gap:g} A the pairs' interaction rms {out['sep_rms']:.2e} kcal/mol; "
          f"the lone molecule's energy over 8 orientations spreads {out['rot_spread']:.2e}  [{out['seconds']:.0f} s; "
          f"{path}]", flush=True)


def run_decompose(a):
    """the test clusters' interaction energy of one of our runs, term by term (decompose_terms), written to
    <out_dir>/decomp__<run tag>.json: what grows with the cluster (exploratory, notes/e4-job19-results)."""
    import e4_job17 as J17
    t0 = time.time()
    params, rung, pin, C, name, seed = _load_ours(a)
    d = np.load(a.clusters18, allow_pickle=False)
    T = unragged(np.asarray(d["test_positions"]), np.asarray(d["test_offsets"]))
    size = np.asarray(d["test_size"], int)
    idx = np.flatnonzero(np.isin(size, TEST19_SIZES))
    terms = decompose_terms(params, rung, pin([T[k] for k in idx]))
    out = {"run": a.run, "rung": name, "seed": seed, "test_index": idx.tolist(), "test_size": size[idx].tolist(),
           "terms": terms, "units": "hartree", "seconds": time.time() - t0}
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, "decomp__" + J17.harness_tag(a.run) + ".json")
    with open(path, "w") as fh:
        json.dump(out, fh)
    print(f"{a.run}: {name} seed {seed}: {len(idx)} test clusters decomposed  [{out['seconds']:.0f} s; {path}]",
          flush=True)




def run_assemble_test(a):
    """the test labels (after the registration) into the readings' files; energies relative to the reference's monomer
    (hartree), dipoles in e A, polarisabilities in A^3:
      <data>/job17_wb97mv.npz       job 17's pairs in job 17's truth format (e4_job17.load_truth): E_A, E_B, E_AB, the
                                    16 + 16 pairs below 9 A NaN (not labelled); the single clusters' dipoles (mu_A,
                                    mu_B); the decomposition (int_<term>) NaN, the reference has none
      <data>/job19_test_truth.npz   job 18's test clusters of 6, 16, 32 (test_index into job 18's test arrays):
                                    interaction, dipole, polarisability (NaN where not labelled); the far probes' test
                                    split and the far trimers as labelled (probe_keys, probe_n, probe_energy); the
                                    monomer
      <data>/job19_response.npz, .extxyz   the response set (job 17P's format): the monomer and the test clusters with
                                    a polarisability, for e4_job17p.py harness and baselines/mace/job19_read.py
    Prints counts only: the values are the readings' (read)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import e4_job17 as J17
    import e4_job17p as J17P
    t0 = time.time()
    Lm = load_labels("match", a.labels)
    E1 = Lm["monomer"]["energy"]
    L, order = {}, {}
    for s in TEST_SETS:
        items = label_items(s, a.clusters, a.probes, a.pairs)
        got = load_labels(s, a.labels)
        miss = [k for k, _, _ in items if k not in got or got[k]["error"] or not np.isfinite(got[k]["energy"])]
        if miss:
            raise SystemExit(f"{s}: {len(miss)} structures without a label ({miss[0]} ...): finish the labels first")
        for k, pos, _ in items:
            L[k] = {**got[k], "n": len(pos) // 3}
        order[s] = [k for k, _, _ in items]
    rel = lambda k: L[k]["energy"] - L[k]["n"] * E1
    os.makedirs(a.data, exist_ok=True)
    # 1. job 17's pairs
    d = np.load(a.pairs, allow_pickle=False)
    meta17 = json.loads(str(d["meta"]))
    sizes = [int(n) for n in meta17["sizes"]]
    arr, lines = {"gaps": np.asarray(d["gaps"], float)}, []
    for n in sizes:
        P, G = np.asarray(d[f"c{n}_B"]).shape[:2]
        for k in ("A", "B", "R", "u", "src"):
            arr[f"c{n}_{k}"] = np.asarray(d[f"c{n}_{k}"])
        EAB = np.array([[rel(f"pair/{n}/{p}/{g}") if f"pair/{n}/{p}/{g}" in L else np.nan for g in range(G)]
                        for p in range(P)])
        arr.update({f"c{n}_E_A": np.array([rel(f"pairA/{n}/{p}") for p in range(P)]),
                    f"c{n}_E_B": np.array([rel(f"pairB/{n}/{p}") for p in range(P)]), f"c{n}_E_AB": EAB,
                    f"c{n}_mu_A": np.array([L[f"pairA/{n}/{p}"]["dipole"] for p in range(P)]) * BOHR,
                    f"c{n}_mu_B": np.array([L[f"pairB/{n}/{p}"]["dipole"] for p in range(P)]) * BOHR,
                    **{f"c{n}_int_{t}": np.full((P, G), np.nan) for t in J17.TERMS}})
        lines.append(f"{n} + {n}: {P} pairs at {int(np.all(np.isfinite(EAB), axis=0).sum())} of {G} gaps")
    meta = {"sizes": sizes, "hash": J17.arrays_hash(arr), "truth": f"{a.xc}/{a.basis} (E4 job 19)",
            "positions_from": a.pairs, "mbpol_hash": meta17.get("hash"),
            "energies": "hartree, relative to the reference's monomer", "unlabelled": "NaN (16 + 16 below 9 A)"}
    out_p = os.path.join(a.data, "job17_wb97mv.npz")
    np.savez(out_p + ".tmp.npz", meta=np.array(json.dumps(meta)), **arr)
    os.replace(out_p + ".tmp.npz", out_p)
    # 2. the test clusters, the probes and trimers, the monomer
    d18 = np.load(a.clusters, allow_pickle=False)
    T = unragged(np.asarray(d18["test_positions"]), np.asarray(d18["test_offsets"]))
    size = np.asarray(d18["test_size"], int)
    idx = np.flatnonzero(np.isin(size, TEST19_SIZES))
    t_mu = np.array([L[f"test/{k}"]["dipole"] for k in idx]) * BOHR
    t_al = np.array([L[f"test/{k}"]["alpha"] for k in idx]) * AU_TO_A3
    pk = [k for k in order["test_small"] if k.startswith(("tprobe/", "tcore/", "tpair/", "trimer/", "trimerpair/"))]
    mono = np.load(os.path.join(a.labels, "match", "monomer.npz"), allow_pickle=False)
    m_pos, m_mu, m_al = (np.asarray(mono["positions"], float), np.asarray(mono["dipole"]) * BOHR,
                         np.asarray(mono["alpha"]) * AU_TO_A3)
    tmeta = {"truth": meta["truth"], "energies": meta["energies"], "clusters": a.clusters, "pairs_hash": meta["hash"]}
    out_t = os.path.join(a.data, "job19_test_truth.npz")
    np.savez(out_t + ".tmp.npz", meta=np.array(json.dumps(tmeta)), test_index=idx, test_size=size[idx],
             test_energy=np.array([rel(f"test/{k}") for k in idx]), test_dipole=t_mu, test_alpha=t_al,
             probe_keys=np.array(pk), probe_n=np.array([L[k]["n"] for k in pk]),
             probe_energy=np.array([rel(k) for k in pk]), monomer_positions=m_pos, monomer_dipole=m_mu,
             monomer_alpha=m_al)
    os.replace(out_t + ".tmp.npz", out_t)
    # 3. the response set: the monomer, then the test clusters with a polarisability
    has = np.all(np.isfinite(t_al), axis=(1, 2))
    R = [("monomer", m_pos, m_mu, m_al)] + [("test", T[k], t_mu[i], t_al[i]) for i, k in enumerate(idx) if has[i]]
    out_r = os.path.join(a.data, "job19_response.npz")
    np.savez(out_r + ".tmp.npz", kind=np.array([r[0] for r in R]), size=np.array([len(r[1]) // 3 for r in R]),
             positions=np.concatenate([r[1] for r in R]), offsets=np.cumsum([0] + [len(r[1]) for r in R]),
             dipole=np.array([r[2] for r in R]), induced=np.full((len(R), 3), np.nan),
             response=np.array([r[3] for r in R]))
    os.replace(out_r + ".tmp.npz", out_r)
    J17P.write_xyz(os.path.join(a.data, "job19_response.extxyz"),
                   [(r[1], None, None, r[2], {"kind": r[0], "n_mol": len(r[1]) // 3}) for r in R])
    print(f"job 19's test files  [{time.time() - t0:.0f} s]\n"
          f"  {out_p} (hash {meta['hash']}): " + "; ".join(lines) + "\n"
          f"  {out_t}: {len(idx)} test clusters ("
          + ", ".join(f"{int((size[idx] == n).sum())} of {n}" for n in TEST19_SIZES)
          + f"), {int(has.sum())} with a polarisability; {len(pk)} probe and trimer structures\n"
          f"  {out_r} and .extxyz: the monomer and {int(has.sum())} clusters", flush=True)


def _rel(model, ref):
    model, ref = np.asarray(model, float).ravel(), np.asarray(ref, float).ravel()
    ok = np.isfinite(model) & np.isfinite(ref)
    if not ok.any():
        return float("nan")
    return float(np.sqrt(np.mean((model[ok] - ref[ok]) ** 2)) / np.sqrt(np.mean(ref[ok] ** 2)))


def _t1(inter, T, gaps):
    """{gap: relative rmse over both sizes' pairs} of {n: (P, G) kcal/mol} against the truth's."""
    out = {}
    for g, gap in enumerate(gaps):
        m, r = [], []
        for n, c in T["clusters"].items():
            if n in inter:
                ref = (c["E_AB"][:, g] - c["E_A"] - c["E_B"]) * HARTREE_KCAL
                m.append(np.asarray(inter[n])[:, g]); r.append(ref)
        out[float(gap)] = _rel(np.concatenate(m), np.concatenate(r)) if m else float("nan")
    return out


def load_arms(a, T, tt, R):
    """{arm: {seed: {"t1": {gap: rel}, "t8": {n: (rms, mean)}, "t2": {group: {...}}}}} from what is there."""
    import glob
    import re
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import e4_job17 as J17
    import e4_job17p as J17P
    gaps = np.asarray(T["gaps"], float)
    truth_R = {"kind": R["kind"], "size": R["size"], "response": R["response"], "dipole": R["dipole"]}
    ref_t = np.asarray(tt["test_energy"]) * HARTREE_KCAL
    tsz = np.asarray(tt["test_size"])

    def t8(model_kcal):
        e = (np.asarray(model_kcal) - ref_t) / tsz
        return {int(n): (float(np.sqrt(np.mean(e[tsz == n] ** 2))), float(np.mean(e[tsz == n])))
                for n in TEST19_SIZES if np.all(np.isfinite(e[tsz == n]))}
    arms, notes = {}, []
    for role, (d, rung) in OURS.items():
        for js in sorted(glob.glob(os.path.join(d, f"{rung}_seed*.json"))):
            m = re.search(r"_seed(\d+)\.json$", js)
            if m is None:           # <stem>.fit.json: train's resume checkpoint, not a run's readings
                continue
            seed = int(m.group(1))
            r = {}
            run = js[:-len(".json")]
            hp = os.path.join(a.harness_dir, J17.harness_tag(run) + ".json")
            if os.path.exists(hp):
                h = json.load(open(hp))
                if h["truth_hash"] != T["hash"]:
                    notes.append(f"{hp}: another truth (hash {h['truth_hash']}), not read")
                else:
                    r["t1"] = _t1({int(n): (np.array(c["E_AB"]) - np.array(c["E_A"])[:, None]
                                            - np.array(c["E_B"])[:, None]) * HARTREE_KCAL
                                   for n, c in h["clusters"].items()}, T, gaps)
            E = np.asarray(json.load(open(js))["readings"]["test_energy"], float)
            r["t8"] = t8(E[np.asarray(tt["test_index"])] * HARTREE_KCAL)
            rp = os.path.join(a.harness_dir, "response__" + J17.harness_tag(run) + ".json")
            if os.path.exists(rp):
                h = json.load(open(rp))
                r["t2"] = J17P.response_errors(np.array(h["response"]), np.array(h["dipole"]), truth_R)
            tp = os.path.join(a.harness_dir, "t0__" + J17.harness_tag(run) + ".json")
            if os.path.exists(tp):
                h = json.load(open(tp))
                r["t0"] = {"sep": h["sep_rms"], "rot": h["rot_spread"]}
            dp = os.path.join(a.harness_dir, "decomp__" + J17.harness_tag(run) + ".json")
            if os.path.exists(dp):
                h = json.load(open(dp))
                if h["test_index"] == np.asarray(tt["test_index"]).tolist():
                    r["decomp"] = h["terms"]
            arms.setdefault(role, {})[seed] = r
    for pattern in a.mace:
        for path in sorted(glob.glob(pattern)):
            z = np.load(path, allow_pickle=False)
            tag = str(z["tag"])
            m = re.match(r"^(.*)_job19_s(\d+)", tag)
            group, seed = (m.group(1), int(m.group(2))) if m else (tag, 0)
            kc = HARTREE_KCAL / EV_PER_HARTREE
            inter = {n: (z[f"n{n}_E_AB"] - z[f"n{n}_E_A"][:, None] - z[f"n{n}_E_B"][:, None]) * kc
                     for n, c in T["clusters"].items()
                     if f"n{n}_E_AB" in z.files and z[f"n{n}_E_AB"].shape == c["E_AB"].shape}
            r = {"t1": _t1(inter, T, gaps)}
            if np.array_equal(np.asarray(z["test_index"]), np.asarray(tt["test_index"])):
                r["t8"] = t8((z["test_E"] - z["test_E_alone"]) * kc)
            if "resp_alpha" in z.files and len(z["resp_alpha"]) == len(R["kind"]):
                al = np.asarray(z["resp_alpha"])
                r["t2"] = J17P.response_errors(al if str(z["kind"]) in ("PolarMACE",) else np.zeros_like(al),
                                               np.asarray(z["resp_dipole"]), truth_R)
            if (group, seed) in {(g, s) for g in arms for s in arms[g]}:
                notes.append(f"{path}: {group} seed {seed} again, this one kept")
            arms.setdefault(group, {})[seed] = r
    for pattern in getattr(a, "mace_t0", None) or []:
        for path in sorted(glob.glob(pattern)):
            z = np.load(path, allow_pickle=False)
            tag = str(z["tag"])
            m = re.match(r"^(.*)_job19_s(\d+)", tag)
            group, seed = (m.group(1), int(m.group(2))) if m else (tag, 0)
            allv = np.concatenate([np.asarray(z[k]) for k in z.files if k.endswith("_inter")])
            arms.setdefault(group, {}).setdefault(seed, {})["t0"] = {"sep": float(np.sqrt(np.mean(allv ** 2))),
                                                                     "rot": float(np.ptp(z["rot_E"]))}
    return arms, notes


def _mean(by, f):
    v = [f(r) for r in by.values()]
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


def run_read(a):
    """the registered readings K19.1-K19.6 (T0's K19.0 from its own runs) and T1, T2, T8 for every arm there."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import e4_job17 as J17
    import e4_job17p as J17P
    T = J17.load_truth(a.pairs19)
    tt = np.load(a.truth, allow_pickle=False)
    R = J17P.load_response(a.resp)
    arms, notes = load_arms(a, T, tt, R)
    groups = list(J17P.response_errors(R["response"], R["dipole"], R).keys())     # monomer1, test6, test16, test32
    fmt = lambda v, f=".3f": format(v, f) if v is not None else "-"
    gaps = [float(g) for g in T["gaps"]]
    far = [g for g in gaps if g >= T1_FROM - 1e-9]
    out = {"arms": {k: {str(s): v for s, v in by.items()} for k, by in arms.items()}, "notes": notes}
    print(f"E4 job 19, read against {T['meta'].get('truth')} (pairs hash {T['hash']}); arms: "
          + ", ".join(f"{k} ({len(v)})" for k, v in arms.items()))
    for n in notes:
        print("  note:", n)
    # T1
    ref = {g: np.sqrt(np.nanmean(np.concatenate([((c["E_AB"][:, i] - c["E_A"] - c["E_B"]) * HARTREE_KCAL) ** 2
                                                 for c in T["clusters"].values()]))) for i, g in enumerate(gaps)}
    print("\nT1, job 17's pairs: relative rmse of the interaction by gap (A), seed mean [seeds]")
    print("  the reference's rms (kcal/mol): " + ", ".join(f"{g:g} {ref[g]:.4f}" for g in gaps))
    for k, by in arms.items():
        if any("t1" in r for r in by.values()):
            cells = [f"{g:g} {fmt(_mean(by, lambda r: r.get('t1', {}).get(g)))}" for g in gaps]
            print(f"  {k:14s} " + ", ".join(cells) + f"  [{len(by)}]")
    # T8
    te, ts = np.asarray(tt["test_energy"]), np.asarray(tt["test_size"])
    print("\nT8, the test clusters: error per molecule rms (mean), kcal/mol, seed mean; the reference's interaction "
          "per molecule " + ", ".join(f"{n} {np.mean(te[ts == n]) / n * HARTREE_KCAL:+.3f}" for n in TEST19_SIZES))
    for k, by in arms.items():
        cells = []
        for n in TEST19_SIZES:
            rm = _mean(by, lambda r: r.get("t8", {}).get(n, (None, None))[0])
            mn = _mean(by, lambda r: r.get("t8", {}).get(n, (None, None))[1])
            cells.append(f"{n} {rm:.4f} ({mn:+.4f})" if rm is not None else f"{n} -")
        print(f"  {k:14s} " + ", ".join(cells))
    # T2
    print("\nT2, the polarisability: relative rms error of the isotropic polarisability by group, seed mean "
          "(per molecule, model / reference, A^3)")
    for k, by in arms.items():
        if any("t2" in r for r in by.values()):
            cells = []
            for gname in groups:
                e = _mean(by, lambda r: (r.get("t2", {}).get(gname) or {}).get("alpha_rel_rms"))
                am = _mean(by, lambda r: (r.get("t2", {}).get(gname) or {}).get("alpha_model"))
                at = _mean(by, lambda r: (r.get("t2", {}).get(gname) or {}).get("alpha_truth"))
                cells.append(f"{gname} {e:.3f} ({am:.3f}/{at:.3f})" if e is not None and am is not None
                             else f"{gname} -")
            print(f"  {k:14s} " + ", ".join(cells))
    # the registered readings
    K = {}
    t1 = lambda k, s=None: ({g: arms[k][s]["t1"].get(g) for g in far} if s is not None else
                            {g: _mean(arms[k], lambda r: r.get("t1", {}).get(g)) for g in far})
    have = lambda k: k in arms and all("t1" in r for r in arms[k].values())
    if have("ours") and len(arms["ours"]) >= 2:
        worst = max(max(v for v in t1("ours", s).values()) for s in arms["ours"])
        K["K19.1"] = ("holds" if worst <= 0.10 else "fails",
                      f"worst {worst:.3f} over both seeds, gaps {far[0]:g}-{far[-1]:g}")
    if have("dagger"):
        low = min(t1("dagger").values())
        K["K19.2"] = ("holds" if low >= 0.15 else "fails", f"lowest {low:.3f}")
    learned = [k for k in LEARNED if have(k)]
    if have("ours") and learned:
        best = {g: min(t1(k)[g] for k in learned) for g in far}
        o = t1("ours")
        ok = all(o[g] < best[g] for g in far)
        miss = [k for k in LEARNED if k not in learned]
        K["K19.3"] = ("holds" if ok else "fails",
                      "ours " + ", ".join(f"{o[g]:.3f}" for g in far) + " against the best learned "
                      + ", ".join(f"{best[g]:.3f}" for g in far)
                      + (f"; not yet read: {', '.join(miss)} (provisional)" if miss else ""))
    inf = lambda v: np.inf if v is None else v                              # an unread group never passes
    t2w = lambda r: max(inf((r.get("t2", {}).get(gn) or {}).get("alpha_rel_rms")) for gn in groups)
    if "ours" in arms and all("t2" in r for r in arms["ours"].values()) and len(arms["ours"]) >= 2:
        worst = max(t2w(r) for r in arms["ours"].values())
        K["K19.4"] = ("holds" if worst <= 0.10 else "fails", f"worst {worst:.3f} over groups and seeds")
    pm = [k for k in ("polarmace", "polarmace1") if have(k)]
    if pm:
        better = min(pm, key=lambda k: np.mean(list(t1(k).values())))
        if all("t2" in r for r in arms[better].values()):
            e = max(inf(_mean(arms[better], lambda r: (r["t2"].get(gn) or {}).get("alpha_rel_rms")))
                    for gn in groups)
            K["K19.5"] = ("holds" if e <= 0.10 else "fails", f"{better}, worst group {e:.3f}"
                          + ("" if len(pm) == 2 else " (one PolarMACE read: provisional)"))
    if have("calibrated") and all("t2" in r for r in arms["calibrated"].values()):
        w1 = max(t1("calibrated").values())
        w2 = max(inf(_mean(arms["calibrated"], lambda r: (r["t2"].get(gn) or {}).get("alpha_rel_rms")))
                 for gn in groups)
        K["K19.6"] = ("holds" if max(w1, w2) <= 0.10 else "fails", f"T1 worst {w1:.3f}, T2 worst {w2:.3f}")
    # T0
    if any("t0" in r for by in arms.values() for r in by.values()):
        print(f"\nT0, label-free: job 17's pairs at {T0_GAP:g} A, the interaction's rms (band {T0_SEP:g}); a lone "
              f"molecule in 8 orientations, its energy's spread (band {T0_ROT:g}); kcal/mol, seed by seed")
        for k, by in arms.items():
            if any("t0" in r for r in by.values()):
                print(f"  {k:14s} " + "; ".join(f"s{s} {r['t0']['sep']:.1e} / {r['t0']['rot']:.1e}"
                                               for s, r in sorted(by.items()) if "t0" in r))
        sep = {k: all(r["t0"]["sep"] <= T0_SEP for r in by.values() if "t0" in r)
               for k, by in arms.items() if any("t0" in r for r in by.values())}
        rot = {k: all(r["t0"]["rot"] <= T0_ROT for r in by.values() if "t0" in r)
               for k, by in arms.items() if any("t0" in r for r in by.values())}
        K["K19.0a"] = ("read", "holds for " + (", ".join(k for k, v in sep.items() if v) or "none") + "; fails for "
                       + (", ".join(k for k, v in sep.items() if not v) or "none"))
        K["K19.0b"] = ("read", "holds for " + (", ".join(k for k, v in rot.items() if v) or "none") + "; fails for "
                       + (", ".join(k for k, v in rot.items() if not v) or "none"))
    # the decomposition (exploratory)
    if any("decomp" in r for by in arms.values() for r in by.values()):
        print("\nThe test clusters' interaction by term, per molecule (kcal/mol), seed mean: total (its error), E_0, "
              "Coulomb, dispersion, the response (its mutual part), E_0's field term")
        ref = np.asarray(tt["test_energy"]) * KCAL
        for k, by in arms.items():
            ds = [r["decomp"] for r in by.values() if "decomp" in r]
            if not ds:
                continue
            for n in TEST19_SIZES:
                sel = np.flatnonzero(ts == n)
                pm = lambda key: float(np.mean([np.mean([d[i].get(key, 0.0) for i in sel]) for d in ds])) * KCAL / n
                err = float(np.mean([np.mean([d[i]["total"] * KCAL - ref[i] for i in sel]) for d in ds])) / n
                disp = pm("E_disp") + pm("E_disp8")
                mut = (pm("E_bf") - pm("E_bf_first")) if any("E_bf_first" in d[0] for d in ds) else 0.0
                print(f"  {k:12s} {n:3d}: total {pm('total'):+.3f} ({err:+.3f}), E_0 {pm('e0'):+.3f}, Coulomb "
                      f"{pm('E_coul'):+.3f}, dispersion {disp:+.3f}, response {pm('E_bf'):+.3f} (mutual {mut:+.3f}), "
                      f"field {pm('E_field'):+.3f}")
    print("\nThe registered readings")
    for k in ("K19.0a", "K19.0b"):
        print(f"  {k}: " + (K[k][1] if k in K else "pending (T0 not read)"))
    for k in ("K19.1", "K19.2", "K19.3", "K19.4", "K19.5", "K19.6"):
        print(f"  {k}: " + (f"{K[k][0]}: {K[k][1]}" if k in K else "pending (its arms are not all read)"))
    out["K"] = K
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1, default=float)
        print(f"\nwritten {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, max_memory):
        p.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
        p.add_argument("--xc", default="wb97m_v")
        p.add_argument("--basis", default="def2-tzvppd")
        p.add_argument("--auxbasis", default="def2-universal-jkfit")
        p.add_argument("--direct", action="store_true", help="direct SCF instead of density fitting")
        p.add_argument("--grid", type=int, default=3)
        p.add_argument("--nlc_level", type=int, default=1, help="VV10's grid level (PySCF 2.15's default: 3)")
        p.add_argument("--conv_tol", type=float, default=1e-9)
        p.add_argument("--clusters", default=CLUSTERS)
        p.add_argument("--max_memory", type=int, default=max_memory, help="MB for PySCF's host memory")
    d = sub.add_parser("dryrun")
    common(d, 600000)
    d.add_argument("--sizes", default="16,32,64")
    d.add_argument("--only", default=None, help="comma-separated calculation names")
    d.add_argument("--pairs", default=PAIRS)
    d.add_argument("--pair_size", type=int, default=16, help="molecules a cluster of job 17's pair")
    d.add_argument("--pair_gap", type=float, default=12.0, help="A, one of job 17's gaps")
    d.add_argument("--out_dir", default=OUT_DIR)
    d.add_argument("--tag", default="")
    lb = sub.add_parser("label", help="stage 1: the training or matching set's labels")
    common(lb, 60000)
    lb.add_argument("--set", choices=("train", "match", "calibration") + TEST_SETS, required=True)
    lb.add_argument("--probes", default=PROBES)
    lb.add_argument("--pairs", default=PAIRS)
    lb.add_argument("--chunk", type=int, default=40)
    lb.add_argument("--shard", default="0/1", help="i/n: this process takes chunks i, i + n, ...; shards share one "
                                                      "folder and any sharding resumes any other")
    lb.add_argument("--grid_response", action="store_true",
                    help="forces with the grids' response (measured once either way; off by default: 1 Dec)")
    lb.add_argument("--out_dir", default=LABEL_DIR)
    asm = sub.add_parser("assemble", help="the pins and the training files from the labels (NumPy, SciPy)")
    asm.add_argument("--labels", default=LABEL_DIR)
    asm.add_argument("--clusters", default=CLUSTERS)
    asm.add_argument("--probes", default=PROBES)
    asm.add_argument("--data", default=DATA)
    asm.add_argument("--record", default=os.path.join(OUT_DIR, "pins.json"))
    asm.add_argument("--xc", default="wb97m_v")
    asm.add_argument("--basis", default="def2-tzvppd")
    asm.add_argument("--tag", default="", help="Phase A (a1): <data>/<tag>_*.npz/extxyz and results/e4_<tag>/pins.json, "
                                              "never over an existing file; without it job 19's names")
    asm.add_argument("--pins_only", action="store_true", help="with --tag: the pins from the match set alone, written "
                                                              "to results/e4_<tag>/pins.json (Phase A's WP4)")
    at = sub.add_parser("assemble-test", help="the test labels into the readings' files (NumPy), counts only")
    at.add_argument("--labels", default=LABEL_DIR)
    at.add_argument("--clusters", default=CLUSTERS)
    at.add_argument("--probes", default=PROBES)
    at.add_argument("--pairs", default=PAIRS)
    at.add_argument("--data", default=DATA)
    at.add_argument("--xc", default="wb97m_v")
    at.add_argument("--basis", default="def2-tzvppd")
    rd = sub.add_parser("read", help="the readings (NumPy)")
    rd.add_argument("--pairs19", default=PAIRS19)
    rd.add_argument("--truth", default=TEST_TRUTH)
    rd.add_argument("--resp", default=RESP19)
    rd.add_argument("--harness_dir", default=HARNESS_DIR)
    rd.add_argument("--mace", nargs="*", default=[MACE_READ], help="globs of baselines/mace/job19_read.py's files")
    rd.add_argument("--mace_t0", nargs="*", default=[MACE_T0], help="globs of job19_read.py --t0's files")
    rd.add_argument("--out", default=os.path.join(OUT_DIR, "readings.json"))
    rdg = sub.add_parser("read-diag", help="the over-binding's checks, read (NumPy)")
    rdg.add_argument("--harness_dir", default=HARNESS_DIR)
    for nm, hp_ in (("t0", "K19.0 for one of our runs (JAX)"), ("decompose", "the test clusters by term (JAX)"),
                    ("diagnose", "the over-binding's checks for one of our runs (JAX)")):
        x = sub.add_parser(nm, help=hp_)
        x.add_argument("--run", required=True, help="results/<dir>/<rung>_seed<s> (its .json and .params.pkl)")
        x.add_argument("--clusters", default=os.path.join(DATA, "job19_clusters.npz"), help="the pins (job 19's)")
        x.add_argument("--clusters18", default=CLUSTERS, help="the test clusters' positions (job 18's)")
        x.add_argument("--pairs", default=PAIRS19)
        x.add_argument("--truth", default=TEST_TRUTH, help="the monomer's positions")
        x.add_argument("--gap", type=float, default=T0_GAP)
        x.add_argument("--out_dir", default=HARNESS_DIR)
    a = ap.parse_args()
    return {"dryrun": run_dryrun, "label": run_label, "assemble": run_assemble, "assemble-test": run_assemble_test,
            "read": run_read, "t0": run_t0, "decompose": run_decompose, "diagnose": run_diagnose,
            "read-diag": run_read_diag}[a.cmd](a)


if __name__ == "__main__":
    main()
