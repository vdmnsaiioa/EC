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


def label_items(which, clusters=CLUSTERS, probes=PROBES):
    """[(key, positions in A (O H H a molecule), what)] in a fixed order; what is a subset of E (energy), F (forces),
    mu (dipole), alpha (polarisability by finite fields).
      train  job 18's 2020 clusters of 1-6 molecules (training and validation): E, F, mu
      match  the monomer and a turned copy; two monomers at DIMER_OO, parallel and turned (E); the far probes'
             training split and its cores (E, F, mu)
      calibration  job 18's 60 calibration clusters' polarisability (E, mu, alpha): only if job 19 registers the arm
             calibrated on it (their energy and dipole are in train)"""
    d = np.load(clusters, allow_pickle=False)
    P = unragged(np.asarray(d["train_positions"]), np.asarray(d["train_offsets"]))
    if which == "train":
        return [(f"train/{k}", p, ("E", "F", "mu")) for k, p in enumerate(P)]
    if which == "calibration":
        return [(f"calibration/{k}", P[k], ("E", "mu", "alpha")) for k in np.asarray(d["calibration_index"], int)]
    if which != "match":
        raise ValueError(f"no set {which!r} before the registration")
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
    u, wu, A, C6 = vv10_atomic(mol, dm, a.xc)
    return {"positions": np.asarray(pos, float), "energy_cpu": float(mf.e_tot), "dipole": dipole_au(mf),
            "second_moments": second, "com_bohr": com, "alpha": polarisability(mol, b),
            "esp_points": pts, "esp": v_el + v_nuc, "vv10_u": u, "vv10_wu": wu, "vv10_alpha": A, "vv10_c6": C6,
            "vv10_c6_molecule": np.array(C6.sum())}


def run_label(a):
    """one set's labels, in chunks: <out_dir>/<set>/chunk_<k>.npz, each written when done, one already there skipped
    (a run that stops is finished by running it again).  A calculation that fails is recorded (NaN, its error) and the
    rest go on."""
    try:
        from pyscf import lib
        lib.num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    except Exception:                                   # noqa: BLE001
        pass
    items = label_items(a.set, a.clusters, a.probes)
    out = os.path.join(a.out_dir, a.set)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    shard, n_shards = (int(x) for x in getattr(a, "shard", "0/1").split("/"))
    print(f"job 19 labels, {a.set}: {len(items)} structures; {a.xc}/{a.basis}, grid {a.grid}, VV10 grid {a.nlc_level}, "
          f"backend {a.backend}" + (f"; shard {shard} of {n_shards}" if n_shards > 1 else ""), flush=True)
    if a.set == "match" and shard == 0 and not os.path.exists(os.path.join(out, "monomer.npz")):
        mp = monomer_properties(items[0][1], a)
        np.savez(os.path.join(out, "monomer.npz"), **mp)
        al = np.trace(mp["alpha"]) / 3 * AU_TO_A3
        print(f"  the monomer (CPU): dipole {np.linalg.norm(mp['dipole']) * 2.541746473:.4f} D, alpha {al:.4f} A^3, "
              f"{len(mp['esp'])} potential points, VV10 C6 {float(mp['vv10_c6_molecule']):.2f} au  "
              f"[{time.time() - t0:.0f} s]", flush=True)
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
    lb.add_argument("--set", choices=("train", "match", "calibration"), required=True)
    lb.add_argument("--probes", default=PROBES)
    lb.add_argument("--chunk", type=int, default=40)
    lb.add_argument("--shard", default="0/1", help="i/n: this process takes chunks i, i + n, ...; shards share one "
                                                      "folder and any sharding resumes any other")
    lb.add_argument("--grid_response", action="store_true",
                    help="forces with the grids' response (measured once either way; off by default: 1 Dec)")
    lb.add_argument("--out_dir", default=LABEL_DIR)
    a = ap.parse_args()
    return run_dryrun(a) if a.cmd == "dryrun" else run_label(a)


if __name__ == "__main__":
    main()
