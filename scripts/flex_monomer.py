"""
flex_monomer.py -- Phase B, step 1: the monomer surfaces of flexible water (notes/phase-b-flex.md; sseft/monomer.py).

One fixed set of monomer geometries is labelled by a reference and fitted.  The MB-pol rehearsal comes first (MB-pol
is flexible: the Partridge-Schwenke monomer and its dipole surface, TTM4-F's charges), then revPBE0 in PySCF at A1's
settings.

    python scripts/flex_monomer.py geometries             # results/flex/geometries.npz (fixed: seed 20261209)
    python scripts/flex_monomer.py mbpol --mbx ROOT       # MB-pol's E1, charges, dipole, alpha: results/flex/mbpol.npz
    python scripts/flex_monomer.py pyscf --first 20       # revPBE0 (A1's settings), one file per geometry, resumable:
                                                          #   results/flex/pyscf/geom_<i>.npz; --shard i/n splits
    python scripts/flex_monomer.py collect                # results/flex/pyscf.npz from the geometries done
    python scripts/flex_monomer.py timing                 # the PySCF run's time and memory per geometry
    python scripts/flex_monomer.py d3 --data FILE         # (env d3) the monomer's own D3, four variants: FILE_d3.npz
    python scripts/flex_monomer.py fit --data FILE --tag T [--d3 zero|bj]
                                                          # degrees by validation, the fit (results/flex/fit_T.json)
                                                          # and its report (results/flex/fit_T_report.json)
    python scripts/flex_monomer.py vasp-inputs [--potcars DIR]
                                                          # the VASP check of E1's shape (step 3): 30 geometries and
                                                          #   the fit's minimum at A1's settings, results/flex/vasp/
    python scripts/flex_monomer.py vasp-read              # VASP against the PySCF fit, relative to the minimum's
                                                          #   calculation: results/flex/vasp_check.json

The geometries: O-H 0.65-1.45 A and H-O-H 65-145 deg, 40 % drawn around the expansion's centre (sigma 0.07 A and
9 deg), the rest uniform; r1 and r2 drawn independently.  The range is wider than the design note's first guess
(0.8-1.3 A, 85-130 deg): a path-integral bead's zero-point spread is about 0.07 A in O-H and 9 deg in the angle, so a
64-molecule cell of 32 beads would put about 20 beads a frame below 0.8 A, and one a frame below 75 deg; at 0.65 A and
65-145 deg it is about 0.01 a frame (notes/phase-b-flex.md section 3).  The order is random, so any prefix is a random
subset (the timing run takes the first 20).
"""
import argparse
import glob
import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

OUT = "results/flex"
GEOMETRIES = os.path.join(OUT, "geometries.npz")
SEED = 20261209
N_GEOM = 4000
R_RANGE = (0.65, 1.45)                     # A
THETA_RANGE = (65.0, 145.0)                # deg
CORE, CORE_SIGMA = 0.4, (0.07, 9.0)
# A1's reference (notes/e4-a1-runbook.md section 2): revPBE0, def2-QZVPPD, density fitted, grid 4
XC = "0.25*HF + 0.75*GGA_X_PBE_R, GGA_C_PBE"
BASIS = "def2-qzvppd"
DEGREES = {"energy": (6, 8, 10, 12), "dipole": (4, 6, 8, 10), "alpha": (3, 4, 5, 6, 8)}
VALID_FRAC = 0.2
BOHR = 0.529177210903                      # A
HARTREE_KCAL = 627.5094740631
DEBYE_PER_AU = 2.541746473


def bohr_per_ang():
    return 1.0 / BOHR


# ---- the geometries ----
def run_geometries(a):
    from sseft import monomer as M
    if os.path.exists(a.out) and not a.force:
        raise SystemExit(f"{a.out} exists (the set is fixed; --force to rewrite it)")
    pos = M.sample_geometries(a.n, a.seed, R_RANGE, THETA_RANGE, CORE, CORE_SIGMA)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out, positions=pos, seed=a.seed, r_range_ang=np.array(R_RANGE), theta_range_deg=np.array(THETA_RANGE),
             core=CORE, core_sigma=np.array(CORE_SIGMA), units="bohr")
    print(f"{a.out}: {len(pos)} monomers (bohr), seed {a.seed}")


def geometries(path=GEOMETRIES):
    if not os.path.exists(path):
        raise SystemExit(f"no {path}: run `python scripts/flex_monomer.py geometries` first")
    return np.load(path)["positions"]


# ---- MB-pol (the rehearsal's truth) ----
def mbpol_monomer(mb, pos_bohr):
    """MB-pol's isolated monomer at one geometry: energy (hartree, MBX's 1-body polynomial on), the four sites' charges
    (O, H1, H2, M), the M-site's gamma, the dipole (e bohr; permanent + induced) and alpha (bohr^3, by MBX's
    external-field response)."""
    p = np.asarray(pos_bohr, float) * BOHR
    e = mb.energy_kcal(p) / HARTREE_KCAL
    s = mb.sites(p)
    xyz, q = s["xyz"], s["charges"]
    b = p[1] + p[2] - 2 * p[0]
    gamma = float(2 * np.dot(xyz[3] - p[0], b) / np.dot(b, b))
    off = float(np.linalg.norm(xyz[3] - p[0] - 0.5 * gamma * b))
    mu = (q[:, None] * xyz).sum(0) + s["induced"].sum(0)
    al = mb.induced_response(p)
    return {"energy": e, "charges": q.copy(), "gamma": gamma, "m_off_bisector": off,
            "dipole": mu * bohr_per_ang(), "induced": s["induced"].sum(0) * bohr_per_ang(),
            "alpha": al * bohr_per_ang() ** 3}


def run_mbpol(a):
    from sseft.mbpol import MBPol
    pos = geometries(a.geometries)[:a.first]
    mb = MBPol(a.mbx, one_body=True)
    rows = [mbpol_monomer(mb, p) for p in pos]
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    np.savez(a.out, positions=pos, reference="MB-pol (MBX)", mbx=json.dumps(mb.describe()), **out)
    g = out["gamma"]
    print(f"{a.out}: {len(pos)} monomers; MB-pol's gamma {g.mean():.9f} (spread {g.max() - g.min():.1e}), M-site off "
          f"the bisector by at most {out['m_off_bisector'].max():.1e} A; largest induced dipole "
          f"{np.abs(out['induced']).max():.1e} e bohr")


# ---- PySCF (revPBE0 at A1's settings) ----
def pyscf_args(a):
    return argparse.Namespace(backend="cpu", xc=a.xc, basis=a.basis, auxbasis=a.auxbasis, direct=False, grid=a.grid,
                              nlc_level=None, conv_tol=a.conv_tol, max_memory=a.max_memory)


def pyscf_monomer(pos_bohr, b):
    """revPBE0 on one monomer: energy (hartree), dipole (au) and alpha (au, central differences of the dipole in fields
    of +-1e-3 au, job 19's polarisability()), with the time each took."""
    import e4_job19 as J
    t0 = time.time()
    mol = J.molecule(np.asarray(pos_bohr, float) * BOHR, b.basis, b.max_memory)
    mf = J.scf(mol, b)
    t1 = time.time()
    out = {"energy": float(mf.e_tot), "dipole": J.dipole_au(mf), "nao": mol.nao, "t_scf": t1 - t0}
    out["alpha"] = J.polarisability(mol, b)
    out["t_alpha"] = time.time() - t1
    return out


def run_pyscf(a):
    pos = geometries(a.geometries)
    i, n = (int(x) for x in a.shard.split("/"))
    todo = list(range(min(a.first, len(pos))))[i::n]
    os.makedirs(a.out_dir, exist_ok=True)
    b = pyscf_args(a)
    import pyscf
    print(f"PySCF {pyscf.__version__}, {a.xc}, {a.basis}, grid {a.grid}, conv_tol {a.conv_tol}; {len(todo)} geometries "
          f"(shard {a.shard} of the first {a.first})", flush=True)
    rigid = os.path.join(a.out_dir, "rigid.npz")
    if i == 0 and not os.path.exists(rigid):            # the rigid E4 monomer: against A1's WP1 numbers (timing)
        def monomer_positions():   # sseft.water's, in NumPy: importing sseft needs JAX, which the qm env lacks
            s, c = np.sin(np.radians(104.52) / 2), np.cos(np.radians(104.52) / 2)
            return np.array([[0.0, 0.0, 0.0], [0.9572 * s, 0.0, 0.9572 * c], [-0.9572 * s, 0.0, 0.9572 * c]])
        r = pyscf_monomer(monomer_positions() / BOHR, b)
        np.savez(rigid, positions=monomer_positions() / BOHR, xc=a.xc, basis=a.basis, grid=a.grid,
                 conv_tol=a.conv_tol, **r)
        print(f"rigid monomer: dipole {np.linalg.norm(r['dipole']) * BOHR:.4f} e A, alpha_iso "
              f"{np.trace(r['alpha']) / 3 * BOHR ** 3:.4f} A^3 (A1's WP1 check values: 0.3843, 1.4298)", flush=True)
    skipped = 0
    for k in todo:
        path = os.path.join(a.out_dir, f"geom_{k}.npz")
        if os.path.exists(path) or not claim(path):
            skipped += not os.path.exists(path)
            continue
        t = time.time()
        try:
            r = pyscf_monomer(pos[k], b)
        except Exception as e:                                      # noqa: BLE001
            json.dump({"index": k, "error": repr(e)}, open(path.replace(".npz", ".failed.json"), "w"))
            print(f"geometry {k}: FAILED {e!r}", flush=True)
            continue
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        tmp = path[:-4] + f".tmp{os.getpid()}.npz"                 # written whole, then moved: never a half file
        np.savez(tmp, index=k, positions=pos[k], xc=a.xc, basis=a.basis, grid=a.grid, conv_tol=a.conv_tol,
                 max_rss_gb=rss, **r)
        os.replace(tmp, path)
        release(path)
        print(f"geometry {k}: {time.time() - t:.1f} s (SCF {r['t_scf']:.1f} s, alpha {r['t_alpha']:.1f} s), "
              f"{r['nao']} basis functions, max RSS {rss:.2f} GB", flush=True)
    if skipped:
        print(f"{skipped} geometries skipped: another process holds them (a second job on the same files)", flush=True)


CLAIM_TTL = 3600.0          # s: a claim older than this is a stopped job's, taken over (a geometry takes about a minute)


def claim(path):
    """True if this process may compute the geometry: its claim file made exclusively, or an old one taken over -- so
    that two jobs on the same folder (9 Dec: 11430010 and 11430012) split the work instead of doing it twice."""
    c = path + ".claim"
    try:
        fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            if time.time() - os.path.getmtime(c) < CLAIM_TTL:
                return False
            os.utime(c)                                     # a stale claim: take it over
            return True
        except FileNotFoundError:                           # released meanwhile: the file exists or the claim is free
            return claim(path) if not os.path.exists(path) else False
    with os.fdopen(fd, "w") as f:
        f.write(f"{os.environ.get('SLURM_JOB_ID', '-')} {os.getpid()} {time.time():.0f}\n")
    return True


def release(path):
    try:
        os.remove(path + ".claim")
    except FileNotFoundError:
        pass


def load_pyscf(out_dir):
    import re
    files = [f for f in glob.glob(os.path.join(out_dir, "geom_*.npz")) if re.search(r"geom_\d+\.npz$", f)]
    files.sort(key=lambda f: int(re.search(r"geom_(\d+)\.npz$", f).group(1)))    # never a file still being written
    return [dict(np.load(f)) for f in files]


def run_collect(a):
    rows = load_pyscf(a.out_dir)
    if not rows:
        raise SystemExit(f"nothing in {a.out_dir}")
    idx = np.array([int(r["index"]) for r in rows])
    np.savez(a.out, index=idx, positions=np.stack([r["positions"] for r in rows]),
             energy=np.array([float(r["energy"]) for r in rows]), dipole=np.stack([r["dipole"] for r in rows]),
             alpha=np.stack([r["alpha"] for r in rows]), reference=f"revPBE0/{rows[0]['basis']} (PySCF)",
             xc=str(rows[0]["xc"]), basis=str(rows[0]["basis"]))
    failed = glob.glob(os.path.join(a.out_dir, "*.failed.json"))
    print(f"{a.out}: {len(rows)} geometries ({len(failed)} failed)")


def run_timing(a):
    rows = load_pyscf(a.out_dir)
    if not rows:
        raise SystemExit(f"nothing in {a.out_dir}")
    ts = np.array([float(r["t_scf"]) for r in rows])
    ta = np.array([float(r["t_alpha"]) for r in rows])
    rss = max(float(r["max_rss_gb"]) for r in rows)
    per = ts + ta
    print(f"{len(rows)} geometries, {int(rows[0]['nao'])} basis functions: SCF {ts.mean():.1f} s, alpha {ta.mean():.1f} s,"
          f" total {per.mean():.1f} s a geometry (max {per.max():.1f}); max RSS {rss:.2f} GB")
    for n in (2000, 4000):
        print(f"  {n} geometries: {n * per.mean() / 3600:.1f} h for one process, {n * per.mean() / 3600 / a.shards:.1f} h "
              f"of wall time with {a.shards} in parallel (run_flex_monomer.sh's layout)")
    rigid = os.path.join(a.out_dir, "rigid.npz")
    if os.path.exists(rigid):
        r = np.load(rigid)
        mu, al = np.linalg.norm(r["dipole"]) * BOHR, np.trace(r["alpha"]) / 3 * BOHR ** 3
        print(f"  the rigid monomer: dipole {mu:.4f} e A ({(mu / 0.3843 - 1) * 100:+.3f} % from A1's 0.3843), alpha_iso "
              f"{al:.4f} A^3 ({(al / 1.4298 - 1) * 100:+.3f} % from A1's 1.4298)")


# ---- D3 (env d3) ----
def run_d3(a):
    import e4_a1 as A1
    from dftd3.interface import DispersionModel
    d = np.load(a.data)
    pos = d["positions"]
    nums = np.array([8, 1, 1])
    out = {}
    for damping in ("zero", "bj"):
        for atm in (False, True):
            par = A1.d3_param(damping, atm)
            out[f"d3_{damping}{'_atm' if atm else ''}"] = np.array(
                [DispersionModel(nums, p).get_dispersion(par, grad=False)["energy"] for p in pos])
    path = a.data[:-4] + "_d3.npz"
    np.savez(path, **out)
    print(f"{path}: the monomer's own D3 (hartree), " + ", ".join(f"{k} {v.min():.2e}..{v.max():.2e}"
                                                                 for k, v in out.items()))


# ---- the fit ----
def load_data(path, d3=None):
    d = np.load(path)
    e = np.asarray(d["energy"], float)
    if d3:
        side = np.load(path[:-4] + "_d3.npz")
        e = e + side[f"d3_{d3}"]
    return d, d["positions"], e, d["dipole"], d["alpha"]


def choose(errs):
    """the degree with the lowest validation rms."""
    return min(errs, key=lambda k: errs[k]["rms"])


def run_fit(a):
    from sseft import monomer as M
    d, pos, e, mu, al = load_data(a.data, a.d3)
    n = len(pos)
    nv = int(round(VALID_FRAC * n))
    tr, va = slice(0, n - nv), slice(n - nv, n)
    gamma = float(np.mean(d["gamma"])) if "gamma" in d.files else (a.gamma or M.GAMMA_TTM)
    c = M.consts_dict()
    report = {"data": a.data, "n": n, "n_valid": nv, "gamma": gamma, "d3": a.d3, "degrees": {}}
    best = {}
    base = {**c, "gamma": gamma, "range": M.data_range(pos)}
    for part, degs in DEGREES.items():
        errs = {}
        for D in degs:                              # each surface alone, fitted on the first 80 %, read on the rest
            if part == "energy":
                m = M.MonomerSurfaces({**base, "energy": M.fit_energy(pos[tr], e[tr], D, c)})
                r = np.asarray(m.energy(pos[va])) + m.e_ref - e[va]
            elif part == "dipole":
                m = M.MonomerSurfaces({**base, "dipole": M.fit_dipole(pos[tr], mu[tr], D, c, gamma)})
                r = np.asarray(m.dipole(pos[va])) - mu[va]
            else:
                m = M.MonomerSurfaces({**base, "alpha": M.fit_alpha(pos[tr], al[tr], D, c)})
                r = np.asarray(m.alpha(pos[va])) - al[va]
            errs[D] = {"rms": float(np.sqrt(np.mean(r ** 2))), "max": float(np.abs(r).max())}
        best[part] = choose(errs)
        report["degrees"][part] = {"validation": {str(k): v for k, v in errs.items()}, "chosen": best[part]}
    fit = M.fit_surfaces(pos, e, mu, al, best, gamma=gamma, consts=c,
                         provenance={"data": a.data, "reference": str(d["reference"]) if "reference" in d.files else "",
                                     "d3": a.d3, "n": n, "degrees_by": f"validation on the last {nv}"})
    m = M.MonomerSurfaces(fit)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"fit_{a.tag}.json")
    m.save(path)
    report["errors_all"] = M.errors(fit, pos, e, mu, al)
    w, pmin = M.harmonic_frequencies(m)
    r1, r2, cmin, _, _ = M.internal(pmin, np)
    report["minimum"] = {"r_ang": [float(r1) * BOHR, float(r2) * BOHR], "theta_deg": float(np.degrees(np.arccos(cmin))),
                         "harmonic_cm1": w.tolist(),
                         "dipole_debye": float(np.linalg.norm(np.asarray(m.dipole(pmin)))) * DEBYE_PER_AU,
                         "alpha_iso_ang3": float(np.trace(np.asarray(m.alpha(pmin))) / 3) * BOHR ** 3}
    if "charges" in d.files:                        # MB-pol: the fit's charges against MB-pol's own, on validation
        q = np.asarray(m.charges(pos[va]))
        report["charges_vs_reference_rms_e"] = float(np.sqrt(np.mean((q - d["charges"][va]) ** 2)))
        qx, res = M.charges_from_dipole(pos[va], mu[va], gamma)
        report["charges_from_dipole_vs_reference_max_e"] = float(np.abs(qx - d["charges"][va][:, 1:3]).max())
        report["dipole_out_of_plane_max"] = float(res.max())
    _, rest = M.alpha_in_frame(pos, al)
    report["alpha_outside_frame_form_max"] = float(rest.max())
    ve = report["degrees"]
    report["summary"] = {
        "energy_valid_rms_kcal": ve["energy"]["validation"][str(best["energy"])]["rms"] * HARTREE_KCAL,
        "dipole_valid_rms_debye": ve["dipole"]["validation"][str(best["dipole"])]["rms"] * DEBYE_PER_AU,
        "alpha_valid_rms_ang3": ve["alpha"]["validation"][str(best["alpha"])]["rms"] * BOHR ** 3}
    with open(os.path.join(OUT, f"fit_{a.tag}_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({"fit": path, "degrees": best, **report["summary"], "minimum": report["minimum"]}, indent=1))


# ---- the VASP check of E1's shape (Phase B, step 3; notes/phase-b-flex.md section 6) ----
# E1 comes from PySCF (def2-QZVPPD), A1's cells from VASP (hard PAW sets, 1000 eV).  The cells' labels take off each
# molecule's E1 from the PySCF fit, anchored by one VASP monomer (sseft.flexible.flexible_labels' monomer), so VASP's
# monomer must vary across geometries as PySCF's does.  The check: 30 geometries of the fixed set, each the one nearest
# a point of a grid in (shorter O-H, longer O-H, theta) inside the region a 300 K path-integral bead reaches (the
# swap folded: r1 <= r2), and the fit's minimum, in VASP at A1's settings as A0's hard clusters were (revPBE0, O_h and
# H_h, 1000 eV, PRECFOCK Normal, ALGO Normal, Gamma only, a 20 A box with the dipole correction, EDIFF 1e-7).
VASP_ROOT = os.path.join(OUT, "vasp")
VASP_FIT = os.path.join(OUT, "fit_revpbe0.json")         # revPBE0 alone: VASP's run has no D3
VASP_POTCARS = "/home/energy/modules/software/VASP/vasp-potpaw-64/potpaw_PBE"      # A1's (scripts/e4_a1.py)
VASP_SUFFIX, VASP_ENCUT, VASP_BOX, VASP_EDIFF = "_h", 1000, 20.0, 1e-7
VASP_GRID = {"r_ang": (0.86, 0.94, 1.02, 1.10), "theta_deg": (90.0, 105.0, 120.0)}     # 10 (r1 <= r2) x 3 = 30
VASP_UNIT = CORE_SIGMA                                   # (0.07 A, 9 deg): the pick's unit of distance, a bead's spread
EV_PER_HARTREE = 27.211386245988


def vasp_pick(pos, grid=VASP_GRID, unit=VASP_UNIT):
    """[{index, grid, distance, r_ang, theta_deg}]: for each grid point (r_short, r_long, theta) in turn the geometry of
    pos (n, 3, 3) bohr nearest it, in units of a bead's spread, each geometry taken once."""
    from sseft import monomer as M
    r1, r2, c, _, _ = M.internal(np.asarray(pos, float), np)
    th = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
    X = np.stack([np.minimum(r1, r2) * BOHR / unit[0], np.maximum(r1, r2) * BOHR / unit[0], th / unit[1]], axis=-1)
    R = grid["r_ang"]
    pts = [(a, b, t) for i, a in enumerate(R) for b in R[i:] for t in grid["theta_deg"]]
    taken = np.zeros(len(X), bool)
    out = []
    for a, b, t in pts:
        d = np.linalg.norm(X - np.array([a / unit[0], b / unit[0], t / unit[1]]), axis=1)
        d[taken] = np.inf
        k = int(np.argmin(d))
        taken[k] = True
        out.append({"index": k, "grid": [a, b, t], "distance": float(d[k]),
                    "r_ang": [float(r1[k]) * BOHR, float(r2[k]) * BOHR], "theta_deg": float(th[k])})
    return out


def fit_minimum(fit_path):
    """(3, 3) bohr: the fit's minimum, from its report (fit's `minimum`), or found again."""
    from sseft import monomer as M
    rep = fit_path[:-5] + "_report.json"
    if os.path.exists(rep):
        m = json.load(open(rep))["minimum"]
        r1, r2 = (x / BOHR for x in m["r_ang"])
        return M.place(r1, r2, np.radians(m["theta_deg"]))[0]
    return np.asarray(M.harmonic_frequencies(M.MonomerSurfaces.load(fit_path))[1])


def run_vasp_inputs(a):
    import e4_a0 as A
    from sseft import monomer as M
    if os.path.exists(os.path.join(a.out, "inputs.json")) and not a.force:
        raise SystemExit(f"{a.out}/inputs.json exists (--force to write the inputs again)")
    pos = geometries(a.geometries)
    picks = vasp_pick(pos)
    m = M.MonomerSurfaces.load(a.fit)
    pmin = fit_minimum(a.fit)
    text, info = A.potcar(a.potcars, VASP_SUFFIX)
    # ALGO All (20 Dec): under Normal the boxed monomer crawled past NELM 150 (about 185 SCF steps); A0's monomer setting
    extra = {"LDIPOL": ".TRUE.", "IDIPOL": 4, "DIPOL": "0.5 0.5 0.5", "PRECFOCK": "Normal", "ALGO": "All"}
    items = [("flex_min", pmin, {"index": None})] + [(f"flex_{k:02d}", pos[p["index"]], p) for k, p in enumerate(picks)]
    e_min = float(m.energy(pmin))
    record = {"fit": a.fit, "geometries": a.geometries, "potcars": info, "grid": VASP_GRID, "unit": list(VASP_UNIT),
              "settings": {"encut": VASP_ENCUT, "box_A": VASP_BOX, "ediff": VASP_EDIFF, "paw": "O_h, H_h", **extra},
              "calcs": {}}
    for name, p, pick in items:
        pa, cell = A.boxed(A.oriented_monomer(np.asarray(p) * BOHR), VASP_BOX)
        d = os.path.join(a.out, name)
        os.makedirs(d, exist_ok=True)
        files = {"POSCAR": A.poscar(name, pa, cell), "KPOINTS": A.GAMMA, "POTCAR": text,
                 "INCAR": A.incar(name, True, VASP_ENCUT, 1, VASP_EDIFF, extra)}
        for f, t in files.items():
            with open(os.path.join(d, f), "w") as fh:
                fh.write(t)
        record["calcs"][name] = {**pick, "positions_bohr": np.asarray(p).tolist(),
                                 "e1_fit_kcal": (float(m.energy(p)) - e_min) * HARTREE_KCAL}
    with open(os.path.join(a.out, "calcs.list"), "w") as fh:
        fh.write("\n".join(name for name, _, _ in items) + "\n")
    with open(os.path.join(a.out, "inputs.json"), "w") as fh:
        json.dump(record, fh, indent=1)
    e1 = np.array([v["e1_fit_kcal"] for k, v in record["calcs"].items() if k != "flex_min"])
    dist = np.array([p["distance"] for p in picks])
    print(f"{a.out}: {len(items)} calculations (the minimum and {len(picks)} geometries); E1 above the minimum "
          f"{e1.min():.2f}-{e1.max():.2f} kcal/mol (median {np.median(e1):.2f}); grid distance median "
          f"{np.median(dist):.2f}, max {dist.max():.2f} bead spreads; POTCARs {[v['TITEL'] for v in info.values()]}")


def scf_converged(path, nelm=150):
    """an OUTCAR's last SCF reached EDIFF within NELM steps (20 Dec: a run can finish unconverged at NELM)."""
    text = open(path, errors="replace").read()
    return "aborting loop because EDIFF is reached" in text and text.count("LOOP:") < nelm


def run_vasp_read(a):
    import e4_a0 as A
    from sseft import monomer as M
    rec = json.load(open(os.path.join(a.root, "inputs.json")))
    m = M.MonomerSurfaces.load(a.fit or rec["fit"])
    rows, missing = {}, []
    for name in rec["calcs"]:
        p = os.path.join(a.root, name, "OUTCAR")
        r = A.parse_outcar(p) if os.path.exists(p) else None
        if r is None or not r["done"] or r["energy_eV"] is None or not scf_converged(p):
            missing.append(name)
            continue
        rows[name] = r
    if "flex_min" not in rows:
        raise SystemExit(f"the minimum's calculation (flex_min) has not finished; missing {missing}")
    P = {k: np.asarray(v["positions_bohr"]) for k, v in rec["calcs"].items()}
    e1 = {k: float(m.energy(P[k])) for k in rows}
    ev0 = rows["flex_min"]["energy_eV"] / EV_PER_HARTREE
    pys = None
    if os.path.exists(a.pyscf):
        d = np.load(a.pyscf)
        pys = dict(zip((int(i) for i in d["index"]), np.asarray(d["energy"], float)))
    table = []
    for k in rows:
        if k == "flex_min":
            continue
        dv = rows[k]["energy_eV"] / EV_PER_HARTREE - ev0
        df = e1[k] - e1["flex_min"]
        row = {"calc": k, "index": rec["calcs"][k]["index"], "fit_kcal": df * HARTREE_KCAL,
               "vasp_kcal": dv * HARTREE_KCAL, "error_kcal": (dv - df) * HARTREE_KCAL}
        i = rec["calcs"][k]["index"]
        if pys is not None and i in pys:                    # the fit's own error there, against PySCF's raw energy
            row["fit_minus_pyscf_kcal"] = (e1[k] + m.e_ref - pys[i]) * HARTREE_KCAL
        table.append(row)
    if not table:
        raise SystemExit("no geometry has finished besides the minimum")
    err = np.array([r["error_kcal"] for r in table])
    x = np.array([r["fit_kcal"] for r in table])
    y = np.array([r["vasp_kcal"] for r in table])
    hours = [r["elapsed_s"] / 3600 for r in rows.values() if r.get("elapsed_s")]
    h = {"mean": float(np.mean(hours)), "total": float(np.sum(hours))} if hours else {"mean": None, "total": None}
    out = {"fit": a.fit or rec["fit"], "n": len(table), "missing": missing,
           "rms_kcal": float(np.sqrt(np.mean(err ** 2))), "max_kcal": float(np.abs(err).max()),
           "mean_kcal": float(err.mean()), "slope": float(x @ y / (x @ x)),
           "range_kcal": [float(x.min()), float(x.max())], "table": table,
           "hours": h}
    fe = [r["fit_minus_pyscf_kcal"] for r in table if "fit_minus_pyscf_kcal" in r]
    if fe:
        out["fit_vs_pyscf_rms_kcal"] = float(np.sqrt(np.mean(np.square(fe))))
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    lo, hi = out["range_kcal"]
    print(f"VASP (O_h/H_h, {rec['settings']['encut']} eV) against the PySCF fit {out['fit']}, relative to the "
          f"minimum's calculation, {out['n']} geometries ({lo:.2f}-{hi:.2f} kcal/mol above it)"
          f"{'; missing ' + str(missing) if missing else ''}:")
    print(f"  rms {out['rms_kcal']:.4f}, max {out['max_kcal']:.4f}, mean {out['mean_kcal']:+.4f} kcal/mol; slope "
          f"VASP/fit {out['slope']:.5f}"
          + (f"; the fit against PySCF's own energies there: rms {out['fit_vs_pyscf_rms_kcal']:.5f}" if fe else ""))
    for r in sorted(table, key=lambda r: r["fit_kcal"]):
        print(f"  {r['calc']}  fit {r['fit_kcal']:8.3f}  VASP {r['vasp_kcal']:8.3f}  error {r['error_kcal']:+.4f}")
    if hours:
        print(f"  VASP {out['hours']['mean']:.3f} h a geometry, {out['hours']['total']:.2f} h in all; written {a.out}")


def vasp_frame(positions_bohr):
    """the check's VASP positions (A) of a geometry: run_vasp_inputs' orientation and box."""
    import e4_a0 as A
    return A.boxed(A.oriented_monomer(np.asarray(positions_bohr) * BOHR), VASP_BOX)[0]


def run_vasp_fit(a):
    """results/flex/fit_vasp_delta.json (v0.0.56, after B2a's reading): VASP's E1 shape less the PySCF fit's, a
    polynomial of degree --degree in the fit's variables (s, d2, c; no antisymmetric terms, so the swap holds), fitted to
    the check's energies relative to its minimum's and to its forces; shifted to vanish at the rigid E4 monomer, so a
    VASP cell's total is unchanged and only its split into sum E1 and the interaction moves (flex_train.py's
    data.vasp_e1_delta).  The reading's diagnosis (results/phaseb_read/diag.json) found a constant O-H stretch force
    of 1.4e-3 hartree/bohr on the VASP cells and none on the PySCF clusters; dE/dr at R0 is printed beside it."""
    import jax
    import jax.numpy as jnp
    import e4_a0 as A
    from sseft import monomer as M
    jax.config.update("jax_enable_x64", True)
    rec = json.load(open(os.path.join(a.root, "inputs.json")))
    m = M.MonomerSurfaces.load(a.fit or rec["fit"])
    pw = [p for p in M.powers(a.degree) if p != (0, 0, 0)]
    order = A.vasp_order(3)
    rows = {}
    for name in rec["calcs"]:
        f = os.path.join(a.root, name, "OUTCAR")
        r = A.parse_outcar(f, order) if os.path.exists(f) else None
        if (r is not None and r["done"] and r["energy_eV"] is not None and r.get("forces_eV_A") is not None
                and scf_converged(f)):
            rows[name] = r
    if "flex_min" not in rows or len(rows) < len(pw) + 2:
        raise SystemExit(f"{len(rows)} finished calculations (the minimum among them: {'flex_min' in rows}); "
                         f"{len(pw)} coefficients to fit")

    def basis(x):
        s, d2, c, _ = M.variables(x, m.consts)
        return M.design(s, d2, c, pw)
    jac = jax.jacfwd(basis)
    g1 = jax.grad(lambda x: m.energy(x))
    X = {k: jnp.asarray(vasp_frame(rec["calcs"][k]["positions_bohr"]) / BOHR) for k in rows}
    D = {k: np.asarray(basis(X[k])) for k in rows}
    e_v0 = rows["flex_min"]["energy_eV"] / EV_PER_HARTREE
    e_f0 = float(m.energy(X["flex_min"]))
    A_rows, y = [], []
    for k in rows:
        if k != "flex_min":
            A_rows.append(D[k] - D["flex_min"])
            y.append(rows[k]["energy_eV"] / EV_PER_HARTREE - e_v0 - (float(m.energy(X[k])) - e_f0))
    nE = len(y)
    for k in rows:
        G = np.asarray(jac(X[k])).reshape(len(pw), 9).T                       # (9, terms): d basis / d x
        gy = -np.asarray(rows[k]["forces_eV_A"]).reshape(9) / (EV_PER_HARTREE / BOHR) - np.asarray(g1(X[k])).reshape(9)
        A_rows.extend(a.w_force * G)
        y.extend(a.w_force * gy)
    A_, y_ = np.array(A_rows), np.array(y)
    coef, *_ = np.linalg.lstsq(A_, y_, rcond=None)
    res0, res1 = y_, y_ - A_ @ coef
    rigid = jnp.asarray(M.place(M.R0, M.R0, M.THETA0)[0])
    c0 = -float(np.asarray(basis(rigid)) @ coef)
    delta = {"powers": [[0, 0, 0]] + [list(p) for p in pw], "coef": [c0] + [float(x) for x in coef]}
    md = m.with_energy_delta(delta)
    h = 1e-4
    dEdr = lambda s: (float(s.energy(jnp.asarray(M.place(M.R0 + h, M.R0, M.THETA0)[0])))            # noqa: E731
                      - float(s.energy(jnp.asarray(M.place(M.R0 - h, M.R0, M.THETA0)[0])))) / (2 * h)
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))                                          # noqa: E731
    out = {"fit": a.fit or rec["fit"], "degree": a.degree, "w_force_bohr": a.w_force, "n_energies": nE,
           "n_force_geometries": len(rows), **delta,
           "energy_rms_kcal": {"before": rms(res0[:nE]) * HARTREE_KCAL, "after": rms(res1[:nE]) * HARTREE_KCAL},
           "force_rms_kcal_A": {"before": rms(res0[nE:] / a.w_force) * HARTREE_KCAL / BOHR,
                                "after": rms(res1[nE:] / a.w_force) * HARTREE_KCAL / BOHR},
           "delta_dE_dr1_at_R0_hartree_bohr": dEdr(md) - dEdr(m),
           "delta_at_rigid_hartree": float(md.energy(rigid) - m.energy(rigid)),
           "reading_diagnosis_offset_hartree_bohr": 1.41e-3}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{a.out}: degree {a.degree}, {len(pw)} terms on {nE} energies and {len(rows)} force sets; energies "
          f"{out['energy_rms_kcal']['before']:.4f} -> {out['energy_rms_kcal']['after']:.4f} kcal/mol, forces "
          f"{out['force_rms_kcal_A']['before']:.4f} -> {out['force_rms_kcal_A']['after']:.4f} kcal/mol/A; "
          f"d delta / d r_OH at R0 {out['delta_dE_dr1_at_R0_hartree_bohr']:+.2e} hartree/bohr (the reading's "
          f"diagnosis: a stretch force of 1.4e-3 on the model, i.e. VASP's dE/dr lower by about that)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("geometries")
    g.add_argument("--n", type=int, default=N_GEOM)
    g.add_argument("--seed", type=int, default=SEED)
    g.add_argument("--out", default=GEOMETRIES)
    g.add_argument("--force", action="store_true")
    m = sub.add_parser("mbpol")
    m.add_argument("--mbx", default=os.environ.get("MBX_HOME", os.path.join(REPO, "external/mbx/build/MBX")))
    m.add_argument("--geometries", default=GEOMETRIES)
    m.add_argument("--first", type=int, default=N_GEOM)
    m.add_argument("--out", default=os.path.join(OUT, "mbpol.npz"))
    p = sub.add_parser("pyscf")
    p.add_argument("--geometries", default=GEOMETRIES)
    p.add_argument("--first", type=int, default=20)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--xc", default=XC)
    p.add_argument("--basis", default=BASIS)
    p.add_argument("--auxbasis", default="def2-universal-jkfit")
    p.add_argument("--grid", type=int, default=4)
    p.add_argument("--conv_tol", type=float, default=1e-11, help="tighter than A1's 1e-9: alpha's derivatives matter")
    p.add_argument("--max_memory", type=int, default=12000, help="MB")
    p.add_argument("--out_dir", default=os.path.join(OUT, "pyscf"))
    c = sub.add_parser("collect")
    c.add_argument("--out_dir", default=os.path.join(OUT, "pyscf"))
    c.add_argument("--out", default=os.path.join(OUT, "pyscf.npz"))
    t = sub.add_parser("timing")
    t.add_argument("--out_dir", default=os.path.join(OUT, "pyscf"))
    t.add_argument("--shards", type=int, default=4, help="processes in parallel, as run_flex_monomer.sh's SHARDS")
    d = sub.add_parser("d3")
    d.add_argument("--data", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--tag", required=True)
    f.add_argument("--d3", choices=("zero", "bj", "zero_atm", "bj_atm"), default=None)
    f.add_argument("--gamma", type=float, default=None, help="the M-site fraction for a reference without sites")
    vi = sub.add_parser("vasp-inputs")
    vi.add_argument("--potcars", default=VASP_POTCARS, help="the PBE PAW set's directory (O_h/POTCAR, H_h/POTCAR)")
    vi.add_argument("--geometries", default=GEOMETRIES)
    vi.add_argument("--fit", default=VASP_FIT)
    vi.add_argument("--out", default=VASP_ROOT)
    vi.add_argument("--force", action="store_true")
    vr = sub.add_parser("vasp-read")
    vr.add_argument("--root", default=VASP_ROOT)
    vr.add_argument("--fit", default=None, help="default: the fit the inputs were written with")
    vr.add_argument("--pyscf", default=os.path.join(OUT, "pyscf.npz"))
    vr.add_argument("--out", default=os.path.join(OUT, "vasp_check.json"))
    vf = sub.add_parser("vasp-fit")
    vf.add_argument("--root", default=VASP_ROOT)
    vf.add_argument("--fit", default=None, help="default: the fit the inputs were written with")
    vf.add_argument("--degree", type=int, default=2)
    vf.add_argument("--w_force", type=float, default=1.0, help="the forces' rows' weight (bohr)")
    vf.add_argument("--out", default=os.path.join(OUT, "fit_vasp_delta.json"))
    a = ap.parse_args()
    {"geometries": run_geometries, "mbpol": run_mbpol, "pyscf": run_pyscf, "collect": run_collect,
     "timing": run_timing, "d3": run_d3, "fit": run_fit, "vasp-inputs": run_vasp_inputs,
     "vasp-read": run_vasp_read, "vasp-fit": run_vasp_fit}[a.cmd](a)


if __name__ == "__main__":
    main()
