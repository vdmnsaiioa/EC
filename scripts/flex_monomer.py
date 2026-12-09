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
    a = ap.parse_args()
    {"geometries": run_geometries, "mbpol": run_mbpol, "pyscf": run_pyscf, "collect": run_collect,
     "timing": run_timing, "d3": run_d3, "fit": run_fit}[a.cmd](a)


if __name__ == "__main__":
    main()
