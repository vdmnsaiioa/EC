"""Check (a) of the bias theory (notes/bias-check-a.md, written before any number here): MB-pol's liquid Born charges
for rigid rotations and translations of each molecule, the charge scale they predict for a student with fixed charges
and no electronic response, c_pred = s / sqrt(eps_inf), and eps_inf on the same frames.

    python scripts/bias_check_a.py md   --mbx DIR --seed 901 --frames 8 --every_ps 1 --equil_ps 8 \
                                        --out results/bias_check_a/frames_s901.npz
    python scripts/bias_check_a.py born --mbx DIR --frames results/bias_check_a/frames_s901.npz \
                                        --out results/bias_check_a/born_s901.json

md: rigid MB-pol MD of 64 molecules at 0.997 g/cm^3 and 300 K with E4's integrator (sseft.rigidmd) and E4's dynamics
settings (on the cell itself, as E4's sampler). Positions only, no labels.

md_openmm: the same cell sampled with rigid TIP4P-Ew in OpenMM (r_OH 0.9572 A, HOH 104.52 deg: the harness's rigid
monomer), a second sampler for the structure's effect on the Born charges. Positions only.

born: for each frame and molecule i,
  - Z_i[:, b]  = dM/dtheta_ib, a rigid rotation of molecule i about its centre of mass around lab axis b;
  - Zt_i[:, b] = dM/dr_ib, a rigid translation;
  M is the cell dipole: the permanent sites (MB-pol's O, H, H, M charges, computed here from whole molecules) plus
  MBX's induced dipoles, under MBX's tin-foil Ewald sum (zero macroscopic field). Central differences, steps
  --delta rad and --h A. The bare (fixed-charge) rotation derivative is Z0_i[:, b] = e_b x mu0_i.
  s = sum <Z0, Z> / sum <Z0, Z0> (Frobenius, rotations only); c_pred = s / sqrt(1.6885) (job 5's eps_inf) and
  s / sqrt(eps_inf on these frames). eps_inf = 1 + (4 pi / V) tr(dM_ind/dE) / 3 at clamped nuclei.
"""
import argparse
import ctypes
import json
import math
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from sseft import mbpol as MB, rigidmd as R  # noqa: E402

EPS_JOB5 = 1.6885                 # MB-pol's eps_inf (job 5)
MU0_DEBYE = 1.864                 # c = 1 in jobs 13-14
DEBYE_PER_EA = 4.803204
N_MOL = 64
RHO = 0.997
CSTAR = {"12 A": 1.070, "6 A": 1.054, "4.5 A": 1.006}        # jobs 13-14, registered construction
CSTAR_RANGE = (1.006, 1.13)                                  # with job 14's other constructions


def cubic_side(n_mol, rho=RHO):
    mass_g = n_mol * 18.01528 / 6.02214076e23
    return (mass_g / rho * 1e24) ** (1.0 / 3.0)


def dynamics_settings():
    import e4_data as E4D
    return {**E4D.DYNAMICS, "replicate": False}


def run_md_openmm(seed, frames, every_ps, equil_ps, T_K=300.0, platform="CPU"):
    import openmm as mm
    from openmm import app, unit
    L = cubic_side(N_MOL)
    cell = np.eye(3) * L
    rng = np.random.default_rng(np.random.SeedSequence([seed, N_MOL, 22122026, 1]))
    pos0 = MB.random_box(N_MOL, cell, rng, min_oo=2.5, min_any=1.5)
    top = app.Topology()
    chain = top.addChain()
    for k in range(N_MOL):
        res = top.addResidue("HOH", chain)
        o = top.addAtom("O", app.element.oxygen, res)
        h1 = top.addAtom("H1", app.element.hydrogen, res)
        h2 = top.addAtom("H2", app.element.hydrogen, res)
        top.addBond(o, h1); top.addBond(o, h2)
    top.setPeriodicBoxVectors(cell * unit.angstrom)
    ff = app.ForceField("tip4pew.xml")
    mod = app.Modeller(top, pos0 * unit.angstrom)
    mod.addExtraParticles(ff)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.6 * unit.nanometer,
                             rigidWater=True, constraints=None)
    integ = mm.LangevinMiddleIntegrator(T_K * unit.kelvin, 1.0 / unit.picosecond, 2.0 * unit.femtosecond)
    integ.setRandomNumberSeed(int(seed) + 7)
    sim = app.Simulation(mod.topology, system, integ, mm.Platform.getPlatformByName(platform))
    sim.context.setPositions(mod.positions)
    sim.minimizeEnergy(maxIterations=500)
    sim.context.setVelocitiesToTemperature(T_K * unit.kelvin, int(seed) + 11)
    real = [a.index for a in mod.topology.atoms() if a.element is not None]
    t0 = time.time()
    sim.step(int(round(equil_ps * 500)))
    print(f"TIP4P-Ew equilibration {equil_ps} ps, {time.time() - t0:.0f} s", flush=True)
    X = []
    for f in range(frames):
        sim.step(int(round(every_ps * 500)))
        p = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        mol = np.asarray(p)[real].reshape(-1, 3, 3)
        # whole molecules, O inside the cell
        d = mol - mol[:, :1]
        d -= np.round(d / L) * L
        mol = mol[:, :1] - np.floor(mol[:, :1] / L) * L + d
        X.append(mol.reshape(-1, 3))
    X = np.array(X)
    geo = X[0].reshape(-1, 3, 3)
    r1 = np.linalg.norm(geo[:, 1] - geo[:, 0], axis=1)
    ang = np.degrees(np.arccos(np.einsum("ki,ki->k", geo[:, 1] - geo[:, 0], geo[:, 2] - geo[:, 0])
                               / (r1 * np.linalg.norm(geo[:, 2] - geo[:, 0], axis=1))))
    print(f"geometry: r_OH {r1.mean():.5f} A (sd {r1.std():.1e}), HOH {ang.mean():.3f} deg", flush=True)
    r, g = R.rdf_oo(X, cell, dr=0.05)
    i1 = int(np.argmax(g * (r < 3.3)))
    return dict(positions=X, cell=cell, T=np.full(frames, T_K), seed=seed, rdf=np.stack([r, g]),
                g_peak=float(g[i1]), r_peak=float(r[i1]), sampler="TIP4P-Ew (OpenMM)")


def run_md(mbx, seed, frames, every_ps, equil_ps, warmup_ps=1.0, dt=2.0, tau_fs=100.0, T_K=300.0):
    L = cubic_side(N_MOL)
    cell = np.eye(3) * L
    pack_seq, md_seq = np.random.SeedSequence([seed, N_MOL, 22122026]).spawn(2)
    pos0 = MB.random_box(N_MOL, cell, np.random.default_rng(pack_seq), min_oo=2.5, min_any=1.5)
    dyn = MB.MBPol(mbx, settings=dynamics_settings())

    def force(p, c):
        e, g = dyn.energy_gradient_kcal(p, c)
        return e, -g

    md = R.RigidWaterMD(pos0, cell, force, dt_fs=0.5, T_K=T_K, tau_fs=50.0, seed=md_seq)
    md.init_velocities()
    t0 = time.time()
    md.run(int(round(warmup_ps * 1000 / 0.5)))
    print(f"warm-up {warmup_ps} ps: T {md.temperature():.0f} K, {time.time() - t0:.0f} s", flush=True)
    md.dt, md.tau = dt, tau_fs
    t0 = time.time()
    md.run(int(round(equil_ps * 1000 / dt)))
    print(f"equilibration {equil_ps} ps: T {md.temperature():.0f} K, E_pot {md.E_pot / N_MOL:.3f} kcal/mol per "
          f"molecule, {time.time() - t0:.0f} s", flush=True)
    X, T = [], []
    steps = int(round(every_ps * 1000 / dt))
    for f in range(frames):
        Ts = []
        md.run(steps, every=max(1, steps // 10), callback=lambda m: Ts.append(m.temperature()))
        X.append(md.positions())
        T.append(float(np.mean(Ts)) if Ts else md.temperature())
        print(f"frame {f}: T {T[-1]:.0f} K", flush=True)
    X = np.array(X)
    r, g = R.rdf_oo(X, cell, dr=0.05)
    i1 = int(np.argmax(g * (r < 3.3)))
    dyn.finalize()
    return dict(positions=X, cell=cell, T=np.array(T), seed=seed, rdf=np.stack([r, g]),
                g_peak=float(g[i1]), r_peak=float(r[i1]))


# ---- the Born charges ----

class Dipoles:
    """the cell dipole (e A) of MB-pol's permanent sites plus MBX's induced dipoles, under tin-foil Ewald."""

    def __init__(self, mbx):
        self.truth = MB.MBPol(mbx, settings={"replicate": False})
        m = MB.monomer_ang()
        s = self.truth.sites(m)                       # an isolated rigid monomer: O, H, H, M
        b = m[1] + m[2] - 2 * m[0]
        self.q = s["charges"].copy()
        self.gamma = float(2 * np.dot(s["xyz"][3] - m[0], b) / np.dot(b, b))
        self.mass = np.asarray(R.MASSES, float)
        lib = self.truth.lib
        D, I = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        lib.get_electrostatic_energy_decomp_pbc_.argtypes = [D, I, D, D, D]
        mu0 = self.mol_dipoles(m.reshape(1, 3, 3))[0]
        self.mu0 = float(np.linalg.norm(mu0))

    def site_xyz(self, mol):
        """(k, 4, 3): O, H, H and the M-site of whole molecules (k, 3, 3)."""
        bis = mol[:, 1] + mol[:, 2] - 2 * mol[:, 0]
        M = mol[:, 0] + 0.5 * self.gamma * bis
        return np.concatenate([mol, M[:, None]], axis=1)

    def com(self, mol):
        return np.einsum("a,kai->ki", self.mass, mol) / self.mass.sum()

    def mol_dipoles(self, mol):
        """permanent dipole of each molecule about its centre of mass, (k, 3) e A."""
        sx = self.site_xyz(mol) - self.com(mol)[:, None]
        return np.einsum("s,ksi->ki", self.q, sx)

    def induced(self, pos, cell):
        t = self.truth
        pos_e, cell_e, k = t._prep(pos, cell)
        assert k == 1
        nat, perm, ind = ctypes.c_int(len(pos_e)), ctypes.c_double(0.0), ctypes.c_double(0.0)
        t.lib.get_electrostatic_energy_decomp_pbc_(t._dp(pos_e.reshape(-1)), ctypes.byref(nat),
                                                   t._dp(cell_e.reshape(-1)), ctypes.byref(perm), ctypes.byref(ind))
        mu = t._site_arrays()[3]
        return mu.sum(axis=0)

    def total(self, pos, cell):
        mol = pos.reshape(-1, 3, 3)
        perm = np.einsum("s,ksi->i", self.q, self.site_xyz(mol))
        return perm + self.induced(pos, cell)


def rotation(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def born_frame(D, pos, cell, mols, delta, h):
    mol = pos.reshape(-1, 3, 3)
    com = D.com(mol)
    mu = D.mol_dipoles(mol)
    Z, Zt, Z0 = [], [], []
    for i in mols:
        zi, zti, z0i = np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))
        for b in range(3):
            e = np.eye(3)[b]
            Ms = []
            for sgn in (+1, -1):
                p = mol.copy()
                p[i] = com[i] + (p[i] - com[i]) @ rotation(e, sgn * delta).T
                Ms.append(D.total(p.reshape(-1, 3), cell))
            zi[:, b] = (Ms[0] - Ms[1]) / (2 * delta)
            Ms = []
            for sgn in (+1, -1):
                p = mol.copy()
                p[i] = p[i] + sgn * h * e
                Ms.append(D.total(p.reshape(-1, 3), cell))
            zti[:, b] = (Ms[0] - Ms[1]) / (2 * h)
            z0i[:, b] = np.cross(e, mu[i])
        Z.append(zi); Zt.append(zti); Z0.append(z0i)
    return np.array(Z), np.array(Zt), np.array(Z0)


def mol_frame(mol):
    """rows: x in plane (H1 - H2), y out of plane, z along the bisector (the dipole's axis)."""
    z = mol[:, 1] + mol[:, 2] - 2 * mol[:, 0]
    z /= np.linalg.norm(z, axis=1)[:, None]
    x = mol[:, 1] - mol[:, 2]
    x -= np.einsum("ki,ki->k", x, z)[:, None] * z
    x /= np.linalg.norm(x, axis=1)[:, None]
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def self_check(D, pos, cell, delta):
    """the permanent part's rotation derivative against e_b x mu0 (the bare Born charges), molecule 0."""
    mol = pos.reshape(-1, 3, 3)
    com, mu = D.com(mol), D.mol_dipoles(mol)
    err = 0.0
    for b in range(3):
        e = np.eye(3)[b]
        Ms = []
        for sgn in (+1, -1):
            p = mol.copy()
            p[0] = com[0] + (p[0] - com[0]) @ rotation(e, sgn * delta).T
            Ms.append(np.einsum("s,ksi->i", D.q, D.site_xyz(p)))
        err = max(err, float(np.abs((Ms[0] - Ms[1]) / (2 * delta) - np.cross(e, mu[0])).max()))
    return err


def born(mbx, frames_path, out, n_frames, n_mols, delta, h, seed):
    F = np.load(frames_path)
    X, cell = F["positions"], F["cell"]
    D = Dipoles(mbx)
    V = float(abs(np.linalg.det(cell)))
    rng = np.random.default_rng(seed)
    print(f"MB-pol rigid monomer: |mu0| {D.mu0:.5f} e A = {D.mu0 * DEBYE_PER_EA:.4f} D; site q {D.q.round(5).tolist()}, "
          f"M-site gamma {D.gamma:.5f}", flush=True)
    chk = self_check(D, X[0], cell, delta)
    print(f"self-check, the permanent part's rotation derivative against e x mu0: max error {chk:.1e} e A", flush=True)
    t0 = time.time()
    D.total(X[0], cell)
    t_eval = time.time() - t0
    print(f"one evaluation {t_eval:.2f} s", flush=True)

    num = den = 0.0
    s_frames, eps_frames, rows = [], [], []
    perp2 = tot2 = trans2 = bare2 = 0.0
    Zmol_sum, Z0mol_sum, nmol_tot = np.zeros((3, 3)), np.zeros((3, 3)), 0
    for f in range(min(n_frames, len(X))):
        t0 = time.time()
        pos = X[f]
        mols = np.sort(rng.choice(N_MOL, size=min(n_mols, N_MOL), replace=False))
        Z, Zt, Z0 = born_frame(D, pos, cell, mols, delta, h)
        nf, df = float(np.sum(Z0 * Z)), float(np.sum(Z0 * Z0))
        num += nf; den += df
        s_f = nf / df
        s_frames.append(s_f)
        resid = Z - s_f * Z0
        perp2 += float(np.sum(resid ** 2)); tot2 += float(np.sum(Z ** 2))
        trans2 += float(np.sum(Zt ** 2)); bare2 += float(np.sum(Z0 ** 2))
        Rm = mol_frame(pos.reshape(-1, 3, 3)[mols])
        Zmol_sum += np.einsum("kai,kij,kbj->ab", Rm, Z, Rm)
        Z0mol_sum += np.einsum("kai,kij,kbj->ab", Rm, Z0, Rm)
        nmol_tot += len(mols)
        Rr = D.truth.induced_response(pos, cell)
        eps = 1.0 + 4.0 * math.pi / V * float(np.trace(Rr)) / 3.0
        eps_frames.append(eps)
        rows.append(dict(frame=f, s=s_f, eps_inf=eps, n_mols=len(mols), seconds=time.time() - t0))
        print(f"frame {f}: s {s_f:.4f}, eps_inf {eps:.4f}, {len(mols)} molecules, {time.time() - t0:.0f} s",
              flush=True)

    s = num / den
    s_arr = np.array(s_frames)
    s_sem = float(s_arr.std(ddof=1) / math.sqrt(len(s_arr))) if len(s_arr) > 1 else float("nan")
    eps = float(np.mean(eps_frames))
    res = dict(
        s=s, s_sem=s_sem, s_frames=s_frames,
        c_pred_job5_eps=s / math.sqrt(EPS_JOB5), c_pred_frames_eps=s / math.sqrt(eps),
        c_pred_sem=s_sem / math.sqrt(EPS_JOB5),
        eps_inf_frames=eps_frames, eps_inf_mean=eps, eps_inf_job5=EPS_JOB5,
        perp_fraction=math.sqrt(perp2 / tot2), translational_over_bare_rms=math.sqrt(trans2 / bare2),
        Z_mol_mean=(Zmol_sum / nmol_tot).tolist(), Z0_mol_mean=(Z0mol_sum / nmol_tot).tolist(),
        mu0_eA=D.mu0, mu0_D=D.mu0 * DEBYE_PER_EA, self_check_max_err=chk,
        cstar_measured=CSTAR, cstar_range=CSTAR_RANGE,
        s_needed=[CSTAR_RANGE[0] * math.sqrt(EPS_JOB5), CSTAR_RANGE[1] * math.sqrt(EPS_JOB5)],
        settings=dict(delta_rad=delta, h_A=h, frames=frames_path, n_frames=len(rows), mols_per_frame=n_mols,
                      seed=seed, mbx=dict(D.truth.settings), eval_seconds=t_eval),
        rows=rows)
    lo, hi = CSTAR_RANGE
    c = res["c_pred_job5_eps"]
    res["verdict"] = ("pass" if lo <= c <= hi else "near" if lo - 0.10 <= c <= hi + 0.10 else "fail")
    D.truth.finalize()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("s", "s_sem", "c_pred_job5_eps", "c_pred_frames_eps", "eps_inf_mean",
                                          "perp_fraction", "translational_over_bare_rms", "verdict")}, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("md")
    m.add_argument("--mbx", required=True)
    m.add_argument("--seed", type=int, default=901)
    m.add_argument("--frames", type=int, default=8)
    m.add_argument("--every_ps", type=float, default=1.0)
    m.add_argument("--equil_ps", type=float, default=8.0)
    m.add_argument("--out", required=True)
    o = sub.add_parser("md_openmm")
    o.add_argument("--seed", type=int, default=902)
    o.add_argument("--frames", type=int, default=8)
    o.add_argument("--every_ps", type=float, default=2.0)
    o.add_argument("--equil_ps", type=float, default=20.0)
    o.add_argument("--out", required=True)
    b = sub.add_parser("born")
    b.add_argument("--mbx", required=True)
    b.add_argument("--frames", required=True)
    b.add_argument("--n_frames", type=int, default=8)
    b.add_argument("--mols", type=int, default=64, help="molecules per frame (a random subset if fewer than 64)")
    b.add_argument("--delta", type=float, default=2e-3, help="rotation step, rad")
    b.add_argument("--h", type=float, default=2e-3, help="translation step, A")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd in ("md", "md_openmm"):
        if a.cmd == "md":
            res = run_md(a.mbx, a.seed, a.frames, a.every_ps, a.equil_ps)
        else:
            res = run_md_openmm(a.seed, a.frames, a.every_ps, a.equil_ps)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        np.savez(a.out, **res)
        print(f"g_OO first peak {res['g_peak']:.2f} at {res['r_peak']:.2f} A; written {a.out}")
    else:
        born(a.mbx, a.frames, a.out, a.n_frames, a.mols, a.delta, a.h, a.seed)


if __name__ == "__main__":
    main()
