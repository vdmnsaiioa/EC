"""
flex_data.py -- Phase B's training structures and their labels (notes/phase-b-flex.md, 17 Dec 2026).

    python scripts/flex_data.py sample --size 64 --seed 0 [--ps 250]     # path-integral MD (OpenMM, q-TIP4P/F): cells
    python scripts/flex_data.py sample --size 256 --seed 0 [--ps 100]    #   and the box the clusters are cut from
    python scripts/flex_data.py cut                                      # the sets: data/e4/flex/{clusters,cells}.npz
    python scripts/flex_data.py refs --backend gpu                       # one monomer at the labels' settings
    python scripts/flex_data.py label --shard 0 --shards 10 --backend gpu  # gpu4pyscf at A1's settings, resumable
    python scripts/flex_data.py assemble                                 # results/flex_data/labels_a1.npz
    python scripts/flex_data.py cell-inputs K / cell-parse K             # VASP on the cells, A1's way (CPU)
    python scripts/flex_data.py d3                                       # (env d3) the clusters' and cells' D3
    python scripts/flex_data.py cut-test                                 # Phase B's test structures (no labels)
    python scripts/flex_data.py label --test ... / cell-inputs K --test / eps-inputs K   # after the registration

The sampler (Vadic, 17 Dec, in place of the design's MB-pol in MBX under i-PI). Ring-polymer MD (OpenMM's
RPMDIntegrator, PILE thermostat) of q-TIP4P/F water (Habershon, Markland and Manolopoulos, J. Chem. Phys. 131,
024501 (2009)): flexible, made for path integrals, 32 beads at 300 K, at 0.997 g/cm^3 (the model's own 298 K density,
the paper's NVT state). Each bead is a whole configuration of the box with quantum-broadened O-H lengths and angles,
the spread the monomer surfaces' range was widened for (0.65-1.45 A, 65-145 degrees). The sampler only chooses the
geometries; their labels are revPBE0's. q-TIP4P/F as built here (QTIP4PF):
  O-H     D_r [a^2 dr^2 - a^3 dr^3 + 7/12 a^4 dr^4], dr = r - r_eq; D_r 116.09 kcal/mol, a 2.287 1/A, r_eq 0.9419 A
  H-O-H   k_theta/2 (theta - theta_eq)^2; k_theta 87.85 kcal/mol/rad^2, theta_eq 107.4 degrees
  LJ O-O  epsilon 0.1852 kcal/mol, sigma 3.1589 A (TIP4P/2005's), between molecules only
  charges +q_M/2 on each H, -q_M on M = gamma r_O + (1 - gamma)(r_H1 + r_H2)/2; q_M 1.1128 e, gamma 0.73612
          (TIP4P/2005's: O-M 0.1546 A at its geometry); no electrostatics within a molecule; PME, 9 A cut-off
          (6 A in the 64-molecule box, whose half-side is 6.2 A)
The reciprocal-space part is contracted to the centroid (ring-polymer contraction, Markland and Manolopoulos 2008),
--contract 0 for none. The time step is 0.5 fs (the paper's intermolecular one; the free ring polymer is propagated
exactly in its normal modes).

Seeds below TEST_SEED are training's; a seed from TEST_SEED on is kept for Phase B's test sets, which are cut only
after their registration (cut refuses them).

The sets (SETS; from two 256-molecule runs, cells from two 64-molecule runs; one bead of one frame per structure):
  train        2-6 molecules, 400 a size, half compact (a molecule and its nearest by O-O), half sparse (others within
               9 A), as job 18's that A1 labelled
  large        12 and 16 molecules, compact, 400 a size (the liquid's environment around a central molecule)
  calibration  60 compact clusters of 3-6 molecules, with alpha (finite fields), as job 18's
  calibration_large  20 compact clusters of 16, with alpha: the condensed-phase response
  cells        210 cells of 64 molecules, frames at least 2 ps apart, for VASP (A1's count)
Every molecule of every structure lies inside the surfaces' range (fit_revpbe0.json) or the structure is not taken.
Every tenth structure of a set is marked valid.

The labels: job 19's labeller (e4_ions.label) at A1's settings, on gpu4pyscf: E, F, the dipole; alpha for the
calibration sets. assemble turns them into what sseft.flexible trains on: the interaction energy and forces with each
molecule's E1 at its own geometry taken off (flexible_labels, e0 from refs' monomer on the same backend), without D3
and, when the dftd3 package is there, with the intermolecular two-body D3 (zero and BJ) beside.
"""
import argparse
import glob
import json
import math
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

DATA = "data/e4/flex"
OUT = "results/flex_data"
FIT = "results/flex/fit_revpbe0.json"
BOHR = 0.529177210903
KCAL = 4.184                                              # kJ per kcal
TEST_SEED = 100
QTIP4PF = {"D_r": 116.09, "a_r": 2.287, "r_eq": 0.9419, "k_theta": 87.85, "theta_eq": 107.4, "epsilon": 0.1852,
           "sigma": 3.1589, "q_M": 1.1128, "gamma": 0.73612}     # kcal/mol, A, degrees, e (the 2009 paper's Table I)
MASS = (15.9994, 1.008, 1.008)
DENSITY = 0.997                                           # g/cm^3
SETS = {
    "train": {"sizes": (2, 3, 4, 5, 6), "per": 400, "compact_share": 0.5},
    "large": {"sizes": (12, 16), "per": 400, "compact_share": 1.0},
    "calibration": {"sizes": (3, 4, 5, 6), "per": 15, "compact_share": 1.0, "alpha": True},
    "calibration_large": {"sizes": (16,), "per": 20, "compact_share": 1.0, "alpha": True},
}
N_CELLS = 210
CELL_GAP_PS = 2.0
SPARSE_R = 9.0


def box_side(n):
    """A: the cubic box of n waters at DENSITY."""
    return (n * 18.01528 / (DENSITY * 6.02214076e23)) ** (1 / 3) * 1e8


# ------------------------------------------------------------------------------------------------- the model
def qtip4pf_system(n, L, cutoff=None, contract=1, Lz=None):
    """an OpenMM System of n q-TIP4P/F waters in a cubic box of side L (A): particles O, H, H, M a molecule (M a
    virtual site); the reciprocal space in force group 1 (contracted when contract > 0).  Lz (20 Dec, B3's slabs,
    scripts/phaseb_interface.py): the box's side along z instead of L, the vacuum above a slab."""
    import openmm as mm
    p = QTIP4PF
    s = mm.System()
    Ln = L / 10.0
    Lzn = (Lz if Lz is not None else L) / 10.0
    s.setDefaultPeriodicBoxVectors(mm.Vec3(Ln, 0, 0), mm.Vec3(0, Ln, 0), mm.Vec3(0, 0, Lzn))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    cut = cutoff if cutoff is not None else min(9.0, 0.5 * L - 0.01)
    nb.setCutoffDistance(cut / 10.0)
    nb.setUseDispersionCorrection(True)
    nb.setReciprocalSpaceForceGroup(1 if contract else 0)
    bond = mm.CustomBondForce("D*(a^2*dr^2 - a^3*dr^3 + 7/12*a^4*dr^4); dr=r-req")
    bond.addGlobalParameter("D", p["D_r"] * KCAL)
    bond.addGlobalParameter("a", p["a_r"] * 10.0)
    bond.addGlobalParameter("req", p["r_eq"] / 10.0)
    ang = mm.HarmonicAngleForce()
    g = p["gamma"]
    for _ in range(n):
        i = s.addParticle(MASS[0])
        s.addParticle(MASS[1])
        s.addParticle(MASS[2])
        s.addParticle(0.0)
        s.setVirtualSite(i + 3, mm.ThreeParticleAverageSite(i, i + 1, i + 2, g, (1 - g) / 2, (1 - g) / 2))
        nb.addParticle(0.0, p["sigma"] / 10.0, p["epsilon"] * KCAL)
        nb.addParticle(p["q_M"] / 2, 1.0, 0.0)
        nb.addParticle(p["q_M"] / 2, 1.0, 0.0)
        nb.addParticle(-p["q_M"], 1.0, 0.0)
        for a in range(4):
            for b in range(a + 1, 4):
                nb.addException(i + a, i + b, 0.0, 1.0, 0.0)
        bond.addBond(i, i + 1)
        bond.addBond(i, i + 2)
        ang.addAngle(i + 1, i, i + 2, math.radians(p["theta_eq"]), p["k_theta"] * KCAL)
    for f in (nb, bond, ang):
        s.addForce(f)
    return s


def with_m(W):
    """(n, 4, 3): waters (n, 3, 3) with their M-sites."""
    g = QTIP4PF["gamma"]
    W = np.asarray(W, float)
    return np.concatenate([W, (g * W[:, 0] + (1 - g) / 2 * (W[:, 1] + W[:, 2]))[:, None]], axis=1)


def start_box(n, L, seed):
    """(n, 3, 3) A: n waters at TIP4P-Ew's geometry from OpenMM's water box, their centres scaled into the side L."""
    import openmm.app as app
    import openmm.unit as u
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(app.ForceField("amber14/tip4pew.xml"), model="tip4pew", numAdded=n)
    X = np.asarray(mod.positions.value_in_unit(u.angstrom))
    W = np.array([[X[a.index] for a in r.atoms() if a.name in ("O", "H1", "H2")] for r in mod.topology.residues()])
    L0 = mod.topology.getUnitCellDimensions()[0].value_in_unit(u.angstrom)
    return W - W[:, :1] + W[:, :1] * (L / L0)


# --------------------------------------------------------------------------------------------------- sampling
def run_sample(a):
    """ring-polymer MD of a box of --size q-TIP4P/F waters: a classical equilibration (minimised, then --classical_ps
    with a Langevin thermostat), every bead started there, --equil_ps of RPMD, then --ps more with every bead's
    O, H, H saved each --every ps (float32, A, molecules whole). A checkpoint every --ckpt_min minutes and a stop
    before --max_hours; sent again, the run continues where it stopped."""
    import openmm as mm
    import openmm.unit as u
    if a.seed >= TEST_SEED and not getattr(a, "test", False):
        raise SystemExit(f"seed {a.seed}: seeds from {TEST_SEED} are Phase B's test sets' (--test to sample them)")
    os.makedirs(DATA, exist_ok=True)
    tag = f"md_n{a.size}_s{a.seed}"
    dest, ckpt = os.path.join(DATA, tag + ".npz"), os.path.join(DATA, tag + ".ckpt.npz")
    L = box_side(a.size)
    t0 = time.time()
    meta = {"size": a.size, "seed": a.seed, "beads": a.beads, "T_K": a.temperature, "dt_fs": a.dt, "every_ps": a.every,
            "ps": a.ps, "equil_ps": a.equil_ps, "box_A": L, "contract": a.contract, "model": "q-TIP4P/F",
            "params": QTIP4PF, "density_g_cm3": DENSITY}
    steps_per_frame = int(round(a.every * 1000 / a.dt))
    n_frames = int(round(a.ps / a.every))
    frames, done_steps = [], 0
    if os.path.exists(dest) and not os.path.exists(ckpt):
        print(f"{dest}: sampled already")
        return
    system = qtip4pf_system(a.size, L, contract=a.contract)
    plat = mm.Platform.getPlatformByName(a.platform)
    props = {"Threads": str(a.threads)} if a.platform == "CPU" else {}
    contractions = {1: 1} if a.contract else {}
    integ = mm.RPMDIntegrator(a.beads, a.temperature * u.kelvin, a.friction / u.picosecond, a.dt * u.femtosecond,
                              contractions)
    integ.setRandomNumberSeed(1000 + a.seed)
    ctx = mm.Context(system, integ, plat, props)
    ctx.setPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    if os.path.exists(ckpt):
        c = np.load(ckpt, allow_pickle=False)
        if c["positions"].shape[0] != a.beads:
            raise SystemExit(f"{ckpt}: {c['positions'].shape[0]} beads, not {a.beads}")
        for k in range(a.beads):
            integ.setPositions(k, c["positions"][k] * u.nanometer)
            integ.setVelocities(k, c["velocities"][k] * u.nanometer / u.picosecond)
        done_steps = int(c["done_steps"])
        if os.path.exists(dest):
            frames = list(np.load(dest, allow_pickle=False)["beads"])
        print(f"continuing {tag}: {len(frames)} frames, {done_steps} sampling steps done")
    else:
        P0 = classical_start(system, a, L, plat, props)
        for k in range(a.beads):
            integ.setPositions(k, P0 * u.nanometer)
        integ.step(int(round(a.equil_ps * 1000 / a.dt)))
        print(f"{tag}: RPMD equilibrated ({a.equil_ps} ps)  [{time.time() - t0:.0f} s]", flush=True)
    last = time.time()

    def save(final):
        B = np.asarray(frames, np.float32)
        np.savez(dest + ".tmp.npz", beads=B, box=np.array(L), time_ps=np.arange(1, len(B) + 1) * a.every,
                 meta=np.array(json.dumps({**meta, "frames": len(B), "seconds": time.time() - t0,
                                           "complete": final, "written": time.strftime("%Y-%m-%d %H:%M")})))
        os.replace(dest + ".tmp.npz", dest)
        if final:
            if os.path.exists(ckpt):
                os.remove(ckpt)
            return
        pos = np.array([integ.getState(k, getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
                        for k in range(a.beads)])
        vel = np.array([integ.getState(k, getVelocities=True).getVelocities(asNumpy=True)
                        .value_in_unit(u.nanometer / u.picosecond) for k in range(a.beads)])
        np.savez(ckpt + ".tmp.npz", positions=pos, velocities=vel, done_steps=np.array(done_steps))
        os.replace(ckpt + ".tmp.npz", ckpt)

    while len(frames) < n_frames:
        integ.step(steps_per_frame)
        done_steps += steps_per_frame
        frames.append(np.array([whole(integ.getState(k, getPositions=True).getPositions(asNumpy=True)
                                      .value_in_unit(u.angstrom), L) for k in range(a.beads)]))
        if time.time() - last > 60 * a.ckpt_min or time.time() - t0 > 3600 * a.max_hours:
            save(False)
            last = time.time()
            print(f"  {len(frames)}/{n_frames} frames  [{time.time() - t0:.0f} s]", flush=True)
            if time.time() - t0 > 3600 * a.max_hours:
                print(f"{tag}: stopped on the clock at {len(frames)} frames; send it again to continue")
                return
    save(True)
    B = np.asarray(frames)
    r = np.linalg.norm(B[:, :, :, 1:] - B[:, :, :, :1], axis=-1)
    print(f"{dest}: {len(B)} frames x {a.beads} beads of {a.size} waters; O-H {r.mean():.4f} A (sd {r.std():.4f}), "
          f"range {r.min():.3f}-{r.max():.3f}  [{time.time() - t0:.0f} s]")


def whole(X, L):
    """(n, 3, 3) A: the O, H, H of each water from OpenMM's positions (4n, 3), each H at its image nearest its O (the
    integrator does not wrap, so this only guards).  L the cubic side, or the box's three sides (B3's slabs)."""
    W = np.asarray(X, float).reshape(-1, 4, 3)[:, :3].copy()
    L = np.asarray(L, float)
    d = W[:, 1:] - W[:, :1]
    W[:, 1:] = W[:, :1] + d - np.round(d / L) * L
    return W


def classical_start(system, a, L, plat, props, W=None):
    """(4n, 3) nm: the start box, or the waters W (n, 3, 3) A, minimised and run --classical_ps classically (Langevin,
    0.5 fs)."""
    import openmm as mm
    import openmm.unit as u
    integ = mm.LangevinMiddleIntegrator(a.temperature * u.kelvin, 1.0 / u.picosecond, 0.5 * u.femtosecond)
    integ.setRandomNumberSeed(2000 + a.seed)
    ctx = mm.Context(system, integ, plat, props)
    ctx.setPositions(with_m(start_box(a.size, L, a.seed) if W is None else W).reshape(-1, 3) / 10.0 * u.nanometer)
    ctx.computeVirtualSites()
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 2000)
    ctx.setVelocitiesToTemperature(a.temperature * u.kelvin, 3000 + a.seed)
    integ.step(int(round(a.classical_ps * 2000)))
    return ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)


# ---------------------------------------------------------------------------------------------------- the sets
def _mi(d, L):
    return d - np.round(d / L) * L


def surfaces(path=FIT):
    from sseft.monomer import MonomerSurfaces
    return MonomerSurfaces.load(path)


def inside(S, mols):
    """every molecule (n, 3, 3) A inside the surfaces' range."""
    return bool(np.all(S.in_range(np.asarray(mols, float) / BOHR)))


def make_cluster(W, L, centre, n, compact, rng):
    """(n, 3, 3) A: the molecule `centre` of a bead's box W (m, 3, 3) and n - 1 others, compact (its nearest by O-O
    minimum image) or sparse (drawn within SPARSE_R), each placed at its image nearest the centre; None if too few."""
    d = _mi(W[:, 0] - W[centre, 0], L)
    r = np.linalg.norm(d, axis=1)
    r[centre] = np.inf
    if compact:
        pick = np.argsort(r)[:n - 1]
    else:
        near = np.flatnonzero(r < SPARSE_R)
        if len(near) < n - 1:
            return None
        pick = rng.choice(near, n - 1, replace=False)
    out = [W[centre]] + [W[j] - W[j, 0] + W[centre, 0] + d[j] for j in pick]
    return np.asarray(out) - W[centre, 0]


def frames_of(size, seeds=None):
    """[(file, beads (F, B, n, 3, 3) A, L)] of the training seeds' runs at this size."""
    out = []
    for f in sorted(glob.glob(os.path.join(DATA, f"md_n{size}_s*.npz"))):
        if f.endswith(".ckpt.npz"):
            continue
        seed = int(f.rsplit("_s", 1)[1].split(".")[0])
        if seed >= TEST_SEED or (seeds is not None and seed not in seeds):
            continue
        d = np.load(f, allow_pickle=False)
        out.append((f, np.asarray(d["beads"]), float(d["box"])))
    return out


def run_cut(a):
    """the training sets from the training seeds' runs: data/e4/flex/clusters.npz and cells.npz."""
    rng = np.random.default_rng(a.seed)
    S = surfaces()
    big, small = frames_of(256), frames_of(64)
    if not big or not small:
        raise SystemExit("sample first: two 256-molecule runs (clusters) and two 64-molecule runs (cells)")
    items, rejected = [], 0
    for name, spec in SETS.items():
        for n in spec["sizes"]:
            n_compact = int(round(spec["per"] * spec["compact_share"]))
            for compact, want in ((True, n_compact), (False, spec["per"] - n_compact)):
                got = 0
                for _ in range(100 * max(want, 1)):
                    if got == want:
                        break
                    r = int(rng.integers(len(big)))
                    f, B, L = big[r]
                    fi, bi, ci = (int(rng.integers(x)) for x in B.shape[:3])
                    c = make_cluster(B[fi, bi], L, ci, n, compact, rng)
                    if c is None:
                        continue
                    if not inside(S, c):
                        rejected += 1
                        continue
                    items.append({"set": name, "n": n, "kind": "compact" if compact else "sparse", "positions": c,
                                  "source": f"{os.path.basename(f)}:{fi}:{bi}:{ci}"})
                    got += 1
                if got < want:
                    raise SystemExit(f"{name}, {n} molecules: only {got} of {want}")
    for s in SETS:
        k = 0
        for c in items:
            if c["set"] == s:
                c["valid"] = (k % 10 == 9)
                k += 1
    off = np.cumsum([0] + [3 * c["n"] for c in items])
    os.makedirs(DATA, exist_ok=True)
    np.savez(os.path.join(DATA, "clusters.npz"), positions=np.concatenate([c["positions"].reshape(-1, 3) for c in items]),
             offsets=off, n=np.array([c["n"] for c in items]), set=np.array([c["set"] for c in items]),
             kind=np.array([c["kind"] for c in items]), valid=np.array([c["valid"] for c in items]),
             source=np.array([c["source"] for c in items]),
             meta=np.array(json.dumps({"seed": a.seed, "sets": SETS, "fit": FIT, "rejected_outside": rejected,
                                       "runs": [os.path.basename(f) for f, _, _ in big],
                                       "written": time.strftime("%Y-%m-%d %H:%M")})))
    cells, src, rej_c = [], [], 0
    pool = [(f, B, L, fi) for f, B, L in small for fi in range(len(B))]
    every = [B for _, B, _ in small]
    gap = max(1, int(round(CELL_GAP_PS / float(np.load(small[0][0])["time_ps"][0]))))
    pool = [(f, B, L, fi) for f, B, L, fi in pool if fi % gap == gap - 1]
    for j in rng.permutation(len(pool)):
        if len(cells) == N_CELLS:
            break
        f, B, L, fi = pool[j]
        bi = int(rng.integers(B.shape[1]))
        W = B[fi, bi].astype(float)
        if not inside(S, W):
            rej_c += 1
            continue
        W = W - np.floor(W[:, :1] / L) * L                   # each O in the cell, the molecule whole
        cells.append(W)
        src.append(f"{os.path.basename(f)}:{fi}:{bi}")
    if len(cells) < N_CELLS:
        raise SystemExit(f"cells: only {len(cells)} of {N_CELLS} frames {CELL_GAP_PS} ps apart; sample longer")
    L = small[0][2]
    np.savez(os.path.join(DATA, "cells.npz"), positions=np.asarray(cells).reshape(len(cells), -1, 3),
             cell=np.eye(3) * L, source=np.array(src), valid=np.arange(len(cells)) % 10 == 9,
             meta=np.array(json.dumps({"seed": a.seed, "n": N_CELLS, "gap_ps": CELL_GAP_PS, "rejected_outside": rej_c,
                                       "runs": [os.path.basename(f) for f, _, _ in small], "frames": len(every)})))
    from collections import Counter
    print(f"{DATA}/clusters.npz: {len(items)} clusters {dict(Counter(c['set'] for c in items))}, {rejected} drawn "
          f"outside the surfaces' range and redrawn; cells.npz: {len(cells)} cells of 64 ({rej_c} redrawn)")


def load_clusters(path=None):
    """the clusters of clusters.npz (or path: test_clusters.npz), each {positions A, n, set, valid, alpha}: alpha, the
    polarisability wanted (the calibration sets; a test set's own flag)."""
    d = np.load(path or os.path.join(DATA, "clusters.npz"), allow_pickle=False)
    off = d["offsets"]
    out = []
    for i in range(len(off) - 1):
        st = str(d["set"][i])
        out.append({"positions": np.asarray(d["positions"][off[i]:off[i + 1]], float), "n": int(d["n"][i]), "set": st,
                    "valid": bool(d["valid"][i]) if "valid" in d.files else False,
                    "alpha": bool(d["alpha"][i]) if "alpha" in d.files else st.startswith("calibration")})
    return out


# ------------------------------------------------------------------------------------------------- the test sets
REGISTRATION = "notes/phaseb-registration.md"
TEST_SETS = {                                          # compact clusters from the test seeds' 256-molecule runs
    "test_6": {"n": 6, "count": 16, "alpha": 16},
    "test_16": {"n": 16, "count": 16, "alpha": 16},
    "test_32": {"n": 32, "count": 16, "alpha": 8},      # A2a's sizes; the first 8 of 32 with alpha, as A2a
}
TEST_PAIRS = {"n": 8, "pairs": 8, "gaps_A": (12.0, 20.0, 30.0)}   # job 17's 8 + 8, at the closest atoms' gaps
N_TEST_CELLS, N_TEST_EPS = 30, 10                      # A2a's 30 test cells; the first 10 also LCALCEPS (T3a, T5)
TEST_CLUSTERS, TEST_CELLS = "test_clusters.npz", "test_cells.npz"


def require_registration():
    """refuse a test label until Phase B's registration is a commit (e4_a3.registration's rule, on REGISTRATION)."""
    import e4_a3
    rec = e4_a3.registration(REPO, REGISTRATION)
    if not rec["registered"]:
        raise SystemExit(f"a Phase B test label waits for the registration: {rec['why']}")
    return rec


def test_frames(size):
    """[(file, beads, L)] of the test seeds' runs at this size (seed >= TEST_SEED); never the training's."""
    out = []
    for f in sorted(glob.glob(os.path.join(DATA, f"md_n{size}_s*.npz"))):
        if f.endswith(".ckpt.npz"):
            continue
        if int(f.rsplit("_s", 1)[1].split(".")[0]) < TEST_SEED:
            continue
        d = np.load(f, allow_pickle=False)
        if "meta" in d.files and not json.loads(str(d["meta"])).get("complete", True):
            raise SystemExit(f"{f}: the run is not complete; finish it first")
        out.append((f, np.asarray(d["beads"]), float(d["box"])))
    return out


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])


def place_at_gap(A, B, u, gap, tol=1e-6):
    """B (3m, 3) translated along the unit vector u from A's centroid so that the closest atoms of A and B are gap A
    apart (bisection on the centroid distance)."""
    B0 = B - B.mean(0) + A.mean(0)
    dmin = lambda t: np.linalg.norm(A[:, None] - (B0 + t * u)[None], axis=-1).min()     # noqa: E731
    lo, hi = 0.0, gap + 2 * (np.linalg.norm(A - A.mean(0), axis=1).max() + np.linalg.norm(B - B.mean(0), axis=1).max())
    while dmin(lo) > gap:
        lo -= 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if dmin(mid) < gap else (lo, mid)
        if hi - lo < tol:
            break
    return B0 + hi * u


def run_cut_test(a):
    """Phase B's test structures from the test seeds' runs only (positions; no label until the registration):
    data/e4/flex/test_clusters.npz -- TEST_SETS' compact clusters (each from its own frame), and TEST_PAIRS: pairs of
    compact 8-molecule clusters from different frames, B turned at random, at each gap of the closest atoms, with their
    singles -- and test_cells.npz: N_TEST_CELLS cells of 64 at least 2 ps apart, the first N_TEST_EPS marked eps. Every
    molecule inside the surfaces' range, or drawn again."""
    rng = np.random.default_rng(a.seed)
    S = surfaces()
    big, small = test_frames(256), test_frames(64)
    if not big or not small:
        raise SystemExit("sample the test seeds first: sample --size 256 --seed 100 --test (and 101), the same at 64")
    used, items, redrawn = set(), [], 0

    def draw(n):
        nonlocal redrawn
        for _ in range(10000):
            r = int(rng.integers(len(big)))
            f, B, L = big[r]
            fi = int(rng.integers(B.shape[0]))
            if (r, fi) in used:
                continue
            c = make_cluster(B[fi, int(rng.integers(B.shape[1]))], L, int(rng.integers(B.shape[2])), n, True, rng)
            if not inside(S, c):
                redrawn += 1
                continue
            used.add((r, fi))
            return c.reshape(-1, 3), f"{os.path.basename(f)}:{fi}"
        raise SystemExit(f"no frame left for a {n}-molecule test cluster: sample longer")

    for name, spec in TEST_SETS.items():
        for j in range(spec["count"]):
            P, src = draw(spec["n"])
            items.append({"set": name, "positions": P, "alpha": j < spec["alpha"], "source": src, "pair": -1,
                          "gap": np.nan, "role": "cluster"})
    for p in range(TEST_PAIRS["pairs"]):
        A, sa = draw(TEST_PAIRS["n"])
        B, sb = draw(TEST_PAIRS["n"])
        B = (B - B.mean(0)) @ random_rotation(rng).T
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        placed = [place_at_gap(A, B, u, g) for g in TEST_PAIRS["gaps_A"]]
        items.append({"set": "test_singles", "positions": A, "alpha": False, "source": sa, "pair": p, "gap": np.nan,
                      "role": "A"})
        items.append({"set": "test_singles", "positions": placed[0], "alpha": False, "source": sb, "pair": p,
                      "gap": np.nan, "role": "B"})
        for g, Bg in zip(TEST_PAIRS["gaps_A"], placed):
            items.append({"set": "test_pairs", "positions": np.concatenate([A, Bg]), "alpha": False,
                          "source": f"{sa}+{sb}", "pair": p, "gap": g, "role": "pair"})
    off = np.cumsum([0] + [len(c["positions"]) for c in items])
    np.savez(os.path.join(DATA, TEST_CLUSTERS), positions=np.concatenate([c["positions"] for c in items]),
             offsets=off, n=np.array([len(c["positions"]) // 3 for c in items]), set=np.array([c["set"] for c in items]),
             alpha=np.array([c["alpha"] for c in items]), pair=np.array([c["pair"] for c in items]),
             gap=np.array([c["gap"] for c in items]), role=np.array([c["role"] for c in items]),
             source=np.array([c["source"] for c in items]),
             meta=np.array(json.dumps({"seed": a.seed, "sets": TEST_SETS, "pairs": TEST_PAIRS, "fit": FIT,
                                       "redrawn_outside": redrawn, "runs": [os.path.basename(f) for f, _, _ in big],
                                       "written": time.strftime("%Y-%m-%d %H:%M")})))
    pool = [(f, B, L, fi) for f, B, L in small for fi in range(len(B))]
    every = float(np.load(small[0][0])["time_ps"][0])
    gap = max(1, int(round(CELL_GAP_PS / every)))
    pool = [x for x in pool if x[3] % gap == gap - 1]
    cells, src, rej = [], [], 0
    for j in rng.permutation(len(pool)):
        if len(cells) == N_TEST_CELLS:
            break
        f, B, L, fi = pool[j]
        bi = int(rng.integers(B.shape[1]))
        W = B[fi, bi].astype(float)
        if not inside(S, W):
            rej += 1
            continue
        cells.append(W - np.floor(W[:, :1] / L) * L)
        src.append(f"{os.path.basename(f)}:{fi}:{bi}")
    if len(cells) < N_TEST_CELLS:
        raise SystemExit(f"test cells: only {len(cells)} of {N_TEST_CELLS} frames {CELL_GAP_PS} ps apart; sample longer")
    np.savez(os.path.join(DATA, TEST_CELLS), positions=np.asarray(cells).reshape(len(cells), -1, 3),
             cell=np.eye(3) * small[0][2], source=np.array(src), eps=np.arange(len(cells)) < N_TEST_EPS,
             valid=np.zeros(len(cells), bool),
             meta=np.array(json.dumps({"seed": a.seed, "n": N_TEST_CELLS, "eps": N_TEST_EPS, "gap_ps": CELL_GAP_PS,
                                       "redrawn_outside": rej, "runs": [os.path.basename(f) for f, _, _ in small]})))
    from collections import Counter
    print(f"{DATA}/{TEST_CLUSTERS}: {len(items)} structures {dict(Counter(c['set'] for c in items))}, "
          f"{sum(c['alpha'] for c in items)} with alpha, {redrawn} redrawn; {TEST_CELLS}: {len(cells)} cells "
          f"({N_TEST_EPS} for LCALCEPS), {rej} redrawn")


# ------------------------------------------------------------------------------------------------------ labels
def label_settings(a):
    import e4_ions
    return e4_ions.settings(a)


def symbols(n):
    return ["O", "H", "H"] * n


def run_refs(a):
    """the labels' own monomer at the surfaces' minimum (e0 for flexible_labels): one SCF on the labels' backend."""
    import e4_ions
    s = label_settings(a)
    pos = minimum_geometry()
    os.makedirs(OUT, exist_ok=True)
    dest = os.path.join(OUT, f"refs_{a.basis or 'a1'}.json")
    t = time.time()
    r = e4_ions.label(symbols(1), pos, 0, False, s)
    json.dump({"monomer_energy": r["energy"], "monomer_positions_A": pos.tolist(), "backend": a.backend,
               "settings": {k: getattr(s, k) for k in ("xc", "basis", "auxbasis", "grid", "conv_tol")},
               "seconds": time.time() - t}, open(dest, "w"), indent=1)
    print(f"{dest}: monomer {r['energy']:.10f} hartree")


def minimum_geometry():
    """(3, 3) A: the fit's minimum (its report's r and theta; the rigid E4 monomer's if the report has none). NumPy
    only, so refs runs in the labelling env."""
    rep = FIT.replace(".json", "_report.json")
    m = json.load(open(rep)).get("minimum", {}) if os.path.exists(rep) else {}
    (r1, r2), th = m.get("r_ang", (0.9572, 0.9572)), math.radians(m.get("theta_deg", 104.52))
    h = 0.5 * th
    return np.array([[0.0, 0.0, 0.0], [r1 * math.cos(h), r1 * math.sin(h), 0.0],
                     [r2 * math.cos(h), -r2 * math.sin(h), 0.0]])


def run_label(a):
    """shard a of n of the clusters (i % n == a), the largest first, each saved as it finishes; a rerun skips what is
    done. alpha for the calibration sets."""
    import e4_ions
    s = label_settings(a)
    if getattr(a, "test", False):
        require_registration()
    C = load_clusters(os.path.join(DATA, TEST_CLUSTERS) if getattr(a, "test", False) else None)
    mine = [i for i in range(len(C)) if i % a.shards == a.shard and (not a.sets or C[i]["set"] in a.sets.split(","))]
    mine.sort(key=lambda i: (-C[i]["n"], i))
    if a.limit:
        mine = mine[:a.limit]
    d = os.path.join(OUT, f"labels_{'test_' if getattr(a, 'test', False) else ''}{a.basis or 'a1'}")
    os.makedirs(d, exist_ok=True)
    dest = os.path.join(d, f"shard_{a.shard}_of_{a.shards}.npz")
    done = np.load(dest, allow_pickle=True)["records"].item() if os.path.exists(dest) else {}
    t0 = time.time()
    for k, i in enumerate(mine):
        if i in done:
            continue
        c = C[i]
        t1 = time.time()
        try:
            rec = e4_ions.label(symbols(c["n"]), c["positions"], 0, c["alpha"], s)
            rec["seconds"] = time.time() - t1
            rec["host_max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        except Exception as e:                                         # noqa: BLE001 -- recorded, the shard goes on
            rec = {"error": repr(e)[:500], "seconds": time.time() - t1}
        done[i] = rec
        np.savez(dest + ".tmp.npz", records=np.array(done, dtype=object), settings=np.array(json.dumps(vars(s))))
        os.replace(dest + ".tmp.npz", dest)
        print(f"  {k + 1}/{len(mine)}: cluster {i} ({c['set']}, {c['n']} molecules) "
              + ("FAILED " + rec["error"][:80] if "error" in rec else
                 f"{rec['seconds']:.0f} s, host peak {rec['host_max_rss_gb']:.1f} GB") + f"  [{time.time() - t0:.0f} s]",
              flush=True)
    print(f"{dest}: {sum('error' not in r for r in done.values())} labelled, "
          f"{sum('error' in r for r in done.values())} failed of {len(mine)}")


def run_assemble(a):
    """results/flex_data/labels_<tag>.npz: every labelled cluster's total energy, forces and dipole (au), alpha where
    labelled, and the interaction labels sseft.flexible trains on: E_int = E - sum_m [E1(m) + e0] (flexible_labels,
    e0 from refs' monomer) and F_int = F + grad sum_m E1(m); beside them, when dftd3 is there, the intermolecular D3
    (zero and BJ, two-body): the cluster's less each molecule's at its own geometry."""
    import jax
    import jax.numpy as jnp
    from sseft.flexible import flexible_labels
    S = surfaces()
    if getattr(a, "test", False):
        require_registration()
    C = load_clusters(os.path.join(DATA, TEST_CLUSTERS) if getattr(a, "test", False) else None)
    tag = a.basis or "a1"
    ref = json.load(open(os.path.join(OUT, f"refs_{tag}.json")))
    lab = f"labels_{'test_' if getattr(a, 'test', False) else ''}{tag}"
    recs = {}
    for f in sorted(glob.glob(os.path.join(OUT, lab, "shard_*.npz"))):
        recs.update(np.load(f, allow_pickle=True)["records"].item())
    have = [i for i in range(len(C)) if i in recs and "error" not in recs[i]]
    failed = sorted(i for i in recs if "error" in recs[i])
    pb = [C[i]["positions"].reshape(-1, 3) / BOHR for i in have]
    E = np.array([recs[i]["energy"] for i in have])
    E_int = flexible_labels(E, pb, S, monomer=(ref["monomer_energy"], np.asarray(ref["monomer_positions_A"]) / BOHR))
    gE1 = jax.jit(jax.grad(lambda x: jnp.sum(S.energy(x))))
    F_int = [np.asarray(recs[i]["forces"]) + np.asarray(gE1(jnp.asarray(p.reshape(-1, 3, 3)))).reshape(-1, 3)
             for i, p in zip(have, pb)]
    out = dict(index=np.array(have), offsets=np.cumsum([0] + [len(p) for p in pb]), positions_bohr=np.concatenate(pb),
               energy=E, forces=np.concatenate([recs[i]["forces"] for i in have]), energy_int=E_int,
               forces_int=np.concatenate(F_int), dipole=np.array([recs[i]["dipole"] for i in have]),
               alpha=np.array([recs[i].get("alpha", np.full((3, 3), np.nan)) for i in have]),
               set=np.array([C[i]["set"] for i in have]), valid=np.array([C[i]["valid"] for i in have]))
    try:
        import e4_ions
        d3 = {}
        for v in e4_ions.D3_DAMPINGS:
            e_, g_ = [], []
            for i in have:
                P = C[i]["positions"]
                e, g = e4_ions.d3(symbols(C[i]["n"]), P, v)
                for m in range(C[i]["n"]):
                    em, gm = e4_ions.d3(symbols(1), P[3 * m:3 * m + 3], v)
                    e -= em
                    g[3 * m:3 * m + 3] -= gm
                e_.append(e)
                g_.append(-g)
            d3[f"d3{v}_energy"], d3[f"d3{v}_forces"] = np.array(e_), np.concatenate(g_)
        out.update(d3)
    except ImportError:
        pass
    os.makedirs(OUT, exist_ok=True)
    dest = os.path.join(OUT, f"{lab}.npz")
    np.savez(dest, **out, meta=np.array(json.dumps({"refs": ref, "fit": FIT, "failed": failed, "labelled": len(have),
                                                     "of": len(C), "d3": "d3zero_energy" in out,
                                                     "written": time.strftime("%Y-%m-%d %H:%M")})))
    print(f"{dest}: {len(have)} of {len(C)} clusters ({len(failed)} failed)"
          + ("" if "d3zero_energy" in out else "; no D3 (no dftd3)"))


# --------------------------------------------------------------------------------------------------------- D3
D3_DAMPINGS = ("zero", "bj")


def d3_inter(pos_A, cell_A, damping):
    """the intermolecular two-body D3 of a water structure (O, H, H per molecule), revPBE0's parameters in
    simple-dftd3 (A1's WP3; ATM off): the structure's (periodic when cell_A is given, A1's default real-space cutoffs)
    less each molecule's alone at its own geometry. (energy hartree, gradient (3n, 3) hartree/bohr)."""
    from dftd3.interface import DispersionModel, RationalDampingParam, ZeroDampingParam
    par = (ZeroDampingParam if damping == "zero" else RationalDampingParam)(method="revpbe0", atm=False)
    P = np.asarray(pos_A, float) / BOHR
    n = len(P) // 3
    kw = {} if cell_A is None else {"lattice": np.asarray(cell_A, float) / BOHR, "periodic": np.array([True] * 3)}
    if cell_A is not None:                                 # each molecule whole for its own monomer term
        L = np.asarray(cell_A, float) / BOHR
        X = P.reshape(n, 3, 3).copy()
        d = X[:, 1:] - X[:, :1]
        X[:, 1:] = X[:, :1] + d - np.round(d @ np.linalg.inv(L)) @ L
        P = X.reshape(-1, 3)
    r = DispersionModel(np.tile([8, 1, 1], n), P, **kw).get_dispersion(par, grad=True)
    e, g = float(r["energy"]), np.asarray(r["gradient"], float).copy()
    for m in range(n):
        rm = DispersionModel(np.array([8, 1, 1]), P[3 * m:3 * m + 3]).get_dispersion(par, grad=True)
        e -= float(rm["energy"])
        g[3 * m:3 * m + 3] -= np.asarray(rm["gradient"], float)
    return e, g


def run_d3(a):
    """results/flex_data/d3.npz: the intermolecular two-body D3 (zero and BJ) of every cluster of clusters.npz and every
    cell of cells.npz (env d3: NumPy and simple-dftd3 only)."""
    if getattr(a, "test", False):
        require_registration()
    C = load_clusters(os.path.join(DATA, TEST_CLUSTERS) if getattr(a, "test", False) else None)
    d = np.load(os.path.join(DATA, TEST_CELLS if getattr(a, "test", False) else "cells.npz"), allow_pickle=False)
    out, t0 = {}, time.time()
    for v in D3_DAMPINGS:
        e = [d3_inter(c["positions"], None, v) for c in C]
        out[f"cluster_{v}_energy"] = np.array([x[0] for x in e])
        out[f"cluster_{v}_forces"] = np.concatenate([-x[1] for x in e])
        x = [d3_inter(p, d["cell"], v) for p in d["positions"]]
        out[f"cell_{v}_energy"] = np.array([y[0] for y in x])
        out[f"cell_{v}_forces"] = np.stack([-y[1] for y in x])
    out["cluster_offsets"] = np.cumsum([0] + [len(c["positions"]) for c in C])
    os.makedirs(OUT, exist_ok=True)
    dest = os.path.join(OUT, "d3_test.npz" if getattr(a, "test", False) else "d3.npz")
    import dftd3
    np.savez(dest, **out, meta=np.array(json.dumps({"simple-dftd3": dftd3.__version__, "atm": False,
                                                     "method": "revpbe0", "clusters": len(C),
                                                     "cells": len(d["positions"]),
                                                     "written": time.strftime("%Y-%m-%d %H:%M")})))
    print(f"{dest}: {len(C)} clusters and {len(d['positions'])} cells, zero and BJ  [{time.time() - t0:.0f} s]")


# ------------------------------------------------------------------------------------------------------ the cells
def flex_cell(k, test=False):
    d = np.load(os.path.join(DATA, TEST_CELLS if test else "cells.npz"), allow_pickle=False)
    if not 0 <= k < len(d["positions"]):
        raise SystemExit(f"no cell {k}: 0-{len(d['positions']) - 1}")
    return {"positions": np.asarray(d["positions"][k], float), "cell": np.asarray(d["cell"], float),
            "source": str(d["source"][k]), "valid": bool(d["valid"][k]),
            "eps": bool(d["eps"][k]) if "eps" in d.files else False}


def write_inputs(d, files):
    """files {name: text} into d; files already there kept if the same, refused if different."""
    os.makedirs(d, exist_ok=True)
    differ = [f for f, t in files.items() if os.path.exists(os.path.join(d, f)) and open(os.path.join(d, f)).read() != t]
    if differ:
        raise SystemExit(f"{d}: {', '.join(differ)} differ from what would be written now; nothing changed")
    for f, t in files.items():
        if not os.path.exists(os.path.join(d, f)):
            with open(os.path.join(d, f), "w") as fh:
                fh.write(t)


N_TRAIN_EPS, TRAIN_EPS_SEED = 20, 20261219              # Born charges on training cells (after B2a's reading)


def eps_train_cells(path=None):
    """the N_TRAIN_EPS training cells (never validation) that get LCALCEPS for the Born-charge fits (19 Dec, after
    B2a's reading: the charge flux's gamma, the read-out's Born step on flexible cells): a seeded draw, sorted."""
    d = np.load(path or os.path.join(DATA, "cells.npz"), allow_pickle=False)
    train = np.flatnonzero(~np.asarray(d["valid"], bool))
    return sorted(int(k) for k in np.random.default_rng(TRAIN_EPS_SEED).choice(train, N_TRAIN_EPS, replace=False))


def run_eps_inputs(a):
    """results/flex_data/eps_test/cell_K/: A1's WP5 run (LCALCEPS: epsilon_inf and every atom's Born charges, vasp_std
    at Gamma, e4_a1.eps_incar) on test cell K, one of the first N_TEST_EPS; after the registration only.  --train: the
    K-th of eps_train_cells() instead, into results/flex_data/eps_train/cell_<its index>/ (training data)."""
    import e4_a0 as A
    import e4_a1 as A1
    train = getattr(a, "train", False)
    if train:
        k = eps_train_cells()[a.cell]
        s = flex_cell(k, False)
        if s["valid"]:
            raise SystemExit(f"cell {k} is a validation cell")
        tag, d = f"flex_train_{k}", os.path.join(OUT, "eps_train", f"cell_{k}")
    else:
        require_registration()
        k = a.cell
        s = flex_cell(k, True)
        if not s["eps"]:
            raise SystemExit(f"test cell {k} is not one of the {N_TEST_EPS} LCALCEPS cells")
        tag, d = f"flex_test_{k}", os.path.join(OUT, "eps_test", f"cell_{k}")
    text, info = A.potcar(a.potcars, A1.SUFFIX)
    inc = A1.eps_incar(tag)
    title = f"flex_train_cell_{k} {s['source']}" if train else f"flex_test_cell_{k} {s['source']}"   # the tests' as run
    write_inputs(d, {"POSCAR": A.poscar(title, s["positions"], s["cell"]),
                     "KPOINTS": A.GAMMA, "POTCAR": text, "INCAR": inc})
    json.dump({"cell": k, "source": s["source"], "incar_sha": A1.sha(inc),
               "potcars": {e: v["TITEL"] for e, v in info.items()}}, open(os.path.join(d, "eps.json"), "w"), indent=1)
    print(f"{d}: LCALCEPS inputs written")


def run_cell_inputs(a):
    """results/flex_data/vasp/cell_K/: A1's inputs for flexible cell K (e4_a1.cell_incars: revPBE, then revPBE0 from
    its wavefunctions, the hard PAW sets at 1000 eV, Gamma; LCALCPOL as A1's WP6 decided). Kept if the same; refused
    if different."""
    import e4_a0 as A
    import e4_a1 as A1
    k = a.cell
    if getattr(a, "test", False):
        require_registration()
    s = flex_cell(k, getattr(a, "test", False))
    dec = A1.wp6_decision()
    pol = True if dec is None else bool(dec["lcalcpol"])
    g, h = A1.cell_incars(f"flex_{k}", pol)
    text, info = A.potcar(a.potcars, A1.SUFFIX)
    files = {"POSCAR": A.poscar(f"flex_cell_{k} {s['source']}", s["positions"], s["cell"]), "KPOINTS": A.GAMMA,
             "POTCAR": text, "INCAR.revpbe": g, "INCAR.revpbe0": h}
    d = os.path.join(OUT, "vasp_test" if getattr(a, "test", False) else "vasp", f"cell_{k}")
    write_inputs(d, files)
    rec = {"cell": k, "source": s["source"], "valid": s["valid"], "lcalcpol": pol, "incar_revpbe_sha": A1.sha(g),
           "incar_revpbe0_sha": A1.sha(h), "potcars": {e: v["TITEL"] for e, v in info.items()},
           "order": A.vasp_order(len(s["positions"])).tolist()}
    with open(os.path.join(d, "cell.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"{d}: inputs written")


def run_cell_parse(a):
    """cell K's two runs into results/flex_data/cells/cell_K.npz (A1's parser); an unfinished or unconverged run into
    cell_K.failed.json instead (exit 1)."""
    import e4_a1 as A1
    k = a.cell
    d = os.path.join(OUT, "vasp_test" if getattr(a, "test", False) else "vasp", f"cell_{k}")
    rec = json.load(open(os.path.join(d, "cell.json")))
    runs, why = {}, []
    for tag, f in (("revpbe", "OUTCAR.revpbe"), ("revpbe0", "OUTCAR")):
        p = os.path.join(d, f)
        if not os.path.exists(p):
            why.append(f"{f} missing")
            continue
        r = runs[tag] = A1.parse_run(p, rec["order"])
        if not r["done"] or not r["converged"]:
            why.append(f"{f} unfinished or not converged ({r['scf_steps']} SCF steps)")
        elif r["energy_eV"] is None or r.get("forces_eV_A") is None:
            why.append(f"{f}: no energy or forces")
    cdir = os.path.join(OUT, "test_cells" if getattr(a, "test", False) else "cells")
    os.makedirs(cdir, exist_ok=True)
    if why:
        json.dump({"cell": k, "why": why}, open(os.path.join(cdir, f"cell_{k}.failed.json"), "w"), indent=1)
        raise SystemExit(f"cell {k}: " + "; ".join(why))
    g, h = runs["revpbe"], runs["revpbe0"]
    s = flex_cell(k, getattr(a, "test", False))
    nan3 = np.full(3, np.nan)
    node, cpu = A1.node_record(d)
    np.savez(os.path.join(cdir, f"cell_{k}.npz"), energy_eV=np.array(h["energy_eV"]), forces_eV_A=h["forces_eV_A"],
             energy_revpbe_eV=np.array(g["energy_eV"]), forces_revpbe_eV_A=g["forces_eV_A"],
             positions=s["positions"], cell=s["cell"], source=np.array(s["source"]), valid=np.array(s["valid"]),
             lcalcpol=np.array(rec["lcalcpol"]),
             dipole_ion_eA=h["dipole_ion_eA"] if h["dipole_ion_eA"] is not None else nan3,
             dipole_elc_eA=h["dipole_elc_eA"] if h["dipole_elc_eA"] is not None else nan3,
             elapsed_s=np.array(g["elapsed_s"] + h["elapsed_s"]), node=np.array(node), cpu_model=np.array(cpu))
    fp = os.path.join(cdir, f"cell_{k}.failed.json")
    if os.path.exists(fp):
        os.remove(fp)
    print(f"cell {k}: {h['energy_eV']:.6f} eV, {(g['elapsed_s'] + h['elapsed_s']) / 3600:.2f} h")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--size", type=int, choices=(64, 256), required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--test", action="store_true",
                   help="a test seed: Phase B's test structures (positions only; their labels wait for the registration)")
    s.add_argument("--ps", type=float, default=None, help="sampled ps (default 250 for 64, 100 for 256)")
    s.add_argument("--every", type=float, default=0.5, help="ps between saved frames")
    s.add_argument("--beads", type=int, default=32)
    s.add_argument("--temperature", type=float, default=300.0)
    s.add_argument("--dt", type=float, default=0.5, help="fs")
    s.add_argument("--friction", type=float, default=1.0, help="1/ps, the centroid's")
    s.add_argument("--contract", type=int, default=1, help="1: reciprocal space on the centroid; 0: on every bead")
    s.add_argument("--equil_ps", type=float, default=10.0)
    s.add_argument("--classical_ps", type=float, default=5.0)
    s.add_argument("--platform", default="CPU")
    s.add_argument("--threads", type=int, default=8)
    s.add_argument("--ckpt_min", type=float, default=15.0)
    s.add_argument("--max_hours", type=float, default=46.0)
    sub.add_parser("d3").add_argument("--test", action="store_true", help="the test sets (after the registration)")
    c = sub.add_parser("cut")
    c.add_argument("--seed", type=int, default=20261217)
    for name in ("cell-inputs", "cell-parse", "eps-inputs"):
        p = sub.add_parser(name)
        p.add_argument("cell", type=int)
        p.add_argument("--potcars", default="/home/energy/modules/software/VASP/vasp-potpaw-64/potpaw_PBE")
        p.add_argument("--test", action="store_true", help="a test cell (after the registration)")
        if name == "eps-inputs":
            p.add_argument("--train", action="store_true", help="the K-th of eps_train_cells() (training data)")
    ct = sub.add_parser("cut-test")
    ct.add_argument("--seed", type=int, default=20261218)
    for name in ("refs", "label", "assemble"):
        p = sub.add_parser(name)
        p.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
        p.add_argument("--basis", default=None, help="another basis (tests); A1's def2-qzvppd by default")
        p.add_argument("--grid", type=int, default=None)
        p.add_argument("--max_memory", type=int, default=16000)
        if name == "assemble":
            p.add_argument("--test", action="store_true", help="the test clusters (after the registration)")
        if name == "label":
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--shards", type=int, default=1)
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--sets", default="")
            p.add_argument("--test", action="store_true", help="the test clusters (after the registration)")
    a = ap.parse_args()
    if a.cmd == "sample" and a.ps is None:
        a.ps = 250.0 if a.size == 64 else 100.0
    os.chdir(REPO)
    {"sample": run_sample, "cut": run_cut, "refs": run_refs, "label": run_label, "assemble": run_assemble,
     "cell-inputs": run_cell_inputs, "cell-parse": run_cell_parse, "d3": run_d3, "cut-test": run_cut_test,
     "eps-inputs": run_eps_inputs}[a.cmd](a)


if __name__ == "__main__":
    main()
