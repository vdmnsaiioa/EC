"""
e4_ions.py -- the ion-water training data (notes/e4-a2b-design.md section 4: A2b's training-side set, its sizes and
labels; 16 Dec 2026, for the GPU week: sampled and labelled now, registered nowhere, read by no test).

    python scripts/e4_ions.py sample --part single --seed 0 [--ns 2]    # OpenMM, CPU: TIP4P-Ew and one Na+Cl-
    python scripts/e4_ions.py sample --part pair --seed 1 --window 2.2,4.5  # the pair held in a flat-bottom well
    python scripts/e4_ions.py cut                                       # the clusters: data/e4/ions/clusters.npz
    python scripts/e4_ions.py refs --backend gpu                        # the rigid monomer and the ions alone
    python scripts/e4_ions.py label --shard 0 --shards 10 --backend gpu # gpu4pyscf on a 3090, A1's settings
    python scripts/e4_ions.py check --backend cpu                       # the bare pairs beyond 5 A: ionic? (CPU)
    python scripts/e4_ions.py assemble                                  # (env d3) data/e4/ions/ions_a1.npz

The sets (SETS; the design's section 4.1, and "large", a GPU-week extension the design did not have):
  single       Na+ or Cl- with 1-6 waters, half compact (the ion's nearest waters), half sparse (any within 9 A), 200 a
               size and ion; the other ion more than 9 A away
  pair         Na+Cl- with 1-4 waters (the pair's nearest), Na-Cl 2.2-7 A, 100 a size; and the bare pair (0 waters):
               100 at Na-Cl uniform over 2.2-7 A in random directions (the design's scan)
  calibration  Na+ or Cl- with 3-6 waters, compact, 20 an ion; also their polarisability (finite fields)
  large        Na+ or Cl- with 8, 12 and 16 waters, compact, 100 a size and ion
Every tenth structure of a set is marked valid (job 18's rule), the MACE arms' checkpoint choice.

Sampling (the design's section 4.2 names MB-nrg through MBX, and as its fallback a classical ion in MB-pol water, since
only geometries are used; the repo's MBX wrapper is water-only, so this goes a step further): OpenMM with amber14's
TIP4P-Ew and its Joung-Cheatham ions, 300 K, 2 fs, PME, 256 waters and one Na+Cl- (the design's box), NPT. TIP4P-Ew's
water is rigid at 0.9572 A and 104.52 degrees, the harness's own monomer, so the clusters' waters are A1's geometry
exactly (cut checks it to 1e-4 A). This is training data: the sampler decides which configurations are labelled, not
their labels. Seeds 0 and 1 are training's; T6b's test clusters take other seeds and the sampler their registration
names (the design's section 4.2). Vadic to confirm the change of sampler.

Labels (the design's section 4.3): revPBE0/def2-QZVPPD, density fitted (def2-universal-jkfit), grid 4, conv_tol 1e-9
(A1's, scripts/gpu4pyscf_probe.py), charge +1, -1 or 0, singlet RKS: the energy, the forces, the dipole (about the ion:
every single-ion cluster is written with its ion at the origin), and for the calibration set the polarisability by
central differences (job 19's). The interaction energy is the cluster's less each water alone (the rigid monomer: one
calculation, refs) and each ion alone. D3 is added in assemble when the dftd3 package is there (env d3): two-body,
zero and Becke-Johnson damping, the cluster's less its waters' (an ion alone has none), as A1's WP3. D3 knows no
charge: Na+ gets a neutral Na's C6 for its coordination (-0.58 kcal/mol zero-damped with one water at 2.35 A), so
whether the ions' D3 is used is the training's choice; the labels keep it apart.
The design's check (job 17R's) is the check command: each bare pair beyond 5 A from a broken-symmetry neutral-atom start
too, on CPU; assemble drops a pair whose ground state is not the ionic one.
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

DATA = "data/e4/ions"
LABELS = "results/e4_ions"
R_OH, THETA = 0.9572, 104.52
IONS = {"Na+": ("Na", 1), "Cl-": ("Cl", -1)}
SETS = {
    "single": {"ions": ("Na+", "Cl-"), "sizes": (1, 2, 3, 4, 5, 6), "per": 200, "compact_share": 0.5},
    "pair": {"sizes": (0, 1, 2, 3, 4), "per": 100},
    "calibration": {"ions": ("Na+", "Cl-"), "sizes": (3, 4, 5, 6), "per": 5, "compact_share": 1.0, "alpha": True},
    "large": {"ions": ("Na+", "Cl-"), "sizes": (8, 12, 16), "per": 100, "compact_share": 1.0},
}
SPARSE_R = 9.0
FAR_OTHER = 9.0
SINGLE_WALL = 10.0                                            # A: sample --part single holds Na-Cl beyond this
N_WATER = 256                                                 # the design's box: 256 waters and one Na+Cl-
PAIR_R = (2.2, 7.0)
PAIR_BIN = 0.5                                                # A: cut deals the pairs evenly over these bins
A1_SETTINGS = {"xc": "0.25*HF + 0.75*GGA_X_PBE_R, GGA_C_PBE", "basis": "def2-qzvppd", "auxbasis": "def2-universal-jkfit",
               "grid": 4, "conv_tol": 1e-9}
BOHR = 0.529177210903


# ---------------------------------------------------------------------------------------------------- sampling
def run_sample(a):
    """an OpenMM trajectory: 256 TIP4P-Ew waters and one Na+Cl- (the box's neutral), NPT at 300 K and 1 bar;
    --part pair holds Na-Cl inside --window (within PAIR_R) by a flat-bottom well, --part single beyond SINGLE_WALL (a
    19.7 A box allows 17 A), so every frame gives either ion's single clusters. A 0.3 ns smoke of the pair part at
    2.2-7 A never reached contact (3.8-7.5 A), so the batch script's second pair run holds 2.2-4.5 A. Frames every
    --every ps: the waters' O, H, H and the two ions (A), the box (A)."""
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    os.makedirs(DATA, exist_ok=True)
    dest = os.path.join(DATA, f"md_{a.part}_s{a.seed}.npz")
    if os.path.exists(dest):
        print(f"{dest}: sampled already")
        return
    t0 = time.time()
    ff = app.ForceField("amber14/tip4pew.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(ff, model="tip4pew", numAdded=N_WATER + 2, positiveIon="Na+", negativeIon="Cl-",
                   ionicStrength=0.2 * u.molar, neutralize=True)           # 0.2 M in 256 waters: one pair
    atoms = list(mod.topology.atoms())
    ions = [x.index for x in atoms if x.residue.name in ("NA", "CL")]
    if sorted(atoms[i].residue.name for i in ions) != ["CL", "NA"]:
        raise SystemExit(f"the box holds {[atoms[i].residue.name for i in ions]}, not one Na+Cl-")
    na = [i for i in ions if atoms[i].residue.name == "NA"][0]
    cl = [i for i in ions if atoms[i].residue.name == "CL"][0]
    water = [[x.index for x in r.atoms() if x.name in ("O", "H1", "H2")] for r in mod.topology.residues()
             if r.name == "HOH"]
    system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                             constraints=app.HBonds, rigidWater=True)
    system.addForce(mm.MonteCarloBarostat(1.0 * u.bar, 300 * u.kelvin))
    if a.part == "pair":
        r0, r1 = (float(x) for x in a.window.split(","))
        if not PAIR_R[0] <= r0 < r1 <= PAIR_R[1]:
            raise SystemExit(f"--window {a.window}: inside the pair's {PAIR_R[0]}-{PAIR_R[1]} A")
    else:
        r0, r1 = SINGLE_WALL, 1e3                                 # single: the ions kept apart, beyond FAR_OTHER
    well = mm.CustomBondForce("k*(max(0, r - r1)^2 + max(0, r0 - r)^2)")
    well.addGlobalParameter("k", 5000.0)                          # kJ/mol/nm^2
    well.addGlobalParameter("r0", r0 / 10.0)
    well.addGlobalParameter("r1", r1 / 10.0)
    well.setUsesPeriodicBoundaryConditions(True)
    well.addBond(na, cl, [])
    system.addForce(well)
    salt = int(a.seed) + (500 if a.part == "pair" else 0)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1.0 / u.picosecond, 2.0 * u.femtosecond)
    integ.setRandomNumberSeed(1000 + salt)
    plat = mm.Platform.getPlatformByName(a.platform)
    props = {"Threads": str(a.threads)} if a.platform == "CPU" else {}
    sim = app.Simulation(mod.topology, system, integ, plat, props)
    sim.context.setPositions(mod.positions)
    sim.minimizeEnergy()
    sim.context.setVelocitiesToTemperature(300 * u.kelvin, 2000 + salt)
    sim.step(int(round(a.equil_ps * 500)))
    n_frames = int(round(a.ns * 1000 / a.every))
    W, I, B = [], [], []
    for _ in range(n_frames):
        sim.step(int(round(a.every * 500)))
        st = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
        X = st.getPositions(asNumpy=True).value_in_unit(u.angstrom)
        W.append(np.asarray(X)[np.asarray(water)])                 # (n_w, 3, 3)
        I.append(np.asarray(X)[[na, cl]])
        B.append(np.diag(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.angstrom)))
    np.savez(dest + ".tmp.npz", waters=np.asarray(W, np.float64), ions=np.asarray(I, np.float64),
             box=np.asarray(B, np.float64), ion_names=np.array(["Na+", "Cl-"]),
             meta=np.array(json.dumps({"part": a.part, "seed": a.seed, "ns": a.ns, "every_ps": a.every,
                                       "equil_ps": a.equil_ps, "model": "amber14 tip4pew + Joung-Cheatham ions",
                                       "window_A": [r0, r1],
                                       "openmm": mm.__version__, "n_water": len(water), "seconds": time.time() - t0})))
    os.replace(dest + ".tmp.npz", dest)
    print(f"{dest}: {n_frames} frames of {len(water)} waters and one Na+Cl-  [{time.time() - t0:.0f} s]")


# --------------------------------------------------------------------------------------------------- the clusters
def _mi(d, box):
    return d - np.round(d / box) * box


def whole_water(w, box):
    """a water (3, 3) made whole: its H atoms at the minimum image of its O."""
    w = np.asarray(w, float).copy()
    w[1:] = w[0] + _mi(w[1:] - w[0], box)
    return w


def check_rigid(W):
    """every water at the harness's rigid geometry, to 1e-4 A and 0.01 degree."""
    W = np.asarray(W, float).reshape(-1, 3, 3)
    r = np.linalg.norm(W[:, 1:] - W[:, :1], axis=-1)
    c = np.sum((W[:, 1] - W[:, 0]) * (W[:, 2] - W[:, 0]), -1) / r[:, 0] / r[:, 1]
    ang = np.degrees(np.arccos(np.clip(c, -1, 1)))
    if np.abs(r - R_OH).max() > 1e-4 or np.abs(ang - THETA).max() > 1e-2:
        raise SystemExit(f"a water off the rigid geometry: O-H {np.abs(r - R_OH).max():.1e} A, angle "
                         f"{np.abs(ang - THETA).max():.1e} degrees")


def make_single(fr, ion, n, compact, rng):
    """one single-ion cluster from a frame (waters, ions, box): the ion at the origin and n waters, or None when the
    other ion is within FAR_OTHER or too few waters are within SPARSE_R."""
    W, I, box = fr
    k = 0 if ion == "Na+" else 1
    if np.linalg.norm(_mi(I[1 - k] - I[k], box)) < FAR_OTHER:
        return None
    d = _mi(W[:, 0] - I[k], box)
    r = np.linalg.norm(d, axis=1)
    if compact:
        pick = np.argsort(r)[:n]
    else:
        near = np.flatnonzero(r < SPARSE_R)
        if len(near) < n:
            return None
        pick = rng.choice(near, n, replace=False)
    waters = [whole_water(W[j], box) for j in pick]
    waters = [w - w[0] + d[j] for w, j in zip(waters, pick)]          # O at its minimum image from the ion
    sym, q = IONS[ion]
    pos = np.concatenate([np.zeros((1, 3))] + waters) if n else np.zeros((1, 3))
    return {"symbols": [sym] + ["O", "H", "H"] * n, "positions": pos, "charge": q, "n_water": n,
            "kind": "compact" if compact else "sparse", "ion": ion}


def make_pair(fr, n):
    """one Na+Cl- cluster with its n nearest waters (by the nearer ion), Na at the origin; None outside PAIR_R."""
    W, I, box = fr
    dcl = _mi(I[1] - I[0], box)
    rp = float(np.linalg.norm(dcl))
    if not PAIR_R[0] <= rp <= PAIR_R[1]:
        return None
    d0 = _mi(W[:, 0] - I[0], box)
    d1 = _mi(W[:, 0] - I[1], box)
    r0, r1 = np.linalg.norm(d0, axis=1), np.linalg.norm(d1, axis=1)
    pick = np.argsort(np.minimum(r0, r1))[:n]
    o = [d0[j] if r0[j] <= r1[j] else dcl + d1[j] for j in pick]   # by the nearer ion: Na's image of a water near Cl
    waters = [whole_water(W[j], box) - W[j][0] + oj for j, oj in zip(pick, o)]   # can be the wrong one (7 + 3.5 > L/2)
    pos = np.concatenate([np.zeros((1, 3)), dcl[None]] + waters)
    return {"symbols": ["Na", "Cl"] + ["O", "H", "H"] * n, "positions": pos, "charge": 0, "n_water": n,
            "kind": "pair", "ion": "Na+Cl-", "r_pair": rp}


def bare_pair(r, rng):
    """Na+Cl- alone, Na at the origin and Cl at r (A) in a random direction (the design's scan for n = 0)."""
    u_ = rng.normal(size=3)
    u_ /= np.linalg.norm(u_)
    return {"symbols": ["Na", "Cl"], "positions": np.array([[0.0, 0.0, 0.0], r * u_]), "charge": 0, "n_water": 0,
            "kind": "pair", "ion": "Na+Cl-", "r_pair": float(r)}


def frames_of(part):
    out = []
    for f in sorted(glob.glob(os.path.join(DATA, f"md_{part}_s*.npz"))):
        d = np.load(f, allow_pickle=False)
        for W, I, B in zip(d["waters"], d["ions"], d["box"]):
            out.append((np.asarray(W, float), np.asarray(I, float), np.asarray(B, float)))
    return out


def run_cut(a):
    """the clusters of every set from the sampled frames, fixed by --seed, into data/e4/ions/clusters.npz. Each
    (ion, size, kind) draws its frames without replacement, and no frame gives the same ion, size and kind twice across
    the sets (a compact cluster is fixed by its frame)."""
    rng = np.random.default_rng(a.seed)
    single, pair = frames_of("single"), frames_of("pair")
    if not single or not pair:
        raise SystemExit("sample both parts first (sample --part single, sample --part pair)")
    items, used = [], set()

    def stratified(frames):
        """the pair frames shuffled, then dealt round the PAIR_BIN-wide bins of Na-Cl distance in turn: the pairs'
        distances as even over 2.2-7 A as the frames allow, not the solution's distribution (mostly 4-6 A)."""
        r = np.array([np.linalg.norm(_mi(fr[1][1] - fr[1][0], fr[2])) for fr in frames])
        b = np.floor((r - PAIR_R[0]) / PAIR_BIN).astype(int)
        order = rng.permutation(len(frames))
        bins = [[f for f in order if b[f] == k] for k in sorted(set(b[(r >= PAIR_R[0]) & (r <= PAIR_R[1])]))]
        out = []
        for j in range(max(map(len, bins), default=0)):
            out += [x[j] for x in bins if j < len(x)]
        return out

    pair_order = stratified(pair)

    def draw(frames, want, make, key):
        got = []
        for f in (pair_order if frames is pair else rng.permutation(len(frames))):
            if len(got) == want:
                break
            if (key, int(f)) in used:
                continue
            c = make(frames[f])
            if c is not None:
                used.add((key, int(f)))
                got.append({**c, "frame": int(f)})
        if len(got) < want:
            raise SystemExit(f"{key}: only {len(got)} of {want} from {len(frames)} frames; sample longer")
        return got

    for name, spec in SETS.items():
        if name == "pair":
            for n in spec["sizes"]:
                if n == 0:                                   # the bare pair: a scan, Na-Cl uniform over PAIR_R
                    items += [{**bare_pair(rng.uniform(*PAIR_R), rng), "set": name, "frame": -1}
                              for _ in range(spec["per"])]
                    continue
                items += [{**c, "set": name} for c in draw(pair, spec["per"], lambda fr: make_pair(fr, n), ("pair", n))]
            continue
        for ion in spec["ions"]:
            for n in spec["sizes"]:
                n_compact = int(round(spec["per"] * spec["compact_share"]))
                for compact, want in ((True, n_compact), (False, spec["per"] - n_compact)):
                    if want:
                        items += [{**c, "set": name} for c in
                                  draw(single, want, lambda fr: make_single(fr, ion, n, compact, rng), (ion, n, compact))]
    check_rigid(np.concatenate([np.asarray(c["positions"])[(2 if c["kind"] == "pair" else 1):] for c in items
                                if c["n_water"]]))
    for s in SETS:
        k = 0
        for c in items:
            if c["set"] == s:
                c["valid"] = (k % 10 == 9)
                k += 1
    off = np.cumsum([0] + [len(c["positions"]) for c in items])
    dest = os.path.join(DATA, "clusters.npz")
    np.savez(dest, positions=np.concatenate([c["positions"] for c in items]).astype(np.float64), offsets=off,
             symbols=np.array(sum((c["symbols"] for c in items), [])), charge=np.array([c["charge"] for c in items]),
             n_water=np.array([c["n_water"] for c in items]), kind=np.array([c["kind"] for c in items]),
             ion=np.array([c["ion"] for c in items]), set=np.array([c["set"] for c in items]),
             valid=np.array([c["valid"] for c in items]), r_pair=np.array([c.get("r_pair", np.nan) for c in items]),
             frame=np.array([c["frame"] for c in items]),
             meta=np.array(json.dumps({"seed": a.seed, "sets": SETS, "frames": {"single": len(single), "pair": len(pair)},
                                       "written": time.strftime("%Y-%m-%d %H:%M")})))
    from collections import Counter
    print(f"{dest}: {len(items)} clusters " + str(dict(Counter(c["set"] for c in items))))


def load_clusters(path=None):
    d = np.load(path or os.path.join(DATA, "clusters.npz"), allow_pickle=False)
    off = d["offsets"]
    return [{"positions": np.asarray(d["positions"][off[i]:off[i + 1]], float),
             "symbols": [str(x) for x in d["symbols"][off[i]:off[i + 1]]], "charge": int(d["charge"][i]),
             "n_water": int(d["n_water"][i]), "kind": str(d["kind"][i]), "ion": str(d["ion"][i]), "set": str(d["set"][i]),
             "valid": bool(d["valid"][i])} for i in range(len(off) - 1)]


# ------------------------------------------------------------------------------------------------------ labels
def settings(a):
    return argparse.Namespace(backend=a.backend, xc=A1_SETTINGS["xc"], basis=a.basis or A1_SETTINGS["basis"],
                              auxbasis=A1_SETTINGS["auxbasis"], direct=False, grid=a.grid or A1_SETTINGS["grid"],
                              nlc_level=None, conv_tol=A1_SETTINGS["conv_tol"], max_memory=a.max_memory,
                              grid_response=False)


def label(symbols, pos, charge, want_alpha, s):
    """job 19's labeller (e4_job19.scf, gradient, dipole_au, polarisability) on any molecule: E (hartree), F
    (hartree/bohr), the dipole about the origin (au) and, if asked, the polarisability (au)."""
    import e4_job19 as J
    from pyscf import gto
    mol = gto.M(atom=[(z, tuple(p)) for z, p in zip(symbols, pos)], basis=s.basis, unit="Angstrom", verbose=0,
                max_memory=s.max_memory, charge=int(charge), spin=0)
    mf = J.scf(mol, s)
    G, _ = J.gradient(mf, s)
    out = {"energy": float(mf.e_tot), "forces": -np.asarray(G, float), "dipole": J.dipole_au(mf)}
    if want_alpha:
        out["alpha"] = J.polarisability(mol, s)
    return out


def water_monomer():
    t = math.radians(THETA / 2)
    return np.array([[0.0, 0.0, 0.0], [R_OH * math.sin(t), 0.0, R_OH * math.cos(t)],
                     [-R_OH * math.sin(t), 0.0, R_OH * math.cos(t)]])


def run_refs(a):
    """the fragments alone: the rigid water monomer, Na+ and Cl- (energies, hartree)."""
    s = settings(a)
    os.makedirs(LABELS, exist_ok=True)
    dest = os.path.join(LABELS, "refs" + (f"_{a.basis}" if a.basis else "") + ".json")
    out = {"settings": {k: getattr(s, k) for k in ("xc", "basis", "auxbasis", "grid", "conv_tol")}, "backend": a.backend}
    t0 = time.time()
    out["water"] = label(["O", "H", "H"], water_monomer(), 0, False, s)["energy"]
    for ion, (z, q) in IONS.items():
        out[ion] = label([z], np.zeros((1, 3)), q, False, s)["energy"]
    out["seconds"] = time.time() - t0
    json.dump(out, open(dest, "w"), indent=1)
    print(f"{dest}: water {out['water']:.8f}, Na+ {out['Na+']:.8f}, Cl- {out['Cl-']:.8f} hartree  [{out['seconds']:.0f} s]")


def run_label(a):
    """shard a of n (the clusters i with i % n == a), the largest first, each labelled and saved as it finishes; a rerun
    skips what is done."""
    s = settings(a)
    C = load_clusters()
    mine = [i for i in range(len(C)) if i % a.shards == a.shard and (not a.sets or C[i]["set"] in a.sets.split(","))]
    mine.sort(key=lambda i: (-C[i]["n_water"], i))                     # the largest first: a memory limit shows at once
    if a.limit:
        mine = mine[:a.limit]
    tag = a.basis or "a1"
    out_dir = os.path.join(LABELS, f"labels_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    dest = os.path.join(out_dir, f"shard_{a.shard}_of_{a.shards}.npz")
    done = {}
    if os.path.exists(dest):
        d = np.load(dest, allow_pickle=True)
        done = d["records"].item()
    t0 = time.time()
    for k, i in enumerate(mine):
        if i in done:
            continue
        c = C[i]
        t1 = time.time()
        try:
            rec = label(c["symbols"], c["positions"], c["charge"], c["set"] == "calibration", s)
            rec["seconds"] = time.time() - t1
            rec["host_max_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        except Exception as e:                                         # noqa: BLE001 -- recorded, the shard goes on
            rec = {"error": repr(e)[:500], "seconds": time.time() - t1}
        done[i] = rec
        np.savez(dest + ".tmp.npz", records=np.array(done, dtype=object), settings=np.array(json.dumps(vars(s))))
        os.replace(dest + ".tmp.npz", dest)
        print(f"  {k + 1}/{len(mine)}: cluster {i} ({c['set']}, {c['ion']}, {c['n_water']} waters) "
              + ("FAILED " + rec["error"][:80] if "error" in rec else
                 f"{rec['seconds']:.0f} s, host peak {rec['host_max_rss_gb']:.1f} GB")
              + f"  [{time.time() - t0:.0f} s]", flush=True)
    print(f"{dest}: {sum('error' not in r for r in done.values())} labelled, {sum('error' in r for r in done.values())} "
          f"failed of {len(mine)}")


CHECK_BEYOND = 5.0                                            # A: the bare pairs the check covers (the design's)
CHECK_TOL = 1e-6                                              # hartree: a broken-symmetry singlet lower by more


def run_check(a):
    """the design's check (section 4.3; job 17R's): every bare pair beyond CHECK_BEYOND, the closed-shell (ionic) RKS
    against a UKS singlet started from the two neutral atoms with opposite spins (broken symmetry), on CPU PySCF at the
    labels' settings (job 17R's SCF: level shift and damping first for the check's start). A pair whose broken-symmetry
    singlet lies lower by more than CHECK_TOL is not ionic in its ground state, and assemble drops it."""
    import e4_job17r as R
    s = settings(a)
    C = load_clusters()
    todo = [i for i, c in enumerate(C) if c["kind"] == "pair" and c["n_water"] == 0
            and np.linalg.norm(c["positions"][1] - c["positions"][0]) > CHECK_BEYOND]
    os.makedirs(LABELS, exist_ok=True)
    dest = os.path.join(LABELS, f"check_pairs_{a.basis or 'a1'}.json")
    out = json.load(open(dest)) if os.path.exists(dest) else {}
    far = np.zeros((1, 3))
    na = R._scf(R._mol(["Na"], far, s, spin=1), s, unrestricted=True)
    cl = R._scf(R._mol(["Cl"], far, s, spin=1), s, unrestricted=True)
    (na_a, na_b), (cl_a, cl_b) = R._dm_pair(na), R._dm_pair(cl)
    guess = np.array([R._blockdiag(na_a, cl_b), R._blockdiag(na_b, cl_a)])
    t0 = time.time()
    for k, i in enumerate(todo):
        if str(i) in out:
            continue
        c = C[i]
        mol = R._mol(c["symbols"], c["positions"], s)
        rks = R._scf(mol, s)
        bs = R._scf(mol, s, dm0=guess, unrestricted=True, shift_first=True)
        q_r, _ = R.populations(rks, [0])
        q_b, spin_b = R.populations(bs, [0])
        out[str(i)] = {"r": float(np.linalg.norm(c["positions"][1] - c["positions"][0])), "E_rks": float(rks.e_tot),
                       "E_bs": float(bs.e_tot), "converged": [bool(rks.converged), bool(bs.converged)],
                       "q_na_rks": q_r, "q_na_bs": q_b, "spin_na_bs": spin_b,
                       "lower": bool(bs.converged and bs.e_tot < rks.e_tot - CHECK_TOL)}
        json.dump(out, open(dest + ".tmp", "w"), indent=1)
        os.replace(dest + ".tmp", dest)
        o = out[str(i)]
        print(f"  {k + 1}/{len(todo)}: pair {i} at {o['r']:.2f} A: broken symmetry {o['E_bs'] - o['E_rks']:+.2e} "
              f"hartree from the ionic, q(Na) {o['q_na_bs']:+.3f}" + ("  LOWER" if o["lower"] else "")
              + f"  [{time.time() - t0:.0f} s]", flush=True)
    print(f"{dest}: {len(out)} of {len(todo)} bare pairs beyond {CHECK_BEYOND} A; "
          f"{sum(o['lower'] for o in out.values())} with a lower broken-symmetry singlet")


Z = {"H": 1, "O": 8, "Na": 11, "Cl": 17}
D3_DAMPINGS = ("zero", "bj")


def d3(symbols, pos, damping):
    """two-body D3 with revPBE0's parameters in simple-dftd3 (A1's WP3, its env d3), zero or Becke-Johnson damping:
    (energy hartree, gradient hartree/bohr)."""
    from dftd3.interface import DispersionModel, RationalDampingParam, ZeroDampingParam
    par = (ZeroDampingParam if damping == "zero" else RationalDampingParam)(method="revpbe0", atm=False)
    m = DispersionModel(np.array([Z[z] for z in symbols]), np.asarray(pos, float) / BOHR)
    r = m.get_dispersion(par, grad=True)
    return float(r["energy"]), np.asarray(r["gradient"], float)


def run_assemble(a):
    """the labels with the fragments taken off: data/e4/ions/ions.npz with every cluster's interaction energy
    (hartree), forces (hartree/bohr), dipole (au, about the ion or Na), polarisability where labelled, and, when the
    dftd3 package is there (env d3), two-body D3's interaction energy and forces beside them, zero and BJ damping
    (d3zero_*, d3bj_*: the cluster's less n_w monomers', as A1's WP3)."""
    C = load_clusters()
    tag = a.basis or "a1"
    refs = json.load(open(os.path.join(LABELS, "refs" + (f"_{a.basis}" if a.basis else "") + ".json")))
    recs = {}
    for f in sorted(glob.glob(os.path.join(LABELS, f"labels_{tag}", "shard_*.npz"))):
        recs.update(np.load(f, allow_pickle=True)["records"].item())
    failed = [i for i in recs if "error" in recs[i]]
    chk = os.path.join(LABELS, f"check_pairs_{tag}.json")
    checked = json.load(open(chk)) if os.path.exists(chk) else {}
    dropped = sorted(int(i) for i, o in checked.items() if o["lower"])
    unchecked = [i for i, c in enumerate(C) if c["kind"] == "pair" and c["n_water"] == 0 and str(i) not in checked
                 and np.linalg.norm(c["positions"][1] - c["positions"][0]) > CHECK_BEYOND]
    if unchecked:
        print(f"  {len(unchecked)} bare pairs beyond {CHECK_BEYOND} A are not checked yet (check): kept, and listed")
    have = [i for i in range(len(C)) if i in recs and "error" not in recs[i] and i not in dropped]
    try:
        mono_d3 = {v: d3(["O", "H", "H"], water_monomer(), v)[0] for v in D3_DAMPINGS}
        with_d3 = True
    except ImportError:
        with_d3 = False
    rows = []
    for i in have:
        c, r = C[i], recs[i]
        frag = c["n_water"] * refs["water"] + (refs["Na+"] + refs["Cl-"] if c["kind"] == "pair" else refs[c["ion"]])
        row = {"index": i, "inter": r["energy"] - frag, "forces": r["forces"], "dipole": r["dipole"],
               "alpha": r.get("alpha", np.full((3, 3), np.nan))}
        if with_d3:                                      # the ions alone have none: one atom
            for v in D3_DAMPINGS:
                e, g = d3(c["symbols"], c["positions"], v)
                row[f"d3{v}"], row[f"d3{v}_forces"] = e - c["n_water"] * mono_d3[v], -g
        rows.append(row)
    off = np.cumsum([0] + [len(C[r["index"]]["positions"]) for r in rows])
    dest = os.path.join(DATA, f"ions_{tag}.npz")
    out = dict(index=np.array([r["index"] for r in rows]), offsets=off,
               positions=np.concatenate([C[r["index"]]["positions"] for r in rows]),
               symbols=np.array(sum((C[r["index"]]["symbols"] for r in rows), [])),
               energy=np.array([r["inter"] for r in rows]), forces=np.concatenate([r["forces"] for r in rows]),
               dipole=np.array([r["dipole"] for r in rows]), alpha=np.array([r["alpha"] for r in rows]),
               charge=np.array([C[r["index"]]["charge"] for r in rows]), set=np.array([C[r["index"]]["set"] for r in rows]),
               valid=np.array([C[r["index"]]["valid"] for r in rows]),
               meta=np.array(json.dumps({"refs": refs, "failed": failed, "labelled": len(rows), "of": len(C),
                                         "dropped_by_check": dropped, "unchecked_pairs": unchecked,
                                         "d3": "two-body, revpbe0, zero and bj (simple-dftd3)" if with_d3 else None,
                                         "written": time.strftime("%Y-%m-%d %H:%M")})))
    if with_d3:
        for v in D3_DAMPINGS:
            out[f"d3{v}_energy"] = np.array([r[f"d3{v}"] for r in rows])
            out[f"d3{v}_forces"] = np.concatenate([r[f"d3{v}_forces"] for r in rows])
    np.savez(dest, **out)
    print(f"{dest}: {len(rows)} of {len(C)} clusters ({len(failed)} failed)" + ("" if with_d3 else "; no D3 (no dftd3)"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--part", choices=("single", "pair"), required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--ns", type=float, default=2.0)
    s.add_argument("--every", type=float, default=1.0, help="ps between frames")
    s.add_argument("--window", default=f"{PAIR_R[0]},{PAIR_R[1]}", help="the pair part's Na-Cl range, A")
    s.add_argument("--equil_ps", type=float, default=100.0)
    s.add_argument("--platform", default="CPU")
    s.add_argument("--threads", type=int, default=8)
    c = sub.add_parser("cut")
    c.add_argument("--seed", type=int, default=20261216)
    for name in ("refs", "label", "assemble", "check"):
        p = sub.add_parser(name)
        p.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
        p.add_argument("--basis", default=None, help="another basis (tests); A1's def2-qzvppd by default")
        p.add_argument("--grid", type=int, default=None)
        p.add_argument("--max_memory", type=int, default=16000)
        if name == "label":
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--shards", type=int, default=1)
            p.add_argument("--limit", type=int, default=0, help="the shard's first N only (smokes, tests)")
            p.add_argument("--sets", default="", help="these sets only, comma separated (a smoke on 'large')")
    a = ap.parse_args()
    os.chdir(REPO)
    {"sample": run_sample, "cut": run_cut, "refs": run_refs, "label": run_label, "assemble": run_assemble,
     "check": run_check}[a.cmd](a)


if __name__ == "__main__":
    main()
