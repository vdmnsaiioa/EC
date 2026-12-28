"""
phaseb_interface.py -- Phase B, B3: flexible water's liquid-vapour interface against revPBE0-D3(0)
(notes/phaseb-b3-registration.md; 20 Dec 2026, Vadic: "the headline", one paper, the interface first).

    python scripts/phaseb_interface.py registration            # the guard's verdict on the B3 note
    python scripts/phaseb_interface.py effect-sizes            # from Phase A's rigid test slabs (A3's t4, read in A3)
    python scripts/phaseb_interface.py sample --seed 200       # (env omm) RPMD q-TIP4P/F slab, a B3 seed: positions only
    python scripts/phaseb_interface.py cut                     # data/e4/flex/b3_slabs.npz (positions only)
    python scripts/phaseb_interface.py d3                      # (env d3) results/phaseb_b3/d3.npz: the two-body D3(0)
                                                               # of every cut structure, from positions alone
    python scripts/phaseb_interface.py inputs SET K [--dry]    # results/phaseb_b3/vasp/<set>/unit_K/ (guarded)
    python scripts/phaseb_interface.py parse SET K [--dry]     # results/phaseb_b3/<set>/unit_K.npz (guarded)
    python scripts/phaseb_interface.py status
sample, cut, inputs and parse take --film 1, 2 or 3 for the films of confined water below instead of the slabs.

The structures.  Liquid-vapour slabs of N_MOL flexible waters in the flexible cells' in-plane box (12.42 A square) with
GAP of vacuum, from ring-polymer MD of q-TIP4P/F (scripts/flex_data.py's model and settings: 32 beads, 300 K, 0.5 fs,
the reciprocal space contracted) in the slab box itself: the slab forms its own interfaces over EQUIL_PS before any
frame is kept.  Two seeds of their own (SEEDS, past Phase B's test seeds), frames FRAME_PS apart, one bead a frame
(drawn); a frame is kept if every molecule lies inside the monomer surfaces' range, no molecule has left the slab (an
O with no other O within ISOLATED_A) and the slab, centred along z, keeps MARGIN_A from the box's faces.  The first
UNITS_PER_SEED kept frames of each seed are the units (8); the first two of each seed also get the in-plane set.

The films (27 Dec 2026; Vadic: the nanoconfined test).  One, two and three layers of the same water in the same square,
held flat while they are sampled by two smooth walls (FILMS: molecules, A between the walls), which act on the O atoms
alone with the 10-4 potential of a sheet of carbon as dense as graphene (WALL; Werder et al., J. Phys. Chem. B 107, 1345
(2003): O-C 3.19 A, 0.392 kJ/mol).  The walls are gone from the labels and from every model: what is tested is confined
water's own response, on shapes no model was trained on, and not the walls'.  Everything else is the slabs': seeds,
beads, the cut's rule (FILM_UNITS a seed, the first FILM_INPLANE of them in-plane too) and the labels.  A film's box has
LAYER_A for every layer and GAP of vacuum.

The labels (VASP at A1's settings: revPBE0, O_h and H_h at 1000 eV, PRECFOCK Normal, Gamma; ALGO All for the hybrid
stages, A3's choice for polar slabs):
  normal   LDIPOL, IDIPOL = 3, DIPOL at the box's centre (A0's and A3's slab): revPBE (a seed only), revPBE0 at zero
           field, then revPBE0 at +FIELD and -FIELD V/A from the zero-field wavefunctions (EFIELD; the field in the
           vacuum, i.e. D).  Energies, forces and the dipole at each.
  inplane  LCALCEPS (WP5's INCAR), no dipole correction, vasp_std at Gamma: the cell's eps_inf and every atom's Born
           charges.  Only the in-plane field's parts are read (eps_xx, eps_yy; the rows of Z* for a field along x and
           y): along x and y the slab is uniform and the tangential field continuous, so the 3D-periodic box's response
           is the slab's.
The sign.  At EFIELD > 0 VASP pushes O along +z and H along -z (A3's t4: dF_z / E = +0.48 for O, -0.24 for H), so the
physical field in the slab points along -z, while VASP's printed dipole rises along +z (it counts electrons positive).
B3's reader maps EFIELD = +E to E_ext = -E z-hat for forces and compares dipoles as VASP prints them with the model's
sign flipped, and checks the O and H signs on every unit before reading.  (Phase A's T4b compared dipoles under the
opposite assumption on both sides; its magnitudes, and so its verdicts, are unchanged by this.)

The guard: inputs and parse of a B3 unit refuse until notes/phaseb-b3-registration.md says "Registered <date>" in a
commit (e4_a3.registration's rule), as A3's and B2a's did.  Exempt: sample and cut (positions only, as B2a's test
seeds were sampled and cut before its registration), effect-sizes (Phase A's slabs, read in A3), --dry (a slab made
from a training cell, A0's construction, to check the scripts and time a run before registering).
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import flex_data as FD                                      # noqa: E402  (NumPy only at import)

REGISTRATION = "notes/phaseb-b3-registration.md"
OUT = "results/phaseb_b3"
SLABS = os.path.join(FD.DATA, "b3_slabs.npz")
N_MOL = 64
GAP = 15.0                                                  # A of vacuum (A0's and A3's slabs)
FIELD = 0.1                                                 # V/A in the vacuum (A0's and A3's slab field)
SEEDS = (200, 201)                                          # B3's own, past Phase B's test seeds (100, 101)
EQUIL_PS = 20.0                                             # RPMD in the slab box before the first frame
FRAME_PS = 5.0
SAMPLE_PS = 40.0                                            # 8 frames a seed; 4 are kept
UNITS_PER_SEED = 4
INPLANE_PER_SEED = 2
ISOLATED_A = 3.5
MARGIN_A = 3.0
CUT_SEED = 20261220
SETS = ("normal", "inplane")
HYBRID_ALGO = "All"
FILMS = {1: (16, 6.7), 2: (32, 9.5), 3: (48, 12.5)}        # layers: molecules, A between the walls
LAYER_A = 3.1                                               # a layer's share of a film's box
WALL = {"sigma": 0.319, "epsilon": 0.392, "density": 38.2}  # nm, kJ/mol, carbon atoms a nm^2
FILM_UNITS, FILM_INPLANE = 2, 1                             # a seed


def n_mol(film=None):
    return FILMS[film][0] if film else N_MOL


def box_sides(film=None):
    L = FD.box_side(N_MOL)
    return np.array([L, L, (LAYER_A * film if film else L) + GAP])


def slabs_file(film=None):
    return os.path.join(FD.DATA, f"b3_film{film}.npz") if film else SLABS


def sampled_file(seed, film=None):
    return os.path.join(FD.DATA, f"film{film}_s{seed}.npz" if film else f"slab_n{N_MOL}_s{seed}.npz")


def set_name(film=None):
    """a set's name in the models' files and the scores (b3_read.py): slab, film1, film2, film3."""
    return f"film{film}" if film else "slab"


def tag_of(which, dry=False, film=None):
    """a set's name in results/phaseb_b3/: normal, film2_inplane, dry_normal, dry_film1_normal."""
    return ("dry_" if dry else "") + (f"film{film}_" if film else "") + which


# --------------------------------------------------------------------------------------------- the registration
def registration(repo=REPO, note=REGISTRATION):
    import e4_a3
    return e4_a3.registration(repo, note)


def require_registration(what, repo=REPO):
    rec = registration(repo)
    if not rec["registered"]:
        if what.startswith("inputs ") and os.environ.get("B3_LABEL_BLIND"):
            # Vadic, 28 Dec 2026: the labels run before the registration, blind; parse stays guarded unless
            # B3_UNREGISTERED is set (below).
            print(f"{what}: NOT registered; inputs written blind (B3_LABEL_BLIND), parse waits for the registration",
                  flush=True)
            return {**rec, "blind": "B3_LABEL_BLIND, Vadic 28 Dec 2026: labels computed before the registration"}
        if os.environ.get("B3_UNREGISTERED"):
            # Vadic, 28 Dec 2026: "i dont care about registration anymore ... just run the comparison".  Everything
            # read this way is exploratory.
            print(f"{what}: NOT registered; EXPLORATORY (B3_UNREGISTERED, Vadic 28 Dec 2026)", flush=True)
            return {**rec, "exploratory": "B3_UNREGISTERED, Vadic 28 Dec 2026: no registration"}
        raise SystemExit(f"{what}: B3's labels wait for {REGISTRATION}'s registration ({rec['why']})")
    return rec


# ------------------------------------------------------------------------------------------------- the effect sizes
HB_EV_A = 27.211386245988 / 0.529177210903


def interface_mask(P):
    """(n,) bool, model-free: a molecule whose O lies within 3.5 A of the slab's outer O layer on its side (the 95th
    and 5th percentiles of the O heights)."""
    zO = np.asarray(P, float).reshape(-1, 3, 3)[:, 0, 2]
    top, bot = np.percentile(zO, 95), np.percentile(zO, 5)
    return (zO > top - 3.5) | (zO < bot + 3.5)


def free_oh(P, cell, r_hb=2.6, uz=0.7):
    """[(molecule, h)]: the free O-H bonds, model-free: an H with no other O within r_hb (in-plane minimum image) on a
    molecule in the outer 30 % of the O heights on its side, its O-H pointing out of the slab (|u_z| > uz, outward)."""
    W = np.asarray(P, float).reshape(-1, 3, 3)
    L = np.diag(np.asarray(cell, float))
    O = W[:, 0]
    hi, lo = np.percentile(O[:, 2], 70), np.percentile(O[:, 2], 30)
    out = []
    for m in range(len(W)):
        for h in (1, 2):
            u = W[m, h] - W[m, 0]
            u = u / np.linalg.norm(u)
            d = O - W[m, h]
            d[:, :2] -= np.round(d[:, :2] / L[:2]) * L[:2]
            r = np.linalg.norm(d, axis=1)
            r[m] = np.inf
            if r.min() > r_hb and ((u[2] > uz and O[m, 2] > hi) or (u[2] < -uz and O[m, 2] < lo)):
                out.append((m, h))
    return out


def run_effect_sizes(a):
    """B3's signals and noise from Phase A's rigid test slabs (results/e4_a3/a3_t4.npz: 8 slabs of 64 at 15 A, 0 and
    0.1 V/A; read in A3, so no B3 label is looked at): the normal field's forces and their noise (the net field force,
    zero for neutral molecules), the interfacial layer against the interior, the free O-H against hydrogen-bonded H,
    the slab dipole's change against a uniform dielectric of the bulk's eps_inf in the slab's volume and against no
    screening, and the screening of the field in the slab against T5's bulk field forces."""
    d = np.load(a.t4, allow_pickle=False)
    sel = [i for i in range(len(d["field"])) if d["field"][i] > 0]
    E = float(d["field"][sel[0]])
    rows, free, bonded, rms_all, asr = [], [], [], [], []
    for i in sel:
        P, cell = d["positions"][i], d["cell"][i]
        dF = ((d["forces_f1"][i] - d["forces_f0"][i]) * HB_EV_A).reshape(-1, 3, 3)
        m = interface_mask(P)
        rms = lambda x: float(np.sqrt(np.mean(x ** 2)))           # noqa: E731
        rows.append({"unit": int(d["unit"][i]), "interfacial": int(m.sum()), "rms_interface": rms(dF[m]),
                     "rms_interior": rms(dF[~m]), "dmu_z": float(d["dmu_z"][i]),
                     "O_dFz_over_E": float(dF[:, 0, 2].mean() / E), "H_dFz_over_E": float(dF[:, 1:, 2].mean() / E)})
        rms_all.append(rms(dF))
        asr.append(float(np.linalg.norm(dF.reshape(-1, 3).sum(0)) / np.sqrt(dF.size / 3)))
        W = np.asarray(P).reshape(-1, 3, 3)
        L = np.diag(cell)
        fo = set(free_oh(P, cell))
        for mol, h in fo:
            free.append(abs(dF[mol, h, 2]) / E)
        for mol in range(len(W)):
            for h in (1, 2):
                dd = W[:, 0] - W[mol, h]
                dd[:, :2] -= np.round(dd[:, :2] / L[:2]) * L[:2]
                r = np.linalg.norm(dd, axis=1)
                r[mol] = np.inf
                if r.min() < 2.0:
                    bonded.append(abs(dF[mol, h, 2]) / E)
    ratio = np.array([r["rms_interface"] / r["rms_interior"] for r in rows])
    dmu = np.array([r["dmu_z"] for r in rows])
    cell0 = d["cell"][sel[0]]
    V_water = FD.box_side(N_MOL) ** 3                         # the slab's volume at the liquid's density
    k = 1.0 / (4 * np.pi * 14.399645)                         # e / (A V) per (V/A): P = k (1 - 1/eps) D
    uniform = k * (1 - 1 / a.eps_inf) * E * V_water
    unscreened = k * (a.eps_inf - 1) * E * V_water
    out = {"source": a.t4, "units": [r["unit"] for r in rows], "field_V_A": E, "rows": rows,
           "field_forces": {"rms_eV_A": float(np.mean(rms_all)), "noise_net_force_eV_A": float(np.mean(asr)),
                            "signal_over_noise": float(np.mean(rms_all) / np.mean(asr))},
           "interface_over_interior": {"mean": float(ratio.mean()), "sd": float(ratio.std(ddof=1)),
                                       "se": float(ratio.std(ddof=1) / np.sqrt(len(ratio)))},
           "free_oh": {"n": len(free), "per_slab": len(free) / len(rows), "mean_abs_dFz_over_E": float(np.mean(free)),
                       "sd": float(np.std(free, ddof=1)), "bonded_mean": float(np.mean(bonded)),
                       "bonded_sd": float(np.std(bonded, ddof=1)), "n_bonded": len(bonded),
                       "relative_difference": float(np.mean(free) / np.mean(bonded) - 1),
                       "difference_in_se": float((np.mean(bonded) - np.mean(free))
                                                 / np.sqrt(np.var(free, ddof=1) / len(free)
                                                           + np.var(bonded, ddof=1) / len(bonded)))},
           "dmu_z": {"mean_eA": float(dmu.mean()), "sd_eA": float(dmu.std(ddof=1)),
                     "uniform_bulk_dielectric_eA": float(uniform), "unscreened_eA": float(unscreened),
                     "eps_inf_bulk": a.eps_inf, "slab_volume_A3": float(V_water),
                     "cell_A": np.diag(cell0).tolist()},
           "screening": {"slab_rms_eV_A_per_V_A": float(np.mean(rms_all) / E),
                         "bulk_t5_rms_eV_A_per_V_A": a.bulk_t5_rms / a.bulk_t5_field,
                         "ratio": float((np.mean(rms_all) / E) / (a.bulk_t5_rms / a.bulk_t5_field))},
           "written": time.strftime("%Y-%m-%d %H:%M")}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "effect_sizes.json"), "w"), indent=1)
    f, s = out["free_oh"], out["dmu_z"]
    print(f"field forces: rms {out['field_forces']['rms_eV_A']:.4f} eV/A at {E} V/A, net-force noise "
          f"{out['field_forces']['noise_net_force_eV_A']:.1e} ({out['field_forces']['signal_over_noise']:.0f}x)")
    print(f"interfacial layer / interior, rms field force: {out['interface_over_interior']['mean']:.3f} "
          f"(sd {out['interface_over_interior']['sd']:.3f} over {len(rows)} slabs)")
    print(f"free O-H: {f['n']} ({f['per_slab']:.1f} a slab), |dF_z|/E {f['mean_abs_dFz_over_E']:.3f} (sd {f['sd']:.3f}) "
          f"against H-bonded {f['bonded_mean']:.3f}: {f['relative_difference']:+.0%}, {f['difference_in_se']:.0f} SE")
    print(f"dmu_z {s['mean_eA']:.3f} (sd {s['sd_eA']:.3f}) e A; a uniform dielectric of eps {a.eps_inf} in the slab's "
          f"volume {s['uniform_bulk_dielectric_eA']:.3f}; unscreened {s['unscreened_eA']:.3f}")
    print(f"the slab's field forces per V/A over T5's bulk: {out['screening']['ratio']:.3f} (1/eps_inf = "
          f"{1 / a.eps_inf:.3f})")


# ------------------------------------------------------------------------------------------------------ sampling
def add_walls(system, n, h, Lz):
    """two sheets of carbon, smeared flat, h (A) apart about the middle of a box Lz (A) long, on the O atoms alone:
    2 pi eps rho sigma^2 [2/5 (sigma/d)^10 - (sigma/d)^4] each, d the distance to the sheet."""
    import openmm as mm
    f = mm.CustomExternalForce("A*(0.4*((s/(z-lo))^10+(s/(hi-z))^10)-(s/(z-lo))^4-(s/(hi-z))^4)")
    f.addGlobalParameter("A", 2 * np.pi * WALL["epsilon"] * WALL["density"] * WALL["sigma"] ** 2)
    f.addGlobalParameter("s", WALL["sigma"])
    f.addGlobalParameter("lo", (Lz - h) / 20.0)
    f.addGlobalParameter("hi", (Lz + h) / 20.0)
    for i in range(n):
        f.addParticle(4 * i, [])
    system.addForce(f)


def film_start(film, Ls, seed):
    """(n, 3, 3) A: a film's waters on a square grid a layer, turned at random, about the middle of the box."""
    rng, n = np.random.default_rng(seed), n_mol(film)
    k = int(np.ceil(np.sqrt(n / film)))
    g = np.array([[(i + 0.5 * (m % 2)) / k * Ls[0], (j + 0.5 * (m % 2)) / k * Ls[1],
                   Ls[2] / 2 + (m - (film - 1) / 2) * LAYER_A]
                  for m in range(film) for i in range(k) for j in range(k)])
    keep = np.sort(np.concatenate([m * k * k + rng.permutation(k * k)[:n // film] for m in range(film)]))
    half = np.radians(104.52 / 2)
    w = 0.9572 * np.array([[0, 0, 0], [np.sin(half), 0, np.cos(half)], [-np.sin(half), 0, np.cos(half)]])
    turn = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in keep]
    return np.stack([g[i] + w @ q for i, q in zip(keep, turn)])


def run_sample(a):
    """ring-polymer MD of the slab's or a film's q-TIP4P/F waters in its box (flex_data's model and integrator
    settings): the slab's cubic start box at the bottom of a box GAP longer along z, or the film's between its walls,
    minimised and run --classical_ps classically, EQUIL_PS of RPMD, then SAMPLE_PS with every bead's O, H, H saved each
    FRAME_PS (A, molecules whole, unwrapped along z)."""
    import openmm as mm
    import openmm.unit as u
    if a.seed not in SEEDS:
        raise SystemExit(f"B3's slabs are seeds {SEEDS}, not {a.seed}")
    os.makedirs(FD.DATA, exist_ok=True)
    film, n, dest = a.film, n_mol(a.film), sampled_file(a.seed, a.film)
    if os.path.exists(dest):
        print(f"{dest}: sampled already")
        return
    Ls = box_sides(film)
    t0 = time.time()
    system = FD.qtip4pf_system(n, Ls[0], contract=a.contract, Lz=Ls[2])
    if film:
        add_walls(system, n, FILMS[film][1], Ls[2])
    plat = mm.Platform.getPlatformByName(a.platform)
    props = {"Threads": str(a.threads)} if a.platform == "CPU" else {}
    integ = mm.RPMDIntegrator(a.beads, a.temperature * u.kelvin, a.friction / u.picosecond, a.dt * u.femtosecond,
                              {1: 1} if a.contract else {})
    integ.setRandomNumberSeed(1000 + a.seed)
    ctx = mm.Context(system, integ, plat, props)
    ctx.setPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    a.size = n                                              # flex_data.classical_start's argument names
    P0 = FD.classical_start(system, a, Ls[0], plat, props, film_start(film, Ls, a.seed) if film else None)
    for k in range(a.beads):
        integ.setPositions(k, P0 * u.nanometer)
    integ.step(int(round(a.equil_ps * 1000 / a.dt)))
    print(f"{f'film {film}' if film else 'slab'} seed {a.seed}: RPMD equilibrated ({a.equil_ps} ps)  "
          f"[{time.time() - t0:.0f} s]", flush=True)
    frames = []
    for _ in range(int(round(a.ps / FRAME_PS))):
        integ.step(int(round(FRAME_PS * 1000 / a.dt)))
        frames.append(np.array([FD.whole(integ.getState(k, getPositions=True).getPositions(asNumpy=True)
                                         .value_in_unit(u.angstrom), Ls) for k in range(a.beads)]))
        print(f"  {len(frames)} frames  [{time.time() - t0:.0f} s]", flush=True)
    meta = {"seed": a.seed, "n_mol": n, "film": film, "walls_A": FILMS[film][1] if film else None, "beads": a.beads,
            "T_K": a.temperature, "dt_fs": a.dt, "frame_ps": FRAME_PS,
            "equil_ps": a.equil_ps, "ps": a.ps, "box_A": Ls.tolist(), "gap_A": GAP, "model": "q-TIP4P/F",
            "contract": a.contract, "seconds": time.time() - t0, "written": time.strftime("%Y-%m-%d %H:%M")}
    np.savez(dest + ".tmp.npz", beads=np.asarray(frames, np.float32), box=Ls,
             time_ps=a.equil_ps + FRAME_PS * np.arange(1, len(frames) + 1), meta=np.array(json.dumps(meta)))
    os.replace(dest + ".tmp.npz", dest)
    print(f"{dest}: {len(frames)} frames x {a.beads} beads  [{time.time() - t0:.0f} s]")


def centred_slab(W, Ls):
    """(n, 3, 3) A: a bead's waters (whole, unwrapped) with every O wrapped into the box in the plane (molecules kept
    whole) and the slab's O centre along z moved to the box's middle."""
    W = np.asarray(W, float).copy()
    shift = np.zeros_like(W[:, 0])
    shift[:, :2] = -np.floor(W[:, 0, :2] / Ls[:2]) * Ls[:2]
    W = W + shift[:, None, :]
    W[..., 2] += Ls[2] / 2 - W[:, 0, 2].mean()
    return W


def slab_ok(W, Ls, S):
    """(ok, why) for a centred slab: inside the surfaces' range, no molecule left alone, MARGIN_A from the faces."""
    if not FD.inside(S, W):
        return False, "a molecule outside the surfaces' range"
    O = W[:, 0]
    d = O[:, None, :] - O[None, :, :]
    d[..., :2] -= np.round(d[..., :2] / Ls[:2]) * Ls[:2]
    r = np.linalg.norm(d, axis=-1)
    np.fill_diagonal(r, np.inf)
    if np.any(r.min(1) > ISOLATED_A):
        return False, "a molecule has left the slab"
    z = W[..., 2]
    if z.min() < MARGIN_A or z.max() > Ls[2] - MARGIN_A:
        return False, "the slab comes within the margin of a face"
    return True, ""


def run_cut(a):
    """data/e4/flex/b3_slabs.npz, or b3_film<n>.npz (positions only, as B2a's cut-test): each seed's first
    UNITS_PER_SEED kept frames, one drawn bead each, centred; the first INPLANE_PER_SEED of each seed marked for the
    in-plane set (a film: FILM_UNITS, FILM_INPLANE).  The rule is the note's (section 2); no label exists until the
    registration."""
    film, S = a.film, FD.surfaces()
    units, inplane_n = (FILM_UNITS, FILM_INPLANE) if film else (UNITS_PER_SEED, INPLANE_PER_SEED)
    rng = np.random.default_rng(CUT_SEED + (film or 0))
    Ls, out = box_sides(film), slabs_file(film)
    P, src, inplane, seeds, frames, beads, times, skipped = [], [], [], [], [], [], [], []
    for seed in SEEDS:
        f = sampled_file(seed, film)
        if not os.path.exists(f):
            raise SystemExit(f"{f}: sample --seed {seed} first")
        d = np.load(f, allow_pickle=False)
        B, tps = np.asarray(d["beads"], float), np.asarray(d["time_ps"], float)
        kept = 0
        for fi in range(B.shape[0]):
            bi = int(rng.integers(B.shape[1]))
            W = centred_slab(B[fi, bi], Ls)
            ok, why = slab_ok(W, Ls, S)
            if not ok:
                skipped.append(f"seed {seed} frame {fi} bead {bi}: {why}")
                continue
            P.append(W.reshape(-1, 3))
            src.append(f"{os.path.basename(f)[:-len('.npz')]} frame {fi} bead {bi} ({tps[fi]:g} ps)")
            inplane.append(kept < inplane_n)
            seeds.append(seed)
            frames.append(fi)
            beads.append(bi)
            times.append(tps[fi])
            kept += 1
            if kept == units:
                break
        if kept < units:
            raise SystemExit(f"seed {seed}: {kept} slabs kept of {units}: sample longer ({skipped})")
    np.savez(out, positions=np.asarray(P), cell=np.diag(Ls), source=np.array(src), inplane=np.array(inplane),
             seed=np.array(seeds), frame=np.array(frames), bead=np.array(beads), time_ps=np.array(times),
             skipped=np.array(skipped if skipped else [""]))
    print(f"{out}: {len(P)} slabs ({sum(inplane)} in-plane); skipped {len(skipped)}")


def run_d3(a):
    """results/phaseb_b3/d3.npz: the intermolecular two-body D3(0) of every slab and film that has been cut, added to
    VASP's energies (hartree) and forces (hartree/bohr) as flex_data.py d3 does for the cells: <set>_energy (U,),
    <set>_forces (U, 3n, 3), <set> as set_name."""
    out = {}
    for film in (None, *FILMS):
        if os.path.exists(slabs_file(film)):
            d = np.load(slabs_file(film), allow_pickle=False)
            r = [FD.d3_inter(p, d["cell"], "zero") for p in d["positions"]]
            out[f"{set_name(film)}_energy"] = np.array([x[0] for x in r])
            out[f"{set_name(film)}_forces"] = np.stack([-x[1] for x in r])
    if not out:
        raise SystemExit("nothing cut yet")
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "d3.npz"), **out)
    print(f"{OUT}/d3.npz: " + ", ".join(f"{k[:-7]} {len(v)}" for k, v in out.items() if k.endswith("_energy")))


# ---------------------------------------------------------------------------------------------------- VASP inputs
def dry_slab(k, film=None):
    """a slab made from flexible training cell k (A0's construction: the box lengthened along z by GAP, the molecules
    whole and moved up by half of it): --dry's structure, to check the scripts and time the runs before registering.  A
    film's: as many of the cell's molecules as it has, the lowest ones, in its box."""
    s = FD.flex_cell(k, False)
    if s["valid"]:
        raise SystemExit(f"cell {k} is a validation cell")
    L = np.diag(np.asarray(s["cell"], float))
    W = np.asarray(s["positions"], float).reshape(-1, 3, 3)
    W = W - np.floor(W[:, :1] / L) * L                        # each O in the box, the molecule whole with it
    d = W[:, 1:] - W[:, :1]
    W[:, 1:] = W[:, :1] + d - np.round(d / L) * L
    if film:
        W, Ls = W[np.sort(np.argsort(W[:, 0, 2], kind="stable")[:n_mol(film)])], box_sides(film)
        cell = np.diag([L[0], L[1], Ls[2]])
        W[..., 2] += Ls[2] / 2 - W[:, 0, 2].mean()
        return {"positions": W.reshape(-1, 3), "cell": cell, "inplane": True,
                "source": f"flex training cell {k}, its lowest {n_mol(film)} molecules, box {Ls[2]:.1f} A"}
    cell = np.diag([L[0], L[1], L[2] + GAP])
    return {"positions": (W + np.array([0, 0, GAP / 2])).reshape(-1, 3), "cell": cell,
            "source": f"flex training cell {k} + {GAP:g} A (A0's construction)", "inplane": True}


def unit_structure(k, dry=False, film=None):
    if dry:
        return dry_slab(k, film)
    d = np.load(slabs_file(film), allow_pickle=False)
    if not 0 <= k < len(d["positions"]):
        raise SystemExit(f"B3 has {len(d['positions'])} slabs, not unit {k}")
    return {"positions": np.asarray(d["positions"][k], float), "cell": np.asarray(d["cell"], float),
            "source": str(d["source"][k]), "inplane": bool(d["inplane"][k])}


def stages(which, k, algo=HYBRID_ALGO, film=None):
    """[(stage, executable, seed stage or None, INCAR)] in the order they run."""
    import e4_a1 as A1
    import e4_a3 as A3
    name, n = f"b3_{tag_of(which, film=film)}_{k}", n_mol(film)
    if which == "normal":
        return [("gga", "gam", None, A3.slab_incar(f"{name}_gga", n, None)),
                ("f0", "gam", "gga", A3.slab_incar(f"{name}_f0", n, 0.0, algo)),
                ("fp", "gam", "f0", A3.slab_incar(f"{name}_fp", n, FIELD, algo)),
                ("fm", "gam", "f0", A3.slab_incar(f"{name}_fm", n, -FIELD, algo))]
    if which == "inplane":
        if film:      # WP5's INCAR with the film's own NBANDS (eps_incar's is the 64-molecule cell's); 28 Dec 2026
            import e4_a0 as A0
            return [("eps", "std", None, A0.incar(f"a1_eps_{name}", True, A1.ENCUT, n,
                                                  extra={"PRECFOCK": "Normal", "ALGO": "Normal", "LCALCEPS": ".TRUE."}))]
        return [("eps", "std", None, A1.eps_incar(name))]
    raise SystemExit(f"no B3 set {which!r} ({', '.join(SETS)})")


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def write_inputs(which, k, out=OUT, potcars=None, dry=False, replace=False, film=None):
    """results/phaseb_b3/vasp/<set>/unit_K/ (--dry: vasp/dry_<set>/): POSCAR, KPOINTS (Gamma), POTCAR (O_h, H_h),
    INCAR.<stage>, stages.list (stage, executable, seed), unit.json.  Kept if the same; refused if different unless
    replace (the old as *.prev).  Guarded unless dry."""
    import e4_a0 as A
    import e4_a1 as A1
    tag = tag_of(which, dry, film)
    reg = None if dry else require_registration(f"inputs {tag} {k}")
    u = unit_structure(k, dry, film)
    if which == "inplane" and not u["inplane"]:
        raise SystemExit(f"unit {k} is not one of the in-plane slabs")
    st = stages(which, k, film=film)
    text, info = A.potcar(potcars or A1.POTCARS, A1.SUFFIX)
    files = {"POSCAR": A.poscar(f"b3_{tag}_{k} {u['source']}", u["positions"], u["cell"]), "KPOINTS": A.GAMMA,
             "POTCAR": text, "stages.list": "".join(f"{s} {exe} {seed or '-'}\n" for s, exe, seed, _ in st)}
    files.update({f"INCAR.{s}": inc for s, _, _, inc in st})
    d = os.path.join(out, "vasp", tag, f"unit_{k}")
    os.makedirs(d, exist_ok=True)
    differ = [f for f, t in files.items() if os.path.exists(os.path.join(d, f)) and open(os.path.join(d, f)).read() != t]
    if differ and not replace:
        raise SystemExit(f"{d}: {', '.join(differ)} differ from what would be written now; nothing changed "
                         "(--replace keeps the old as *.prev)")
    for f in differ:
        os.replace(os.path.join(d, f), os.path.join(d, f + ".prev"))
    for f, t in files.items():
        p = os.path.join(d, f)
        if not os.path.exists(p):
            with open(p, "w") as fh:
                fh.write(t)
    rec = {"set": which, "dry": bool(dry), "film": film, "unit": int(k), "source": u["source"], "n_mol": n_mol(film),
           "field_V_A": FIELD if which == "normal" else None, "algo_hybrid": HYBRID_ALGO,
           "stages": [[s, exe, seed] for s, exe, seed, _ in st], "incar_sha": {s: _sha(inc) for s, _, _, inc in st},
           "potcars": {e: v["TITEL"] for e, v in info.items()}, "order": A.vasp_order(3 * n_mol(film)).tolist(),
           "registration": reg, "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(d, "unit.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"{d}: inputs written ({', '.join(s for s, _, _, _ in st)})")
    return rec


# ------------------------------------------------------------------------------------------------------- parsing
def parse_unit(which, k, out=OUT, dry=False, film=None):
    """unit K's runs into results/phaseb_b3/<set>/unit_K.npz, or unit_K.failed.json with the reasons.  normal: every
    stage's energy (eV), forces (eV/A, our order), the dipole correction's dipole (e A) and time; gga must finish
    only (a seed, A3's rule); the others must converge and print a dipole.  inplane: eps_inf and the Born charges
    (our order, VASP's rows: the field's index first).  Guarded unless dry."""
    import e4_a1 as A1
    import e4_a2 as A2
    tag = tag_of(which, dry, film)
    if not dry:
        require_registration(f"parse {tag} {k}")
    d = os.path.join(out, "vasp", tag, f"unit_{k}")
    rec = json.load(open(os.path.join(d, "unit.json")))
    order = np.asarray(rec["order"])
    n3 = 3 * int(rec["n_mol"])
    runs, why = {}, []
    for s, exe, seed in rec["stages"]:
        p = os.path.join(d, f"OUTCAR.{s}")
        if not os.path.exists(p):
            why.append(f"OUTCAR.{s} missing")
            continue
        r = runs[s] = A1.parse_run(p, order)
        if not r["done"]:
            why.append(f"OUTCAR.{s} unfinished")
        elif s == "gga":
            pass
        elif not r["ediff_reached"]:
            why.append(f"OUTCAR.{s}: EDIFF never reached")
        elif which == "normal" and not r["converged"]:
            why.append(f"OUTCAR.{s} not converged ({r['scf_steps']} SCF steps)")
        elif r["energy_eV"] is None or r.get("forces_eV_A") is None or np.shape(r["forces_eV_A"]) != (n3, 3):
            why.append(f"OUTCAR.{s}: no energy or forces")
        elif which == "normal" and r["dipole_eA"] is None:
            why.append(f"OUTCAR.{s}: no dipole (LDIPOL)")
    Z = None
    if which == "inplane" and "eps" in runs and not why:
        Z = A2.born_charges(os.path.join(d, "OUTCAR.eps"), order)
        if runs["eps"]["eps_inf"] is None or Z is None:
            why.append("OUTCAR.eps: no dielectric tensor or Born charges")
    sdir = os.path.join(out, tag)
    os.makedirs(sdir, exist_ok=True)
    fp = os.path.join(sdir, f"unit_{k}.failed.json")
    if why:
        json.dump({"set": tag, "unit": int(k), "why": why}, open(fp, "w"), indent=1)
        return False, {"unit": int(k), "why": why}
    u = unit_structure(k, dry, film)
    arrays = {"set": np.array(tag), "unit": np.array(int(k)), "source": np.array(rec["source"]),
              "positions": u["positions"], "cell": u["cell"], "field_V_A": np.array(rec["field_V_A"] or np.nan),
              "incar_sha": np.array(json.dumps(rec["incar_sha"])),
              "registration_commit": np.array((rec.get("registration") or {}).get("commit") or "")}
    hours = 0.0
    for s, r in runs.items():
        arrays.update({f"{s}_energy_eV": np.array(np.nan if r["energy_eV"] is None else r["energy_eV"]),
                       f"{s}_forces_eV_A": (np.full((n3, 3), np.nan) if r.get("forces_eV_A") is None
                                            else np.asarray(r["forces_eV_A"], float)),
                       f"{s}_dipole_eA": np.full(3, np.nan) if r["dipole_eA"] is None else np.asarray(r["dipole_eA"]),
                       f"{s}_converged": np.array(bool(r["converged"])), f"{s}_scf": np.array(r["scf_steps"]),
                       f"{s}_elapsed_s": np.array(r["elapsed_s"] or np.nan)})
        hours += (r["elapsed_s"] or 0) / 3600
    if which == "inplane":
        arrays.update(eps_inf=np.asarray(runs["eps"]["eps_inf"], float), born=np.asarray(Z, float))
    arrays["hours"] = np.array(hours)
    np.savez(os.path.join(sdir, f"unit_{k}.npz"), **arrays)
    if os.path.exists(fp):
        os.remove(fp)
    return True, {"unit": int(k), "hours": hours}


def run_status(a):
    for which in SETS:
        for tag in (tag_of(which, dry, film) for film in (None, *FILMS) for dry in (False, True)):
            done = sorted(glob.glob(os.path.join(OUT, tag, "unit_*.npz")))
            failed = sorted(glob.glob(os.path.join(OUT, tag, "unit_*.failed.json")))
            if done or failed:
                h = [float(np.load(f)["hours"]) for f in done]
                print(f"{tag}: {len(done)} parsed ({sum(h):.1f} h, {np.mean(h) if h else 0:.1f} h a unit), "
                      f"{len(failed)} failed")
    rec = registration()
    print(f"registration: {'registered' if rec['registered'] else 'not registered'} ({rec['why']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("registration")
    e = sub.add_parser("effect-sizes")
    e.add_argument("--t4", default="results/e4_a3/a3_t4.npz")
    e.add_argument("--eps_inf", type=float, default=1.7532, help="the flexible test cells' VASP mean (B2a)")
    e.add_argument("--bulk_t5_rms", type=float, default=1.12e-2, help="eV/A: A2's T5 dry run, F(E) - F(0) rms")
    e.add_argument("--bulk_t5_field", type=float, default=0.03, help="V/A: that run's field (Berry phase)")
    s = sub.add_parser("sample")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--ps", type=float, default=SAMPLE_PS)
    s.add_argument("--equil_ps", type=float, default=EQUIL_PS)
    s.add_argument("--classical_ps", type=float, default=5.0)
    s.add_argument("--beads", type=int, default=32)
    s.add_argument("--temperature", type=float, default=300.0)
    s.add_argument("--dt", type=float, default=0.5)
    s.add_argument("--friction", type=float, default=1.0)
    s.add_argument("--contract", type=int, default=1)
    s.add_argument("--platform", default="CPU")
    s.add_argument("--threads", type=int, default=8)
    film = {"type": int, "choices": tuple(FILMS), "default": None, "help": "a film of this many layers, not the slab"}
    s.add_argument("--film", **film)
    sub.add_parser("cut").add_argument("--film", **film)
    sub.add_parser("d3")
    for name in ("inputs", "parse"):
        p = sub.add_parser(name)
        p.add_argument("set", choices=SETS)
        p.add_argument("unit", type=int)
        p.add_argument("--dry", action="store_true", help="made from flexible training cell <unit> (A0's construction)")
        p.add_argument("--film", **film)
        if name == "inputs":
            p.add_argument("--potcars", default=None)
            p.add_argument("--replace", action="store_true")
    sub.add_parser("status")
    a = ap.parse_args()
    os.chdir(REPO)
    if a.cmd == "registration":
        rec = registration()
        print(json.dumps(rec, indent=1))
    elif a.cmd == "effect-sizes":
        run_effect_sizes(a)
    elif a.cmd == "sample":
        run_sample(a)
    elif a.cmd == "cut":
        run_cut(a)
    elif a.cmd == "d3":
        run_d3(a)
    elif a.cmd == "inputs":
        write_inputs(a.set, a.unit, potcars=a.potcars, dry=a.dry, replace=a.replace, film=a.film)
    elif a.cmd == "parse":
        ok, rec = parse_unit(a.set, a.unit, dry=a.dry, film=a.film)
        print(rec)
        if not ok:
            sys.exit(1)
    elif a.cmd == "status":
        run_status(a)


if __name__ == "__main__":
    main()
