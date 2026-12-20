"""
phaseb_interface.py -- Phase B, B3: flexible water's liquid-vapour interface against revPBE0-D3(0)
(notes/phaseb-b3-registration.md; 20 Dec 2026, Vadic: "the headline", one paper, the interface first).

    python scripts/phaseb_interface.py registration            # the guard's verdict on the B3 note
    python scripts/phaseb_interface.py effect-sizes            # from Phase A's rigid test slabs (A3's t4, read in A3)
    python scripts/phaseb_interface.py sample --seed 200       # (env omm) RPMD q-TIP4P/F slab, a B3 seed: positions only
    python scripts/phaseb_interface.py cut                     # data/e4/flex/b3_slabs.npz (positions only)
    python scripts/phaseb_interface.py inputs SET K [--dry]    # results/phaseb_b3/vasp/<set>/unit_K/ (guarded)
    python scripts/phaseb_interface.py parse SET K [--dry]     # results/phaseb_b3/<set>/unit_K.npz (guarded)
    python scripts/phaseb_interface.py status

The structures.  Liquid-vapour slabs of N_MOL flexible waters in the flexible cells' in-plane box (12.42 A square) with
GAP of vacuum, from ring-polymer MD of q-TIP4P/F (scripts/flex_data.py's model and settings: 32 beads, 300 K, 0.5 fs,
the reciprocal space contracted) in the slab box itself: the slab forms its own interfaces over EQUIL_PS before any
frame is kept.  Two seeds of their own (SEEDS, past Phase B's test seeds), frames FRAME_PS apart, one bead a frame
(drawn); a frame is kept if every molecule lies inside the monomer surfaces' range, no molecule has left the slab (an
O with no other O within ISOLATED_A) and the slab, centred along z, keeps MARGIN_A from the box's faces.  The first
UNITS_PER_SEED kept frames of each seed are the units (8); the first two of each seed also get the in-plane set.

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


def box_sides():
    L = FD.box_side(N_MOL)
    return np.array([L, L, L + GAP])


# --------------------------------------------------------------------------------------------- the registration
def registration(repo=REPO, note=REGISTRATION):
    import e4_a3
    return e4_a3.registration(repo, note)


def require_registration(what, repo=REPO):
    rec = registration(repo)
    if not rec["registered"]:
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
def run_sample(a):
    """ring-polymer MD of N_MOL q-TIP4P/F waters in the slab box (flex_data's model and integrator settings): the
    cubic start box at the bottom of a box GAP longer along z, minimised and run --classical_ps classically, EQUIL_PS
    of RPMD, then SAMPLE_PS with every bead's O, H, H saved each FRAME_PS (A, molecules whole, unwrapped along z)."""
    import openmm as mm
    import openmm.unit as u
    if a.seed not in SEEDS:
        raise SystemExit(f"B3's slabs are seeds {SEEDS}, not {a.seed}")
    os.makedirs(FD.DATA, exist_ok=True)
    dest = os.path.join(FD.DATA, f"slab_n{N_MOL}_s{a.seed}.npz")
    if os.path.exists(dest):
        print(f"{dest}: sampled already")
        return
    Ls = box_sides()
    t0 = time.time()
    system = FD.qtip4pf_system(N_MOL, Ls[0], contract=a.contract, Lz=Ls[2])
    plat = mm.Platform.getPlatformByName(a.platform)
    props = {"Threads": str(a.threads)} if a.platform == "CPU" else {}
    integ = mm.RPMDIntegrator(a.beads, a.temperature * u.kelvin, a.friction / u.picosecond, a.dt * u.femtosecond,
                              {1: 1} if a.contract else {})
    integ.setRandomNumberSeed(1000 + a.seed)
    ctx = mm.Context(system, integ, plat, props)
    ctx.setPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    a.size = N_MOL                                          # flex_data.classical_start's argument names
    P0 = FD.classical_start(system, a, Ls[0], plat, props)
    for k in range(a.beads):
        integ.setPositions(k, P0 * u.nanometer)
    integ.step(int(round(a.equil_ps * 1000 / a.dt)))
    print(f"slab seed {a.seed}: RPMD equilibrated ({a.equil_ps} ps)  [{time.time() - t0:.0f} s]", flush=True)
    frames = []
    for _ in range(int(round(a.ps / FRAME_PS))):
        integ.step(int(round(FRAME_PS * 1000 / a.dt)))
        frames.append(np.array([FD.whole(integ.getState(k, getPositions=True).getPositions(asNumpy=True)
                                         .value_in_unit(u.angstrom), Ls) for k in range(a.beads)]))
        print(f"  {len(frames)} frames  [{time.time() - t0:.0f} s]", flush=True)
    meta = {"seed": a.seed, "n_mol": N_MOL, "beads": a.beads, "T_K": a.temperature, "dt_fs": a.dt, "frame_ps": FRAME_PS,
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
    """data/e4/flex/b3_slabs.npz (positions only, as B2a's cut-test): each seed's first UNITS_PER_SEED kept frames, one
    drawn bead each, centred; the first INPLANE_PER_SEED of each seed marked for the in-plane set.  The rule is the
    note's (section 3); no label exists until the registration."""
    S = FD.surfaces()
    rng = np.random.default_rng(CUT_SEED)
    Ls = box_sides()
    P, src, inplane, seeds, frames, beads, times, skipped = [], [], [], [], [], [], [], []
    for seed in SEEDS:
        f = os.path.join(FD.DATA, f"slab_n{N_MOL}_s{seed}.npz")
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
            src.append(f"slab_n{N_MOL}_s{seed} frame {fi} bead {bi} ({tps[fi]:g} ps)")
            inplane.append(kept < INPLANE_PER_SEED)
            seeds.append(seed)
            frames.append(fi)
            beads.append(bi)
            times.append(tps[fi])
            kept += 1
            if kept == UNITS_PER_SEED:
                break
        if kept < UNITS_PER_SEED:
            raise SystemExit(f"seed {seed}: {kept} slabs kept of {UNITS_PER_SEED}: sample longer ({skipped})")
    np.savez(SLABS, positions=np.asarray(P), cell=np.diag(Ls), source=np.array(src), inplane=np.array(inplane),
             seed=np.array(seeds), frame=np.array(frames), bead=np.array(beads), time_ps=np.array(times),
             skipped=np.array(skipped if skipped else [""]))
    print(f"{SLABS}: {len(P)} slabs ({sum(inplane)} in-plane); skipped {len(skipped)}")


# ---------------------------------------------------------------------------------------------------- VASP inputs
def dry_slab(k):
    """a slab made from flexible training cell k (A0's construction: the box lengthened along z by GAP, the molecules
    whole and moved up by half of it): --dry's structure, to check the scripts and time the runs before registering."""
    s = FD.flex_cell(k, False)
    if s["valid"]:
        raise SystemExit(f"cell {k} is a validation cell")
    L = np.diag(np.asarray(s["cell"], float))
    W = np.asarray(s["positions"], float).reshape(-1, 3, 3)
    W = W - np.floor(W[:, :1] / L) * L                        # each O in the box, the molecule whole with it
    d = W[:, 1:] - W[:, :1]
    W[:, 1:] = W[:, :1] + d - np.round(d / L) * L
    cell = np.diag([L[0], L[1], L[2] + GAP])
    return {"positions": (W + np.array([0, 0, GAP / 2])).reshape(-1, 3), "cell": cell,
            "source": f"flex training cell {k} + {GAP:g} A (A0's construction)", "inplane": True}


def unit_structure(k, dry=False):
    if dry:
        return dry_slab(k)
    d = np.load(SLABS, allow_pickle=False)
    if not 0 <= k < len(d["positions"]):
        raise SystemExit(f"B3 has {len(d['positions'])} slabs, not unit {k}")
    return {"positions": np.asarray(d["positions"][k], float), "cell": np.asarray(d["cell"], float),
            "source": str(d["source"][k]), "inplane": bool(d["inplane"][k])}


def stages(which, k, algo=HYBRID_ALGO):
    """[(stage, executable, seed stage or None, INCAR)] in the order they run."""
    import e4_a1 as A1
    import e4_a3 as A3
    name = f"b3_{which}_{k}"
    if which == "normal":
        return [("gga", "gam", None, A3.slab_incar(f"{name}_gga", N_MOL, None)),
                ("f0", "gam", "gga", A3.slab_incar(f"{name}_f0", N_MOL, 0.0, algo)),
                ("fp", "gam", "f0", A3.slab_incar(f"{name}_fp", N_MOL, FIELD, algo)),
                ("fm", "gam", "f0", A3.slab_incar(f"{name}_fm", N_MOL, -FIELD, algo))]
    if which == "inplane":
        return [("eps", "std", None, A1.eps_incar(name))]
    raise SystemExit(f"no B3 set {which!r} ({', '.join(SETS)})")


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def write_inputs(which, k, out=OUT, potcars=None, dry=False, replace=False):
    """results/phaseb_b3/vasp/<set>/unit_K/ (--dry: vasp/dry_<set>/): POSCAR, KPOINTS (Gamma), POTCAR (O_h, H_h),
    INCAR.<stage>, stages.list (stage, executable, seed), unit.json.  Kept if the same; refused if different unless
    replace (the old as *.prev).  Guarded unless dry."""
    import e4_a0 as A
    import e4_a1 as A1
    reg = None if dry else require_registration(f"inputs {which} {k}")
    u = unit_structure(k, dry)
    if which == "inplane" and not u["inplane"]:
        raise SystemExit(f"unit {k} is not one of the in-plane slabs")
    st = stages(which, k)
    text, info = A.potcar(potcars or A1.POTCARS, A1.SUFFIX)
    tag = f"dry_{which}" if dry else which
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
    rec = {"set": which, "dry": bool(dry), "unit": int(k), "source": u["source"], "n_mol": N_MOL,
           "field_V_A": FIELD if which == "normal" else None, "algo_hybrid": HYBRID_ALGO,
           "stages": [[s, exe, seed] for s, exe, seed, _ in st], "incar_sha": {s: _sha(inc) for s, _, _, inc in st},
           "potcars": {e: v["TITEL"] for e, v in info.items()}, "order": A.vasp_order(3 * N_MOL).tolist(),
           "registration": reg, "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(d, "unit.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    print(f"{d}: inputs written ({', '.join(s for s, _, _, _ in st)})")
    return rec


# ------------------------------------------------------------------------------------------------------- parsing
def parse_unit(which, k, out=OUT, dry=False):
    """unit K's runs into results/phaseb_b3/<set>/unit_K.npz, or unit_K.failed.json with the reasons.  normal: every
    stage's energy (eV), forces (eV/A, our order), the dipole correction's dipole (e A) and time; gga must finish
    only (a seed, A3's rule); the others must converge and print a dipole.  inplane: eps_inf and the Born charges
    (our order, VASP's rows: the field's index first).  Guarded unless dry."""
    import e4_a1 as A1
    import e4_a2 as A2
    if not dry:
        require_registration(f"parse {which} {k}")
    tag = f"dry_{which}" if dry else which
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
    u = unit_structure(k, dry)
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
        for tag in (which, f"dry_{which}"):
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
    sub.add_parser("cut")
    for name in ("inputs", "parse"):
        p = sub.add_parser(name)
        p.add_argument("set", choices=SETS)
        p.add_argument("unit", type=int)
        p.add_argument("--dry", action="store_true", help="a slab from flexible training cell <unit> (A0's construction)")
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
    elif a.cmd == "inputs":
        write_inputs(a.set, a.unit, potcars=a.potcars, dry=a.dry, replace=a.replace)
    elif a.cmd == "parse":
        ok, rec = parse_unit(a.set, a.unit, dry=a.dry)
        print(rec)
        if not ok:
            sys.exit(1)
    elif a.cmd == "status":
        run_status(a)


if __name__ == "__main__":
    main()
