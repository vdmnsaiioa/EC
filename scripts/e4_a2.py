"""
e4_a2.py -- Phase A, A2 (notes/e4-a2-registration.md): what the registration needs before it is registered.  NumPy
only; VASP runs in run_e4_a2_t5_dry.sh.

    python scripts/e4_a2.py t5-dry-inputs [--field 0.03]   # results/e4_a2/t5_dry_all/: A1's cell 0 in a field
    python scripts/e4_a2.py t5-dry-read [--eps_outcar P]   # does it run, at what cost; its response against WP5's
    python scripts/e4_a2.py effect-sizes [--d3 auto]       # section 7: results/e4_a2/effect_sizes.json, the 3x rule

The effect sizes (section 7, section 10's item 3; programme-plan.md section 4.4: a test whose signal is below 3x its
noise is dropped) are computed from data that exist before any test label: job 19's wB97M-V pair labels (T1), A1's
calibration clusters (T2), WP5's epsilon_inf (T3a), E4's MB-pol-trained models on MB-pol's 64- and 128-molecule
frames (T3b), the test frames' positions with A1's site model (T4a), A0's slab (T4b) and T5's dry run.  Every input is
looked for in this clone, then ~/EC, then ~/EC-a1 (--roots); a missing one is reported and its test left pending.  See
run_effect_sizes for what each test reads.

T5's dry run (Vadic, 10 Dec, D3): T5 puts bulk cells in a uniform field.  In a periodic cell that needs VASP's
Berry-phase finite field (EFIELD_PEAD, the electric enthalpy E_0 - Omega E.P), which no run here has tried, with a
hybrid least of all: VASP's pages describe it for insulators on a regular k-mesh that includes Gamma, and say nothing
of hybrids.  The dry run is one TRAINING cell (A1's cell 0, never a test cell) at section 2's settings, vasp_std at
Gamma as WP5 ran it, with one field along z.  It reads:

  - whether it runs and converges with the hybrid, its time and memory (T5's cost);
  - the field-induced change of the cell's electronic dipole, Delta M_z / (eps_0 E V), against WP5's own
    eps_inf_zz - 1 for cell 0 (1.7148 isotropic): the finite field and the linear response must agree, which checks
    the method at our settings;
  - the field-induced forces F(E) - F(0) (F(0): A1's cell 0 label, vasp_gam) as each molecule's torque about its
    centre of mass, T5's reading (its net force, zero to first order for a neutral molecule in a uniform field, beside),
    against the noise: vasp_std against vasp_gam at zero field (WP5's cell 0 run: LCALCEPS leaves the field out of its
    printed forces, so they are its zero-field forces), so a signal below 3x that noise drops T5 (programme-plan.md
    section 4.4);
  - beside, a check of the forces themselves: F(E) - F(0), both vasp_std (WP5's printed forces as F(0)), against WP5's
    Born effective charges times E, atom by atom (slope and correlation; read for both index orders of VASP's Z*).

The first dry run (job 11461256, results/e4_a2/t5_dry/, 11 Dec) left LPEAD_RELAX out: VASP's EFIELD_PEAD then acts on
the electrons only (chi_zz within 0.8 % of WP5's) and the printed forces carry no field (F(E) - F(0) 2.6e-4 eV/A rms,
uncorrelated with Z*.E at 1.1e-2), so its torques read 0.92x the noise.  The field's forces need LPEAD_RELAX = .TRUE.
(VASP forum, Dec 2024; not with LCALCEPS).  The second (job 11478401, results/e4_a2/t5_dry_relax/, 13 Dec) had it, with
NSW = 0 and ALGO Normal: the field's -E.P entered the energy but VASP 6.5.1 printed no forces.  Checks in revPBE on the
same cell (13 Dec, ~/t5_pead_check): NSW = 1 with ALGO Normal still gives none (g(F) = 0); ALGO = All with NSW = 1,
IBRION = 1 prints them, F(E) - F(0) 1.07e-2 eV/A rms, slope 0.968 and correlation 0.999 against revPBE0's Z*.E (job
11480223).  So dry_incar uses ALGO = All (the same calculation as Normal, A0d; about 1.36x the cost) and one ionic step,
and the dry run is repeated in T5_DIR.

The field: VASP warns when e |E . a_i| > E_gap / (10 N_i) (N_i k-points along a_i; here 1), past which the electric
enthalpy loses its minimum.  For a 12.4 A cell and a gap near 8 eV that is about 0.065 V/A, so T5's planned
0.05-0.2 V/A cannot be reached in a 64-molecule cell; the dry run takes 0.03 V/A, half the limit, and T5's fields are
set from it (at most 0.05 V/A).
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import e4_a0 as A                                         # noqa: E402
import e4_a1 as A1m                                       # noqa: E402

OUT = "results/e4_a2"
A1 = "results/e4_a1"
CELL = 0                                                   # A1's cell 0: a training cell (WP2's order)
POTCARS = "/home/energy/modules/software/VASP/vasp-potpaw-64/potpaw_PBE"
N_MOL = 64
EPS0 = 0.0055263494                                        # e / (V A)
FIELD = 0.03                                               # V/A along z
EPS_OUTCAR = (os.path.expanduser("~/EC-a1/results/e4_a1/eps/cell_0/OUTCAR"),
              "results/e4_a1/eps/cell_0/OUTCAR")
CHECK = {"chi_rel": 0.02}                                  # the finite field's chi_zz against WP5's, relative
T5_DIR = "t5_dry_all"                                      # the third dry run (t5_dry: no LPEAD_RELAX; t5_dry_relax: no forces)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def dry_incar(field):
    """section 2's revPBE0 (A1's cell INCAR, as WP5's: from scratch, PRECFOCK Normal) with the field, the field's forces
    on the ions (LPEAD_RELAX: without it EFIELD_PEAD acts on the electrons only) and the Berry phase's dipole printed.
    ALGO = All, not A0d's Normal, and one ionic step (NSW 1, IBRION 1, ISIF 0): under LPEAD_RELAX, VASP 6.5.1 prints no
    forces with ALGO Normal, at NSW 0 or 1 (the module docstring; job 11480223).  The ions are not moved before the
    forces are printed."""
    return A.incar("a2_t5_dry", True, A1m.ENCUT, N_MOL,
                   extra={"PRECFOCK": "Normal", "ALGO": "All", "EFIELD_PEAD": f"0.0 0.0 {field:.4f}",
                          "LPEAD_RELAX": ".TRUE.", "LCALCPOL": ".TRUE.", "NSW": 1, "IBRION": 1, "ISIF": 0})


def cell0(a1=A1):
    p = os.path.join(a1, "cells", f"cell_{CELL}.npz")
    if not os.path.exists(p):
        raise SystemExit(f"no {p}: A1's cell 0 label is needed")
    return np.load(p)


def run_inputs(a):
    c = cell0()
    text, info = A.potcar(a.potcars, "_h")
    inc = dry_incar(a.field)
    d = os.path.join(OUT, a.dir)
    os.makedirs(d, exist_ok=True)
    files = {"POSCAR": A.poscar(f"a1_cell_{CELL} under {a.field} V/A along z", c["positions"], c["cell"]),
             "KPOINTS": A.GAMMA, "POTCAR": text, "INCAR": inc}
    for f, t in files.items():
        p = os.path.join(d, f)
        if os.path.exists(p) and open(p).read() != t and not a.replace:
            raise SystemExit(f"{p} differs from what would be written now; nothing changed (--replace)")
        with open(p, "w") as fh:
            fh.write(t)
    rec = {"cell": CELL, "field_V_A": a.field, "axis": "z", "incar_sha": sha(inc),
           "potcars": {e: v["TITEL"] for e, v in info.items()},
           "cell_A": np.asarray(c["cell"]).tolist(), "zener_note": __doc__.split("The field:")[1].strip()}
    with open(os.path.join(d, "dry.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    L = np.linalg.norm(np.asarray(c["cell"]), axis=1)
    print(f"{d}: cell 0 at {a.field} V/A along z; e E a_z = {a.field * L[2]:.3f} eV against E_gap/10 (about 0.8 eV)")


def molecule_terms(F, P):
    """each molecule's net force (n, 3) and torque about its centre of mass (n, 3) from atomic forces F and positions
    P (3n, 3), atoms O, H, H (masses 16, 1, 1)."""
    n = len(P) // 3
    F, P = F.reshape(n, 3, 3), P.reshape(n, 3, 3)
    m = np.array([15.999, 1.008, 1.008])
    com = (m[None, :, None] * P).sum(1) / m.sum()
    net = F.sum(1)
    tau = np.cross(P - com[:, None, :], F).sum(1)
    return net, tau


def branch_change(dM, cell):
    """a change of the cell's Berry-phase dipole (e A) less whole quanta e a_i: the field moves the dipole by far less
    than a quantum (e times a lattice vector), so the nearest representative is the change (an orthorhombic cell)."""
    L = np.linalg.norm(np.asarray(cell, float), axis=1)
    dM = np.asarray(dM, float).copy()
    return dM - np.round(dM / L) * L


def dipole(r):
    if r.get("dipole_ion_eA") is None or r.get("dipole_elc_eA") is None:
        return None
    return np.asarray(r["dipole_ion_eA"]) + np.asarray(r["dipole_elc_eA"])


def born_charges(outcar, order):
    """the last BORN EFFECTIVE CHARGES block of an OUTCAR (LCALCEPS), (n, 3, 3) in our atom order (order: vasp_order,
    VASP's atoms as indices into ours), rows and columns as VASP prints them; None if there is none."""
    L = open(outcar, errors="replace").read().splitlines()
    heads = [k for k, ln in enumerate(L) if "BORN EFFECTIVE CHARGES" in ln]
    if not heads:
        return None
    Z, k = [], heads[-1] + 1
    while len(Z) < len(order) and k < len(L):
        if L[k].strip().startswith("ion"):
            Z.append([[float(x) for x in L[k + j].split()[1:4]] for j in (1, 2, 3)])
            k += 4
        else:
            k += 1
    if len(Z) != len(order):
        return None
    out = np.empty((len(order), 3, 3))
    out[np.asarray(order)] = np.asarray(Z)
    return out


def forces_vs_born(dF, Z, field):
    """the field's forces F(E) - F(0) against Z*.E for a field along z, atom by atom: the rms of each, the slope
    (dF on Z*.E, through zero) and the correlation, for both index orders of VASP's printed Z* (the field's index first,
    Z[:, z, :], or last, Z[:, :, z]); a slope near 1 with a high correlation says VASP's forces carry the field."""
    dF = np.asarray(dF, float).ravel()
    rec = {"dF_rms_eV_A": float(np.sqrt(np.mean(dF ** 2)))}
    for key, Zf in (("Z_field_first", Z[:, 2, :]), ("Z_field_last", Z[:, :, 2])):
        pr = (field * Zf).ravel()
        rec[key] = {"pred_rms_eV_A": float(np.sqrt(np.mean(pr ** 2))), "slope": float(dF @ pr / (pr @ pr)),
                    "corr": float(np.corrcoef(dF, pr)[0, 1])}
    return rec


def run_read(a):
    d = os.path.join(OUT, a.dir)
    meta = json.load(open(os.path.join(d, "dry.json")))
    r = A1m.parse_run(os.path.join(d, "OUTCAR"), A.vasp_order(3 * N_MOL))
    c = cell0()
    out = {"done": r["done"], "converged": r["converged"], "ediff_reached": r["ediff_reached"],
           "scf_steps": r["scf_steps"], "hours": (r["elapsed_s"] or 0) / 3600, "max_memory_gib": (r["max_memory_kb"] or 0) / 2 ** 20,
           "field_V_A": meta["field_V_A"]}
    text = open(os.path.join(d, "OUTCAR"), errors="replace").read()
    log = os.path.join(d, "vasp.log")
    warn = [ln.strip() for src in (text, open(log, errors="replace").read() if os.path.exists(log) else "")
            for ln in src.splitlines() if "WARNING" in ln.upper() or "ZENER" in ln.upper()]
    out["warnings"] = sorted(set(warn))[:20]
    # the electronic response against WP5's linear response
    V = abs(np.linalg.det(np.asarray(c["cell"])))
    M0 = dipole({k: c[k] for k in ("dipole_ion_eA", "dipole_elc_eA") if k in c.files})
    M1 = dipole(r)
    ok = lambda M: M is not None and np.shape(M) == (3,) and np.all(np.isfinite(M))     # noqa: E731
    if ok(M0) and ok(M1):
        dM = branch_change(M1 - M0, c["cell"])
        chi = float(dM[2] / (EPS0 * meta["field_V_A"] * V))
        eps = json.load(open(os.path.join(A1, "eps", f"eps_{CELL}.json")))
        chi_wp5 = float(np.asarray(eps["eps_inf"])[2][2] - 1.0)
        out.update(dM_eA=dM.tolist(), chi_zz=chi, chi_zz_wp5=chi_wp5, chi_rel=chi / chi_wp5 - 1,
                   chi_check=abs(chi / chi_wp5 - 1) <= CHECK["chi_rel"])
    else:
        out["chi_zz"] = None
    # the field-induced forces, by molecule, against the zero-field noise
    if r.get("forces_eV_A") is not None:
        F1, F0 = np.asarray(r["forces_eV_A"]), np.asarray(c["forces_eV_A"])
        P = np.asarray(c["positions"])
        net, tau = molecule_terms(F1 - F0, P)
        out.update(dF_rms_eV_A=float(np.sqrt(np.mean((F1 - F0) ** 2))),
                   net_rms_eV_A=float(np.sqrt(np.mean(net ** 2))), torque_rms_eV=float(np.sqrt(np.mean(tau ** 2))))
        for p in ([a.eps_outcar] if a.eps_outcar else list(EPS_OUTCAR)):
            if os.path.exists(p):
                rz = A.parse_outcar(p, A.vasp_order(3 * N_MOL))
                if rz.get("forces_eV_A") is not None:
                    Fz = np.asarray(rz["forces_eV_A"])
                    nz, tz = molecule_terms(Fz - F0, P)
                    out.update(noise_source=p, noise_dF_rms_eV_A=float(np.sqrt(np.mean((Fz - F0) ** 2))),
                               noise_net_rms_eV_A=float(np.sqrt(np.mean(nz ** 2))),
                               noise_torque_rms_eV=float(np.sqrt(np.mean(tz ** 2))))
                    out["torque_signal_over_noise"] = out["torque_rms_eV"] / max(out["noise_torque_rms_eV"], 1e-30)
                    out["net_signal_over_noise"] = out["net_rms_eV_A"] / max(out["noise_net_rms_eV_A"], 1e-30)
                    Z = born_charges(p, A.vasp_order(3 * N_MOL))
                    if Z is not None:
                        out["forces_vs_born"] = forces_vs_born(F1 - Fz, Z, meta["field_V_A"])
                break
    with open(os.path.join(d, "read.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
    if "torque_signal_over_noise" not in out:
        print("T5 by the dry run: no zero-field noise read (WP5's cell 0 OUTCAR not found: --eps_outcar)")
        return
    keep = bool(out["converged"] and out.get("chi_check") and out["torque_signal_over_noise"] >= 3)
    print(f"T5 by the dry run: {'KEEP' if keep else 'DROP, or look at why'} (converged; chi_zz within "
          f"{CHECK['chi_rel']:.0%} of WP5's; the field-induced torques at least 3x the zero-field noise; a uniform "
          f"field puts no net force on a neutral molecule to first order, so the net forces are read beside)")
    fb = out.get("forces_vs_born")
    if fb:
        best = max(("Z_field_first", "Z_field_last"), key=lambda k: fb[k]["corr"])
        print(f"beside, the forces: F(E) - F(0) {fb['dF_rms_eV_A']:.2e} eV/A rms against WP5's Z*.E "
              f"{fb[best]['pred_rms_eV_A']:.2e} ({best}): slope {fb[best]['slope']:.3f}, correlation "
              f"{fb[best]['corr']:.3f} (near 1 and 1: VASP's forces carry the field)")


# ======================================================================== the effect sizes (section 7, before registering)
RATIO_MIN = 3.0                                            # programme-plan.md section 4.4: signal at least 3x its noise
ROOTS = (".", "~/EC", "~/EC-a1")                           # where a relative input path is looked for, in order
EFFECT_OUT = os.path.join(OUT, "effect_sizes.json")
DATA = "data/e4"
HARTREE_KCAL, EV_KCAL, BOHR = A.HARTREE_KCAL, A.EV_KCAL, A.BOHR
EV_PER_HARTREE = HARTREE_KCAL / EV_KCAL
REGISTERED = {"T1": 0.10, "T2": 0.05, "T3a": 0.05, "T3b": 0.01, "T4a": 0.01, "T4b": 0.10, "T5": 0.10}  # section 6
NOT_SIZED = {"T0": "label-free checks (separability, a lone molecule's orientation): no truth to size",
             "T7": "the seeds' spread, reported", "T8": "the control, read and not banded"}

# T1: job 19's wB97M-V labels of job 17's pairs (e4_job19.py assemble-test, job 17's truth format)
PAIRS19 = os.path.join(DATA, "job17_wb97mv.npz")
T1_FROM = 12.0                                             # A: the registered gaps
CONV_TOL = 1e-9                                            # hartree, PySCF's conv_tol a calculation (section 2)
SCF_CALCS = 3                                              # E_AB, E_A, E_B
D3_NO_CUTOFF = 1000.0                                      # bohr: simple-dftd3's two-body cutoff set past every pair
# T2: A1's calibration clusters; WP1's finite-field repeatability on the monomer (alpha_iso 1.4298 against 1.4300 A^3)
ALPHA_NOISE_REL = 3e-5
# T3b: Phase A's frames (D5): the 30 test_n64, and the 15 test_n128 and 15 valid_n128; E4's models at L_0 = 64
T3B_SETS = {64: ("test",), 128: ("test", "valid")}
T3B_N = {64: 30, 128: 30}
T3B_SIGNAL = "maceles"
T3B_MODELS = (
    {"key": "maceles", "label": "MACE-LES as deployed (dl 2 A: LES's k-space cutoff; jobs 15, 16.5, 16.6)",
     "kind": "npz", "path": "results/e4_baselines/maceles_n64_s{seed}/maceles_n64_s{seed}_stagetwo_job16_5.npz",
     "seeds": (0, 1)},
    {"key": "maceles_tail", "label": "MACE-LES with LES's k-space tail added back (job 16.6; as dl 1 A)",
     "kind": "npz", "path": "results/e4_baselines/maceles_n64_s{seed}/maceles_n64_s{seed}_stagetwo_job16_5.npz",
     "tail": "results/e4_job16_6/maceles_n64_s{seed}_tails.npz", "seeds": (0, 1)},
    {"key": "mace", "label": "MACE, no long range (job 16.5's control)", "kind": "npz",
     "path": "results/e4_baselines/mace_n64_s{seed}/mace_n64_s{seed}_stagetwo_job16_5.npz", "seeds": (0, 1)},
    {"key": "ours", "label": "E4's model (job 12)", "kind": "json", "dir": "results/e4_job12",
     "rung": "M_16C2pm_us_d20", "seeds": (0, 1, 2, 3)},
    {"key": "dagger", "label": "the dagger: pins, no response (job 11)", "kind": "json", "dir": "results/e4_job11",
     "rung": "M_16pm_us_d20", "seeds": (0, 1)},
    {"key": "m_inf", "label": "M_inf, E_0 alone, carrying its training cell (job 16; beside, not a Phase A arm)",
     "kind": "json", "dir": "results/e4_job16_64", "rung": "M_inf", "seeds": (0, 1), "beside": True},
)
# T4: the slabs are test_n64's first 8 frames (A0's construction); T4a reads two of them at 9, 15 and 24 A
T4_FRAMES = 8
T4A_FRAMES = (3, 2)                                        # into the 8: the largest |M_z| (the 10 Dec job; was 0, 1)
T4_GAPS = (9.0, 15.0, 24.0)
T4A_BAND_FRACTION = 0.2                                    # the band from the signal: a fifth of the smallest
T4B = {"dmu_z_eA": 0.375, "noise_eA": 1e-3, "source": "results/e4_a0/SUMMARY.md (A0 stage b, read 10 Dec)",
       "noise_source": "section 7: the dipole's convergence, below 1e-3 e A"}


def locate(rel, roots=ROOTS):
    """the first <root>/<rel> that exists (rel itself if absolute), or None."""
    if os.path.isabs(rel):
        return rel if os.path.exists(rel) else None
    for r in roots:
        p = os.path.join(os.path.expanduser(r), rel)
        if os.path.exists(p):
            return p
    return None


def rule_3x(signal, noise, k=RATIO_MIN):
    """programme-plan.md section 4.4: "keep" if |signal| >= k |noise|, "drop" if below, None if either is unknown."""
    if signal is None or noise is None or not np.isfinite(signal) or not np.isfinite(noise):
        return None
    return "keep" if abs(signal) >= k * abs(noise) else "drop"


def _ratio(signal, noise):
    if signal is None or noise is None or not np.isfinite(signal) or not np.isfinite(noise):
        return None
    return float(abs(signal) / abs(noise)) if noise else float("inf")


def _rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2))) if x.size else None


def _record(test, what, unit, signal=None, noise=None, band=None, verdict=None, **kw):
    """one test's summary: signal, noise (same unit), their ratio, the 3x rule's verdict, the proposed band."""
    v = verdict if verdict is not None else (rule_3x(signal, noise) or "pending")
    return {"test": test, "what": what, "unit": unit, "signal": signal, "noise": noise, "ratio": _ratio(signal, noise),
            "verdict": v, "band": band, "band_registered": REGISTERED.get(test), "missing": [], "notes": [], **kw}


# ---------------------------------------------------------------------------------------------------------------- T1
def load_pairs(path):
    """job 17's pairs with job 19's labels (job 17's truth format): (gaps (G,) A, {n: {"A": (P, 3n, 3) A, "B":
    (P, G, 3n, 3) A, "inter": E_AB - E_A - E_B (P, G) kcal/mol, NaN where not labelled}})."""
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
    sizes = [int(n) for n in meta.get("sizes", [])] or \
        sorted(int(m.group(1)) for m in (re.fullmatch(r"c(\d+)_A", k) for k in d.files) if m)
    out = {}
    for n in sizes:
        E = (np.asarray(d[f"c{n}_E_AB"], float) - np.asarray(d[f"c{n}_E_A"], float)[:, None]
             - np.asarray(d[f"c{n}_E_B"], float)[:, None]) * HARTREE_KCAL
        out[n] = {"A": np.asarray(d[f"c{n}_A"], float), "B": np.asarray(d[f"c{n}_B"], float), "inter": E}
    return np.asarray(d["gaps"], float), out


def d3_pins_pair(A_, B_, c6, c8, s6, s8):
    """two-body D3 between clusters A and B (A, O H H a molecule), hartree: -sum_{i in A, j in B} (s6 C6_ij / r^6 +
    s8 C8_ij / r^8), with the monomer's C6 and C8 between its atoms (A1's pins, au, O H H order) for every molecule.
    Zero damping is taken as 1: beyond 7 A it is 1 within 2e-4 for any cutoff radius below 3.5 A.  The coefficients are
    the isolated monomer's; D3's own move with each atom's coordination number inside a cluster (by a few %)."""
    ta, tb = np.arange(len(A_)) % 3, np.arange(len(B_)) % 3
    r = np.linalg.norm(np.asarray(A_, float)[:, None] - np.asarray(B_, float)[None], axis=-1) / BOHR
    C6, C8 = np.asarray(c6, float)[ta[:, None], tb[None]], np.asarray(c8, float)[ta[:, None], tb[None]]
    return -float(np.sum(s6 * C6 / r ** 6 + s8 * C8 / r ** 8))


def d3_lib_pair(A_, B_, cutoff_bohr=None):
    """two-body D3(0) interaction E(AB) - E(A) - E(B) of clusters A and B, hartree, revPBE0's parameters in
    simple-dftd3 (env d3; e4_a1.d3_param, no ATM).  cutoff_bohr None keeps the library's default real-space cutoffs (as
    A1's labels have it: the two-body term ends between 60 and 66 bohr); otherwise the two-body cutoff is set to it."""
    from dftd3.interface import DispersionModel
    par = A1m.d3_param("zero", False)

    def e(P):
        m = DispersionModel(np.tile([8, 1, 1], len(P) // 3), np.asarray(P, float) / BOHR)
        if cutoff_bohr is not None:
            m.set_realspace_cutoff(disp2=cutoff_bohr, disp3=40.0, cn=40.0)
        return float(m.get_dispersion(par, grad=False)["energy"])
    return e(np.concatenate([A_, B_])) - e(A_) - e(B_)


def d3_backend(mode="auto"):
    """("lib", None) if simple-dftd3 imports and mode is auto or lib; ("pins", why) otherwise (lib then a stop)."""
    if mode == "pins":
        return "pins", "asked (--d3 pins)"
    try:
        import dftd3                                       # noqa: F401
        return "lib", None
    except ImportError:
        if mode == "lib":
            raise SystemExit("--d3 lib: simple-dftd3 does not import here (it is in env d3)")
        return "pins", ("simple-dftd3 does not import here (env d3 only): D3 from A1's pins' monomer C6 and C8 in "
                        "NumPy, undamped; run in env d3 for D3 itself")


def t1_effect(pairs_path, pins_path, d3="auto", conv_tol=CONV_TOL, calcs=SCF_CALCS, t1_from=T1_FROM):
    """T1's effect size at each gap.  Signal: the reference's interaction E_AB - E_A - E_B, rms over the labelled pairs
    of both sizes (job 19's wB97M-V labels of job 17's pairs, a stand-in for revPBE0-D3's).  Noise, in quadrature:
    PySCF's convergence, sqrt(calcs) conv_tol a pair (three calculations, each to conv_tol), and D3's two-body share
    (rms over the same pairs).  The 3x rule at each gap; the band's floor 3 noise / signal against the registered 10 %
    (the band proposed is the larger), at the registered gaps (>= t1_from)."""
    rec = _record("T1", "far field: E_AB - E_A - E_B of job 17's pairs, rms at each gap", "kcal/mol")
    if pairs_path is None:
        rec["missing"].append(PAIRS19)
        return rec
    gaps, P = load_pairs(pairs_path)
    use, why = d3_backend(d3)
    if use == "pins":
        pins = json.load(open(pins_path)) if pins_path else {}
        if not pins.get("d3"):
            rec["missing"].append("results/e4_a1/pins.json with its d3 block (WP4)")
            return rec
        c6, c8 = np.asarray(pins["d3"]["c6_matrix_au"]), np.asarray(pins["d3"]["c8_matrix_au"])
        s6, s8 = A1m.D3_PARAMS["zero"]["s6"], A1m.D3_PARAMS["zero"]["s8"]
        D3, D3_default = (lambda a, b: d3_pins_pair(a, b, c6, c8, s6, s8)), None
        rec["notes"].append(why)
    else:
        D3 = lambda a, b: d3_lib_pair(a, b, D3_NO_CUTOFF)                               # noqa: E731
        D3_default = lambda a, b: d3_lib_pair(a, b, None)                               # noqa: E731
    scf = float(np.sqrt(calcs) * conv_tol * HARTREE_KCAL)
    rows = []
    for g, gap in enumerate(gaps):
        ref, d3v, d3d, by = [], [], [], {}
        for n, c in sorted(P.items()):
            idx = np.flatnonzero(np.isfinite(c["inter"][:, g]))
            if not len(idx):
                continue
            e = c["inter"][idx, g]
            dv = np.array([D3(c["A"][p], c["B"][p, g]) for p in idx]) * HARTREE_KCAL
            ref += list(e)
            d3v += list(dv)
            if D3_default is not None:
                d3d += [D3_default(c["A"][p], c["B"][p, g]) * HARTREE_KCAL for p in idx]
            by[str(n)] = {"pairs": int(len(idx)), "signal_rms_kcal": _rms(e), "mean_kcal": float(np.mean(e)),
                          "d3_rms_kcal": _rms(dv)}
        if not ref:
            continue
        sig, d3r = _rms(ref), _rms(d3v)
        noise = float(np.hypot(scf, d3r))
        rows.append({"gap_A": float(gap), "registered": bool(gap >= t1_from - 1e-9), "pairs": len(ref),
                     "signal_rms_kcal": sig, "scf_noise_kcal": scf, "d3_rms_kcal": d3r, "d3_share": d3r / sig,
                     "d3_rms_default_cutoff_kcal": _rms(d3d) if d3d else None, "noise_kcal": noise,
                     "ratio": _ratio(sig, noise), "band_floor": RATIO_MIN * noise / sig, "keep": rule_3x(sig, noise),
                     "by_size": by})
    reg = [r for r in rows if r["registered"]]
    rec.update(rows=rows, d3_backend=use, scf_noise_kcal=scf, conv_tol_hartree=conv_tol, calculations=calcs,
               source=pairs_path)
    if not reg:
        rec["missing"].append(f"no labelled pair at a registered gap (>= {t1_from:g} A)")
        return rec
    worst = min(reg, key=lambda r: r["ratio"])
    drop = [r["gap_A"] for r in reg if r["keep"] != "keep"]
    rec.update(signal=worst["signal_rms_kcal"], noise=worst["noise_kcal"], ratio=worst["ratio"],
               worst_gap_A=worst["gap_A"], drop_gaps_A=drop,
               verdict="keep" if not drop else ("drop" if len(drop) == len(reg) else "partial"),
               band=max(REGISTERED["T1"], max(r["band_floor"] for r in reg)))
    rec["notes"].append(f"signal and noise: the registered gap with the smallest ratio; noise = SCF (sqrt({calcs}) x "
                        f"{conv_tol:g} hartree; {calcs} x if the errors add) in quadrature with D3's two-body share")
    if use == "lib":
        rec["notes"].append("d3_rms_default_cutoff: D3 with simple-dftd3's default cutoffs, as the labels add it (the "
                            "two-body term ends near 32 A, so far pairs lose part of it)")
    return rec


# ---------------------------------------------------------------------------------------------------------------- T2
def cluster_sizes(keys, d3_path=None, clusters_path=None):
    """{key: molecules} for calibration/<k> keys: from WP3's D3 file's positions (results/e4_a1/d3/calibration.npz),
    else job 18's clusters file (train_offsets); keys not found are left out."""
    out = {}
    if d3_path is not None:
        t, _ = A1m.d3_table(d3_path)
        out.update({k: len(t[k][2]) // 3 for k in keys if k in t})
    if clusters_path is not None and len(out) < len(keys):
        off = np.asarray(np.load(clusters_path, allow_pickle=False)["train_offsets"], int)
        for k in keys:
            m = re.fullmatch(r"calibration/(\d+)", k)
            if k not in out and m and int(m.group(1)) + 1 < len(off):
                out[k] = int(off[int(m.group(1)) + 1] - off[int(m.group(1))]) // 3
    return out


def t2_effect(labels, d3_path=None, clusters_path=None, noise_rel=ALPHA_NOISE_REL):
    """T2's effect size from A1's calibration clusters (revPBE0, def2-QZVPPD, one-sided finite fields).  Signal: the
    isotropic polarisability per molecule, alpha_iso / n (A^3), its mean over the clusters (what a model without a
    response misses).  Noise: WP1's finite-field repeatability on the monomer, noise_rel of it.  Beside, by size: the
    spread between clusters and the non-additivity alpha_iso / (n alpha_iso(monomer)) - 1, which is what a model with
    each molecule's own polarisability and no local field would miss."""
    rec = _record("T2", "clusters' polarisability: alpha_iso per molecule (A1's calibration clusters)", "A^3")
    if labels is None:
        rec["missing"].append("results/e4_a1/labels/calibration")
        return rec
    import e4_job19 as J
    L = {k: v for k, v in J.load_labels("calibration", labels).items()
         if not v["error"] and np.all(np.isfinite(v["alpha"]))}
    mp = os.path.join(labels, "match", "monomer.npz")
    if not L:
        rec["missing"].append(os.path.join(labels, "calibration") + " (no polarisability)")
        return rec
    n = cluster_sizes(list(L), d3_path, clusters_path)
    if len(n) < len(L):
        rec["missing"].append(f"the sizes of {len(L) - len(n)} calibration clusters (results/e4_a1/d3/calibration.npz "
                              "or data/e4/job18_clusters.npz)")
    keys = [k for k in L if k in n]
    if not keys:
        return rec
    al = np.array([np.trace(L[k]["alpha"]) / 3 * BOHR ** 3 for k in keys])
    size = np.array([n[k] for k in keys])
    per = al / size
    mono = float(np.trace(np.load(mp, allow_pickle=False)["alpha"]) / 3 * BOHR ** 3) if os.path.exists(mp) else None
    rows = []
    for s in sorted(set(size.tolist())):
        x = per[size == s]
        row = {"size": int(s), "clusters": int(len(x)), "alpha_iso_per_mol_A3": float(x.mean()),
               "sd_A3": float(x.std(ddof=1)) if len(x) > 1 else 0.0, "min_A3": float(x.min()), "max_A3": float(x.max())}
        if mono:
            na = x / mono - 1
            row.update(nonadditive_mean=float(na.mean()), nonadditive_min=float(na.min()),
                       nonadditive_max=float(na.max()))
        rows.append(row)
    sig = float(per.mean())
    noise = noise_rel * sig
    rec.update(signal=sig, noise=noise, ratio=_ratio(sig, noise), verdict=rule_3x(sig, noise), rows=rows,
               clusters=int(len(keys)), monomer_alpha_iso_A3=mono, noise_rel=noise_rel,
               spread_rel=float(per.std(ddof=1) / sig) if len(per) > 1 else 0.0,
               band=max(REGISTERED["T2"], RATIO_MIN * noise_rel), source=labels)
    if mono:
        na = per / mono - 1
        rec["nonadditive_mean"] = float(na.mean())
        rec["nonadditive_max_abs"] = float(np.abs(na).max())
        if rec["nonadditive_max_abs"] < REGISTERED["T2"]:
            rec["notes"].append(f"alpha_iso per molecule is additive within {rec['nonadditive_max_abs']:.1%} on the "
                                f"calibration clusters (sizes {', '.join(str(r['size']) for r in rows)}): a model "
                                "with each molecule's own polarisability and no local field would pass the 5 % band "
                                "here; T2 separates no response and a wrong scale, not the local field, on clusters "
                                "like these")
    else:
        rec["missing"].append(mp + " (the monomer's alpha: the non-additivity is not read)")
    return rec


# --------------------------------------------------------------------------------------------------------------- T3a
def t3a_effect(eps_dir):
    """T3a's effect size from WP5's epsilon_inf on 20 training cells.  Signal: chi = epsilon_inf - 1 (isotropic), the
    mean over the cells.  Noise: chi's spread over the cells (sd).  Beside: the tensors' asymmetry |eps_ij - eps_ji|
    (zero for the exact tensor: LCALCEPS's numerical noise) and the standard error of a 10-cell mean (T3a reads 10)."""
    rec = _record("T3a", "epsilon_inf of the cells: chi = eps_inf - 1", "1")
    files = sorted(p for p in glob.glob(os.path.join(eps_dir, "eps_*.json")) if
                   re.fullmatch(r"eps_\d+\.json", os.path.basename(p))) if eps_dir else []
    if len(files) < 2:
        rec["missing"].append("results/e4_a1/eps/eps_<K>.json (WP5): " + (f"{len(files)} found" if eps_dir else
                                                                            "no directory"))
        return rec
    E = [json.load(open(p)) for p in files]
    chi = np.array([float(e["eps_iso"]) - 1 for e in E])
    asym = max(float(np.abs(np.asarray(e["eps_inf"]) - np.asarray(e["eps_inf"]).T).max()) for e in E)
    aniso = max(float(np.ptp(np.diag(np.asarray(e["eps_inf"])))) for e in E)
    sig, noise = float(chi.mean()), float(chi.std(ddof=1))
    rec.update(signal=sig, noise=noise, ratio=_ratio(sig, noise), verdict=rule_3x(sig, noise), cells=len(chi),
               chi_min=float(chi.min()), chi_max=float(chi.max()), eps_inf_mean=float(sig + 1),
               se_10_cells=noise / np.sqrt(10), tensor_asymmetry_max=asym, diagonal_spread_max=aniso,
               band_floor=RATIO_MIN * noise / sig, band=max(REGISTERED["T3a"], RATIO_MIN * noise / sig),
               source=eps_dir)
    return rec


# --------------------------------------------------------------------------------------------------------------- T3b
def mbpol_energy(roots, n, split):
    """MB-pol's energies (F,) hartree of data/e4/<split>_n<n>.npz, or None."""
    p = locate(os.path.join(DATA, f"{split}_n{n}.npz"), roots)
    return None if p is None else np.asarray(np.load(p, allow_pickle=False)["energy"], float)


def npz_errors(z, truth, n, splits, tail=None):
    """a model's energy error per molecule (kcal/mol) on the frames of size n, split by split: baselines/mace's
    energies (eV, <split>_n<n>__energy) less MB-pol's (hartree); with tail, job 16.6's per-frame tail (eV,
    <split>_n<n>__tail) added.  None when anything is missing."""
    out = []
    for split in splits:
        key = f"{split}_n{n}__energy"
        if key not in z or truth.get(split) is None or len(z[key]) != len(truth[split]):
            return None
        e = (np.asarray(z[key], float) / EV_PER_HARTREE - truth[split]) * HARTREE_KCAL / n
        if tail is not None:
            tk = f"{split}_n{n}__tail"
            if tk not in tail or len(tail[tk]) != len(e):
                return None
            e = e + np.asarray(tail[tk], float) * EV_KCAL / n
        out.append(e)
    return np.concatenate(out)


def json_errors(r, n, splits):
    """a harness run's energy error per molecule (kcal/mol) on the frames of size n, split by split (its json's
    readings.cells[n][split].energy_per_molecule_errors); None when a split is missing."""
    cells = r.get("readings", {}).get("cells", {}).get(str(n), {})
    out = []
    for split in splits:
        v = cells.get(split, {})
        if "energy_per_molecule_errors" not in v:
            return None
        out.append(np.asarray(v["energy_per_molecule_errors"], float))
    return np.concatenate(out)


def harness_runs(d, rung, seeds):
    """{seed: json} of one rung's runs in a results directory (scripts/e4_water.py's <run>_seed<s>.json)."""
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*_seed*.json"))):
        try:
            r = json.load(open(p))
        except (OSError, ValueError):
            continue
        if r.get("rung") == rung and int(r.get("seed", -1)) in seeds:
            out[int(r["seed"])] = r
    return out


def drift_stats(e64, e128, n=T3B_N):
    """one model's drift (kcal/mol per molecule): mean error at 128 less at 64; the frames' sd at each size; the
    drift's standard error on Phase A's frame counts, sqrt(sd_64^2 / 30 + sd_128^2 / 30) (sd sqrt(1/30 + 1/30) when
    the two sd are equal)."""
    s64, s128 = float(np.std(e64, ddof=1)), float(np.std(e128, ddof=1))
    return {"drift": float(np.mean(e128) - np.mean(e64)), "sigma_64": s64, "sigma_128": s128,
            "se_phase_a": float(np.sqrt(s64 ** 2 / n[64] + s128 ** 2 / n[128])),
            "se_here": float(np.sqrt(s64 ** 2 / len(e64) + s128 ** 2 / len(e128))),
            "frames": {"64": int(len(e64)), "128": int(len(e128))}}


def t3b_model(spec, roots, truth, sets=T3B_SETS):
    """one model's drift over its seeds (t3b_effect); (record or None, what is missing)."""
    missing, by = [], {}
    runs = None
    if spec["kind"] == "json":
        d = locate(spec["dir"], roots)
        runs = harness_runs(d, spec["rung"], spec["seeds"]) if d else {}
        if not runs:
            return None, [f"{spec['dir']}/*_seed*.json ({spec['rung']})"]
    for s in spec["seeds"]:
        e = {}
        if spec["kind"] == "json":
            if s not in runs:
                missing.append(f"{spec['dir']} {spec['rung']} seed {s}")
                continue
            e = {n: json_errors(runs[s], n, splits) for n, splits in sets.items()}
        else:
            p = locate(spec["path"].format(seed=s), roots)
            t = locate(spec["tail"].format(seed=s), roots) if spec.get("tail") else None
            if p is None or (spec.get("tail") and t is None):
                missing.append(spec["path"].format(seed=s) if p is None else spec["tail"].format(seed=s))
                continue
            z = dict(np.load(p, allow_pickle=False))
            tail = dict(np.load(t, allow_pickle=False)) if t else None
            e = {n: npz_errors(z, truth[n], n, splits, tail) for n, splits in sets.items()}
        if any(v is None or len(v) < 2 for v in e.values()):
            missing.append(f"{spec['key']} seed {s}: frames of 64 or 128 molecules (splits {dict(sets)})")
            continue
        by[s] = drift_stats(e[64], e[128])
    if not by:
        return None, missing
    dr = [v["drift"] for v in by.values()]
    rec = {"key": spec["key"], "label": spec["label"], "beside": bool(spec.get("beside")), "seeds": sorted(by),
           "drift": float(np.mean(dr)), "drift_seed_sd": float(np.std(dr)),
           "sigma_64": float(np.mean([v["sigma_64"] for v in by.values()])),
           "sigma_128": float(np.mean([v["sigma_128"] for v in by.values()])),
           "se_phase_a": float(np.mean([v["se_phase_a"] for v in by.values()])),
           "frames": next(iter(by.values()))["frames"], "by_seed": {str(k): v for k, v in by.items()}}
    rec["drift_over_se"] = _ratio(rec["drift"], rec["se_phase_a"])
    return rec, missing


def t3b_effect(roots, models=T3B_MODELS, signal_key=T3B_SIGNAL):
    """T3b's effect size from E4's MB-pol-trained models (L_0 = 64) on MB-pol's frames: the 30 test_n64 and the 15 +
    15 test_n128 and valid_n128, Phase A's T3b frames.  Signal: the drift, the mean energy error per molecule at 128
    less at 64, of MACE-LES as deployed (a known size artefact: LES's k-space cutoff, job 16.6).  Noise: the drift's
    standard error on Phase A's 30 + 30 frames from the frames' scatter, the largest over the models read that stand
    for Phase A's arms (M_inf beside).  Band: max(0.01, 3 noise)."""
    rec = _record("T3b", "the bulk: energy error per molecule at 128 less at 64 (the drift)", "kcal/mol")
    truth = {}
    for n, splits in T3B_SETS.items():
        truth[n] = {s: mbpol_energy(roots, n, s) for s in splits}
        rec["missing"] += [f"{DATA}/{s}_n{n}.npz" for s in splits if truth[n][s] is None]
    rows = []
    for spec in models:
        m, miss = t3b_model(spec, roots, truth)
        rec["missing"] += miss
        if m is not None:
            rows.append(m)
    rec["rows"] = rows
    found = {m["key"]: m for m in rows}
    se = [m["se_phase_a"] for m in rows if not m["beside"]]
    noise = max(se) if se else None
    sig = abs(found[signal_key]["drift"]) if signal_key in found else None
    rec.update(signal=sig, noise=noise, ratio=_ratio(sig, noise), verdict=rule_3x(sig, noise) or "pending",
               band=max(REGISTERED["T3b"], RATIO_MIN * noise) if noise is not None else None,
               signal_model=signal_key, noise_model=max((m for m in rows if not m["beside"]),
                                                        key=lambda m: m["se_phase_a"])["key"] if se else None)
    if sig is not None and rec["band"] is not None:
        rec["signal_over_band"] = sig / rec["band"]
        if sig <= rec["band"]:
            rec["notes"].append(f"the band ({rec['band']:.4f}) is wider than the artefact's drift ({sig:.4f}): T3b at "
                                "this band cannot see MACE-LES's size artefact")
    rec["notes"].append("E4's models are MB-pol's; Phase A's arms, trained on revPBE0, may scatter differently")
    return rec


# --------------------------------------------------------------------------------------------------------------- T4a
def site_dipoles(P, cell, q_H, q_M, gamma, q_O=0.0):
    """the total dipole (F, 3), e A, of frames P (F, 3n, 3) A (O H H a molecule) from the rigid site model: q_O, q_H,
    q_H on the atoms and q_M at the M-site r_O + gamma / 2 (r_H1 + r_H2 - 2 r_O) (A1's pins), each molecule whole (its
    H at the minimum image of an orthorhombic cell from its O), as A0's and job 17's slabs are built.  Each molecule is
    neutral, so where it sits in the cell does not change the dipole."""
    if abs(q_O + 2 * q_H + q_M) > 1e-9:
        raise ValueError("the site model is not neutral")
    L = np.diag(np.asarray(cell, float))
    X = np.asarray(P, float).reshape(len(P), -1, 3, 3)
    O = X[:, :, 0]
    d = X[:, :, 1:] - O[:, :, None]
    d = d - np.round(d / L) * L
    H1, H2 = O + d[:, :, 0], O + d[:, :, 1]
    M = O + gamma / 2 * (H1 + H2 - 2 * O)
    return (q_O * O + q_H * (H1 + H2) + q_M * M).sum(1)


def yeh_berkowitz_kcal(Mz_eA, area_A2, length_z_A):
    """2 pi M_z^2 / V (Yeh and Berkowitz 1999), kcal/mol: what a slab with total dipole M_z (e A) carries in a
    tin-foil 3D-periodic cell of volume V = area length_z (A^3) against the isolated slab, in atomic units (M in e bohr,
    V in bohr^3, hartree).  A model that sums the cell without the dipole correction lies this much below it."""
    return 2 * np.pi * (np.asarray(Mz_eA, float) / BOHR) ** 2 / (area_A2 * length_z_A / BOHR ** 3) * HARTREE_KCAL


def t4a_effect(frames_path, pins_path, frames=T4_FRAMES, t4a=T4A_FRAMES, gaps=T4_GAPS, frac=T4A_BAND_FRACTION,
               cells_path=None):
    """T4a's effect size: the energy change with the vacuum gap that a wrong boundary condition gives.  test_n64's
    first `frames` frames, positions only (never a label), as slabs: the cell (L, L, L + gap), A0's construction.  Their
    site-model dipoles M_z (A1's pins) give, per molecule, 2 pi M_z^2 / V at each gap (yeh_berkowitz_kcal); T4a's
    readings are E(9) - E(15) and E(24) - E(15), and E(9) - E(24) beside.  Signal: the smallest of the readings on
    T4a's frames.  Noise: VASP's own gap dependence with the dipole correction on, measured only in A3 (unknown).  Band:
    max(0.01, frac signal)."""
    rec = _record("T4a", "slabs: energy per molecule at 9 and 24 A less at 15 A, a wrong boundary's change",
                  "kcal/mol", verdict="pending")
    if frames_path is None or pins_path is None:
        rec["missing"] += ([f"{DATA}/test_n64.npz (positions)"] if frames_path is None else []) + \
                          (["results/e4_a1/pins.json"] if pins_path is None else [])
        return rec
    d = np.load(frames_path, allow_pickle=False)
    P = np.asarray(d["positions"][:frames], float)                     # positions and cell only: never a label
    cell = np.asarray(d["cell"], float)
    cell = cell[0] if cell.ndim == 3 else cell
    if np.abs(cell - np.diag(np.diag(cell))).max() > 1e-9:
        raise SystemExit("T4a: the slabs assume an orthorhombic cell")
    fit = json.load(open(pins_path))["fit"]
    M = site_dipoles(P, cell, fit["q_H"], fit["q_M"], fit["gamma"], fit.get("q_O", 0.0))
    n_mol = P.shape[1] // 3
    Lx, Ly, Lz = np.diag(cell)
    E = {g: yeh_berkowitz_kcal(M[:, 2], Lx * Ly, Lz + g) / n_mol for g in gaps}
    g9, g15, g24 = gaps
    rows = []
    for f in range(len(P)):
        r = {"frame": f, "t4a": f in t4a, "Mz_eA": float(M[f, 2]),
             **{f"E_{g:g}_kcal": float(E[g][f]) for g in gaps},
             "d_9_24": float(E[g9][f] - E[g24][f]), "d_9_15": float(E[g9][f] - E[g15][f]),
             "d_24_15": float(E[g24][f] - E[g15][f])}
        r["smallest"] = min(abs(r["d_9_15"]), abs(r["d_24_15"]))
        rows.append(r)
    sel = [r for r in rows if r["t4a"]]
    if not sel:
        rec["missing"].append(f"T4a's frames {list(t4a)} among the {len(rows)} read")
        rec["rows"] = rows
        return rec
    sig = min(r["smallest"] for r in sel)
    band = max(REGISTERED["T4a"], frac * sig)
    rec.update(rows=rows, signal=sig, band=band, signal_over_band=sig / band, t4a_frames=list(t4a),
               signal_9_24=[r["d_9_24"] for r in sel], n_mol=int(n_mol), gaps_A=list(gaps), source=frames_path,
               pins={k: fit[k] for k in ("q_H", "q_M", "gamma")},
               largest_Mz_frames=[r["frame"] for r in sorted(rows, key=lambda r: -abs(r["Mz_eA"]))[:len(t4a)]],
               noise_note="VASP's own E(gap) with the dipole correction on: measured only in A3; the 3x rule waits")
    if cells_path is not None:
        try:
            s = json.loads(str(np.load(cells_path, allow_pickle=False)["meta"]))["dipole"]["s"]
            rec["enhancement_s"] = float(s)
            rec["notes"].append(f"beside: with the liquid's electronic enhancement of the dipole (s = {s:.2f}, WP7's "
                                f"cells) the signal is s^2 = {s * s:.2f} times larger")
        except (KeyError, TypeError, ValueError):
            pass
    if sig <= band:
        rec["notes"].append(f"the band ({band:.4f}) is not below the smallest signal ({sig:.4f}): on T4a's frames a "
                            "boundary error would stay inside it; frames with a larger |M_z| (positions only) "
                            f"would see it, e.g. {rec['largest_Mz_frames']}")
    elif sig < 5 * band:
        rec["notes"].append(f"the smallest signal is {sig / band:.1f}x the band: a boundary error is not a qualitative "
                            "failure (> 5x the band) on every frame")
    return rec


# ------------------------------------------------------------------------------------------------------ T4b and T5
def t4b_effect(a0_read=None):
    """T4b: A0's slab, dmu_z at 0.1 V/A (results/e4_a0's read.json if it carries the slab, else SUMMARY.md's 0.375 e A),
    against the dipole's convergence (below 1e-3 e A)."""
    v, src = T4B["dmu_z_eA"], T4B["source"]
    if a0_read is not None:
        r = json.load(open(a0_read))
        for blk in (r.get("a0d"), r.get("a0c"), r):
            s = (blk or {}).get("slab") or {}
            if s.get("dmu_z_eA") is not None:
                v, src = float(s["dmu_z_eA"]), a0_read
                break
    rec = _record("T4b", "slabs: the dipole's change dmu_z at 0.1 V/A", "e A", signal=abs(v), noise=T4B["noise_eA"],
                  source=src, noise_source=T4B["noise_source"])
    rec["band"] = max(REGISTERED["T4b"], RATIO_MIN * T4B["noise_eA"] / abs(v))
    return rec


def t5_effect(read_path):
    """T5: decided by its dry run (t5-dry-read's read.json): the field-induced torques against the zero-field noise,
    kept if the run converged, chi_zz agreed with WP5's and the ratio is at least 3."""
    rec = _record("T5", "bulk under a field: the field-induced torques (the dry run, cell 0)", "eV")
    if read_path is None:
        rec["missing"].append(os.path.join(OUT, T5_DIR, "read.json") + " (t5-dry-read, after the dry run)")
        return rec
    r = json.load(open(read_path))
    if r.get("torque_signal_over_noise") is None:
        rec["missing"].append(f"{read_path}: no zero-field noise read (t5-dry-read --eps_outcar)")
        return rec
    keep = bool(r.get("converged") and r.get("chi_check") and r["torque_signal_over_noise"] >= RATIO_MIN)
    rec.update(signal=r.get("torque_rms_eV"), noise=r.get("noise_torque_rms_eV"), ratio=r["torque_signal_over_noise"],
               verdict="keep" if keep else "drop", band=REGISTERED["T5"], converged=r.get("converged"),
               chi_check=r.get("chi_check"), chi_rel=r.get("chi_rel"), source=read_path)
    return rec


# ----------------------------------------------------------------------------------------------------------- report
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    return x


def _f(x, fmt=".4g"):
    return "-" if x is None else (f"{x:{fmt}}" if isinstance(x, (int, float, np.floating)) else str(x))


def report_lines(rep):
    """the printed report: each test's own table, then the summary (signal, noise, ratio, band, 3x rule)."""
    T, out = rep["tests"], []
    t = T["T1"]
    out.append(f"T1  {t['what']}  [D3: {t.get('d3_backend', '-')}]")
    if t.get("rows"):
        out.append(f"  {'gap A':>6} {'pairs':>5} {'signal':>10} {'SCF':>9} {'D3 rms':>10} {'D3 share':>8} "
                   f"{'noise':>10} {'ratio':>8} {'floor':>7}  3x")
        for r in t["rows"]:
            out.append(f"  {r['gap_A']:>5g}{'*' if r['registered'] else ' '} {r['pairs']:>5d} "
                       f"{r['signal_rms_kcal']:>10.3e} {r['scf_noise_kcal']:>9.1e} {r['d3_rms_kcal']:>10.3e} "
                       f"{r['d3_share']:>8.1%} {r['noise_kcal']:>10.3e} {r['ratio']:>8.1f} {r['band_floor']:>7.1%}  "
                       f"{r['keep']}")
        out.append("  (* registered gap; kcal/mol; floor = 3 noise / signal, against the 10 % band)")
    t = T["T2"]
    out.append(f"T2  {t['what']}")
    if t.get("rows"):
        out.append(f"  {'size':>4} {'clusters':>8} {'alpha/n A^3':>11} {'sd':>8} {'min':>8} {'max':>8} "
                   f"{'non-additive':>12}")
        for r in t["rows"]:
            out.append(f"  {r['size']:>4d} {r['clusters']:>8d} {r['alpha_iso_per_mol_A3']:>11.4f} {r['sd_A3']:>8.4f} "
                       f"{r['min_A3']:>8.4f} {r['max_A3']:>8.4f} {_f(r.get('nonadditive_mean'), '+.2%'):>12}")
        out.append(f"  monomer {_f(t.get('monomer_alpha_iso_A3'), '.4f')} A^3; spread between clusters "
                   f"{_f(t.get('spread_rel'), '.2%')}; noise {t['noise_rel']:.0e} of alpha (WP1)")
    t = T["T3a"]
    out.append(f"T3a {t['what']}")
    if t.get("cells"):
        out.append(f"  {t['cells']} cells: chi {t['signal']:.4f} (sd {t['noise']:.4f}, {t['chi_min']:.4f}-"
                   f"{t['chi_max']:.4f}); a 10-cell mean's se {t['se_10_cells']:.4f}; the tensors' largest asymmetry "
                   f"{t['tensor_asymmetry_max']:.1e}")
    t = T["T3b"]
    out.append(f"T3b {t['what']}")
    if t.get("rows"):
        out.append(f"  {'model':<14} {'seeds':>7} {'drift':>9} {'seed sd':>8} {'sd 64':>8} {'sd 128':>8} "
                   f"{'se (30+30)':>10} {'drift/se':>8}")
        for r in t["rows"]:
            out.append(f"  {r['key'] + ('*' if r['beside'] else ''):<14} {','.join(map(str, r['seeds'])):>7} "
                       f"{r['drift']:>+9.4f} {r['drift_seed_sd']:>8.4f} {r['sigma_64']:>8.4f} {r['sigma_128']:>8.4f} "
                       f"{r['se_phase_a']:>10.4f} {_f(r['drift_over_se'], '.1f'):>8}")
        out.append("  (kcal/mol per molecule; * beside, not in the noise; frames read: "
                   + "; ".join(f"{r['key']} {r['frames']['64']}+{r['frames']['128']}" for r in t["rows"]) + ")")
    t = T["T4a"]
    out.append(f"T4a {t['what']}")
    if t.get("rows"):
        out.append(f"  {'frame':>5} {'M_z e A':>8} {'9-24':>8} {'9-15':>8} {'24-15':>8}")
        for r in t["rows"]:
            out.append(f"  {r['frame']:>4d}{'*' if r['t4a'] else ' '} {r['Mz_eA']:>+8.3f} {r['d_9_24']:>8.4f} "
                       f"{r['d_9_15']:>8.4f} {r['d_24_15']:>+8.4f}")
        out.append("  (* T4a's frames; kcal/mol per molecule, 2 pi M_z^2 / V from A1's site model; noise: A3)")
    t = T["T4b"]
    out.append(f"T4b {t['what']}: {t['signal']:.3f} e A ({t['source']})")
    t = T["T5"]
    out.append(f"T5  {t['what']}" + (f": converged {t.get('converged')}, chi_zz check {t.get('chi_check')}"
                                     if t.get("source") else ""))
    out.append("")
    out.append(f"{'test':<5} {'unit':<9} {'signal':>10} {'noise':>10} {'ratio':>8} {'band':>8} {'registered':>10}"
               "  3x rule")
    for k in ("T1", "T2", "T3a", "T3b", "T4a", "T4b", "T5"):
        t = T[k]
        out.append(f"{k:<5} {t['unit']:<9} {_f(t['signal']):>10} {_f(t['noise']):>10} {_f(t['ratio'], '.3g'):>8} "
                   f"{_f(t['band']):>8} {_f(t['band_registered']):>10}  {t['verdict']}")
    for k in ("T0", "T7", "T8"):
        out.append(f"{k:<5} not sized: {NOT_SIZED[k]}")
    out.append("(T1, T2, T3a, T4b: bands relative; T3b, T4a: kcal/mol per molecule; T5's band relative)")
    for k in ("T1", "T2", "T3a", "T3b", "T4a", "T4b", "T5"):
        for n in rep["tests"][k]["notes"]:
            out.append(f"{k}: {n}")
        for m in rep["tests"][k]["missing"]:
            out.append(f"{k}: MISSING {m}")
    return out


def effect_sizes(roots=ROOTS, d3="auto", t4a=T4A_FRAMES):
    """every test's effect size (the functions above) from the inputs found under roots: {"tests": {T: record}}."""
    a1 = lambda rel: locate(os.path.join(A1, rel), roots)                               # noqa: E731
    pins = a1("pins.json")
    tests = {
        "T1": t1_effect(locate(PAIRS19, roots), pins, d3),
        "T2": t2_effect(a1("labels"), a1(os.path.join("d3", "calibration.npz")),
                        locate(os.path.join(DATA, "job18_clusters.npz"), roots)),
        "T3a": t3a_effect(a1("eps")),
        "T3b": t3b_effect(roots),
        "T4a": t4a_effect(locate(os.path.join(DATA, "test_n64.npz"), roots), pins, t4a=tuple(t4a),
                          cells_path=a1("a1_cells_n64.npz")),
        "T4b": t4b_effect(locate("results/e4_a0/read.json", roots)),
        "T5": t5_effect(locate(os.path.join(OUT, T5_DIR, "read.json"), roots)),
    }
    for t in tests.values():
        t["missing"] = list(dict.fromkeys(t["missing"]))
    return {"what": "Phase A, A2a section 7: the effect sizes before registering (programme-plan.md section 4.4: a "
                    "test whose signal is below 3x its noise is dropped)",
            "rule": {"ratio_min": RATIO_MIN}, "roots": [os.path.expanduser(r) for r in roots], "tests": tests,
            "not_sized": NOT_SIZED, "commit": A1m._commit(), "written": time.strftime("%Y-%m-%dT%H:%M:%S")}


def run_effect_sizes(a):
    """section 7's effect sizes: results/e4_a2/effect_sizes.json and the printed tables.  Reads (each looked for under
    --roots): job 19's pair labels (data/e4/job17_wb97mv.npz), A1's pins, calibration labels, D3 file, WP5's eps and
    cells file (results/e4_a1/), MB-pol's 64- and 128-molecule frames (data/e4/{test,valid}_n{64,128}.npz) and E4's
    models' energies on them (results/e4_baselines, e4_job16_6, e4_job11, e4_job12, e4_job16_64), test_n64's positions,
    A0's read.json and T5's dry-run read.json."""
    rep = effect_sizes(tuple(a.roots), a.d3, a.t4a_frames)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out + ".tmp", "w") as fh:
        json.dump(_jsonable(rep), fh, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print("\n".join(report_lines(rep)))
    print(f"written {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("t5-dry-inputs")
    i.add_argument("--field", type=float, default=FIELD)
    i.add_argument("--potcars", default=POTCARS)
    i.add_argument("--replace", action="store_true")
    i.add_argument("--dir", default=T5_DIR, help=f"under {OUT}/ (default {T5_DIR}; t5_dry: the first run)")
    r = sub.add_parser("t5-dry-read")
    r.add_argument("--dir", default=T5_DIR, help=f"under {OUT}/ (default {T5_DIR}; t5_dry: the first run)")
    r.add_argument("--eps_outcar", default=None, help="WP5's cell 0 OUTCAR (default: ~/EC-a1's, then this clone's)")
    e = sub.add_parser("effect-sizes")
    e.add_argument("--roots", nargs="+", default=list(ROOTS), help="where inputs are looked for, in order")
    e.add_argument("--d3", choices=("auto", "lib", "pins"), default="auto",
                   help="T1's D3: simple-dftd3 (env d3) if it imports, else A1's pins' C6/C8 in NumPy")
    e.add_argument("--t4a_frames", type=int, nargs="+", default=list(T4A_FRAMES), help="T4a's frames among the 8")
    e.add_argument("--out", default=EFFECT_OUT)
    a = ap.parse_args()
    {"t5-dry-inputs": run_inputs, "t5-dry-read": run_read, "effect-sizes": run_effect_sizes}[a.cmd](a)


if __name__ == "__main__":
    main()
