"""
e4_a2.py -- Phase A, A2 (notes/e4-a2-registration.md): what the registration needs before it is registered.  NumPy
only; VASP runs in run_e4_a2_t5_dry.sh.

    python scripts/e4_a2.py t5-dry-inputs [--field 0.03]   # results/e4_a2/t5_dry/: A1's cell 0 under a uniform field
    python scripts/e4_a2.py t5-dry-read [--eps_outcar P]   # does it run, at what cost; its response against WP5's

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
    against the noise: vasp_std against vasp_gam at zero field (WP5's cell 0 run prints its ground-state forces), so a
    signal below 3x that noise drops T5 (programme-plan.md section 4.4).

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


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def dry_incar(field):
    """section 2's revPBE0 (A1's cell INCAR, as WP5's: from scratch, PRECFOCK Normal, ALGO Normal) with the field and
    the Berry phase's dipole printed."""
    return A.incar("a2_t5_dry", True, A1m.ENCUT, N_MOL,
                   extra={"PRECFOCK": "Normal", "ALGO": "Normal", "EFIELD_PEAD": f"0.0 0.0 {field:.4f}",
                          "LCALCPOL": ".TRUE."})


def cell0(a1=A1):
    p = os.path.join(a1, "cells", f"cell_{CELL}.npz")
    if not os.path.exists(p):
        raise SystemExit(f"no {p}: A1's cell 0 label is needed")
    return np.load(p)


def run_inputs(a):
    c = cell0()
    text, info = A.potcar(a.potcars, "_h")
    inc = dry_incar(a.field)
    d = os.path.join(OUT, "t5_dry")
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


def run_read(a):
    d = os.path.join(OUT, "t5_dry")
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("t5-dry-inputs")
    i.add_argument("--field", type=float, default=FIELD)
    i.add_argument("--potcars", default=POTCARS)
    i.add_argument("--replace", action="store_true")
    r = sub.add_parser("t5-dry-read")
    r.add_argument("--eps_outcar", default=None, help="WP5's cell 0 OUTCAR (default: ~/EC-a1's, then this clone's)")
    a = ap.parse_args()
    {"t5-dry-inputs": run_inputs, "t5-dry-read": run_read}[a.cmd](a)


if __name__ == "__main__":
    main()
