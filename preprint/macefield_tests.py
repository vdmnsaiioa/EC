"""MACE-Field against its own response (registered in preprint/more_models_prereg.md before any run on these systems).

MACE-Field (Martin, Ganose, Kapil, Li, Butler; arXiv 2508.17870; github.com/mdi-group/mace-field, mace-field-torch
1.1.0) is a local MACE energy with one uniform electric field as an extra input. It has no charges and no Coulomb term;
Born effective charges and the electronic susceptibility are derivatives of the same local energy:
Z*_k = Omega dP/dR_k with P = -Omega^-1 dE/dField, and chi = eps0^-1 dP/dField (its docs, guide/introduction.md).

The test: a polar insulator's own Z* and eps_inf fix, by exact electrostatics, how much more a longitudinal optical
displacement wave costs than a transverse one as the wavevector q goes to 0 (the macroscopic field of a longitudinal
polarisation wave; LO-TO splitting, Lyddane-Sachs-Teller). For a pure optical pattern, cation +u/2 e and anion -u/2 e
times cos(q x), the dipole per primitive cell is Z* u cos(q x) and

    [E(+u) + E(-u) - 2 E(0)]_LO - [same]_TO  ->  2 pi k_e (Z* u)^2 / (eps_inf Omega)   per primitive cell, q -> 0,

(k_e = 14.3996 eV A). A model whose energy is local (receptive field num_interactions x r_max) gives a difference that
vanishes as q -> 0. Nothing here needs a reference: Z* and eps_inf = 1 + chi are the model's own, at zero field.

Systems: rocksalt MgO, LiF and NaCl (experimental lattice constants; cubic, so Z* and chi are isotropic), supercells
of N conventional cells along x (q = 2 pi / (N a) along x), N = 2, 4, 8, 16, 32; u = 0.01 A. Models: MACEField-MH-1
(heads Pheasy-MP-Phonon-v1.1, the phonon head, and MP-Dielectric) and MACEField-MH-0 (head mp-dielectric), float64.
Control: the energy and forces with a field of 0.02 V/A are unchanged (1e-8 eV) when the cell, the atoms and the field
are rotated together.

    PYTHONNOUSERSITE=1 ~/anaconda3/envs/mace-field/bin/python -s preprint/macefield_tests.py [--smoke]
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

_jit_load = torch.jit.load                                   # the checkpoints were saved on a GPU: e3nn's compiled
torch.jit.load = lambda f, map_location=None, *a, **k: _jit_load(f, map_location=map_location or "cpu", *a, **k)

EC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.expanduser("~/models/mace-field")
RUNS = [("MACEField-MH-1.model", "Pheasy-MP-Phonon-v1.1"), ("MACEField-MH-1.model", "MP-Dielectric"),
        ("MACEField-MH-0-omat-dielectric.model", "mp-dielectric")]
CRYSTALS = {"MgO": ("Mg", "O", 4.212), "LiF": ("Li", "F", 4.026), "NaCl": ("Na", "Cl", 5.640)}
NS = (2, 4, 8, 16, 32)
U = 0.01                                                     # A
KE = 14.399645351950548                                      # eV A
CM1 = 521.4709                                               # cm^-1 per sqrt(eV / (A^2 amu))


_CALCS = {}


def calc(model, head, field=(0.0, 0.0, 0.0), response=False):
    """one calculator per (model, head, field, response), reused: ASE recomputes when the atoms change."""
    key = (model, head, tuple(np.round(np.asarray(field, float), 12)), response)
    if key not in _CALCS:
        _CALCS[key] = _make(model, head, field, response)
    return _CALCS[key]


def _make(model, head, field, response):
    from mace.calculators import MACECalculator
    return MACECalculator(model_paths=[os.path.join(MODELS, model)], model_type="MACEField", head=head,
                          electric_field=tuple(field), compute_polarization=response, compute_becs=response,
                          compute_polarizability=response, device="cpu", default_dtype="float64")


def crystal(name, n=1, cubic=True):
    from ase.build import bulk
    c, a_, a = CRYSTALS[name]
    at = bulk(f"{c}{a_}", "rocksalt", a=a, cubic=cubic)
    return at.repeat((n, 1, 1)) if cubic else at


def response(model, head, name):
    """the model's own Z* (cation, isotropic) and eps_inf = 1 + chi, primitive cell, zero field."""
    at = crystal(name, cubic=False)
    at.calc = calc(model, head, response=True)
    at.get_potential_energy()
    b = np.asarray(at.calc.results["becs"]).reshape(-1, 3, 3)
    chi = np.asarray(at.calc.results["polarizability"]).reshape(3, 3)
    return {"Z_cation": float(np.trace(b[0]) / 3), "Z_anion": float(np.trace(b[1]) / 3),
            "Z_offdiag_max": float(np.abs(b - np.einsum("kii->k", b)[:, None, None] / 3 * np.eye(3)).max()),
            "eps_inf": float(1 + np.trace(chi) / 3), "chi_offdiag_max": float(np.abs(chi - np.trace(chi) / 3 * np.eye(3)).max())}


def pattern(at, cation, ehat, q, u):
    s = np.where(np.array(at.get_chemical_symbols()) == cation, 0.5, -0.5)
    return (s * u * np.cos(q * at.positions[:, 0]))[:, None] * np.asarray(ehat, float)[None, :]


def lo_to(model, head, name, ns=NS, u=U):
    c, a_, a = CRYSTALS[name]
    rows = {}
    for n in ns:
        at = crystal(name, n)
        at.calc = calc(model, head)
        e0 = at.get_potential_energy()
        q = 2 * np.pi / (n * a)
        d2 = {}
        for tag, e in (("LO", (1, 0, 0)), ("TO", (0, 1, 0))):
            es = []
            for sgn in (1, -1):
                b = at.copy()
                b.positions += pattern(at, c, e, q, sgn * u)
                b.calc = calc(model, head)
                es.append(b.get_potential_energy())
            d2[tag] = (es[0] + es[1] - 2 * e0) / (4 * n)      # per primitive cell (4 per conventional cell)
        rows[str(n)] = {"q": q, "d2_LO": d2["LO"], "d2_TO": d2["TO"], "diff": d2["LO"] - d2["TO"]}
    return rows


def rotation_control(model, head, name, field=(0.0, 0.0, 0.02)):
    from scipy.spatial.transform import Rotation
    R = Rotation.from_euler("zyx", [37.0, -21.0, 64.0], degrees=True).as_matrix()
    at = crystal(name, 1)
    at.calc = calc(model, head, field)
    e, f = at.get_potential_energy(), at.get_forces()
    b = at.copy()
    b.set_cell(at.cell.array @ R.T, scale_atoms=False)
    b.positions = at.positions @ R.T
    b.calc = calc(model, head, np.asarray(field) @ R.T)
    return {"dE": float(b.get_potential_energy() - e), "dF_max": float(np.abs(b.get_forces() - f @ R.T).max())}


def run(model, head, names, ns):
    from ase.data import atomic_masses, atomic_numbers
    out = {}
    for name in names:
        c, a_, a = CRYSTALS[name]
        r = response(model, head, name)
        omega = a ** 3 / 4
        exact = 2 * np.pi * KE * (r["Z_cation"] * U) ** 2 / (r["eps_inf"] * omega)
        rows = lo_to(model, head, name, ns)
        mu = 1 / (1 / atomic_masses[atomic_numbers[c]] + 1 / atomic_masses[atomic_numbers[a_]])
        big = rows[str(max(ns))]
        w_to = CM1 * np.sqrt(2 * big["d2_TO"] / (mu * U ** 2))          # d2 per cell = mu w^2 u^2 / 2
        w_lo_model = CM1 * np.sqrt(2 * big["d2_LO"] / (mu * U ** 2))
        w_lo_own = CM1 * np.sqrt(2 * (big["d2_TO"] + exact) / (mu * U ** 2))
        out[name] = {"response": r, "omega_prim_A3": omega, "exact_diff_q0": exact, "rows": rows,
                     "ratio_at_largest_N": big["diff"] / exact, "w_TO_cm1": float(w_to),
                     "w_LO_model_cm1": float(w_lo_model), "w_LO_from_own_Zstar_eps_cm1": float(w_lo_own),
                     "rotation_control": rotation_control(model, head, name)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(EC, "results/preprint/macefield.json"))
    ap.add_argument("--smoke", action="store_true", help="the code check only: MH-1 phonon head, KCl (not registered), N = 2, 4, 8")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    t0 = time.time()
    if a.smoke:                                              # an unregistered crystal, to check the code
        CRYSTALS["KCl"] = ("K", "Cl", 6.293)
        print(json.dumps(run(*RUNS[0], ["KCl"], (2, 4, 8)), indent=1))
        print(f"[{time.time() - t0:.0f} s]")
        return
    from importlib.metadata import version
    rep = {"environment": {"mace-field-torch": version("mace-field-torch"), "torch": torch.__version__},
           "checkpoints_sha256": {m: hashlib.sha256(open(os.path.join(MODELS, m), "rb").read()).hexdigest()
                                  for m in sorted({m for m, _ in RUNS})},
           "u_A": U, "Ns": list(NS), "runs": {}}
    for model, head in RUNS:
        key = f"{model.replace('.model', '')}/{head}"
        rep["runs"][key] = run(model, head, list(CRYSTALS), NS)
        print(key, {k: round(v["ratio_at_largest_N"], 4) for k, v in rep["runs"][key].items()},
              f"[{time.time() - t0:.0f} s]", flush=True)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(rep, open(a.out, "w"), indent=1)
    print("written", a.out)


if __name__ == "__main__":
    main()
