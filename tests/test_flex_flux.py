"""After B2a's reading (19 Dec, v0.0.56): the hydrogen-bond charge flux (sseft.flexible.with_charge_flux) -- neutral,
zero at the rigid bond length and beyond the taper, the same at every image, forces against finite differences in a
field, field forces linear in gamma, the clamped-nuclei polarisability unchanged; flex_born.py's fit recovering a
known gamma; flex_monomer.py vasp-fit recovering a known VASP-shape difference (zero at the rigid monomer); and
flex_data.py's training cells for LCALCEPS."""
import argparse
import json
import os
import sys
from dataclasses import replace

import numpy as np
import jax
import jax.numpy as jnp
import pytest

import sseft  # noqa: F401  -- float64
from sseft import flexible as FX, model as M, monomer as MO

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from test_flexible import FIT, SURF, flexed, frozen, one, structure, switched_on            # noqa: E402
from test_flex_alpha import rigidified                                                      # noqa: E402
from sseft.units import ang_to_bohr as A2B                                                  # noqa: E402

SF = FX.with_charge_flux(SURF, [12.0, 40.0])


@pytest.fixture(scope="module")
def model():
    rung = frozen()
    return rung, switched_on(rung)


def flux(b, S=SF):
    p, idx, on = FX._geometries(b, b["positions"])
    return np.asarray(FX.hbond_charge_flux(S, p, on, b["cell"])), np.asarray(on)


def test_neutral_zero_at_r0_and_beyond_the_taper():
    b = one(structure(flexed(4, 3)))
    dq, on = flux(b)
    assert np.abs(dq[on].sum(1)).max() < 1e-14 and np.abs(dq[on]).max() > 1e-5 and np.all(dq[:, 0] == 0)
    dq0, _ = flux(one(structure(rigidified(flexed(4, 3)))))
    assert np.abs(dq0).max() < 1e-12                                       # r_OH = R0: nothing moves
    A, B = flexed(1, 5), flexed(1, 6)
    far = np.concatenate([A, B - B.mean(0) + A.mean(0) + np.array([8.0, 0, 0])])
    dqf, onf = flux(one(structure(far)))
    assert np.abs(dqf[onf]).max() == 0.0                                   # 8 A apart: past the 6 A taper


def test_c0():
    """c0 (v0.0.59): at the rigid bond length the flux is c0 E_par, neutral and gone beyond the taper; at c0 = 0 it is
    gamma's alone, to the last bit."""
    b = one(structure(rigidified(flexed(4, 3))))
    S = FX.with_charge_flux(SURF, [12.0, 40.0], c0=0.7)
    dq, on = flux(b, S)
    p, _, o = FX._geometries(b, b["positions"])
    E = np.asarray(FX.hbond_field(S, p, o, b["cell"]))
    assert np.allclose(dq[on][:, 1:3], 0.7 * E[on], atol=1e-13) and np.abs(E[on]).max() > 1e-4
    assert np.abs(dq[on].sum(1)).max() < 1e-14 and np.all(dq[:, 0] == 0)
    b = one(structure(flexed(4, 3)))
    assert np.array_equal(flux(b, FX.with_charge_flux(SURF, [12.0, 40.0], c0=0.0))[0], flux(b)[0])
    assert np.allclose(flux(b, S)[0] - flux(b)[0], flux(b, FX.with_charge_flux(SURF, [0.0], c0=0.7))[0], atol=1e-13)
    A, B = flexed(1, 5), flexed(1, 6)
    far = np.concatenate([A, B - B.mean(0) + A.mean(0) + np.array([8.0, 0, 0])])
    dqf, onf = flux(one(structure(far)), S)
    assert np.abs(dqf[onf]).max() == 0.0


def test_images_and_rotation():
    box = 7.0
    pos = flexed(8, 11, box=box, cell=True)
    cell = np.eye(3) * box
    dq, _ = flux(one(structure(pos, cell)))
    moved = pos.copy()
    moved[3:6] += np.array([box, 0.0, -box])                               # a molecule one image over
    dq2, _ = flux(one(structure(moved, cell)))
    assert np.abs(dq - dq2).max() < 1e-12
    R = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))[0]
    q, _ = flux(one(structure(flexed(4, 3))))
    qr, _ = flux(one(structure(flexed(4, 3) @ R.T)))
    assert np.abs(q - qr).max() < 1e-12


def test_forces_in_a_field_and_linearity(model):
    rung, p = model
    rf = replace(rung, field_on_permanent=True)
    b = one(structure(flexed(3, 7)))
    e = jnp.array([0.0, 0.01, 0.02])
    bE = {**b, "E_ext": e}
    _, F = FX.flexible_energy_forces(p, rf, bE, SF)
    en = lambda x: M.energy_single(p, rf, FX.flexible_batch(bE, SF, x, p, rf))[0]       # noqa: E731
    x = b["positions"]
    for i, c in ((1, 0), (4, 2), (8, 1)):
        h = 1e-4
        v = [float(en(x.at[i, c].add(k * h))) for k in (2, 1, -1, -2)]
        assert abs(-(-v[0] + 8 * v[1] - 8 * v[2] + v[3]) / (12 * h) - float(F[i, c])) < 1e-8

    def dF(S):
        fp = FX.flexible_energy_forces(p, rf, bE, S)[1]
        fm = FX.flexible_energy_forces(p, rf, {**b, "E_ext": -e}, S)[1]
        return np.asarray(fp - fm) / 2
    d0, d1, d2 = dF(SURF), dF(FX.with_charge_flux(SURF, [1.0, 0.0])), dF(FX.with_charge_flux(SURF, [0.0, 1.0]))
    assert np.abs(dF(SF) - (d0 + 12.0 * (d1 - d0) + 40.0 * (d2 - d0))).max() < 1e-12
    assert np.abs(d1 - d0).max() > 1e-8


def test_clamped_alpha_unchanged(model):
    rung, p = model
    b = one(structure(flexed(3, 9)))

    def alpha(S):
        bb = FX.flexible_batch(b, S, params=p, rung=rung)
        z = jnp.zeros(3)
        return np.asarray(jax.hessian(lambda q: M.whole_energy(p, rung, {**bb, "E_ext": q}))(z))
    assert np.abs(alpha(SF) - alpha(SURF)).max() < 1e-10


def test_fit_gamma_recovers():
    import flex_born as FB
    rng = np.random.default_rng(0)
    dF0, dFk = rng.normal(size=(6, 3, 9, 3)), rng.normal(size=(2, 6, 3, 9, 3))
    truth = dF0 + 3.0 * dFk[0] - 0.5 * dFk[1]
    import phaseb_read as PR
    g = FB.fit_gamma(dF0, dFk, truth, np.arange(4))
    assert np.allclose(g, [3.0, -0.5])
    X = np.stack([np.asarray(flexed(3, s), float).reshape(-1, 3, 3) for s in range(6)])
    Z = rng.normal(size=(6, 9, 3, 3))
    assert np.isfinite(FB.h_along_oh(PR.truth_field({"born": Z}), X))


def test_vasp_fit_recovers_a_known_delta(tmp_path, monkeypatch):
    import flex_monomer as F
    import e4_a0 as A
    pot = tmp_path / "pot"
    for el in ("O", "H"):
        (pot / f"{el}_h").mkdir(parents=True)
        (pot / f"{el}_h" / "POTCAR").write_text(f"   TITEL  = PAW_PBE {el}_h 06Feb2004\n   ENMAX  =  700.000\n")
    out = tmp_path / "vasp"
    F.run_vasp_inputs(argparse.Namespace(potcars=str(pot), geometries=os.path.join(REPO, F.GEOMETRIES), fit=FIT,
                                         out=str(out), force=False))
    rec = json.load(open(out / "inputs.json"))
    m = MO.MonomerSurfaces.load(FIT)
    pw = [list(x) for x in MO.powers(2) if x != (0, 0, 0)]
    true = {"powers": [[0, 0, 0]] + pw, "coef": [0.0, 2e-3, -1e-3, 5e-4, 3e-4, -2e-4, 1e-4]}
    mv = m.with_energy_delta(true)                                         # "VASP": the fit plus a known shape
    ev = F.EV_PER_HARTREE
    stand_in = {}
    for k, v in rec["calcs"].items():
        x = jnp.asarray(F.vasp_frame(v["positions_bohr"]) / F.BOHR)
        e, g = jax.value_and_grad(lambda y: mv.energy(y))(x)
        stand_in[k] = {"done": True, "energy_eV": (float(e) - 17.0) * ev,
                       "forces_eV_A": -np.asarray(g) * ev / F.BOHR}
        (out / k / "OUTCAR").write_text("stand-in\n  aborting loop because EDIFF is reached\n")
    monkeypatch.setattr(A, "parse_outcar", lambda path, order=None: stand_in[os.path.basename(os.path.dirname(path))])
    res = tmp_path / "delta.json"
    F.run_vasp_fit(argparse.Namespace(root=str(out), fit=None, degree=2, w_force=1.0, out=str(res)))
    r = json.load(open(res))
    assert r["energy_rms_kcal"]["after"] < 1e-8 and r["force_rms_kcal_A"]["after"] < 1e-7
    assert abs(r["delta_at_rigid_hartree"]) < 1e-14
    md = m.with_energy_delta(r)
    rigid = jnp.asarray(MO.place(MO.R0, MO.R0, MO.THETA0)[0])
    for k in ("flex_03", "flex_17"):
        x = jnp.asarray(np.asarray(rec["calcs"][k]["positions_bohr"]))
        want = float(mv.energy(x) - m.energy(x)) - float(mv.energy(rigid) - m.energy(rigid))
        assert abs(float(md.energy(x) - m.energy(x)) - want) < 1e-10


def test_eps_train_cells(tmp_path, monkeypatch):
    import flex_data as FD
    valid = np.zeros(210, bool)
    valid[::10] = True
    np.savez(tmp_path / "cells.npz", valid=valid)
    c = FD.eps_train_cells(str(tmp_path / "cells.npz"))
    assert len(c) == FD.N_TRAIN_EPS == len(set(c)) and not valid[c].any() and c == sorted(c)
    assert c == FD.eps_train_cells(str(tmp_path / "cells.npz"))           # seeded: the same draw every time


def test_cell_surfaces_switch(tmp_path):
    import flex_train as FT
    d = {"powers": [[0, 0, 0], [1, 0, 0]], "coef": [0.0, 1e-3]}
    (tmp_path / "d.json").write_text(json.dumps(d))
    S = FX.with_alpha_geometry(SURF)
    Sc = FT.cell_surfaces({"data": {"vasp_e1_delta": str(tmp_path / "d.json")}}, S)
    x = jnp.asarray(flexed(1, 2).reshape(1, 3, 3) * A2B(1.0))
    assert FX.alpha_geometry(Sc) and abs(float(Sc.energy(x)[0] - S.energy(x)[0])) > 0
    assert FT.cell_surfaces({"data": {}}, S) is S
    cfg = {"data": {"fit": FIT}, "model": {"alpha_geometry": True, "charge_flux": {"gamma": [11.0]}}}
    S2 = FT.surfaces(cfg)
    assert FX.alpha_geometry(S2) and FX.charge_flux(S2)["gamma"] == [11.0]
