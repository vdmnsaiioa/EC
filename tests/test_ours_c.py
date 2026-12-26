"""scripts/ours_c.py and scripts/lean_response.py (our electrostatics with C fitted; notes/interface-comparison.md) on
small flexible models: the light response is the full model's, open, in a cell and in a slab; a fit finds a response
made with known numbers; the labels less the electrostatics add up again; the slabs' part."""
import json
import os
import sys
from dataclasses import replace

import numpy as np
import jax
import jax.numpy as jnp
import pytest

import sseft  # noqa: F401  -- float64
from sseft import flexible as FX, periodic as PB
from sseft.units import ang_to_bohr as A2B

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from test_flexible import SURF, flexed, frozen, in_cell, one, structure, switched_on   # noqa: E402
import lean_response as LR                                                             # noqa: E402
import ours_c as OC                                                                    # noqa: E402
import phaseb_read as PR                                                               # noqa: E402
import transfer as TR                                                                  # noqa: E402

BOX, BOHR = 7.0, PR.BOHR


def parts():
    rung = frozen()
    return None, SURF, switched_on(rung), {"rung_open": rung}, 8, 0.3, lambda cb: in_cell(rung, cb)


def made(side="both", seed=1, size=0.02):
    """a calibration with C's numbers at random."""
    b = parts()
    st = OC.light_settings(TR.lr_rung(b[3]["rung_open"]))
    th = np.concatenate([size * np.random.default_rng(seed).normal(size=8 * st["nr"]), [5 * size, 2.5 * size]])
    return {"side": side, "phi": np.r_[th, 3.0, 0.5].tolist(), "width_A": OC.WIDTH_A, "reach_A": list(OC.REACH_A),
            "settings": st}, b


def slab(n=6, seed=12):
    x = flexed(n, seed, box=BOX, cell=True).reshape(-1, 3, 3)
    x = (x - x[:, :1]) + x[:, :1] % BOX
    x[..., 2] += 3.0
    return x.reshape(-1, 3), np.diag([BOX, BOX, 16.0])


def test_light_is_the_full_model():
    f, b = made()
    m, phi, st = OC.electrostatics(f, b), np.asarray(f["phi"]), f["settings"]
    assert m["rung_open"].bf_l_mutual == pytest.approx(OC.WIDTH_A / BOHR) == st["l_mutual"]
    P = flexed(4, 92)
    mu, al = OC.open_fn(SURF, st)(phi, jnp.asarray(P / BOHR))
    a = PR.part_response(m, [{"positions": P, "alpha": True}])["alpha"][0]
    assert np.abs(np.asarray(al) * BOHR ** 3 - a).max() < 1e-4 * np.abs(a).max()                 # finite fields
    d = TR.interaction_dipoles(m, [P])[0] + TR.molecules_dipole(SURF, P)
    assert np.abs(np.asarray(mu) - d).max() < 1e-7                         # the two bohr constants
    none = np.r_[np.zeros(len(phi) - 2), phi[-2:]]
    assert abs(np.trace(np.asarray(OC.open_fn(SURF, st)(none, jnp.asarray(P / BOHR))[1]) - np.asarray(al))) > 1e-3
    cells = {"positions": flexed(8, 97, box=BOX, cell=True)[None], "cell": np.eye(3) * BOX, "eps": np.array([True])}
    x = PR.whole(cells["positions"][0], cells["cell"]).reshape(-1, 3) / BOHR
    Z, chi = OC.cell_fn(SURF, st, cells["cell"] / BOHR)(phi, jnp.asarray(x))
    dF = PR.part_field(m, cells)["dF"][0] / (PR.FIELD_V_A / PR.V_A_PER_AU)
    assert np.abs(np.asarray(Z) - dF).max() < 1e-7 * np.abs(dF).max() + 1e-8
    assert float(chi) == pytest.approx(np.trace(PR.part_cells(m, cells)["eps_inf"][0]) / 3 - 1, rel=1e-6)


def test_light_slab():
    """dM_z/dx under the slab's boundary condition: the full model's force per unit field along z in the vacuum."""
    f, b = made()
    m, (x, cell) = OC.electrostatics(f, b), slab()
    cb = np.asarray(A2B(cell))
    rung = replace(m["rung_open"], periodic=True, slab_dipole_correction=True, ewald_b_max=4.0,
                   ewald_n_max=PB.n_max_for(cb, m["rung_open"].l1, 4.0))
    st = one(structure(x, cell))
    force = jax.jit(lambda bb: FX.flexible_energy_forces(m["params"], rung, bb, m["S"])[1])
    F = [np.asarray(force({**st, "E_ext": jnp.array([0.0, 0.0, e])})) for e in (1e-3, -1e-3)]
    want = (F[0] - F[1])[:len(x)] / 2e-3
    got, al = OC.slab_fn(SURF, f["settings"], cb)(np.asarray(f["phi"]), jnp.asarray(A2B(x)))
    assert np.abs(np.asarray(got) - want).max() < 1e-7 * np.abs(want).max() + 1e-9 and np.abs(want).max() > 0.1
    assert float(al) > 0


def test_a_fit_finds_the_response():
    """clusters and a cell made with known numbers: the fit gives their response back, C included."""
    f, _ = made(seed=3, size=0.01)
    st, phi = f["settings"], np.asarray(f["phi"])
    go = OC.open_fn(SURF, st)
    items = []
    for n, s in ((3, 1), (3, 2), (4, 3), (4, 4), (5, 5), (5, 6)):
        x = np.asarray(A2B(flexed(n, 60 + s)))
        d, a = go(phi, jnp.asarray(x))
        own = np.asarray(SURF.dipole(jnp.asarray(x.reshape(-1, 3, 3)))).sum(0)
        items.append((x, np.asarray(d), own, np.asarray(a)))
    cb = np.eye(3) * BOX / BOHR
    x = PR.whole(flexed(8, 71, box=BOX, cell=True), np.eye(3) * BOX).reshape(-1, 3) / BOHR
    Z, chi = OC.cell_fn(SURF, st, cb)(phi, jnp.asarray(x))
    C, K = OC.Clusters(SURF, st, items), OC.Cell(SURF, st, cb, jnp.asarray(x), np.asarray(Z), float(chi))
    start = np.r_[np.zeros(len(phi) - 2), 3.4, 0.7]
    before = C.errors(start)
    got, cost = OC.solve(C, [K], start, ridge=1e-9, steps=6, log=lambda s: None)
    after, r = C.errors(got), K.rows(got)
    assert after["alpha"] < 0.02 * before["alpha"] and after["induced_dipole"] < 0.02 * before["induced_dipole"]
    assert np.sqrt(np.mean(r ** 2)) < 5e-3 and got[-2] == pytest.approx(3.0, abs=0.1)
    alone, _ = OC.solve(C, [], start, ridge=1e-9, steps=6, log=lambda s: None)                  # the clusters side
    assert C.errors(alone)["alpha"] < 0.02 * before["alpha"]
    J = K.jacobian(phi)                                                    # the Jacobian against a difference
    v = np.random.default_rng(0).normal(size=len(phi)) * 1e-4
    num = (K.rows(phi + v) - K.rows(phi - v)) / 2
    assert np.abs(J @ v - num).max() < 0.02 * np.abs(num).max()


def test_labels_add_up(tmp_path):
    f, b = made()
    m = OC.electrostatics(f, b)
    import e4_a3_train as TT
    rng, fr = np.random.default_rng(0), []
    for n, s, cell in ((2, 1, None), (1, 2, None), (3, 3, None), (8, 4, np.eye(3) * BOX), (2, 5, None)):
        p = flexed(n, 80 + s, box=BOX, cell=True) if cell is not None else flexed(n, 80 + s)
        fr.append((p, float(rng.normal()), rng.normal(size=p.shape), np.zeros(3), cell, {"n_mol": n, "kind": "x"}))
    src, dst = str(tmp_path / "in.extxyz"), str(tmp_path / "out.extxyz")
    TT.write_xyz(src, fr)
    a = OC.read_xyz(src)
    OC.write_xyz(dst, a)
    assert open(src).read() == open(dst).read()                            # read and written back to the last digit
    OC.write_xyz(dst, OC.less(m, a))
    c = OC.read_xyz(dst)
    E, F = TR.lr_labels(m, [(r["pos"], None, None, r["cell"], None) for r in a])
    for i, (p, q) in enumerate(zip(a, c)):
        assert q["E"] + E[i] * PR.EV_PER_HARTREE == pytest.approx(p["E"], abs=1e-9)
        assert np.abs(q["F"] + F[i] * PR.EV_A_PER_HARTREE_BOHR - p["F"]).max() < 1e-9
        assert np.array_equal(q["pos"], p["pos"]) and (q["cell"] is None) == (p["cell"] is None)
    assert E[1] == 0 and np.all(F[1] == 0) and abs(E[3]) > 1e-4


def test_slabs_part(tmp_path, monkeypatch):
    """predict's slab part: the forces at zero field are minus the energy's derivative, with the slab's own boundary."""
    f, b = made()
    m, (x, cell) = OC.electrostatics(f, b), slab(4)
    h, i = 1e-4, (4, 2)
    y = [x.copy(), x.copy(), x.copy()]
    y[1][i] += h; y[2][i] -= h                                                                    # noqa: E702
    p = str(tmp_path / "s.npz")
    np.savez(p, positions=np.stack(y), cell=np.stack([cell] * 3), unit=np.arange(3), frame=np.zeros(3, int),
             gap=np.full(3, 9.0))
    q = str(tmp_path / "b.npz")
    np.savez(q, positions=flexed(8, 97, box=BOX, cell=True)[None], cell=np.eye(3) * BOX, frame=np.array([0]))
    monkeypatch.setattr(OC, "SLABS", p)
    monkeypatch.setattr(OC, "BULK64", q)
    r = OC.part_slabs(m, f, SURF)
    num = -(r["slab_E"][1] - r["slab_E"][2]) / (2 * h / BOHR)
    assert r["slab_F"][0][i] == pytest.approx(num, abs=1e-6) and abs(num) > 1e-5
    assert r["slab_Mz"].shape == (3, 12, 3) and r["bulk_F"].shape == (1, 24, 3) and np.all(r["slab_alpha_zz"] > 0)
    assert json.dumps(f)                                                   # a calibration is a plain file
