"""scripts/ours_c.py and scripts/lean_response.py (our electrostatics with C fitted; notes/interface-comparison.md) on
small flexible models: the light response is the full model's, open, in a cell and in a slab; a fit finds a response
made with known numbers; the labels less the electrostatics add up again; the slabs' part; the response labels written
for the control, and the drops."""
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


def test_the_hand_over(monkeypatch):
    """an arm's hand-over: the energy gives up the answer to the molecules within its distances and nothing else.  Its
    response to a field is the same, and two clusters farther apart than it interact the same."""
    f, b = made()
    monkeypatch.setitem(OC.ARMS, "none", (0.0, 0.0))
    monkeypatch.setitem(OC.ARMS, "near", (3.0, 5.0))
    a, d = OC.electrostatics(f, b, "none"), OC.electrostatics(f, b, "near")
    assert OC.electrostatics(f, b)["rung_open"].bf_near_off == b[3]["rung_open"].bf_near_off        # the base run's
    rung = d["rung_open"]
    assert (rung.bf_near_on, rung.bf_near_off) == pytest.approx((3.0 / BOHR, 5.0 / BOHR))
    assert d["in_cell"](np.eye(3) * BOX / BOHR).bf_near_off == rung.bf_near_off and d["arm"] == "near_both"
    P = flexed(4, 92)
    lone = lambda m, p: TR.lr_labels(m, [(np.asarray(p), None, None, None, None)])                        # noqa: E731
    assert abs(lone(a, P)[0][0] - lone(d, P)[0][0]) > 1e-5                                 # the near answer is there
    x, y = (PR.part_response(m, [{"positions": P, "alpha": True}])["alpha"][0] for m in (a, d))
    assert np.abs(x - y).max() < 1e-6 * np.abs(x).max()
    Q = flexed(3, 41)
    Q = Q - Q.mean(0) + P.mean(0) + np.array([12.0, 0, 0])
    far = [lone(m, np.concatenate([P, Q]))[0][0] - lone(m, P)[0][0] - lone(m, Q)[0][0] for m in (a, d)]
    assert far[0] == pytest.approx(far[1], abs=1e-9) and abs(far[0]) > 1e-7
    assert OC.lr_dir("both") == os.path.join(OC.OUT, "lr", "both")
    assert OC.lr_dir("both", "oursd") == os.path.join(OC.OUT, "lr", "both_oursd")


def coulomb(f, x, cell, w):
    """hartree: the Coulomb energy between the molecules' permanent charges (the flux in them) at x (3n, 3) A, smeared at
    w (bohr), a plain sum over the images next to each other; right up to what does not depend on w."""
    p = x.reshape(-1, 3, 3) / BOHR
    S, cb = OC.surfaces_at(SURF, jnp.asarray(f["phi"])), None if cell is None else jnp.asarray(cell) / BOHR
    q, X = LR.charges(S, p, cb).reshape(-1), S.sites(p).reshape(-1, 3)
    mol = jnp.repeat(jnp.arange(p.shape[0]), 4)
    g = [np.zeros(3)] if cell is None else np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)
    E = 0.0
    for n in g:
        d = X[:, None] - X[None] + (0.0 if cell is None else jnp.asarray(n, float) @ cb)
        on = (mol[:, None] != mol[None]) | bool(np.any(n))
        r = jnp.sqrt(jnp.sum(jnp.where(on[..., None], d, 1.0) ** 2, -1))
        E = E + 0.5 * jnp.sum(jnp.where(on, q[:, None] * q[None] * jax.scipy.special.erf(r / w) / r, 0.0))
    return E


def test_the_coulomb_width(monkeypatch):
    """ourse against oursd: the energy and the forces differ by the permanent charges' Coulomb energy at the two widths,
    open and in a cell, and the response to a field not at all."""
    f, b = made()
    assert OC.ARMS["ourse"] == OC.ARMS["oursd"]
    for arm in ("oursd", "ourse"):                                         # a hand-over that the toy cell has room for
        monkeypatch.setitem(OC.ARMS, arm, (2.0, 3.0))
    d, e = OC.electrostatics(f, b, "oursd"), OC.electrostatics(f, b, "ourse")
    base, w = b[3]["rung_open"], OC.COULOMB_A["ourse"] / BOHR
    assert w * BOHR == pytest.approx(np.sqrt(2)) and d["rung_open"].l1 == base.l1 != pytest.approx(w)
    assert e["rung_open"].l1 == pytest.approx(w) == e["in_cell"](np.eye(3) * BOX / BOHR).l1
    assert LR.settings(e["rung_open"]) == LR.settings(d["rung_open"])                       # the response's own widths
    assert e["rung_open"].bf_near_off == d["rung_open"].bf_near_off == pytest.approx(3.0 / BOHR)
    for x, cell in ((flexed(4, 92), None), (flexed(8, 97, box=BOX, cell=True), np.eye(3) * BOX)):
        x = PR.whole(x, cell).reshape(-1, 3)
        (E0, F0), (E1, F1) = (TR.lr_labels(m, [(x, None, None, cell, None)]) for m in (d, e))
        g = jax.value_and_grad(lambda y: coulomb(f, y, cell, w) - coulomb(f, y, cell, base.l1))
        dE, dF = g(jnp.asarray(x))
        assert E1[0] - E0[0] == pytest.approx(float(dE), abs=1e-7) and abs(float(dE)) > 1e-4
        assert np.abs(F1[0] - F0[0] + np.asarray(dF) * BOHR).max() < 1e-6
    P = flexed(4, 92)
    u, v = (PR.part_response(m, [{"positions": P, "alpha": True}])["alpha"][0] for m in (d, e))
    assert np.abs(u - v).max() < 1e-6 * np.abs(u).max()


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


def test_the_blind_tests_part():
    """b3_part on toy slabs: part_slabs' numbers across, and along the surface the rows x and y of the cell's own
    response under tin-foil."""
    f, b = made()
    m, (x, cell) = OC.electrostatics(f, b), slab(4)
    phi, st, cb = np.asarray(f["phi"]), f["settings"], np.asarray(cell) / BOHR
    r = OC.b3_part(m, f, SURF, np.stack([x, x + 0.4]), cell)
    assert r["F"].shape == r["Mz"].shape == (2, 12, 3) and r["Mxy"].shape == (2, 2, 12, 3)
    assert np.allclose(r["E"][0], r["E"][1], atol=1e-9)                                                 # moved whole
    assert np.allclose(r["Mxy"][0], r["Mxy"][1], atol=1e-7)
    X = jnp.asarray(PR.whole(x, cell).reshape(-1, 3) / BOHR)
    Mz, zz = OC.slab_fn(SURF, st, cb)(phi, X)
    assert np.allclose(r["Mz"][0], np.asarray(Mz)) and r["alpha_zz"][0] == pytest.approx(float(zz) * BOHR ** 3)
    Z, chi = OC.cell_fn(SURF, st, cb)(phi, X)
    assert np.allclose(r["Mxy"][0], np.asarray(Z)[:2], atol=1e-10)
    a = np.asarray(OC.along_fn(SURF, st, cb)(phi, X)[1])
    assert 4 * np.pi * np.trace(a) / 3 / np.prod(np.diag(cb)) == pytest.approx(float(chi))
    assert np.allclose(r["alpha_xy"][0], np.diagonal(a)[:2] * BOHR ** 3) and np.all(r["alpha_xy"] > r["alpha_zz"][0])


def test_response_labels(tmp_path, monkeypatch):
    """the file's positions, dipoles, polarisabilities, Born charges and chi are the calibration's, in A and e: the
    light response at the file's own positions gives them back."""
    f, b = made()
    st, phi, cb = f["settings"], np.asarray(f["phi"]), np.eye(3) * BOX / BOHR
    go, ce = jax.jit(OC.open_fn(SURF, st)), jax.jit(OC.cell_fn(SURF, st, cb))
    items = []
    for n, s in ((3, 1), (3, 2), (3, 3)):
        x = np.asarray(flexed(n, 40 + s)) / BOHR
        d, a = go(phi, jnp.asarray(x))
        own = np.asarray(SURF.dipole(jnp.asarray(x.reshape(-1, 3, 3)))).sum(0)
        items.append((x, np.asarray(d), own, np.asarray(a)))
    recs = []
    for k in range(3):
        x = PR.whole(flexed(8, 71 + k, box=BOX, cell=True), np.eye(3) * BOX).reshape(-1, 3) / BOHR
        Z, chi = ce(phi, jnp.asarray(x))
        recs.append((10 + k, x, np.asarray(Z), float(chi)))
    monkeypatch.setattr(TR, "base", lambda: (None, SURF))
    monkeypatch.setattr(OC, "training_clusters", lambda cfg, S0: (items[:2], items[2:]))
    monkeypatch.setattr(OC, "training_cells", lambda d: (np.eye(3) * BOX, recs[:2], recs[2:], {}))
    monkeypatch.setattr(OC, "DATA", str(tmp_path))
    monkeypatch.setattr(OC, "N_CELLS", 1)
    for side, held, cells in (("both", [0, 0, 1], [10, 12]), ("bulk", [1], [10, 12]), ("clusters", [0, 0, 1], [12])):
        OC.run_response(argparse.Namespace(side=side, eps_dir=None))
        z = np.load(tmp_path / f"response_{side}.npz")
        assert z["cluster_held"].astype(int).tolist() == held and z["cell_number"].tolist() == cells
        assert z["cell_held"].astype(int).tolist() == [0] * (len(cells) - 1) + [1]
        for i in range(len(held)):
            x = z["cluster_pos"][z["cluster_offsets"][i]:z["cluster_offsets"][i + 1]]
            d, a = go(phi, jnp.asarray(x / BOHR))
            assert np.allclose(z["cluster_dipole"][i], np.asarray(d) * BOHR, atol=1e-9)
            assert np.allclose(z["cluster_alpha"][i], np.asarray(a) * BOHR ** 3, atol=1e-7)
        for i in range(len(cells)):
            Z, chi = ce(phi, jnp.asarray(z["cell_pos"][i] / BOHR))
            assert np.allclose(z["cell_Z"][i], np.asarray(Z), atol=1e-9)
            assert z["cell_chi"][i] == pytest.approx(float(chi), abs=1e-10)
        C = OC.Clusters(SURF, st, items[:2])
        assert z["mu_rms"] == pytest.approx(C.mu * BOHR) and z["alpha_mean"] == pytest.approx(C.al * BOHR ** 3)


def test_drops(tmp_path, monkeypatch):
    f, _ = made()
    P = np.stack([flexed(8, 97 + k, box=BOX, cell=True) for k in range(2)])
    cells = {"positions": P, "cell": np.eye(3) * BOX, "eps": np.ones(2, bool)}
    monkeypatch.setattr(OC, "DROPS", (3, 12))
    D = OC.drops(cells)
    assert [(n, len(x)) for n, x in D] == [(3, 9), (12, 36)] * 2
    X = D[1][1].reshape(-1, 3, 3)
    assert np.linalg.norm(X[:, 1:] - X[:, :1], axis=-1).max() < 1.2 and np.abs(X.mean((0, 1))).max() < 1e-12
    near = np.linalg.norm(X[:, None, 0] - X[None, :, 0], axis=-1) + 9 * np.eye(12)
    assert near.min() > 2.0                                                            # no molecule twice
    monkeypatch.setattr(OC, "OUT", str(tmp_path))
    monkeypatch.setattr(OC, "load_fit", lambda side: f)
    monkeypatch.setattr(TR, "base", lambda: (None, SURF))
    monkeypatch.setattr(PR, "test_cells", lambda path=None: cells)
    OC.run_drops(argparse.Namespace(side="both"))
    z = np.load(tmp_path / "lr" / "both" / "drops.npz")
    assert z["n"].tolist() == [3, 12, 3, 12] and z["alpha"].shape == z["own"].shape == (4, 3, 3)
    al = OC.open_fn(SURF, f["settings"])(np.asarray(f["phi"]), jnp.asarray(D[0][1] / BOHR))[1]
    assert np.allclose(z["alpha"][0], np.asarray(al) * BOHR ** 3, atol=1e-6)
