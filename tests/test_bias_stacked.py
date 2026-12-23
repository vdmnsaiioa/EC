"""bias_stacked's pieces: the rigid components against sseft.train's sums, the bidiagonalisation's ridge curve against
dense linear algebra, and the residual vector against the training objective on one frame."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import jax.numpy as jnp  # noqa: E402
import bias_stacked as BS  # noqa: E402
from sseft import train as T  # noqa: E402

FRAMES = os.path.join(REPO, "results", "bias_check_a", "frames_tip4pew_s902.npz")


def test_rigid_components_match_rigid_force_sums():
    rng = np.random.default_rng(1)
    n_mol = 4
    pos = rng.normal(size=(3 * n_mol, 3)) * 2.0
    err = rng.normal(size=(3 * n_mol, 3))
    mask = np.ones(3 * n_mol, bool)
    frag = np.zeros((n_mol, 3 * n_mol), bool)
    for m in range(n_mol):
        frag[m, 3 * m:3 * m + 3] = True
    cell = np.eye(3) * 1e6
    s, dof = T.rigid_force_sums(jnp.asarray(err), jnp.asarray(pos), jnp.asarray(mask), jnp.asarray(frag),
                                jnp.asarray(cell))
    comp = BS.rigid_components(jnp.asarray(err), jnp.asarray(pos), jnp.asarray(mask), jnp.asarray(frag),
                               jnp.asarray(cell))
    assert comp.shape == (n_mol, 6)
    assert np.isclose(float(jnp.sum(comp ** 2)), float(s), rtol=1e-12)
    assert float(dof) == 6 * n_mol


@pytest.mark.parametrize("rank", [40, 25])
def test_ridge_curve_matches_dense(rank):
    rng = np.random.default_rng(rank)
    N, P = 60, 40
    A = rng.normal(size=(N, rank)) @ rng.normal(size=(rank, P)) * np.logspace(0, -3, P)
    b, r = rng.normal(size=N), rng.normal(size=N)
    lam_grid = np.array([0.0, 1e-6, 1e-3, 1e-1, 10.0])
    U, B, beta1, _ = BS.gkl(lambda x: A @ x, lambda y: A.T @ y, b, kmax=P + 5, lam_grid=lam_grid, log_every=1000,
                            tol=0.0, say=lambda *a, **k: None)
    R, dots, _ = BS.analyse(U, B, beta1, lam_grid, {"r": r, "b": b})
    for i, lam in enumerate(lam_grid):
        if lam > 0:
            S = lam * np.linalg.inv(A @ A.T + lam * np.eye(N))
        else:
            Uf, sv, _ = np.linalg.svd(A, full_matrices=False)
            Ur = Uf[:, sv > 1e-10 * sv[0]]
            S = np.eye(N) - Ur @ Ur.T
        assert np.isclose(R[i], b @ S @ b, rtol=1e-7, atol=1e-10)
        assert np.isclose(dots["b"][i], b @ S @ b, rtol=1e-7, atol=1e-10)
        assert np.isclose(dots["r"][i], b @ S @ r, rtol=1e-6, atol=1e-9)


@pytest.mark.skipif(not os.path.exists(FRAMES), reason="needs results/bias_check_a's frames")
def test_residual_reproduces_the_objective(tmp_path):
    F = np.load(FRAMES)
    rng = np.random.default_rng(0)
    pos = F["positions"][:1]
    data = dict(positions=pos, cell=F["cell"], energy=np.array([-0.98]),
                forces=rng.normal(size=pos.shape) * 0.01, time_ps=np.zeros(1), source=np.zeros(1, int),
                site_q=np.array([0.0, 0.57765, 0.57765, -1.1553]), site_alpha=np.array([1.31, 0.29, 0.29, 0.0]),
                site_gamma=np.array(0.42671))
    path = tmp_path / "train_n64.npz"
    np.savez(path, **data)
    L = BS.load(os.path.join(REPO, "configs", "e4_job11.yaml"), "M_1q110", None, str(path))
    rung, chunk = L["rung"], L["chunk"]
    sums = T.make_chunked_sums(rung, L["scale"], L["data"], L["w_f"], chunk, "rigid")
    se, ce, sf, cf = (float(x) for x in sums(L["params"]))
    obj = L["w_e"] * se / ce + L["w_f"] * sf / cf
    r = np.asarray(BS.make_residual(rung, L["scale"], L["w_e"], L["w_f"], ce, cf, L["data"], chunk)(L["params"]))
    assert np.isclose(r @ r, obj, rtol=1e-10)
    parts = BS.residual_parts(L["data"], chunk)
    assert sum(int(m.sum()) for m in parts.values()) == r.size
    assert int(parts["energy"].sum()) == 1 and int(parts["rotation"].sum()) == 64 * 3
    # the band is quadratic in c: second differences of r are h^2 b / c
    h, c0 = BS.H_C, float(rung.q_scale)
    f = lambda c: np.asarray(BS.make_residual(BS.with_scale(rung, c), L["scale"], L["w_e"], L["w_f"], ce, cf,  # noqa
                                              L["data"], chunk)(L["params"]))
    rp, rm = f(c0 + h), f(c0 - h)
    b = (rp - rm) / (2 * h)
    assert np.abs(rp + rm - 2 * r - h * h * b / c0).max() <= 1e-9 * np.abs(b).max()


def test_site_charges_scale_through_the_batch():
    data = {"pin_q_site": np.array([0.0, 0.5, 0.5]), "vs_q": np.array([-1.0]), "positions": np.zeros((3, 3))}

    class R:                                                   # a stand-in rung: scaled() only reads nothing of it
        q_scale = 1.0
    rung_c, data_c = BS.scaled(R(), data, "site", 1.1)
    assert rung_c is not None and np.allclose(data_c["pin_q_site"], [0.0, 0.55, 0.55])
    assert np.allclose(data_c["vs_q"], [-1.1]) and data_c["positions"] is data["positions"]
    assert np.allclose(data["vs_q"], [-1.0])                   # the original batch is untouched


def _toy(nonlinear, seed=3, n_res=30, n_th=12):
    """r(theta, c) = f(theta) + c^2 e - y, f a tanh layer (nonlinear) or linear; its exact pieces at a theta that is
    not stationary, densely."""
    import jax
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(seed)
    A, d = rng.normal(size=(n_res, n_th)), rng.normal(size=n_res)
    e, y = rng.normal(size=n_res) * 0.3, rng.normal(size=n_res)
    f = (lambda th: jnp.tanh(A @ th + d)) if nonlinear else (lambda th: A @ th + d)
    r_of = lambda th, c: f(th) + c * c * e - y                                     # noqa: E731
    th0, c0 = jnp.asarray(rng.normal(size=n_th) * 0.5), 1.1
    r = np.asarray(r_of(th0, c0))
    J = np.asarray(jax.jacfwd(r_of)(th0, c0))
    b = 2 * c0 * e
    G = np.asarray(jax.hessian(lambda th: 0.5 * jnp.sum(r_of(th, c0) ** 2))(th0))
    h = float(b @ b + r @ (2 * e))
    return r, J, b, G, h, c0


@pytest.mark.parametrize("nonlinear", [True, False])
def test_full_profile_matches_dense(nonlinear):
    r, J, b, G, h, c0 = _toy(nonlinear)
    p, g = J.T @ b, J.T @ r
    lam_min = max(0.0, -np.linalg.eigvalsh(G).min())
    lam_grid = lam_min + np.array([1e-3, 1e-1, 1.0, 10.0])
    Q, al, be, pn, _ = BS.lanczos(lambda x: G @ x, p, kmax=G.shape[0])
    rows, _ = BS.full_profile(al, be, pn, Q @ g, h, float(b @ r), c0, lam_grid)
    for lam, row in zip(lam_grid, rows):
        A = G + lam * np.eye(G.shape[0])
        k = h - p @ np.linalg.solve(A, p)
        s = b @ r - p @ np.linalg.solve(A, g)
        assert row is not None
        assert np.isclose(row["k"], k, rtol=1e-8, atol=1e-10)
        assert np.isclose(row["s"], s, rtol=1e-8, atol=1e-10)
        assert np.isclose(row["c_pred"], c0 - s / k, rtol=1e-8)
        if not nonlinear:                       # S = 0: the Gauss-Newton profile, R plus the walls' second-order part
            R = lam * b @ np.linalg.solve(J @ J.T + lam * np.eye(J.shape[0]), b)
            assert np.isclose(row["k"], R + h - b @ b, rtol=1e-8)
    if nonlinear:                               # the toy's S matters: the full profile is not the Gauss-Newton one
        lam = lam_grid[2]
        R = lam * b @ np.linalg.solve(J @ J.T + lam * np.eye(J.shape[0]), b)
        assert abs(rows[2]["k"] - (R + h - b @ b)) > 1e-3 * abs(rows[2]["k"])


def test_full_profile_flags_indefinite():
    r, J, b, G, h, c0 = _toy(True, seed=5)
    ev = np.linalg.eigvalsh(G)
    G = G - (ev.min() + 0.5) * np.eye(G.shape[0])                  # the smallest eigenvalue now -0.5
    Q, al, be, pn, _ = BS.lanczos(lambda x: G @ x, J.T @ b, kmax=G.shape[0])
    rows, th = BS.full_profile(al, be, pn, Q @ (J.T @ r), h, float(b @ r), c0, np.array([0.1, 1.0]))
    assert rows[0] is None and rows[1] is not None
    assert th.min() < 0


def _write_run(root, sub, c, loss):
    import json
    d = os.path.join(root, "results", sub)
    os.makedirs(d, exist_ok=True)
    tr = {"final_loss": {"total": loss}, "lbfgs_trace": [[0, loss * 1.1], [750, loss * 1.02], [1000, loss]]}
    with open(os.path.join(d, f"M_1q{round(100 * c):03d}_seed0.json"), "w") as fh:
        json.dump({"training": tr}, fh)


def _write_lin(root, tag, c, gn, full, pd=True, change=0.001, convex=True):
    import json
    d = os.path.join(root, "results", "bias_cont")
    os.makedirs(d, exist_ok=True)
    row = {"c_pred": gn, "c_pred_envelope": gn + 0.1, "kappa": 300.0, "eta": 0.01}
    frow = ({"positive_definite": True, "convex": convex, "c_pred": full, "kappa": 500.0 if convex else -500.0,
             "eta": 0.012} if pd else {"positive_definite": False})
    with open(os.path.join(d, f"{tag}.json"), "w") as fh:
        json.dump({"c": c, "loss": 30.0, "primary": 0, "lam_rel": [1e-11], "ridge": [row],
                   "full": {"rows": [frow], "primary_change": change, "ritz_min_rel": 1e-12, "S_fraction": 0.1,
                            "p_check": 1e-12}}, fh)


def _write_released(root, sub, rung, c):
    import json
    d = os.path.join(root, "results", sub)
    os.makedirs(d, exist_ok=True)
    rd = {"cells": {"64": {"test": {"learned_sources": {"dipole_debye": [c * BS.PERMANENT_DEBYE, 0.1]}}}}}
    with open(os.path.join(d, f"{rung}_seed0.json"), "w") as fh:
        json.dump({"readings": rd}, fh)


def _write_stacked(root, tag, c_pred):
    import json
    d = os.path.join(root, "results", "bias_stacked")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{tag}_s0.json"), "w") as fh:
        json.dump({"primary": 1, "ridge": [{"c_pred": 9.0}, {"c_pred": c_pred}]}, fh)


@pytest.mark.parametrize("case", ["gn", "released", "full", "neither"])
def test_read_cont_decision(tmp_path, case):
    root = str(tmp_path)
    prof = lambda c, cs, k: 30.0 + 0.5 * k * (c - cs) ** 2                     # noqa: E731
    for c in BS.CONT_C:
        _write_run(root, BS.CONT_1000.get(c, "e4_job15_a"), c, prof(c, 1.15, 200.0))
        _write_run(root, "bias_cont_c1", c, prof(c, 1.10, 220.0) - 1)
        _write_run(root, "bias_cont_c2", c, prof(c, 1.00, 250.0) - 2)
    for c in BS.CONT_W:
        _write_run(root, "bias_cont_w1", c, prof(c, 0.97, 300.0) - 1)
        _write_run(root, "bias_cont_w2", c, prof(c, 0.96, 300.0) - 2)
    _write_run(root, "bias_cont_w2", 1.00, 0.0)                                 # not read: the centre is arm C's
    gn, full = {"gn": (1.02, 1.3), "released": (1.3, 1.3), "full": (1.3, 0.98), "neither": (1.3, 1.3)}[case]
    for tag, c in (("lin_q100_k3000", 1.0), ("lin_q110_k3000", 1.1), ("lin_q100_k1000", 1.0), ("lin_q110_k1000", 1.1)):
        _write_lin(root, tag, c, gn, full)
    for rung, tag, c_pred in (("M_1zr100", "r45_q100", 0.94), ("M_1zr110", "r45_q110", 0.955)):
        _write_stacked(root, tag, c_pred)
        _write_released(root, "bias_cont_f1", rung, 1.0)
        _write_released(root, "bias_cont_f2", rung, 0.97 if case == "released" else 1.06)

    class A:
        pass
    a = A()
    a.root = root
    out = BS.read_cont(a)
    P, V = out["profiles"], out["verdicts"]
    assert np.isclose(P["C1000"]["c_star"], 1.15) and np.isclose(P["C3000"]["c_star"], 1.00)
    assert np.isclose(P["W3000"]["c_star"], 0.96, atol=0.03)                   # the centre from arm C's own parabola
    assert V["B1"]["holds"]
    assert V["B2"]["holds"] == (case == "gn") and V["B3"]["holds"] == (case == "full")
    assert V["BF"]["holds"] == (case == "released")
    assert out["released"]["M_1zr110"]["c_pred"] == 0.955 and out["released"]["M_1zr100"]["c0"] == 1.0
    want = {"gn": "trained profile's minimum", "released": "released scale goes", "full": "reduced form",
            "neither": "option 1"}[case]
    assert want in V["decision"]
    assert np.isclose(V["curvature_3000"]["gn_ratio"][0], 300.0 / 250.0)


def test_read_cont_full_unusable_fails(tmp_path):
    root = str(tmp_path)
    for c in BS.CONT_C:
        for sub in (BS.CONT_1000.get(c, "e4_job15_a"), "bias_cont_c1", "bias_cont_c2"):
            _write_run(root, sub, c, 30.0 + 100.0 * (c - 1.0) ** 2)
    _write_lin(root, "lin_q100_k3000", 1.0, 1.3, 1.0, pd=False)
    _write_lin(root, "lin_q110_k3000", 1.1, 1.3, 1.0, change=0.05)              # unconverged
    _write_lin(root, "lin_q100_k1000", 1.0, 1.3, 1.0, convex=False)             # a maximum, not a minimum
    for rung, tag in (("M_1zr100", "r45_q100"), ("M_1zr110", "r45_q110")):
        _write_stacked(root, tag, 0.94)
        _write_released(root, "bias_cont_f2", rung, 1.10)

    class A:
        pass
    a = A()
    a.root = root
    V = BS.read_cont(a)["verdicts"]
    assert not V["B3"]["holds"] and V["B3"]["usable"] == [False, False]
    assert BS.cont_linear(root, "lin_q100_k1000")["full"]["usable"] is False
    assert "option 1" in V["decision"]
