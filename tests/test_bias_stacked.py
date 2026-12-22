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
