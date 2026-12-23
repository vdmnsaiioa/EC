"""bias_anchors' pieces on two committed frames with a made-up truth: the metric against bias_stacked's band derivative,
the regressions recovering scales put in by hand, the gauge, and the pair columns' forces."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import bias_anchors as BA  # noqa: E402

FRAMES = os.path.join(REPO, "results", "bias_check_a", "frames_tip4pew_s902.npz")
SITE_Q, SITE_ALPHA, GAMMA = (0.0, 0.57765002, 0.57765002, -1.15530005), (1.31, 0.294, 0.294, 0.0), 0.426706882


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    import e4_water as E
    from sseft import water as W
    d = np.load(FRAMES)
    pos = d["positions"][:2]
    rng = np.random.default_rng(0)
    path = str(tmp_path_factory.mktemp("anchors") / "fake.npz")
    np.savez(path, positions=pos, cell=d["cell"], energy=rng.normal(size=2) * 1e-3 - 1.0,
             forces=rng.normal(size=pos.shape) * 1e-2, time_ps=np.arange(2.0), source=np.full(2, 902),
             site_q=np.array(SITE_Q), site_alpha=np.array(SITE_ALPHA), site_gamma=np.array(GAMMA))
    cfg = E.load_config(os.path.join(REPO, "configs", "e4_job14_r45.yaml"))
    train = W.e4_structures(path, pins=True, K=int(cfg["model"]["K"]), omega0=float(cfg["model"]["omega0"]))
    bands, batch, rung = BA.band_vectors(cfg, train, [None, 4.8], chunk=2, say=lambda *a, **k: None)
    to_vec, kind, frame = BA.metric_fn(batch)
    return dict(cfg=cfg, train=train, bands=bands, batch=batch, rung=rung, to_vec=to_vec, kind=kind, frame=frame,
                path=path)


def test_metric_is_the_loss_metric(setup):
    """the band in this metric is proportional to bias_stacked's b = dr/dc at c = 1, entry by entry."""
    import jax
    import bias_stacked as BS
    from sseft import train as T
    L = BS.load(os.path.join(REPO, "configs", "e4_job14_r45.yaml"), "M_1q100", None, setup["path"])
    sums = T.make_chunked_sums(L["rung"], L["scale"], L["data"], L["w_f"], L["chunk"], "rigid")
    se, ce, sf, cf = (float(x) for x in sums(L["params"]))
    mk = lambda rg: jax.jit(BS.make_residual(rg, L["scale"], L["w_e"], L["w_f"], ce, cf, L["data"], L["chunk"]))  # noqa
    h = 1e-3
    b = (np.asarray(mk(BS.with_scale(L["rung"], 1 + h))(L["params"])) -
         np.asarray(mk(BS.with_scale(L["rung"], 1 - h))(L["params"]))) / (2 * h)
    e = setup["to_vec"](*setup["bands"][None])
    parts = BS.residual_parts(L["data"], L["chunk"])
    # bias_stacked orders by chunk (energies, then components); with one chunk of two frames that is this order
    assert L["chunk"] == 2 and b.shape == e.shape
    ratio = b @ e / (e @ e)
    assert np.allclose(b, ratio * e, rtol=1e-6, atol=1e-9 * np.abs(b).max())
    for name, code in (("energy", 0), ("translation", 1), ("rotation", 2)):
        assert np.array_equal(parts[name], setup["kind"] == code)


def test_regressions_recover_given_scales(setup):
    v, kind, frame = setup["to_vec"], setup["kind"], setup["frame"]
    e, far = v(*setup["bands"][None]), v(*setup["bands"][4.8])
    gauge = (kind == 0).astype(float)
    vec = {"e": e, ("e", 4.8): far, "t": 0.7 * far + 1.44 * (e - far) + 3.0 * gauge}
    r = BA.analyse(vec, kind, frame, edges=(4.8,), cum_edges=(4.8,))
    assert np.allclose(r["c_bands"], [np.sqrt(0.7), 1.2], atol=1e-8)
    c = r["c_cumulative"]["4.8"]
    assert np.isclose(c["far_joint"], np.sqrt(0.7), atol=1e-8) and np.isclose(c["near_joint"], 1.2, atol=1e-8)
    assert 0.0 < r["gauge_fraction"] < 1.0 and r["eta_prime"] == pytest.approx(1.0)
    one = BA.analyse({**vec, "t": 1.21 * e - 5.0 * gauge}, kind, frame, edges=(4.8,), cum_edges=(4.8,))
    assert np.isclose(one["c_total"], 1.1, atol=1e-8) and np.isclose(one["c_forces"], 1.1, atol=1e-8)
    # the far part alone, the rest held at s = 1: exact when the rest is at 1
    alone = BA.analyse({**vec, "t": e + 0.3 * far}, kind, frame, edges=(4.8,), cum_edges=(4.8,))
    assert np.isclose(alone["c_cumulative"]["4.8"]["far_alone"], np.sqrt(1.3), atol=1e-8)
    # a column absorbed leaves nothing of itself, and eta' falls below one
    r2 = BA.analyse(vec, kind, frame, absorb=far[:, None], edges=(4.8,), cum_edges=(4.8,))
    assert r2["eta_prime"] < 1.0 and np.isclose(r2["c_total"], 1.2, atol=1e-6)
    boot = BA.bootstrap(vec, kind, frame, 3, 0, edges=(4.8,), cum_edges=(4.8,))
    assert len(boot) == 3 and np.isfinite(BA.spread(boot, lambda d: d["c_total"]))


def test_pair_columns_forces(setup):
    import jax.numpy as jnp
    batch = {k: v[:1] for k, v in setup["batch"].items()}
    Ek, Fk = BA.pair_columns(batch, 3.0, step=0.5)
    assert Ek.shape == (1, 3 * 5) and Fk.shape == (1, 15, 192, 3)
    assert np.abs(Ek).max() > 0 and np.allclose(Fk.sum(axis=2), 0.0, atol=1e-9)        # pair forces sum to zero
    i, x, h = 7, 1, 1e-4
    p, m = np.array(batch["positions"]), np.array(batch["positions"])
    p[0, i, x] += h; m[0, i, x] -= h
    Ep, _ = BA.pair_columns({**batch, "positions": jnp.asarray(p)}, 3.0, step=0.5)
    Em, _ = BA.pair_columns({**batch, "positions": jnp.asarray(m)}, 3.0, step=0.5)
    assert np.allclose(-(Ep - Em)[0] / (2 * h), Fk[0, :, i, x], rtol=1e-5, atol=1e-8)


def test_three_body_columns_forces(setup):
    import jax.numpy as jnp
    batch = {k: v[:1] for k, v in setup["batch"].items()}
    Ek, Fk = BA.three_body_columns(batch, 3.0, step=0.75)
    A = 2 * 3                                                   # neighbour species x Gaussians at 1.5, 2.25, 3.0 A
    assert Ek.shape == (1, 2 * 2 * A * (A + 1) // 2) and Fk.shape == (1, Ek.shape[1], 192, 3)
    assert np.abs(Ek).max() > 0 and np.allclose(Fk.sum(axis=2), 0.0, atol=1e-8)        # translation invariance
    h = 1e-4
    for i, x in ((7, 1), (30, 2)):
        p, m = np.array(batch["positions"]), np.array(batch["positions"])
        p[0, i, x] += h; m[0, i, x] -= h
        Ep, _ = BA.three_body_columns({**batch, "positions": jnp.asarray(p)}, 3.0, step=0.75)
        Em, _ = BA.three_body_columns({**batch, "positions": jnp.asarray(m)}, 3.0, step=0.75)
        fd = -(Ep - Em)[0] / (2 * h)
        assert np.allclose(fd, Fk[0, :, i, x], rtol=2e-5, atol=1e-7 * np.abs(Fk[0, :, i, x]).max())
