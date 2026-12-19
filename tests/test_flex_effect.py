"""scripts/flex_effect.py on a box of rigid molecules: there the surfaces' alpha and dipole are the rigid geometry's,
and the rigid and flexible charges give the same far field, so every ratio is 1 and every error 0."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

pytest.importorskip("jax")


@pytest.fixture(scope="module")
def rigid_box(tmp_path_factory):
    import jax
    jax.config.update("jax_enable_x64", True)
    import flex_data as FD
    from sseft import monomer as MO
    rng = np.random.default_rng(3)
    L = 12.42
    x0 = MO.place(MO.R0, MO.R0, MO.THETA0)[0] * 0.529177210903
    g = (np.arange(4) + 0.5) * L / 4
    mols = []
    for O in np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3):
        mols.append((x0 - x0[0]) @ FD.random_rotation(rng).T + O)
    W = np.stack(mols)[None, None]                                       # (1 frame, 1 bead, 64, 3, 3)
    p = tmp_path_factory.mktemp("md") / "md_n64_s0.npz"
    np.savez(p, beads=W, box=np.array(L), time_ps=np.array([1.0]))
    return str(p)


def test_rigid_box(rigid_box):
    import flex_effect as FE
    from sseft import monomer as MO
    S = MO.MonomerSurfaces.load(os.path.join(REPO, FE.FIT))
    a = FE.geometry_alpha(S, rigid_box)
    assert a["molecules"] == 64
    assert a["alpha_iso_ratio"]["mean"] == pytest.approx(1.0, abs=1e-9)
    assert a["dipole_ratio"]["sd"] < 1e-9
    m = FE.monomer_born(S, n=200)
    assert m["Z_iso_fixed"]["O"] + 2 * m["Z_iso_fixed"]["H"] == pytest.approx(0.0, abs=1e-12)    # neutral
    assert m["Z_iso_flux"]["O"] + 2 * m["Z_iso_flux"]["H"] == pytest.approx(0.0, abs=1e-9)      # acoustic sum
    f = m["field_forces_eV_A"]
    assert 0 < f["intra_rms"] < f["atomic_rms"] and 0 < f["rigid_rms"] < f["atomic_rms"]
    X = MO.place(MO.R0, MO.R0, MO.THETA0)[0] * 0.529177210903
    F = np.random.default_rng(0).normal(size=(3, 3))
    Fi = F - FE.rigid_projection(F, X)                                  # the rest: no net force, no torque
    com = (FE.MASS[:, None] * X).sum(0) / FE.MASS.sum()
    assert np.abs(Fi.sum(0)).max() < 1e-12 and np.abs(np.cross(X - com, Fi).sum(0)).max() < 1e-12
    t = FE.t1_pairs(S, rigid_box, reps=1)
    for g in ("12", "20", "30"):
        r = t["by_gap"][g]
        assert r["rms_rel"]["p50"] < 1e-9 and r["slope"]["p50"] == pytest.approx(1.0, abs=1e-9)
        assert r["rms_kcal"]["p50"] > 0
    ls = FE.liquid_share(n=500)
    assert 0 < ls["rigid_rms_estimate"] < ls["atomic_rms_eV_A"]
    assert ls["atomic_signal_over_noise"] > 3


def test_readout_alpha(rigid_box):
    """the read-out's own alpha against the surface's on a small model (tests/test_flexible.py's): on rigid molecules
    both ratios are 1; the derivatives are numbers."""
    import flex_effect as FE
    from sseft import monomer as MO
    from test_flexible import frozen, switched_on
    rung = frozen()
    S = MO.MonomerSurfaces.load(os.path.join(REPO, FE.FIT))
    r = FE.readout_alpha(switched_on(rung), rung, S, rigid_box, cap=64)
    assert r["molecules"] == 64
    assert abs(r["readout_alpha_iso_ratio"]["mean"] - 1) < 1e-9 and abs(r["surface_alpha_iso_ratio"]["mean"] - 1) < 1e-9
    assert np.isfinite(r["dalpha_OH_dr_OH_bohr2"]["readout"])
    assert abs(r["dalpha_OH_dr_OH_bohr2"]["surface"] - 7.142) < 0.01
