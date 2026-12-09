"""Flexible water's monomer surfaces (sseft/monomer.py; notes/phase-b-flex.md): symmetry, neutrality, covariance,
exact recovery of a truth inside the basis, a smooth truth outside it, gradients, and the harmonic frequencies."""
import math

import numpy as np
import jax
import jax.numpy as jnp
import pytest

import sseft  # noqa: F401  (float64)
from sseft import monomer as M
from sseft.units import BOHR_PER_ANGSTROM


def random_fit(seed, degrees=None, gamma=M.GAMMA_TTM):
    """a fit dict with random coefficients (a truth inside the basis)."""
    degrees = degrees or {"energy": 4, "dipole": 3, "alpha": 2}
    rng = np.random.default_rng(seed)
    c = M.consts_dict()
    part = lambda d: {"powers": M.powers(d), "coef": (0.1 * rng.normal(size=len(M.powers(d)))).tolist()}  # noqa: E731
    fit = {**c, "gamma": gamma, "range": {"r_bohr": [1.4, 2.5], "theta_deg": [85, 130]},
           "energy": {**part(degrees["energy"]), "e_ref": -76.0},
           "dipole": {"sym": part(degrees["dipole"]), "anti": part(degrees["dipole"] - 1)},
           "alpha": {k: part(degrees["alpha"] - (k == "bp")) for k in M.ALPHA_PARTS}}
    fit["dipole"]["sym"]["coef"][0] = 1.2                     # q_H1 + q_H2 about +1.2 e, as water's
    for k, v in (("bb", 9.9), ("pp", 9.6), ("nn", 9.2)):
        fit["alpha"][k]["coef"][0] = v
    return fit


def rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def oriented(n, seed):
    """n monomers in the default range, each rotated at random and shifted."""
    rng = np.random.default_rng(seed)
    pos = M.sample_geometries(n, seed)
    R = np.stack([rotation(rng) for _ in range(n)])
    return np.einsum("nij,naj->nai", R, pos) + rng.normal(size=(n, 1, 3)), R


def test_swap_symmetry_and_neutrality():
    m = M.MonomerSurfaces(random_fit(0))
    pos, _ = oriented(50, 1)
    sw = pos[:, [0, 2, 1]]
    np.testing.assert_allclose(m.energy(sw), m.energy(pos), atol=1e-12)
    q, qs = np.asarray(m.charges(pos)), np.asarray(m.charges(sw))
    np.testing.assert_allclose(qs[:, [0, 2, 1, 3]], q, atol=1e-12)
    np.testing.assert_allclose(q.sum(-1), 0.0, atol=1e-14)
    np.testing.assert_allclose(q[:, 0], 0.0, atol=0)
    np.testing.assert_allclose(m.dipole(sw), m.dipole(pos), atol=1e-12)
    np.testing.assert_allclose(m.alpha(sw), m.alpha(pos), atol=1e-12)
    al = np.asarray(m.alpha(pos))
    np.testing.assert_allclose(al, np.swapaxes(al, -1, -2), atol=1e-12)


def test_rotation_and_translation_covariance():
    m = M.MonomerSurfaces(random_fit(1))
    base = M.sample_geometries(30, 2)
    pos, R = oriented(30, 2)                                   # the same molecules, rotated and shifted
    np.testing.assert_allclose(m.energy(pos), m.energy(base), atol=1e-12)
    np.testing.assert_allclose(m.dipole(pos), np.einsum("nij,nj->ni", R, np.asarray(m.dipole(base))), atol=1e-12)
    np.testing.assert_allclose(m.alpha(pos), np.einsum("nij,njk,nlk->nil", R, np.asarray(m.alpha(base)), R),
                               atol=1e-11)


def test_exact_recovery_inside_the_basis():
    fit = random_fit(2)
    truth = M.MonomerSurfaces(fit)
    pos = M.sample_geometries(400, 3)
    e = np.asarray(truth.energy(pos)) + truth.e_ref
    mu, al = np.asarray(truth.dipole(pos)), np.asarray(truth.alpha(pos))
    got = M.fit_surfaces(pos, e, mu, al, {"energy": 4, "dipole": 3, "alpha": 2}, gamma=fit["gamma"])
    err = M.errors(got, pos, e, mu, al)
    assert err["energy"]["max"] < 1e-10 and err["dipole"]["max"] < 1e-10 and err["alpha"]["max"] < 1e-10
    test = M.sample_geometries(100, 4)                         # and between the data points
    err2 = M.errors(got, test, np.asarray(truth.energy(test)) + truth.e_ref, np.asarray(truth.dipole(test)),
                    np.asarray(truth.alpha(test)))
    assert max(v["max"] for v in err2.values()) < 1e-9


def test_charges_from_dipole_are_exact_for_a_site_model():
    rng = np.random.default_rng(5)
    pos = M.sample_geometries(40, 6)
    q12 = 0.58 + 0.05 * rng.normal(size=(40, 2))
    g = 0.4267
    Mx = M.m_site(pos, g, np)
    mu = q12[:, :1] * pos[:, 1] + q12[:, 1:] * pos[:, 2] - q12.sum(1, keepdims=True) * Mx
    q, res = M.charges_from_dipole(pos, mu, g)
    np.testing.assert_allclose(q, q12, atol=1e-12)
    assert res.max() < 1e-12


class SmoothTruth:
    """a monomer unlike any polynomial: Morse stretches, a cos-harmonic bend with stretch-bend coupling, charges with
    an exponential dependence, and an anisotropic polarisability growing with the bonds."""
    re, De, a = 1.81, 0.20, 1.22
    ce, kb = math.cos(math.radians(104.5)), 0.08
    gamma = 0.43

    def energy(self, pos):
        r1, r2, c, _, _ = M.internal(pos)
        mo = lambda r: self.De * (1 - jnp.exp(-self.a * (r - self.re))) ** 2       # noqa: E731
        return mo(r1) + mo(r2) + self.kb * (c - self.ce) ** 2 * (1 + 0.3 * (r1 + r2 - 2 * self.re)) \
            + 0.01 * (r1 - self.re) * (r2 - self.re)

    def q12(self, pos):
        r1, r2, c, _, _ = M.internal(pos)
        f = lambda r, r_: 0.58 * jnp.exp(0.4 * (r - self.re)) - 0.05 * (r_ - self.re) + 0.03 * (c - self.ce)  # noqa
        return f(r1, r2), f(r2, r1)

    def dipole(self, pos):
        q1, q2 = self.q12(pos)
        Mx = M.m_site(pos, self.gamma)
        pos = jnp.asarray(pos)
        return q1[..., None] * (pos[..., 1, :] - Mx) + q2[..., None] * (pos[..., 2, :] - Mx)

    def alpha(self, pos):
        r1, r2, c, _, _ = M.internal(pos)
        eb, ep, en = M.frame(pos)
        o = lambda u, v: u[..., :, None] * v[..., None, :]                         # noqa: E731
        bb = 9.9 + 2.0 * jnp.tanh(r1 + r2 - 2 * self.re)
        pp = 9.6 + 1.5 * (r1 + r2 - 2 * self.re) + 0.5 * (c - self.ce)
        nn = 9.2 + 0.8 * (r1 + r2 - 2 * self.re)
        bp = 0.7 * jnp.sin(r1 - r2)
        return (bb[..., None, None] * o(eb, eb) + pp[..., None, None] * o(ep, ep) + nn[..., None, None] * o(en, en)
                + bp[..., None, None] * (o(eb, ep) + o(ep, eb)))


def smooth_fit(n=1500, degrees=None):
    t = SmoothTruth()
    pos = M.sample_geometries(n, 7)
    e, mu, al = (np.asarray(f(pos)) for f in (t.energy, t.dipole, t.alpha))
    return t, M.fit_surfaces(pos, e, mu, al, degrees or {"energy": 8, "dipole": 6, "alpha": 5}, gamma=t.gamma)


def test_smooth_truth_outside_the_basis():
    t, fit = smooth_fit()
    test = M.sample_geometries(400, 8)
    err = M.errors(fit, test, np.asarray(t.energy(test)), np.asarray(t.dipole(test)), np.asarray(t.alpha(test)))
    assert err["energy"]["rms"] < 2e-6           # hartree: about 0.001 kcal/mol
    assert err["dipole"]["rms"] < 1e-5           # e bohr
    assert err["alpha"]["rms"] < 5e-4            # bohr^3, of about 10: 5e-5 relative


def test_forces_and_dipole_derivatives_by_autodiff():
    _, fit = smooth_fit(600, {"energy": 6, "dipole": 4, "alpha": 3})
    m = M.MonomerSurfaces(fit)
    x = jnp.asarray(oriented(1, 9)[0][0])
    g = np.asarray(jax.grad(lambda p: m.energy(p))(x))
    dmu = np.asarray(jax.jacfwd(lambda p: m.dipole(p))(x))               # (3, 3 atoms, 3)
    h = 1e-5
    for a in range(3):
        for i in range(3):
            d = np.zeros((3, 3)); d[a, i] = h
            fd = (float(m.energy(x + d)) - float(m.energy(x - d))) / (2 * h)
            assert abs(fd - g[a, i]) < 1e-8
            fdm = (np.asarray(m.dipole(x + d)) - np.asarray(m.dipole(x - d))) / (2 * h)
            np.testing.assert_allclose(fdm, dmu[:, a, i], atol=1e-8)
    np.testing.assert_allclose(g.sum(0), 0.0, atol=1e-12)                 # no net force on an isolated molecule


def test_harmonic_frequencies_follow_the_truth():
    t, fit = smooth_fit()
    w_fit, _ = M.harmonic_frequencies(fit)
    w_true, _ = M.harmonic_frequencies(t)
    np.testing.assert_allclose(w_fit, w_true, atol=0.5)                  # cm^-1


def test_save_load_and_range(tmp_path):
    fit = random_fit(3)
    m = M.MonomerSurfaces(fit)
    p = tmp_path / "fit.json"
    m.save(p)
    m2 = M.MonomerSurfaces.load(p)
    pos = M.sample_geometries(10, 10)
    np.testing.assert_array_equal(np.asarray(m2.energy(pos)), np.asarray(m.energy(pos)))
    far = M.place(np.array([2.0 * BOHR_PER_ANGSTROM]), np.array([1.0 * BOHR_PER_ANGSTROM]), np.radians([104.0]))
    assert m.in_range(pos).all() and not m.in_range(far).any()


def test_fit_script_end_to_end(tmp_path, monkeypatch):
    """scripts/flex_monomer.py fit on a smooth synthetic reference with sites (the MB-pol branch): degrees chosen by
    validation, the fit written and its report's checks."""
    import argparse
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import flex_monomer as F
    t = SmoothTruth()
    pos = M.sample_geometries(800, 11, F.R_RANGE, F.THETA_RANGE, F.CORE, F.CORE_SIGMA)
    q1, q2 = (np.asarray(x) for x in t.q12(pos))
    data = tmp_path / "synthetic.npz"
    np.savez(data, positions=pos, energy=np.asarray(t.energy(pos)) - 76.0, dipole=np.asarray(t.dipole(pos)),
             alpha=np.asarray(t.alpha(pos)), charges=np.stack([0 * q1, q1, q2, -(q1 + q2)], -1),
             gamma=np.full(len(pos), t.gamma), reference="synthetic")
    monkeypatch.chdir(tmp_path)
    F.run_fit(argparse.Namespace(data=str(data), tag="syn", d3=None, gamma=None))
    rep = json.load(open(tmp_path / "results/flex/fit_syn_report.json"))
    assert rep["summary"]["energy_valid_rms_kcal"] < 0.01
    assert rep["summary"]["dipole_valid_rms_debye"] < 1e-3
    assert rep["charges_from_dipole_vs_reference_max_e"] < 1e-10       # the sites' charges, exactly, from the dipole
    assert rep["charges_vs_reference_rms_e"] < 1e-3
    assert rep["dipole_out_of_plane_max"] < 1e-12 and rep["alpha_outside_frame_form_max"] < 1e-10
    m = M.MonomerSurfaces.load(tmp_path / "results/flex/fit_syn.json")
    w_true, _ = M.harmonic_frequencies(t)
    np.testing.assert_allclose(rep["minimum"]["harmonic_cm1"], w_true, atol=2.0)
    assert m.in_range(pos).all()


def test_mbpol_monomer_rehearsal_truth():
    """MB-pol's monomer through MBX (skipped without a build): its M-site sits at a fixed gamma on the bisector at every
    geometry, its induced dipoles vanish for an isolated molecule, and the charges recovered from its dipole are its own
    exactly -- the construction the flexible model's charges use."""
    import os
    import sys
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    root = os.environ.get("MBX_HOME", str(repo / "external" / "mbx" / "build" / "MBX"))
    if not os.path.isfile(os.path.join(root, "lib", "libmbx.so")):
        pytest.skip("no MBX build (sh external/mbx/build.sh, or set MBX_HOME)")
    sys.path.insert(0, str(repo / "scripts"))
    import flex_monomer as F
    from sseft.mbpol import MBPol
    mb = MBPol(root, one_body=True)
    pos = M.sample_geometries(12, 12, F.R_RANGE, F.THETA_RANGE)
    rows = [F.mbpol_monomer(mb, p) for p in pos]
    g = np.array([r["gamma"] for r in rows])
    assert np.ptp(g) < 1e-12 and abs(g[0] - M.GAMMA_TTM) < 1e-8
    assert max(r["m_off_bisector"] for r in rows) < 1e-12
    assert max(np.abs(r["induced"]).max() for r in rows) < 1e-12
    mu = np.array([r["dipole"] for r in rows])
    q, res = M.charges_from_dipole(pos, mu, g[0])
    np.testing.assert_allclose(q, np.array([r["charges"][1:3] for r in rows]), atol=1e-12)
    np.testing.assert_allclose([r["charges"].sum() for r in rows], 0.0, atol=1e-12)
    assert res.max() < 1e-12


def test_pyscf_claims_split_two_jobs(tmp_path):
    """flex_monomer.py's claims: a geometry is claimed once; a second process skips it; a claim older than CLAIM_TTL (a
    stopped job's) is taken over; a finished geometry is released; a file still being written is never read."""
    import os
    import sys
    import time
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import flex_monomer as F
    p = str(tmp_path / "geom_7.npz")
    assert F.claim(p) and not F.claim(p)
    old = time.time() - F.CLAIM_TTL - 10
    os.utime(p + ".claim", (old, old))
    assert F.claim(p) and not F.claim(p)
    F.release(p)
    assert not os.path.exists(p + ".claim") and F.claim(p)
    np.savez(tmp_path / "geom_3.npz", index=3)
    np.savez(tmp_path / "geom_3.tmp123.npz", index=3)
    np.savez(tmp_path / "geom_10.npz", index=10)
    assert [int(r["index"]) for r in F.load_pyscf(str(tmp_path))] == [3, 10]
