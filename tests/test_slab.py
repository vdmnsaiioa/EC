"""v0.0.53: slabs with the dipole correction and a uniform field along the normal (model.Rung.slab_dipole_correction;
periodic.slab_normal, depolarising_field, slab_energy, the slab's rank-one term in the response).  A slab's energy
stops depending on its vacuum gap, where tin-foil's drifts as M_z^2 / V; a polarisable site and a molecule respond to
the field in the vacuum (D) with the slab's depolarisation, the response tied exactly to tin-foil's; forces are the
energy's gradient with the correction and the field on, both solvers; with the mode off nothing changes from v0.0.52;
a slab's energy does not change when it is translated along the normal, its molecules wrapped across the cell's face.

The band edge here is 1.5 A (the frozen model's is 0.75 A), so that the k grids of the long cells stay small."""
import hashlib
import math
import warnings
from dataclasses import replace

import numpy as np
import jax
import jax.numpy as jnp

import sseft  # noqa: F401  (x64)
from sseft import model as M, periodic as PB, structure as S
from sseft.mbpol import random_box
from sseft.units import ang_to_bohr as A2B
from test_periodic import frozen, switched_on, water_structure, one, in_cell

SLAB_A, SLAB_T = 8.0, 4.0              # A: the slab's cell in the plane, the box its molecules were placed in along z
GAPS = (15.0, 30.0, 60.0)              # bohr of vacuum added along z
E_FIELD = jnp.asarray([0.002, -0.001, 0.004])   # a.u. (0.004 a.u. = 0.21 V/A); along z the field in the vacuum
_FN = {}                               # jitted functions, compiled once for the module


def slab_rung(slab=True, **kw):
    """E3's frozen model at r_c = 3 A, every channel on, the band edge (l1, the response's) at 1.5 A."""
    return replace(frozen(r_cut=3.0), l1=A2B(1.5), bf_l=A2B(1.5), slab_dipole_correction=slab, **kw)


def slab_waters():
    """four rigid waters in an 8 x 8 x 4 A box (A), their whole dipole 2.2 e bohr along z."""
    return random_box(4, np.diag([SLAB_A, SLAB_A, SLAB_T]), np.random.default_rng(10), min_oo=2.6, min_any=1.6)


def slab_cell(gap):
    """the slab's cell (A) with `gap` bohr of vacuum added along z (A0's construction)."""
    return np.diag([SLAB_A, SLAB_A, SLAB_T + gap / A2B(1.0)])


def slab_structure(pos, gap, wrap=False):
    """the waters (A) centred in the vacuum along z (A0's), or wrapped into the cell (wrap)."""
    cell = slab_cell(gap)
    p = pos + np.array([0.0, 0.0, 0.5 * gap / A2B(1.0)])
    if wrap:
        p = p - np.floor(p @ np.linalg.inv(cell)) @ cell
    return water_structure(p, cell)


def batch(structures):
    return S.pad_batch(structures, n_freq=8)


def batched_energy(name, rung):
    """energy_single over a batch (energies, aux), jitted once per name."""
    if name not in _FN:
        _FN[name] = jax.jit(jax.vmap(lambda p, bb: M.energy_single(p, rung, bb), in_axes=(None, 0)))
    return _FN[name]


def long_cell_rung(slab=True, **kw):
    """the rung with a k grid for the longest slab cell (the gap of 60 bohr), which holds every shorter one."""
    return in_cell(slab_rung(slab, **kw), A2B(slab_cell(max(GAPS))), 4.0)


def order0(params, rung):
    """the parameters with the pair read-out's orders >= 1 off (its invariants past the first two, E.E and (E.n)^2):
    the response is then the induced dipoles' alone."""
    nr = rung.e0["n_rbf_readout"]
    last = params["readout"]["theta"][-1]
    theta = list(params["readout"]["theta"][:-1]) + [{"w": last["w"].at[:, 2 * nr:].set(0.0),
                                                       "b": last["b"].at[2 * nr:].set(0.0)}]
    return {**params, "readout": {**params["readout"], "theta": theta}}


# ---------------------------------------------------------------- 1. the vacuum gap ------------------------------
def test_slab_energy_converges_with_the_gap():
    """four waters at gaps of 15, 30 and 60 bohr.  With the correction the interaction energy converges: its
    electrostatics and response by 1e-6 hartree at 15 bohr, by 1e-9 at 30 (the images' remaining coupling falls as
    exp(-2 pi g / a)), the dispersion band's own image tail (1 / L_z^4 for a thin slab, 2.4e-5 at 15 bohr) set aside,
    the same in both.  Without it the energy drifts by -(2 pi / V) M_tf M_slab, as 1 / V: exactly, in a linear
    response, with M_tf and M_slab the cell's whole dipole under either condition (-(2 pi / V) M_z^2 at first order);
    the read-out's orders >= 1, which read the permanent sources' depolarising field, add about 1 % here."""
    rung = slab_rung()
    pos = slab_waters()
    b = batch([slab_structure(pos, g) for g in GAPS])
    V = np.abs(np.linalg.det(np.asarray(b["cell"])))
    f_s, f_t = batched_energy("slab", long_cell_rung(True)), batched_energy("tinfoil", long_cell_rung(False))
    for p, full in ((switched_on(rung, key=1), True), (order0(switched_on(rung, key=1), rung), False)):
        E_s, a_s = f_s(p, b)
        E_t, a_t = f_t(p, b)
        E_s, E_t = np.asarray(E_s), np.asarray(E_t)
        Mp = np.asarray(a_s["M_perm"])[:, 2]
        M_slab = np.asarray(a_s["M_cell"])[:, 2]
        M_tf = Mp + np.asarray(a_t["mu_ind"]).sum(1)[:, 2]
        assert np.all(np.abs(Mp) > 2.0) and np.allclose(Mp, Mp[0], rtol=1e-12)   # the whole molecules', any gap
        assert np.all(np.abs(M_slab) < np.abs(M_tf))                             # the slab's depolarisation
        ratio = (E_t - E_s) / (-(2 * math.pi / V) * M_tf * M_slab)
        np.testing.assert_allclose(ratio, 1.0, atol=3e-2 if full else 1e-10)
        if not full:
            continue
        disp = np.asarray(a_s["E_disp"])
        assert np.array_equal(disp, np.asarray(a_t["E_disp"]))
        drift_t = np.abs(E_t - E_t[-1])
        drift_s = np.abs((E_s - disp) - (E_s - disp)[-1])
        assert drift_t[0] > 2e-3 and drift_t[1] > 8e-4, E_t
        assert drift_s[0] < 1e-3 * drift_t[0] and drift_s[1] < 1e-5 * drift_t[1], (E_s - disp, E_t)
        assert drift_s[1] < 1e-2 * drift_s[0]


# ---------------------------------------------------------------- 2. a polarisable site, a molecule -------------
def test_rank_one_term_is_the_slab_energy_of_dipoles():
    """-1/2 mu . T mu with the slab's rank-one term is the tin-foil band energy of the dipoles plus (2 pi / V)(M.n)^2;
    the explicit tensor is the matvec; n is z in an orthorhombic cell."""
    rng = np.random.default_rng(2)
    a, l, N = 11.0, 1.6, 5
    cell = jnp.asarray(np.diag([a, 1.1 * a, 2.3 * a]))
    X = jnp.asarray(rng.uniform(0, a, (N, 3))); mu = jnp.asarray(rng.normal(size=(N, 3)))
    mask = jnp.ones(N, bool)
    n = PB.n_max_for(np.asarray(cell), l, 5.0)
    own_idx = jnp.asarray([[1, 2], [0, 2], [0, 1], [4, 4], [3, 3]])
    own_on = jnp.asarray([[True, True]] * 3 + [[True, False]] * 2)
    np.testing.assert_allclose(np.asarray(PB.slab_normal(cell)), [0.0, 0.0, 1.0], atol=1e-15)
    none_idx, none_on = jnp.zeros((N, 1), int), jnp.zeros((N, 1), bool)
    Tmu = PB.dipole_matvec_pbc(mu, X, mask, none_idx, none_on, cell, l, n, 5.0, slab=True)
    V = float(jnp.linalg.det(cell))
    E_band = float(PB.coulomb_pbc(X, jnp.zeros(N), mask, cell, l, n, 5.0, mu=mu))
    E_slab = E_band + (2 * math.pi / V) * float(jnp.sum(mu[:, 2])) ** 2
    assert abs(-0.5 * float(jnp.sum(mu * Tmu)) - E_slab) < 1e-11 * abs(E_slab)
    assert abs(float(PB.slab_energy(jnp.sum(mu, 0), cell)) - (E_slab - E_band)) < 1e-14
    T = PB.dipole_tensor_pbc(X, mask, own_idx, own_on, cell, l, n, 5.0, slab=True)
    Tmu_x = PB.dipole_matvec_pbc(mu, X, mask, own_idx, own_on, cell, l, n, 5.0, slab=True)
    np.testing.assert_allclose(np.asarray(jnp.einsum("ijab,jb->ia", T, mu)), np.asarray(Tmu_x), rtol=1e-11, atol=1e-13)
    T0 = PB.dipole_tensor_pbc(X, mask, own_idx, own_on, cell, l, n, 5.0)
    nn = np.zeros((3, 3)); nn[2, 2] = 1.0
    np.testing.assert_allclose(np.asarray(T - T0), np.broadcast_to(-(4 * math.pi / V) * nn, (N, N, 3, 3)), atol=1e-15)


def test_polarisable_site_in_a_large_cell():
    """one isotropic site alpha per cubic cell in a uniform field E0 (both solvers): along z, the field in the vacuum
    (D), mu = alpha E0 / (1 + 4 pi alpha / V - 4 pi alpha / 3V), the depolarisation and the Lorentz field of the site's
    images (tin-foil's, test_periodic's Clausius-Mossotti), so that E0 / mu is tin-foil's plus 4 pi / V exactly, and mu
    tends to alpha E0 / (1 + 4 pi alpha / V) as V grows; in the plane (E) the slab is tin-foil's."""
    l, alpha, E0 = 1.4, 25.0, 1e-3
    sizes = (10.0, 20.0, 40.0)
    n = PB.n_max_for(np.eye(3) * max(sizes), l, 6.0)                 # one grid, which holds every cell
    X, C = jnp.asarray([[0.3, 0.3, 0.3]]), alpha * jnp.eye(3)[None]
    one_site = (jnp.ones(1, bool), jnp.zeros((1, 1), int), jnp.zeros((1, 1), bool))
    solve = {(s, sl): jax.jit(lambda E, cell, s=s, sl=sl: PB.mutual_response_pbc(
        C, E, X, *one_site, cell, l, n, 6.0, solver=s, tol=1e-13, slab=sl)[1])
        for s in ("direct", "gmres") for sl in (False, True)}
    dev = []
    for a in sizes:
        V = a ** 3
        x = 4 * math.pi * alpha / V
        for solver in ("direct", "gmres"):
            mu = {}
            for slab in (False, True):
                for ax in (0, 2):
                    m = solve[solver, slab](jnp.zeros((1, 3)).at[0, ax].set(E0), jnp.eye(3) * a)
                    mu[slab, ax] = float(m[0, ax])
                    assert float(jnp.max(jnp.abs(m.at[0, ax].set(0.0)))) < 1e-15
            assert abs(mu[True, 2] / (alpha * E0 / (1 + x - x / 3)) - 1) < 1e-10, (a, solver, mu)
            assert abs((E0 / mu[True, 2] - E0 / mu[False, 2]) / (4 * math.pi / V) - 1) < 1e-9, (a, solver, mu)
            assert abs(mu[True, 0] / mu[False, 0] - 1) < 1e-12
        dev.append(mu[True, 2] / (alpha * E0 / (1 + x)) - 1)                     # the images' Lorentz field
        assert 0 < dev[-1] < 1.01 * x / 3
    assert dev[2] < dev[1] < dev[0]


def test_one_molecule_response_in_a_large_cell():
    """one water in cubic cells of 12 and 18 A: its response to a uniform field, R = -d^2E/dE_ext^2, under the slab's
    boundary condition is tin-foil's with the depolarisation added exactly, R_slab^-1 = R_tf^-1 + (4 pi / V) z z^T (both
    solvers); the point-dipole answer (alpha^-1 - (4 pi / 3V) 1 + (4 pi / V) z z^T)^-1 from the open molecule's alpha
    (its images' Lorentz field and the depolarisation) to 2e-4 of alpha at 12 A, falling as L^-5 (the sites' spread);
    and R_zz tends to the open molecule's alpha_zz, its distance from alpha_zz / (1 + 4 pi alpha_zz / V) the Lorentz
    term's, 4 pi alpha_zz / 3V, falling as 1 / V."""
    m = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399872, 0.92662721, 0.0]])
    rot = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))[0]
    m = m @ rot.T
    rung = slab_rung()
    params = switched_on(rung, key=4)
    open_b = one(water_structure(m))
    alpha = np.asarray(M.energy_single(params, replace(rung, periodic=False), open_b)[1]["C_pol"]).sum(0)
    sizes = (12.0, 18.0)
    b = batch([water_structure(m + L / 2, np.eye(3) * L) for L in sizes])
    z3 = jnp.zeros(3)
    R = {}
    for solver in ("direct", "gmres"):
        for slab in (False, True):
            rc = in_cell(slab_rung(slab, bf_solver=solver, bf_tol=1e-13), A2B(np.eye(3) * max(sizes)), 4.0)
            hess = jax.hessian(lambda e, bb: M.energy_single(params, rc, {**bb, "E_ext": e})[0])
            R[solver, slab] = -np.asarray(jax.jit(jax.vmap(hess, in_axes=(None, 0)))(z3, b))
    zz = np.zeros((3, 3)); zz[2, 2] = 1.0
    point, devs = [], []
    for k, L in enumerate(sizes):
        V = float(A2B(L)) ** 3
        for solver in ("direct", "gmres"):
            Rs, Rt = R[solver, True][k], R[solver, False][k]
            np.testing.assert_allclose(np.linalg.inv(Rs) - np.linalg.inv(Rt), (4 * math.pi / V) * zz, atol=1e-9 / V)
            np.testing.assert_allclose(Rs, R["direct", True][k], rtol=1e-10, atol=1e-12)
        Rs = R["direct", True][k]
        ref = np.linalg.inv(np.linalg.inv(alpha) - (4 * math.pi / (3 * V)) * np.eye(3) + (4 * math.pi / V) * zz)
        point.append(np.abs(Rs - ref).max() / np.abs(alpha).max())
        lorentz = 4 * math.pi * alpha[2, 2] / (3 * V)
        devs.append(Rs[2, 2] / (alpha[2, 2] / (1 + 4 * math.pi * alpha[2, 2] / V)) - 1)
        assert abs(devs[-1] / lorentz - 1) < 0.05, (devs[-1], lorentz)
        assert abs(Rs[2, 2] / alpha[2, 2] - 1) < 3 * 4 * math.pi * np.abs(alpha).max() / V
    assert point[0] < 5e-4 and point[1] < point[0] / 5, point                 # L^-5: 7.6 from 12 to 18 A
    assert 0 < devs[1] < devs[0] / 2.5, devs


# ---------------------------------------------------------------- 3. forces ----------------------------------------
def test_forces_with_the_correction_and_the_field():
    """the slab at a 15 bohr gap in a uniform field: forces against five-point differences of the energy (direct), the
    matrix-free solve's energy and forces the direct one's."""
    b0 = one(slab_structure(slab_waters(), GAPS[0]))
    b0 = {**b0, "E_ext": E_FIELD}
    params = switched_on(slab_rung(), key=2)
    out = {}
    for solver in ("direct", "gmres"):
        rc = in_cell(slab_rung(bf_solver=solver, bf_tol=1e-13), np.asarray(b0["cell"]), 4.0)
        out[solver] = jax.jit(lambda x, rc=rc: M.energy_forces_single(params, rc, {**b0, "positions": x}))
    E, F = out["direct"](b0["positions"])
    Eg, Fg = out["gmres"](b0["positions"])
    assert abs(float(Eg) - float(E)) < 1e-12 * abs(float(E))
    np.testing.assert_allclose(np.asarray(Fg), np.asarray(F), rtol=1e-9, atol=1e-12)
    h = 1e-5
    for i, c in [(0, 2), (4, 0), (8, 2), (10, 1)]:
        v = [float(out["direct"](b0["positions"].at[i, c].add(k * h))[0]) for k in (2, 1, -1, -2)]
        fd = -(-v[0] + 8 * v[1] - 8 * v[2] + v[3]) / (12 * h)
        assert abs(fd - float(F[i, c])) < 1e-6 * abs(fd) + 1e-9, (i, c, fd, float(F[i, c]))


def test_the_field_acts_on_the_whole_cell():
    """in a slab E_ext acts on the permanent sources and the induced dipoles alike: -dE/dE_ext is the cell's whole
    dipole M_cell (aux), every component (the read-out at order 0; its orders >= 1 add a field-independent dipole).  By
    central differences, exact for an energy quadratic in the field."""
    rung = slab_rung()
    params = order0(switched_on(rung, key=1), rung)
    st = slab_structure(slab_waters(), GAPS[0])
    h = 1e-3
    f = batched_energy("slab", long_cell_rung(True))
    out = []
    for sgn in (1.0, -1.0):
        b = batch([st] * 3)
        out.append(f(params, {**b, "E_ext": jnp.asarray(sgn * h * np.eye(3))}))
    dEdE = -(np.asarray(out[0][0]) - np.asarray(out[1][0])) / (2 * h)
    M0 = 0.5 * (np.asarray(out[0][1]["M_cell"][2]) + np.asarray(out[1][1]["M_cell"][2]))
    assert abs(M0[2]) > 1.0
    np.testing.assert_allclose(dEdE, M0, rtol=1e-9, atol=1e-10)


# ---------------------------------------------------------------- 4. the mode off --------------------------------
# v0.0.52 (44e8941) on test_periodic's 8 A cell of four waters in a field, recorded with jax 0.11.2 on CPU: the energy's
# bits, the forces' bytes (sha256) and their norm.  A different XLA build or CPU may round differently even at v0.0.52.
V0052 = {"E": "-0x1.8f2725b7cb400p-9", "F_sha256": "a6bd7cdc6028c3ca884fbfc82cf046715a35d4ef25cb7c301e98e70dc4f8cf16",
         "F_norm": "0x1.8b49f893b6b8bp-7"}


def test_mode_off_is_v0052():
    """with slab_dipole_correction off (the default) a periodic cell's energy and forces are v0.0.52's bit for bit (the
    recording's platform; elsewhere within 1e-12, with a warning)."""
    rung = frozen(r_cut=3.0)
    params = switched_on(rung, key=3)
    L = 8.0
    pos = random_box(4, np.eye(3) * L, np.random.default_rng(5), min_oo=2.6, min_any=1.6)
    b = one(water_structure(pos, np.eye(3) * L))
    b = {**b, "E_ext": jnp.asarray([0.003, -0.002, 0.005])}
    rc = replace(in_cell(rung, np.asarray(b["cell"]), 4.0), bf_solver="direct", bf_tol=1e-13)
    assert rc.slab_dipole_correction is False
    E, F = jax.jit(lambda pp, bb: M.energy_forces_single(pp, rc, bb))(params, b)
    E, F = float(E), np.ascontiguousarray(np.asarray(F), dtype=np.float64)
    E0, Fn0 = float.fromhex(V0052["E"]), float.fromhex(V0052["F_norm"])
    assert abs(E - E0) < 1e-12 * abs(E0) and abs(np.linalg.norm(F) - Fn0) < 1e-10 * Fn0, (E.hex(), E0)
    if E.hex() != V0052["E"] or hashlib.sha256(F.tobytes()).hexdigest() != V0052["F_sha256"]:
        warnings.warn("the mode off matches v0.0.52 to 1e-12 but not bit for bit (another platform or XLA build?)")


# ---------------------------------------------------------------- 5. translation along the normal -----------------
def test_translation_along_the_normal():
    """the slab in a field, translated along z (and in the plane) with its atoms wrapped into the cell, so that it
    straddles the cell's face and molecules are split across it: the energy and the cell's dipole are unchanged (the
    dipole taken with the molecules whole: each neutral molecule's own, wherever it sits)."""
    pos = slab_waters()
    gap = GAPS[0]
    Lz = SLAB_T + gap / A2B(1.0)

    def cut_through(k):
        """the shift along z (A) that brings the cell's face between molecule k's O and its H farthest along z."""
        z = pos[3 * k:3 * k + 3, 2] + 0.5 * gap / A2B(1.0)
        j = 1 + np.argmax(np.abs(z[1:] - z[0]))
        return Lz - 0.5 * (z[0] + z[j])
    shifts = (np.zeros(3), np.array([0.0, 0.0, cut_through(0)]), np.array([1.3, -2.1, cut_through(2) - Lz]))
    sts = [slab_structure(pos + s, gap, wrap=k > 0) for k, s in enumerate(shifts)]
    b = batch(sts)
    b = {**b, "E_ext": jnp.broadcast_to(E_FIELD, (3, 3))}
    # the wrapped copies split molecules 0 and 2 across the z face: a naive sum q z of the wrapped atoms would jump
    for st, k in ((sts[1], 0), (sts[2], 2)):
        assert np.ptp(np.asarray(st.positions)[3 * k:3 * k + 3, 2]) > 0.5 * float(A2B(Lz))
    E, aux = batched_energy("slab", long_cell_rung(True))(switched_on(slab_rung(), key=1), b)
    E, Mc = np.asarray(E), np.asarray(aux["M_cell"])
    np.testing.assert_allclose(E[1:], E[0], rtol=1e-11)
    np.testing.assert_allclose(Mc[1:], np.broadcast_to(Mc[0], (2, 3)), rtol=1e-10, atol=1e-12)


def test_field_on_permanent_gives_each_molecule_mu_cross_E():
    """v0.0.53, field_on_permanent (T5): in a bulk cell the field also acts on the permanent site charges.  Against the
    same rung without it, the energy changes by -E.M_perm, every molecule's net force by zero (neutral) and its torque
    about its centre by mu_perm x E, mu_perm its site-model dipole."""
    from dataclasses import replace as _replace
    import numpy as _np
    import jax as _jax
    import jax.numpy as _jnp
    from sseft import model as _M
    from sseft.mbpol import random_box as _rb
    from test_periodic import frozen as _frozen, switched_on as _on, water_structure as _ws, one as _one, in_cell as _ic
    L = 8.0
    pos = _rb(4, _np.eye(3) * L, _np.random.default_rng(3), min_oo=2.6, min_any=1.6)
    b = _one(_ws(pos, _np.eye(3) * L))
    E_ext = _jnp.array([0.0, 0.0, 2e-3])
    b = {**b, "E_ext": E_ext}
    base = _ic(_frozen(r_cut=3.0), _np.asarray(b["cell"]), 4.0)
    perm = _replace(base, field_on_permanent=True)
    params = _on(base, key=12)
    E0, F0 = _jax.jit(lambda bb: _M.energy_forces_single(params, base, bb))(b)
    E1, F1 = _jax.jit(lambda bb: _M.energy_forces_single(params, perm, bb))(b)
    _, aux = _M.energy_single(params, perm, b)
    _np.testing.assert_allclose(float(E1 - E0), -float(_jnp.dot(E_ext, aux["M_perm"])), rtol=1e-10, atol=1e-14)
    dF = _np.asarray(F1 - F0).reshape(-1, 3, 3)
    P = _np.asarray(b["positions"]).reshape(-1, 3, 3)
    q = _np.asarray(b["pin_q_site"]).reshape(-1, 3)
    w = _np.asarray(b["vs_w"])
    qM = _np.asarray(b["vs_q"])
    for m in range(len(P)):
        _np.testing.assert_allclose(dF[m].sum(0), 0.0, atol=1e-12)
        M_site = w[m, 3 * m:3 * m + 3] @ P[m]
        mu = q[m] @ P[m] + qM[m] * M_site - (q[m].sum() + qM[m]) * P[m][0]
        c = P[m].mean(0)
        tau = _np.cross(P[m] - c, dF[m]).sum(0)
        _np.testing.assert_allclose(tau, _np.cross(mu, _np.asarray(E_ext)), atol=1e-10)
