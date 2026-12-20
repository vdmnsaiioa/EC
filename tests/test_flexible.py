"""Flexible water in the harness (sseft/flexible.py; notes/phase-b-flex.md section 6, step 3): the rigid limit, the
charge-flux forces, an isolated molecule (E_0 made intermolecular), invariance, padded batches, the labels, cells and
their supercell; and the VASP check of E1's shape (scripts/flex_monomer.py vasp-inputs, vasp-read) on stand-in files."""
import argparse
import json
import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import jax
import jax.numpy as jnp
import pytest

import sseft  # noqa: F401  (float64)
from sseft import flexible as FX, model as M, monomer as MO, periodic as PB, structure as S, water as W
from sseft.mbpol import random_box
from sseft.units import ang_to_bohr as A2B

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
FIT = os.path.join(REPO, "results", "flex", "fit_revpbe0.json")
SURF = MO.MonomerSurfaces.load(FIT)                 # revPBE0's surfaces: charges that move with the geometry
GAMMA, QH = 0.4267, 0.57765                         # MB-pol's rigid site model (tests/test_periodic.py)


def constant_surface(gamma=GAMMA, qh=QH):
    """revPBE0's E1 with charges fixed at a rigid site model's: q_H1 = q_H2 = qh, q_M = -2 qh at every geometry."""
    f = json.load(open(FIT))
    fit = {k: f[k] for k in ("r0", "theta0", "beta", "range", "energy")}
    fit.update(gamma=gamma, dipole={"degree": 0, "gamma": gamma, "sym": {"powers": [[0, 0, 0]], "coef": [2.0 * qh]},
                                    "anti": {"powers": [[0, 0, 0]], "coef": [0.0]}})
    return MO.MonomerSurfaces(fit)


def frozen(r_cut=3.0, F=8):
    """M_16C2pm_us (tests/test_periodic.py's frozen) with job 20's range-separated response, at a small reach."""
    e0 = {**M.RUNGS["M_1"].e0, "r_cut": A2B(r_cut), "F": F, "n_rbf_readout": 8}
    return M.with_rung(M.RUNGS["M_1"], name="M_16C2pm_us_rs_flex", pin_q=True, msites=True, dispersion=True,
                       pin_alpha=True, band_fields=2, bf_species=True, bf_mutual=-1, e0_field=True, e0_field_whole=True,
                       e0_field_on=A2B(r_cut - 1.0), e0_field_off=A2B(r_cut), e0_field_self_on=A2B(r_cut - 2.0),
                       e0_field_self_off=A2B(r_cut - 1.0), e0_field_cross_species=True, l1=A2B(0.75), bf_l=A2B(0.75),
                       bf_rs=0.0, bf_near_on=A2B(r_cut - 1.0), bf_near_off=A2B(r_cut), e0=e0)


def switched_on(rung, key=0):
    """every channel on (test_periodic.switched_on), E_0 small (energy scale 1e-3 hartree)."""
    p = M.init_params(jax.random.PRNGKey(key), rung, energy_scale=1e-3)
    k = jax.random.split(jax.random.PRNGKey(key + 1), 3)
    last = p["readout"]["theta"][-1]
    p["readout"]["theta"][-1] = {"w": 0.01 * jax.random.normal(k[0], last["w"].shape), "b": last["b"]}
    il = p["readout"]["iso"][-1]
    p["readout"]["iso"][-1] = {"w": jnp.zeros_like(il["w"]), "b": jnp.full_like(il["b"], 0.5)}
    fl = p["field"]["mlp"][-1]
    p["field"]["mlp"][-1] = {"w": 0.05 * jax.random.normal(k[1], fl["w"].shape), "b": fl["b"]}
    p["field_x"] = {"a": jnp.full_like(p["field_x"]["a"], 0.1), "c": jnp.full_like(p["field_x"]["c"], 0.05)}
    return p


def flexed(n, seed, box=6.0, cell=False):
    """n waters (A) at random, each atom moved by 0.04 A (rms per component): O-H and H-O-H off the rigid monomer's."""
    rng = np.random.default_rng(seed)
    pos = random_box(n, np.eye(3) * box, rng, min_oo=2.6, min_any=1.6)
    pos = pos + 0.04 * rng.normal(size=pos.shape)
    return pos if cell else pos - pos.mean(axis=0)


def structure(pos_ang, cell_ang=None, surfaces=SURF):
    st = W.water_structure(pos_ang, pinned_q=False)
    if cell_ang is not None:
        st.cell, st.pbc = A2B(np.asarray(cell_ang, float)), True
    return FX.pin_flexible_site_model([st], surfaces)[0]


def one(st):
    return {k: v[0] for k, v in S.pad_batch([st], n_freq=8).items()}


def in_cell(rung, cell_bohr, b_max=4.0):
    return replace(rung, periodic=True, ewald_n_max=PB.n_max_for(cell_bohr, rung.l1, b_max), ewald_b_max=b_max)


def fd(energy, x, i, c, h=1e-4):
    v = [float(energy(x.at[i, c].add(k * h))) for k in (2, 1, -1, -2)]
    return -(-v[0] + 8 * v[1] - 8 * v[2] + v[3]) / (12 * h)


@pytest.fixture(scope="module")
def model():
    rung = frozen()
    return SimpleNamespace(rung=rung, params=switched_on(rung),
                           flex=jax.jit(lambda p, b: FX.flexible_energy_forces(p, rung, b, SURF)),
                           rigid=jax.jit(lambda p, b: M.energy_forces_single(p, rung, b)))


@pytest.fixture(scope="module")
def cluster():
    pos = flexed(3, seed=0)
    st = structure(pos)
    b = one(st)
    FX.check_batch(b, SURF, frozen())
    assert np.all(SURF.in_range(FX.whole_molecules(st.positions)))
    return SimpleNamespace(pos=pos, st=st, b=b)


# ---------------------------------------------------------------- the rigid limit --------------------------------
def test_rigid_limit(model, cluster):
    """charges constant at a rigid site model's: the flexible path is the rigid model, energy and forces, exactly (the
    charges are the pins bit for bit, their derivatives zero)."""
    st = W.pin_rigid_site_model([W.water_structure(cluster.pos, pinned_q=False)], [0.0, QH, QH, -2 * QH], GAMMA)[0]
    b = one(st)
    const = constant_surface()
    FX.check_batch(b, const)
    q, v = FX.site_charges(const, b, b["positions"])
    assert np.array_equal(np.asarray(q), np.asarray(b["pin_q_site"]))
    assert np.array_equal(np.asarray(v), np.asarray(b["vs_q"]))
    Er, Fr = model.rigid(model.params, b)
    Ef, Ff = jax.jit(lambda p, bb: FX.flexible_energy_forces(p, model.rung, bb, const))(model.params, b)
    assert abs(float(Ef) - float(Er)) <= 1e-14 * abs(float(Er)), (float(Ef), float(Er))
    np.testing.assert_allclose(np.asarray(Ff), np.asarray(Fr), rtol=1e-12, atol=1e-16)
    with pytest.raises(ValueError):
        FX.check_batch(b, SURF)                            # the pins' gamma (MB-pol's) is not revPBE0's surface's


# ---------------------------------------------------------------- the forces -------------------------------------
def test_forces_include_the_charge_flux(model, cluster):
    """-grad E against differences with the charges moving with the geometry; the forces with the charges held at their
    values here differ by the flux term -dE/dq . dq/dx, which is internal to each molecule (no net force or torque:
    the charges depend on r1, r2, theta alone) and is what the differences need."""
    b = cluster.b
    E, F = model.flex(model.params, b)
    Ex, Fx = model.rigid(model.params, FX.flexible_batch(b, SURF))        # the charges pinned at their values here
    assert abs(float(E) - float(Ex)) < 1e-13                                # hartree
    flux = np.asarray(F - Fx)
    assert np.abs(flux).max() > 1e-4, np.abs(flux).max()
    x = np.asarray(b["positions"])
    for m in range(3):
        sl = slice(3 * m, 3 * m + 3)
        np.testing.assert_allclose(flux[sl].sum(0), 0.0, atol=1e-13)
        np.testing.assert_allclose(np.cross(x[sl] - x[3 * m], flux[sl]).sum(0), 0.0, atol=1e-13)
    energy = lambda y: model.flex(model.params, {**b, "positions": y})[0]           # noqa: E731
    err, err_held = [], []
    for i, c in [(0, 0), (1, 1), (2, 2), (4, 0), (5, 2), (8, 1)]:
        f = fd(energy, b["positions"], i, c)
        err.append(abs(f - float(F[i, c])))
        err_held.append(abs(f - float(Fx[i, c])))
        assert err[-1] < 1e-9 + 1e-6 * abs(f), (i, c, f, float(F[i, c]))
    assert max(err_held) > 1e3 * max(err), (err, err_held)


# ---------------------------------------------------------------- separation: E_0 made intermolecular --------------
def test_isolated_molecule_and_e0_intermolecular(model):
    """an isolated flexible molecule: interaction exactly 0 and no force at any geometry, though the model's own energy
    of it (E_0's site energies, its sites' band) changes with the geometry -- each molecule alone is subtracted, so E_0
    is strictly intermolecular; the total is E1 and its forces -grad E1.  Two molecules 1000 bohr apart: the total is
    their two E1."""
    rung, p = model.rung, model.params
    fn = jax.jit(lambda pp, bb: (FX.flexible_energy_forces(pp, rung, bb, SURF),
                                 FX.total_energy(pp, rung, bb, SURF, absolute=True),
                                 jax.value_and_grad(lambda x: M.whole_energy(pp, rung, FX.flexible_batch(bb, SURF, x)))(
                                     bb["positions"])))
    R = W.random_rotation(np.random.default_rng(3))
    whole = []
    for r1, r2, th in ((1.00, 0.93, 98.0), (0.90, 1.08, 117.0)):
        g = MO.place(A2B(r1), A2B(r2), np.radians(th))[0] @ R.T + 2.0
        b = one(structure(g / A2B(1.0)))
        (E, F), Ea, (Ew, Gw) = fn(p, b)
        e1 = float(SURF.energy(jnp.asarray(g)))
        assert abs(float(E)) < 1e-14 and np.abs(np.asarray(F)).max() < 1e-13, (float(E), np.abs(np.asarray(F)).max())
        assert abs(float(Ea) - e1 - SURF.e_ref) < 1e-12
        assert np.abs(np.asarray(Gw)).max() > 1e-2                      # the model's own intramolecular forces ...
        whole.append(float(Ew))
    assert abs(whole[1] - whole[0]) > 1e-3, whole                   # ... and energy: subtracted at every geometry
    # two molecules 1000 bohr apart: the interaction (a dipole-dipole term, 1e-9 hartree) and its forces vanish
    g = MO.place(A2B(np.array([0.99, 0.95])), A2B(np.array([0.94, 1.01])), np.radians([101.0, 109.0]))
    g[1] = g[1] @ R.T + np.array([1000.0, 0.0, 0.0])
    E, F = model.flex(p, one(structure(np.concatenate(g) / A2B(1.0))))
    assert abs(float(E)) < 1e-8 and np.abs(np.asarray(F)).max() < 1e-8, (float(E), np.abs(np.asarray(F)).max())


# ---------------------------------------------------------------- invariance -------------------------------------
def test_rotation_translation_and_swap(model, cluster):
    """the energy is invariant and the forces covariant under a rotation with a translation, and under swapping H1 and
    H2 in a molecule (its charges swap with them, the M-site does not move)."""
    b = cluster.b
    E, F = model.flex(model.params, b)
    R = W.random_rotation(np.random.default_rng(7))
    x = b["positions"]
    xr = (x - x.mean(0)) @ R.T + jnp.asarray([3.0, -1.5, 0.7])
    Er, Fr = model.flex(model.params, {**b, "positions": xr})
    assert abs(float(Er) - float(E)) < 1e-12 * abs(float(E))
    np.testing.assert_allclose(np.asarray(Fr), np.asarray(F) @ R.T, rtol=1e-10, atol=1e-13)
    perm = np.array([0, 1, 2, 3, 5, 4, 6, 8, 7])
    Es, Fs = model.flex(model.params, {**b, "positions": x[perm]})
    q, v = FX.site_charges(SURF, b, x)
    qs, vs = FX.site_charges(SURF, b, x[perm])
    np.testing.assert_allclose(np.asarray(qs), np.asarray(q)[perm], atol=1e-15)
    np.testing.assert_allclose(np.asarray(vs), np.asarray(v), atol=1e-15)
    assert abs(float(Es) - float(E)) < 1e-12 * abs(float(E))
    np.testing.assert_allclose(np.asarray(Fs), np.asarray(F)[perm], rtol=1e-10, atol=1e-13)


# ---------------------------------------------------------------- a padded batch --------------------------------
def test_padded_batch(model, cluster):
    """a cluster and a lone molecule in one padded batch (padding atoms and fragments): the totals and their forces
    are the single structures', nothing NaN."""
    mono = MO.place(A2B(0.97), A2B(0.95), np.radians(103.0))[0]
    sts = [cluster.st, structure(mono / A2B(1.0))]
    batch = S.pad_batch(sts, n_freq=8)
    E, F = jax.jit(lambda p, bb: FX.energy_forces(p, model.rung, bb, SURF, total=True))(model.params, batch)
    assert np.all(np.isfinite(np.asarray(F)))
    Ec, Fc = model.flex(model.params, cluster.b)
    e1c, g1c = jax.value_and_grad(lambda y: jnp.sum(SURF.energy(y.reshape(-1, 3, 3))))(cluster.b["positions"])
    assert abs(float(E[0]) - float(Ec + e1c)) < 1e-12
    np.testing.assert_allclose(np.asarray(F[0]), np.asarray(Fc - g1c), rtol=1e-10, atol=1e-13)
    e1, g1 = jax.value_and_grad(SURF.energy)(jnp.asarray(mono))
    assert abs(float(E[1]) - float(e1)) < 1e-13
    np.testing.assert_allclose(np.asarray(F[1, :3]), -np.asarray(g1), rtol=1e-12, atol=1e-15)
    assert np.all(np.asarray(F[1, 3:]) == 0)


# ---------------------------------------------------------------- labels -----------------------------------------
def test_flexible_labels(model, cluster):
    """the labels take each molecule's E1 off a reference's totals: the model's own totals give back its interaction;
    another code's zero is anchored by its monomer at one geometry; molecules wrapped across a face are made whole; a
    molecule outside the fit's range is refused.  The pins are the surfaces' charges."""
    b, st = cluster.b, cluster.st
    E, _ = model.flex(model.params, b)
    mol = FX.whole_molecules(st.positions)
    e1 = np.asarray(SURF.energy(mol))
    q = np.asarray(SURF.charges(mol))
    np.testing.assert_allclose(st.pinned["q_site"], q[:, :3].reshape(-1), atol=0)
    np.testing.assert_allclose(st.pinned["vsite_q"], q[:, 3], atol=0)
    np.testing.assert_allclose(st.pinned["q"].reshape(-1, 3).sum(1), 0.0, atol=1e-14)
    total = float(E) + e1.sum() + 3 * SURF.e_ref
    np.testing.assert_allclose(FX.flexible_labels([total], [st.positions], SURF), [float(E)], rtol=0, atol=1e-12)
    delta = 0.0123                                                         # another code's zero, per molecule
    g0 = MO.place(A2B(0.99), A2B(0.99), np.radians(100.0))[0]
    lab = FX.flexible_labels([total + 3 * delta], [st.positions], SURF,
                             monomer=(float(SURF.energy(g0)) + SURF.e_ref + delta, g0))
    np.testing.assert_allclose(lab, [float(E)], atol=1e-12)
    L = A2B(6.5)
    wrapped = st.positions.copy()
    wrapped[1] += np.array([L, 0.0, 0.0])
    wrapped[8] -= np.array([0.0, 0.0, L])
    lw = FX.flexible_labels([total, total], [st.positions, wrapped], SURF, cells=[None, np.eye(3) * L])
    np.testing.assert_allclose(lw, [float(E)] * 2, atol=1e-12)
    far = st.positions.copy()
    far[2] = far[0] + 1.6 * A2B(1.0) * (far[2] - far[0]) / np.linalg.norm(far[2] - far[0])
    with pytest.raises(ValueError):
        FX.flexible_labels([total], [far], SURF)
    assert np.isnan(FX.flexible_labels([total], [far], SURF, outside="nan")[0])


# ---------------------------------------------------------------- cells -------------------------------------------
def test_periodic_cell_and_supercell(model):
    """three flexible molecules in a 6.5 A cell (E_0's and the near response's reach 3 A): the rigid model's energy with
    the charges pinned at their values (the fragments alone too); forces against differences; the same charges, E1 and
    energy with a molecule split across a face and with every atom translated and wrapped (read on whole molecules); a
    2x1x1 supercell has twice the interaction and twice the total."""
    La = 6.5
    pos = flexed(3, seed=11, box=La, cell=True)
    st = structure(pos, np.eye(3) * La)
    b = one(st)
    FX.check_batch(b, SURF)
    rc = in_cell(model.rung, A2B(np.diag([2 * La, La, La])))           # n_max for the supercell holds the cell
    fc = jax.jit(lambda p, bb: FX.flexible_energy_forces(p, rc, bb, SURF))
    E, F = fc(model.params, b)
    E1 = float(jnp.sum(FX.monomer_energies(SURF, b)))
    assert np.isfinite(float(E)) and abs(float(E)) > 1e-4
    q, v = FX.site_charges(SURF, b, b["positions"])
    np.testing.assert_allclose(np.asarray(q), st.pinned["q_site"], rtol=0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(v[:3]), st.pinned["vsite_q"], rtol=0, atol=1e-15)
    Er = jax.jit(lambda p, bb: M.energy_single(p, rc, bb)[0])(model.params, FX.flexible_batch(b, SURF))
    assert abs(float(Er) - float(E)) < 1e-13, (float(Er), float(E))       # hartree: a difference of O(1) terms
    energy = lambda y: fc(model.params, {**b, "positions": y})[0]           # noqa: E731
    for i, c in [(0, 2), (4, 0), (8, 1)]:
        f = fd(energy, b["positions"], i, c)
        assert abs(f - float(F[i, c])) < 1e-9 + 1e-6 * abs(f), (i, c, f, float(F[i, c]))
    for moved in (pos + np.where(np.arange(9)[:, None] == 4, np.array([[La, 0.0, 0.0]]), 0.0),
                  (pos + np.array([0.37, -2.1, 5.3])) % La):
        bm = {**b, "positions": jnp.asarray(A2B(moved))}
        Em, _ = fc(model.params, bm)
        assert abs(float(Em) - float(E)) < 1e-11 * abs(float(E)), (float(Em), float(E))
        np.testing.assert_allclose(np.asarray(FX.site_charges(SURF, bm, bm["positions"])[0]), np.asarray(q), atol=1e-14)
        assert abs(float(jnp.sum(FX.monomer_energies(SURF, bm))) - E1) < 1e-13
    sup = np.concatenate([pos, pos + np.array([La, 0.0, 0.0])])
    b2 = one(structure(sup, np.diag([2 * La, La, La])))
    E2 = float(jax.jit(lambda p, bb: FX.interaction_energy(p, rc, bb, SURF)[0])(model.params, b2))
    assert abs(E2 - 2 * float(E)) < 1e-10 * abs(float(E)), (E2, float(E))
    assert abs(float(jnp.sum(FX.monomer_energies(SURF, b2))) - 2 * E1) < 1e-13


# ---------------------------------------------------------------- the VASP check of E1's shape ---------------------
def test_vasp_check_inputs_and_read(tmp_path):
    """flex_monomer.py vasp-inputs on stand-in POTCARs: the fit's minimum and 30 distinct geometries of the fixed set,
    spread over E1, at A1's settings in a 20 A box; vasp-read on stand-in OUTCARs whose energies are the fit's,
    stretched by 1 % and shifted: the slope, the errors relative to the minimum's calculation, a missing calculation."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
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
    names = (out / "calcs.list").read_text().split()
    assert names[0] == "flex_min" and len(names) == 31 and list(rec["calcs"]) == names
    idx = [rec["calcs"][k]["index"] for k in names[1:]]
    assert len(set(idx)) == 30
    e1 = np.array([rec["calcs"][k]["e1_fit_kcal"] for k in names[1:]])
    assert e1.min() < 1.0 and 15.0 < e1.max() < 30.0 and abs(rec["calcs"]["flex_min"]["e1_fit_kcal"]) < 1e-12
    inc = (out / "flex_07" / "INCAR").read_text()
    for tag in ("ENCUT = 1000", "PRECFOCK = Normal", "ALGO = All", "LHFCALC = .TRUE.", "AEXX = 0.25", "GGA = RE",
                "EDIFF = 1E-07", "IDIPOL = 4"):
        assert tag in inc, tag
    pc = (out / "flex_07" / "POSCAR").read_text().splitlines()
    assert pc[2].split()[0] == "20.0000000000" and pc[5].split() == ["O", "H"] and pc[6].split() == ["1", "2"]
    p = np.array([[float(v) for v in l.split()] for l in pc[8:11]])
    q = np.asarray(rec["calcs"]["flex_07"]["positions_bohr"]) / A2B(1.0)
    assert np.allclose(A.internal(p), A.internal(q[A.vasp_order(3)]), atol=1e-9)   # the molecule, turned and boxed
    with pytest.raises(SystemExit):
        F.run_vasp_inputs(argparse.Namespace(potcars=str(pot), geometries=os.path.join(REPO, F.GEOMETRIES), fit=FIT,
                                             out=str(out), force=False))
    # stand-in OUTCARs: VASP's energy = 1.01 x the fit's above the minimum, shifted; one calculation left out
    m = MO.MonomerSurfaces.load(FIT)
    P = {k: np.asarray(v["positions_bohr"]) for k, v in rec["calcs"].items()}
    e_min = float(m.energy(P["flex_min"]))
    for k in names:
        if k == "flex_29":
            continue
        e = (-469.0 + 1.01 * (float(m.energy(P[k])) - e_min) * F.EV_PER_HARTREE)
        (out / k / "OUTCAR").write_text(f"  free  energy   TOTEN  =      {e:.10f} eV\n"
                                        "  aborting loop because EDIFF is reached\n"
                                        "  General timing and accounting informations for this job:\n"
                                        "                  Elapsed time (sec):      612.000\n")
    res = tmp_path / "check.json"
    F.run_vasp_read(argparse.Namespace(root=str(out), fit=None, pyscf=os.path.join(REPO, "results/flex/pyscf.npz"),
                                       out=str(res)))
    r = json.load(open(res))
    assert r["n"] == 29 and r["missing"] == ["flex_29"]
    assert abs(r["slope"] - 1.01) < 1e-6
    x = np.array([t["fit_kcal"] for t in r["table"]])
    assert abs(r["rms_kcal"] - 0.01 * np.sqrt(np.mean(x ** 2))) < 1e-6 and abs(r["max_kcal"] - 0.01 * x.max()) < 1e-6
    assert r["fit_vs_pyscf_rms_kcal"] < 0.01                              # the fit itself there, against PySCF
    assert abs(r["hours"]["mean"] - 0.17) < 1e-12
