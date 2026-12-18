"""Phase B's training (18 Dec): sseft.train.fit_mixed with flexible water (surfaces=) and a warm start (params_init=),
and scripts/flex_train.py's labels, structures, scores and MACE frames on stand-in files; scripts/flex_data.py's D3."""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp
import pytest

import sseft  # noqa: F401  -- float64
from sseft import flexible as FX, train as T, water as W
from sseft.structure import pad_batch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from test_flexible import SURF, flexed, frozen, in_cell, switched_on, structure   # noqa: E402


def labelled(sts, params, rung, scale=1.0, seed=0):
    """the structures with a model's own flexible energies and forces as labels, perturbed (so the loss is not 0)."""
    rng = np.random.default_rng(seed)
    for st in sts:
        b = {k: v[0] for k, v in pad_batch([st], n_freq=rung.K).items()}
        E, F = FX.flexible_energy_forces(params, rung, b, SURF)
        st.energy = float(E) * scale + 1e-4 * rng.normal()
        st.forces = np.asarray(F)[:st.n_atoms] * scale + 1e-4 * rng.normal(size=(st.n_atoms, 3))
    return sts


def test_fit_mixed_flexible_and_warm_start():
    rung = frozen()
    p0 = switched_on(rung)
    cl = labelled([structure(flexed(3, s)) for s in range(4)], p0, rung, 1.1)
    sums = T.make_loss_sums(rung, 1.0, 1.0, "atomic", SURF)
    b = pad_batch(cl, n_freq=rung.K)
    se, ce_, sf, cf = sums(p0, b)
    E, F = FX.energy_forces(p0, rung, b, SURF)                    # the flexible model's, the flux included
    n = jnp.sum(b["mask"], axis=1)
    assert abs(float(se) - float(jnp.sum(((E - b["energy"]) / n) ** 2))) < 1e-12 * max(1.0, float(se))
    assert abs(float(sf) - float(jnp.sum((F - b["forces"]) ** 2 * b["mask"][:, :, None]))) < 1e-10 * max(1.0, float(sf))
    rigid = T.make_loss_sums(rung, 1.0, 1.0, "atomic")(p0, b)     # the rigid path on the same pins: different forces
    assert abs(float(rigid[2]) - float(sf)) > 1e-8
    params, info = T.fit_mixed([(rung, cl)], steps=2, lr=1e-4, lbfgs_steps=1, surfaces=SURF, params_init=p0,
                               w_energy=1.0, w_force=1.0, scale=1.0, batch_sizes=[2], lbfgs_chunks=[2],
                               force_mode=["atomic"])                      # one mode a group
    o = info["training_options"]
    assert o["flexible"] and o["warm_start"] and np.isfinite(info["history"][-1][1])
    held = jax.tree_util.tree_leaves(params["readout"]), jax.tree_util.tree_leaves(p0["readout"])
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(*held))      # the read-out held
    assert o["objective_end"] <= o["objective_start"]                                    # L-BFGS does not climb
    assert o["force_mode"] == ["atomic"]
    with pytest.raises(ValueError):                                # a tree of another shape is refused
        T.fit_mixed([(rung, cl)], steps=1, surfaces=SURF, params_init={"x": jnp.zeros(1)}, scale=1.0)
    with pytest.raises(ValueError):                                # a mode for every group, no more
        T.fit_mixed([(rung, cl)], steps=1, surfaces=SURF, params_init=p0, scale=1.0, force_mode=["atomic", "rigid"])


def test_loss_sums_flexible_cell():
    rung = frozen()
    p0 = switched_on(rung)
    L = 6.5
    rc = in_cell(rung, W.ang_to_bohr(np.eye(3) * L))
    ce = labelled([structure(flexed(3, 10, box=L, cell=True), np.eye(3) * L)], p0, rc, 1.1)
    b = pad_batch(ce, n_freq=rc.K)
    se, _, sf, _ = T.make_loss_sums(rc, 1.0, 1.0, "atomic", SURF)(p0, b)
    E, F = FX.energy_forces(p0, rc, b, SURF)
    assert abs(float(sf) - float(jnp.sum((F - b["forces"]) ** 2 * b["mask"][:, :, None]))) < 1e-10 * max(1.0, float(sf))
    assert float(se) > 0


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, "scripts", f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def water(r1, r2, th, at=(0.0, 0.0, 0.0)):
    import math
    t = math.radians(th) / 2
    return np.array([[0, 0, 0], [r1 * math.sin(t), 0, r1 * math.cos(t)], [-r2 * math.sin(t), 0, r2 * math.cos(t)]]) \
        + np.asarray(at)


def stand_in_files(tmp_path, rng):
    """clusters.npz, labels_a1.npz, cells.npz, cells/cell_K.npz (VASP-like), the config: two dimers, three cells."""
    FD = load_script("flex_data")
    d = tmp_path / "flex"
    (d / "cells").mkdir(parents=True)
    P = [np.concatenate([water(0.96, 0.97, 104.0), water(0.97, 0.96, 106.0, (2.9 + 0.1 * k, 0.2, 0.1))])
         for k in range(2)]
    np.savez(d / "clusters.npz", positions=np.concatenate(P), offsets=np.array([0, 6, 12]), n=np.array([2, 2]),
             set=np.array(["train", "train"]), kind=np.array(["compact"] * 2), valid=np.array([False, True]),
             source=np.array(["a", "b"]))
    np.savez(d / "labels_a1.npz", index=np.array([0, 1]), offsets=np.array([0, 6, 12]),
             positions_bohr=np.concatenate(P) / FD.BOHR, energy=np.array([-152.9, -152.9]),
             energy_int=np.array([-0.008, -0.007]), forces=rng.normal(size=(12, 3)) * 1e-3,
             forces_int=rng.normal(size=(12, 3)) * 1e-3, dipole=rng.normal(size=(2, 3)),
             alpha=np.full((2, 3, 3), np.nan), set=np.array(["train", "train"]), valid=np.array([False, True]))
    L = 6.5
    cells = [np.concatenate([water(0.96 + 0.01 * j, 0.97, 104.0 + j, (1.0 + 3.1 * j, 1.0 + 1.5 * k, 1.0 + k))
                             for j in range(2)]) for k in range(3)]
    np.savez(d / "cells.npz", positions=np.array(cells), cell=np.eye(3) * L, source=np.array(["x", "y", "z"]),
             valid=np.array([False, False, True]))
    for k, p in enumerate(cells):
        np.savez(d / "cells" / f"cell_{k}.npz", energy_eV=np.array(-2 * 469.5 - 0.4 + 0.01 * k),
                 forces_eV_A=rng.normal(size=(6, 3)) * 0.1, positions=p, cell=np.eye(3) * L, valid=np.array(k == 2),
                 dipole_ion_eA=np.zeros(3), dipole_elc_eA=rng.normal(size=3) * 0.1)
    return d


def config(tmp_path, d):
    return {"out": str(tmp_path / "out"),
            "data": {"labels": str(d / "labels_a1.npz"), "clusters": str(d / "clusters.npz"),
                     "cells_index": str(d / "cells.npz"), "cells_dir": str(d / "cells"), "d3": str(d / "d3.npz"),
                     "d3_variant": "zero", "fit": os.path.join(REPO, "results", "flex", "fit_revpbe0.json"),
                     "vasp_monomer": os.path.join(REPO, "results", "e4_a0", "vasp_hard", "monomer", "OUTCAR"),
                     "mace_dir": str(tmp_path / "mace")}}


def test_d3_labels_structures_frames(tmp_path, monkeypatch):
    pytest.importorskip("dftd3")
    FD, FT = load_script("flex_data"), load_script("flex_train")
    rng = np.random.default_rng(0)
    d = stand_in_files(tmp_path, rng)
    monkeypatch.setattr(FD, "DATA", str(d))
    monkeypatch.setattr(FD, "OUT", str(d))
    FD.run_d3(argparse.Namespace())
    D = np.load(d / "d3.npz")
    assert D["cluster_zero_forces"].shape == (12, 3) and D["cell_zero_forces"].shape == (3, 6, 3)
    assert (D["cluster_zero_energy"] < 0).all() and (D["cell_zero_energy"] < 0).all()
    assert np.abs(D["cluster_zero_forces"].reshape(2, 6, 3).sum(1)).max() < 1e-10       # no net force
    e_far, _ = FD.d3_inter(np.concatenate([water(0.96, 0.96, 104), water(0.96, 0.96, 104, (40.0, 0, 0))]), None, "zero")
    assert abs(e_far) < 1e-8                                                             # each molecule's own taken off
    cfg = config(tmp_path, d)
    monkeypatch.chdir(REPO)                                       # results/e4_a1/pins.json, A1's monomer OUTCAR
    Cl = FT.cluster_labels(cfg)
    assert np.allclose(Cl["energy"], np.array([-0.008, -0.007]) + D["cluster_zero_energy"])
    S = FT.surfaces(cfg)
    X = FT.cell_labels(cfg, S)
    import e4_a1 as A1
    from sseft.flexible import flexible_labels
    from sseft.mbpol import monomer_ang
    E_m = A1.monomer_energy(cfg["data"]["vasp_monomer"]) / FT.EV_PER_HARTREE
    k = 1
    want = flexible_labels([(-2 * 469.5 - 0.4 + 0.01 * k) / FT.EV_PER_HARTREE], [X["positions"][k] / FT.BOHR], S,
                           cells=[X["cell"] / FT.BOHR], monomer=(E_m, monomer_ang() / FT.BOHR))[0]
    assert abs(X["energy"][k] - want - D["cell_zero_energy"][k]) < 1e-12
    from test_flexible import frozen as fz
    K, om = 8, 0.3
    d3pins = json.load(open(os.path.join(REPO, "results", "e4_a1", "pins.json")))["d3"]
    tr = FT.structures(Cl, X, "train", d3pins, K, om, S)
    va = FT.structures(Cl, X, "valid", d3pins, K, om, S)
    assert (len(tr[0]), len(tr[1]), len(va[0]), len(va[1])) == (1, 2, 1, 1)
    st = tr[1][0]
    assert st.pbc and np.allclose(st.cell, W.ang_to_bohr(X["cell"]))
    q = st.pinned["q_site"]
    assert abs(q[1] - q[2]) > 1e-4                                 # the flexible charges: H1 and H2 differ when flexed
    FX.check_batch({k_: v[0] for k_, v in pad_batch([st], n_freq=K).items()}, S, fz())
    monkeypatch.setattr(FT, "cell_labels", lambda cfg_, S_: X)
    fr, dip = FT.mace_frames(cfg, "train")
    assert [t[5]["kind"] for t in fr] == ["cluster", "cell", "cell"]
    p, E, F, mu, cell, tags = fr[0]
    mol = p.reshape(-1, 3, 3) / FT.BOHR
    e1 = float(np.sum(np.asarray(S.energy(mol))))
    assert abs(E - (Cl["energy"][0] + e1) * FT.EV_PER_HARTREE) < 1e-9
    g = np.asarray(jax.grad(lambda x: jnp.sum(S.energy(x)))(jnp.asarray(mol))).reshape(-1, 3)
    assert np.allclose(F, (Cl["forces"][0] - g) * FT.EV_A_PER_HARTREE_BOHR)
    assert cell is None and fr[1][4] is not None


def test_predict_and_score(tmp_path):
    FT = load_script("flex_train")
    rung = frozen()
    p0 = switched_on(rung)
    sts = labelled([structure(flexed(3, s)) for s in range(3)], p0, rung)
    E, F = FT.predict_flexible(p0, rung, sts, SURF, chunk=2)
    for st, e, f in zip(sts, E, F):
        assert abs(e - st.energy) < 5e-4 and np.abs(f - st.forces).max() < 5e-4
    su = {"valid": (sts, []), "rung_open": rung, "rung_cell": None, "S": SURF, "cells": {"cell": None}}
    m = FT.score_sets(p0, su)["clusters"]
    assert m["n"] == 3 and m["energy_rmse_per_mol"] < 0.2 and m["atomic_force_rmse"] < 1.0
