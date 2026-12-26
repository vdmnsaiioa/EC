"""scripts/transfer.py (one short-range network on four electrostatics; notes/transfer-registration.md) on small
flexible models and toy labels: the response made of one molecule's polarisability, the electrostatics cut out of a full
model, the labels less it adding up again, the monomers, the two codes' monomers put on one surface, the reading of
made-up arms and the rule."""
import argparse
import json
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp
import pytest

import sseft  # noqa: F401  -- float64
from sseft import flexible as FX, model as M
from sseft.units import ang_to_bohr as A2B

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from test_flexible import SURF, flexed, frozen, in_cell, one, structure, switched_on   # noqa: E402
from test_phaseb_read import self_truth, write_test_sets                                # noqa: E402
import phaseb_read as PR                                                                # noqa: E402
import transfer as TF                                                                   # noqa: E402

BOX = 7.0


def setup():
    rung = frozen()
    return rung, switched_on(rung), {"rung_open": rung}


def ours(side, gamma=None, readout=None):
    rung, p, su = setup()
    return TF.model(side, SURF, p, su, 8, 0.3, lambda cb: in_cell(rung, cb), readout or p["readout"], gamma)


def test_one_molecules_polarisability():
    """whole=True: a lone molecule's polarisability is the surface's, with a zero read-out and with one that is not."""
    rung, p, _ = setup()
    S = FX.with_alpha_geometry(SURF, whole=True)
    x = flexed(1, 3)
    b = one(structure(x))
    want = np.asarray(SURF.alpha(jnp.asarray(A2B(x).reshape(1, 3, 3))))[0]
    for ro in (TF.zero_readout(rung), p["readout"]):
        q = {**p, "readout": ro}
        bb = FX.flexible_batch(b, S, params=q, rung=rung)
        z = jnp.zeros(3)
        a = -jax.hessian(lambda e: M.whole_energy(q, rung, {**bb, "E_ext": e}))(z)
        assert np.abs(np.asarray(a) - want).max() < 1e-8 * np.abs(want).max()
    assert np.trace(want) / 3 * 0.529177 ** 3 == pytest.approx(1.45, abs=0.25)


def test_electrostatics_of_a_full_model():
    """E_0 off: the same far field, polarisability and field forces as the full model's; the rest is short-ranged."""
    rung, p, _ = setup()
    lr = ours("clusters")
    S = lr["S"]
    full = {**lr, "params": p, "rung_open": rung, "in_cell": lambda cb: in_cell(rung, cb)}
    A, B = flexed(2, 1), flexed(2, 2) + np.array([14.0, 1.0, 0.0])
    inter = lambda m: (lambda e: e[2] - e[0] - e[1])(PR.predict_ef(m, m["rung_open"], m["pin"](           # noqa: E731
        [A, B, np.concatenate([A, B])]))[0])
    # dispersion is the short-range network's to learn: take it off the full model for the comparison
    from dataclasses import replace
    nod = {**full, "rung_open": replace(rung, dispersion=False, disp_l=0.0),
           "in_cell": lambda cb: replace(in_cell(rung, cb), dispersion=False, disp_l=0.0)}
    assert abs(inter(lr) - inter(nod)) < 1e-12 and abs(inter(lr)) > 1e-7
    cells = {"positions": flexed(8, 5, box=BOX, cell=True)[None], "cell": np.eye(3) * BOX, "eps": np.array([True])}
    a, b = PR.part_field(lr, cells)["dF"], PR.part_field(full, cells)["dF"]
    assert np.abs(a - b).max() < 1e-12 and np.abs(a).max() > 1e-6
    assert S is not SURF and lr["rung_open"].site_energies is False
    assert TF.rung_mismatch(rung, repr(rung)) == []
    assert TF.rung_mismatch(rung, repr(replace(rung, l1=2 * rung.l1))) == ["l1"]


def test_bulk_side_has_one_fitted_number():
    """the bulk side ignores any trained read-out; its field forces are linear in gamma, which fit_gamma recovers."""
    import flex_born as FB
    rung, p, _ = setup()
    cells = {"positions": np.stack([flexed(8, 5 + k, box=BOX, cell=True) for k in range(2)]), "cell": np.eye(3) * BOX,
             "eps": np.ones(2, bool)}
    dF = {g: PR.part_field(ours("bulk", g and {"gamma": [g], "on_A": 2.0, "off_A": 3.0}), cells)["dF"]
          for g in (None, 1.0, 3.0)}
    assert np.abs(dF[1.0] - dF[None]).max() > 1e-8
    g = FB.fit_gamma(dF[None], [dF[1.0] - dF[None]], dF[3.0], np.arange(2))
    assert abs(float(g[0]) - 3.0) < 1e-8
    # and in the clusters' dipoles: what the flux adds to a cluster's, less its molecules' own
    C = [flexed(3, 80), flexed(2, 81)]
    mu = {g: TF.interaction_dipoles(ours("clusters", g and {"gamma": [g], "on_A": 5.0, "off_A": 6.0}), C)
          for g in (None, 1.0, 3.0)}
    k = mu[1.0] - mu[None]
    assert np.abs(k).max() > 1e-6 and np.allclose(mu[3.0] - mu[None], 3 * k, atol=1e-12)
    m = ours("bulk")
    assert all(np.all(np.asarray(x) == 0) for x in jax.tree_util.tree_leaves(m["params"]["readout"]["theta"][-1]))


def toy_labels():
    rng = np.random.default_rng(0)
    P = [flexed(n, 50 + n) for n in (2, 3, 4, 3)]
    Cl = {"positions": P, "energy": rng.normal(size=4) * 0.01, "forces": [rng.normal(size=p.shape) * 1e-3 for p in P],
          "valid": np.array([False, False, False, True])}
    Q = np.stack([flexed(8, 60 + k, box=BOX, cell=True) for k in range(3)])
    X = {"positions": Q, "energy": rng.normal(size=3) * 0.05, "forces": rng.normal(size=Q.shape) * 1e-3,
         "valid": np.array([False, False, True]), "cell": np.eye(3) * BOX}
    return Cl, X


@pytest.mark.parametrize("side", TF.SIDES)
def test_labels_add_up(side):
    """the labels less the electrostatics, plus the electrostatics, are the totals; the totals less E1 are the
    interaction labels; an isolated molecule has none."""
    Cl, X = toy_labels()
    st = TF.common_totals(Cl, X, SURF)[side]
    mono = TF.monomers(st, SURF, 3, 1)
    assert all(len(m[0]) == 3 and m[3] is None for m in mono)
    e, f = TF.e1_and_forces(SURF, mono[0][0][None] / TF.BOHR)
    assert mono[0][1] == pytest.approx(e, abs=1e-14) and np.allclose(mono[0][2], f, atol=1e-14)
    m = ours(side, {"gamma": [4.0], "on_A": 2.0, "off_A": 3.0} if side == "bulk" else None)
    lr = TF.lr_labels(m, st + mono, chunk=2)
    assert np.all(lr[0][len(st):] == 0) and np.abs(lr[0][:len(st)]).min() > 1e-8
    a, b = TF.frames(st + mono), TF.frames(st + mono, lr)
    kinds = {x[5]["kind"] for x in a}
    assert kinds == {"monomer", "cell" if side == "bulk" else "cluster"}
    for x, y, el, fl in zip(a, b, *lr):
        assert y[1] + el * TF.EV == pytest.approx(x[1], abs=1e-10)
        assert np.allclose(y[2] + fl * TF.EV_A, x[2], atol=1e-12)
    src = X if side == "bulk" else Cl
    mol = PR.whole(st[0][0], st[0][3])
    assert st[0][1] - float(jnp.sum(SURF.energy(mol / TF.BOHR))) == pytest.approx(float(src["energy"][0]), abs=1e-13)


def test_interaction_dipole():
    """an open pair's dipole (the charges' and the induced one, by a field's energy) less its molecules' own."""
    m = ours("clusters")
    p = flexed(2, 90)
    got = TF.interaction_dipoles(m, [p])[0]
    from sseft import flexible as F
    b = one(m["pin"]([p])[0])
    bb = F.flexible_batch(b, m["S"], params=m["params"], rung=m["rung_open"])
    ind = np.asarray(M.whole_induced_dipole(m["params"], m["rung_open"], bb))
    assert np.allclose(got, ind, atol=1e-10) and np.abs(ind).max() > 1e-4         # no flux: the induced dipole alone
    own = TF.molecules_dipole(SURF, p)
    mol = np.asarray(SURF.sites(jnp.asarray(p.reshape(-1, 3, 3) / TF.BOHR)))
    q = np.asarray(SURF.charges(jnp.asarray(p.reshape(-1, 3, 3) / TF.BOHR)))
    assert np.allclose(own, (q[..., None] * mol).sum((0, 1))) and 0.2 < np.linalg.norm(own) < 2.0


def test_interaction_dipole_has_the_flux():
    """with the charge flux on, the whole structure's dipole (every charge at its site and the induced dipoles, nothing
    taken off) less the molecules' own is interaction_dipoles' (26 Dec 2026: the flux's own part was missing, and gamma
    came out 3.5 times too large)."""
    P = [flexed(2, 91), flexed(4, 92)]
    m = ours("clusters", {"gamma": [5.0], "on_A": 5.0, "off_A": 6.0})
    got = TF.interaction_dipoles(m, P)
    for p, g in zip(P, got):
        b = one(m["pin"]([p])[0])
        bb = FX.flexible_batch(b, m["S"], params=m["params"], rung=m["rung_open"])
        n, x = len(p), np.asarray(bb["positions"])
        whole = (np.asarray(bb["pin_q_site"])[:n] @ x[:n] + np.asarray(bb["vs_q"]) @ (np.asarray(bb["vs_w"]) @ x)
                 + np.asarray(M.whole_induced_dipole(m["params"], m["rung_open"], bb)))
        assert np.allclose(g, whole - TF.molecules_dipole(SURF, p), atol=1e-10)
        own = np.asarray(TF.flux_dipole(m["S"], jnp.asarray(p / TF.BOHR)))
        assert np.linalg.norm(own) > 1e-4


def test_common_truth():
    """a cell's truth moves by the two codes' monomer difference, energy and forces, and by nothing else."""
    delta = {"powers": [[1, 0, 0], [2, 0, 0]], "coef": [1e-3, 2e-3]}
    Sc = SURF.with_energy_delta(delta)
    P = np.stack([flexed(8, 70, box=BOX, cell=True)])
    cells = {"positions": P, "cell": np.eye(3) * BOX}
    T = {"cell_E": np.zeros(1), "cell_F": np.zeros((1, 24, 3)), "other": 1}
    N = TF.common_truth(T, cells, SURF, Sc)
    mol = jnp.asarray(PR.whole(P[0], cells["cell"]) / TF.BOHR)
    d = lambda x: jnp.sum(Sc.energy(x) - SURF.energy(x))                          # noqa: E731
    assert abs(float(N["cell_E"][0] + d(mol))) < 1e-14 and abs(float(d(mol))) > 1e-6
    assert np.allclose(N["cell_F"][0], np.asarray(jax.grad(d)(mol)).reshape(-1, 3), atol=1e-13)
    assert np.all(T["cell_E"] == 0) and N["other"] == 1                           # the committed truth is not touched


def arm(E, F, v):
    return {"far": (E, F), "verdicts": v}


def test_outcome():
    P, Q = {"T1": "pass", "T2": "pass", "T5a": "pass", "T5b": "pass"}, {"T1": "fail", "T2": "qual.", "T5a": "pass",
                                                                        "T5b": "fail"}

    def side(E, F, mine=P, theirs=Q):
        return {"mace": arm(1.0, 1.0, Q), "uiu": arm(1.2, 1.0, theirs), "uiun": arm(1.0, 1.1, theirs),
                "ours": arm(E, F, mine)}
    r = TF.outcome({"bulk": side(0.8, 0.85), "clusters": side(1.0, 1.0)})
    assert r["outcome"] == "headline" and r["bulk"]["energies"] == "win" and r["clusters"]["energies"] == "tie"
    assert r["bulk"]["ratio_energy"] == pytest.approx(0.8)                       # each against the better uiu arm
    assert TF.outcome({"bulk": side(0.8, 0.85), "clusters": side(1.0, 1.2)})["outcome"] == "electrostatics only"
    assert TF.outcome({"bulk": side(0.8, 0.95), "clusters": side(1.0, 1.0)})["outcome"] == "electrostatics only"
    assert TF.outcome({"bulk": side(0.8, 0.8, P, P), "clusters": side(0.8, 0.8, P, P)})["outcome"] == "none"
    assert TF.outcome({"bulk": side(0.8, 0.8, Q), "clusters": side(0.8, 0.8, Q)})["outcome"] == "none"
    assert "outcome" not in TF.outcome({"bulk": side(1, 1)})


def test_reading(tmp_path, monkeypatch):
    """a truth made of our electrostatics plus a short-range part that MACE has right: ours reads zero on both sides;
    the other arms' files are read by their own routes; the first reading is not written over."""
    data, out, pout = (str(tmp_path / x) for x in ("data", "transfer", "phaseb"))
    for d in (data, out, pout, os.path.join(out, "mace")):
        os.makedirs(d)
    write_test_sets(data, np.random.default_rng(0))
    monkeypatch.setattr(PR, "DATA", data)
    monkeypatch.setattr(PR, "OUT", pout)
    monkeypatch.setattr(TF, "OUT", out)
    monkeypatch.setattr(PR.load_truth, "__defaults__", (pout,))
    items, cells = PR.test_items(), PR.test_cells()
    m = ours("clusters")
    for side in TF.SIDES:
        PR.predict_parts(m, items, cells, PR.PARTS, os.path.join(out, "lr", side))
    q = PR.ours_quantities(os.path.join(out, "lr", "bulk"))
    self_truth(pout, items, cells, q)
    json.dump({"eps_inf": 1.75}, open(os.path.join(pout, "eps_train.json"), "w"))
    T = PR.load_truth()
    np.savez(os.path.join(out, "truth_cells.npz"), cell_E=T["cell_E"], cell_F=T["cell_F"])
    V, n_al = BOX ** 3, len(q["alpha_index"])

    def write(tag, scale, **extra):                               # the interaction times scale, as totals in eV
        np.savez(os.path.join(out, "mace", f"{tag}_s0_stagetwo.npz"),
                 item_E=(scale * q["item_E"] + T["item_E1"]) * TF.EV,
                 item_F=np.concatenate([scale * f * TF.EV_A for f in q["item_F"]]) - T["item_gE1"] * TF.EV_A,
                 item_offsets=T["item_offsets"], alpha_index=q["alpha_index"], alpha=np.zeros((n_al, 3, 3)),
                 t0_E_AB=np.zeros(2), t0_E_A=np.zeros(2), t0_E_B=np.zeros(2), rot_E=np.zeros(4 * PR.N_ROT),
                 cell_E=(scale * q["cell_E"] + T["cell_E1"]) * TF.EV,
                 cell_F=(scale * q["cell_F"] - T["cell_gE1"]) * TF.EV_A, external_field_sign=np.array(-1), **extra)
    les = dict(les_Z=T["born"] - T["born"].mean(1, keepdims=True), les_alpha_cell=np.zeros((1, 3, 3)),
               cell_volume=np.array(V), les_induced=np.array(True))
    for side in TF.SIDES:
        write(f"{side}_mace", 0.9)
        write(f"{side}_uiu", 0.95, **les)
        write(f"{side}_uiun", 0.95, les_neutral=np.array("molecule"), **les)
        write(f"{side}_ours", 0.0)
    TF.run_gate(argparse.Namespace())
    g = json.load(open(os.path.join(out, "gate.json")))
    assert g["headline_possible"] and all(v == "pass" for s in TF.SIDES for v in g[s]["verdicts"].values())
    TF.run_read(argparse.Namespace(tag=None))
    r = json.load(open(os.path.join(out, "readings.json")))
    for side in TF.SIDES:
        o = r["arms"][side]["ours"]
        assert max(o["far"]) < 1e-9 and all(o["verdicts"][t] == "pass" for t in ("T0", "T1", "T2", "T3a", "T5a", "T5b"))
        assert r["arms"][side]["uiu"]["verdicts"]["T2"] == "qual."
        assert r["arms"][side]["mace"]["far"][1] > r["arms"][side]["uiu"]["far"][1] > 0
        a, b = (r["arms"][side]["uiu"]["mean"][k]["T5b"]["ratio"] for k in ("T5", "T5_no_eps_inf"))
        assert a / b == pytest.approx(np.sqrt(1.75), rel=1e-9)                    # the given eps_inf's whole effect
    assert r["outcome"]["bulk"]["energies"] == "win" and r["outcome"]["bulk"]["electrostatics"] is True
    assert "outcome (section 5)" in open(os.path.join(out, "report.txt")).read()
    with pytest.raises(SystemExit):
        TF.run_read(argparse.Namespace(tag=None))
