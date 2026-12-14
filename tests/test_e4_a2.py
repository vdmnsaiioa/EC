"""Phase A, A2 (notes/e4-a2-registration.md section 7): scripts/e4_a2.py effect-sizes on synthetic files (tiny fakes in
tmp_path, no cluster data): the 3x rule, each test's signal and noise (T1-T5), the missing inputs reported, the
command end to end; and T5's dry-run helpers kept working."""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import e4_a2 as E                                         # noqa: E402

MONO = np.array([[0.0, 0.0, 0.0], [0.7572, 0.0, 0.5865], [-0.7572, 0.0, 0.5865]])
KCAL, BOHR = E.HARTREE_KCAL, E.BOHR
C6 = np.array([[10.4, 5.4, 5.4], [5.4, 3.1, 3.1], [5.4, 3.1, 3.1]])
C8 = np.array([[210.0, 85.0, 85.0], [85.0, 37.0, 37.0], [85.0, 37.0, 37.0]])
FIT = {"q_O": 0.0, "q_H": 0.55, "q_M": -1.10, "gamma": 0.41}


def _pins(path):
    with open(path, "w") as fh:
        json.dump({"fit": FIT, "d3": {"c6_matrix_au": C6.tolist(), "c8_matrix_au": C8.tolist()}}, fh)
    return str(path)


def _d3_loop(A_, B_, s6=1.0, s8=0.792):
    e = 0.0
    for i, a in enumerate(A_):
        for j, b in enumerate(B_):
            r = np.linalg.norm(a - b) / BOHR
            e -= s6 * C6[i % 3, j % 3] / r ** 6 + s8 * C8[i % 3, j % 3] / r ** 8
    return e


# ------------------------------------------------------------------------------------------------------ the rule
def test_rule_3x_and_locate(tmp_path):
    assert E.rule_3x(3.0, 1.0) == "keep" and E.rule_3x(-3.0, 1.0) == "keep"
    assert E.rule_3x(2.999, 1.0) == "drop"
    assert E.rule_3x(None, 1.0) is None and E.rule_3x(1.0, None) is None and E.rule_3x(1.0, np.nan) is None
    assert E._ratio(6.0, 2.0) == 3.0 and E._ratio(1.0, None) is None
    a, b = tmp_path / "a", tmp_path / "b"
    (a / "x").mkdir(parents=True)
    (b / "x").mkdir(parents=True)
    (b / "x" / "f.txt").write_text("b")
    assert E.locate("x/f.txt", (str(a), str(b))) == os.path.join(str(b), "x/f.txt")
    (a / "x" / "f.txt").write_text("a")
    assert E.locate("x/f.txt", (str(a), str(b))) == os.path.join(str(a), "x/f.txt")      # the first root wins
    assert E.locate("x/none", (str(a), str(b))) is None
    assert E.locate(str(b / "x" / "f.txt"), ()) == str(b / "x" / "f.txt")


# ---------------------------------------------------------------------------------------------------------------- T1
def _pairs(path, inter):
    """sizes 1 and 2, two pairs each, gaps 7, 12, 30 (B shifted along x); inter[n] (P, G) kcal/mol; one 2 + 2 pair not
    labelled at 7 A."""
    gaps = np.array([7.0, 12.0, 30.0])
    arr = {"gaps": gaps}
    for n in (1, 2):
        A_ = np.stack([np.concatenate([MONO + [0, 3.0 * m + p, 0] for m in range(n)]) for p in range(2)])
        width = A_[..., 0].max() - A_[..., 0].min()
        B_ = np.stack([np.stack([A_[p] + [width + g + 2.0, 0.3 * p, 0.1] for g in gaps]) for p in range(2)])
        EA, EB = np.array([-0.001, -0.002]) * n, np.array([-0.0015, -0.0025]) * n
        EAB = EA[:, None] + EB[:, None] + np.asarray(inter[n], float) / KCAL
        if n == 2:
            EAB[1, 0] = np.nan
        arr.update({f"c{n}_A": A_, f"c{n}_B": B_, f"c{n}_E_A": EA, f"c{n}_E_B": EB, f"c{n}_E_AB": EAB})
    np.savez(path, meta=np.array(json.dumps({"sizes": [1, 2], "hash": "t"})), **arr)
    return str(path), arr


def test_d3_pins_pair():
    B_ = MONO @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]) + [8.0, 1.0, -0.5]
    assert abs(E.d3_pins_pair(MONO, B_, C6, C8, 1.0, 0.792) - _d3_loop(MONO, B_)) < 1e-15
    two = np.concatenate([MONO, MONO + [3.0, 0, 0]])
    assert abs(E.d3_pins_pair(two, B_ + [5, 0, 0], C6, C8, 1.0, 0.792) - _d3_loop(two, B_ + [5, 0, 0])) < 1e-15


def test_t1(tmp_path, monkeypatch):
    inter = {1: [[1e-2, 2e-3, 1e-6], [-1e-2, -2e-3, -1e-6]], 2: [[3e-2, 4e-3, 2e-6], [np.nan, -4e-3, -2e-6]]}
    p, arr = _pairs(tmp_path / "pairs.npz", inter)
    pins = _pins(tmp_path / "pins.json")
    monkeypatch.setitem(sys.modules, "dftd3", None)                     # simple-dftd3 absent: auto falls to the pins
    rec = E.t1_effect(p, pins, d3="auto")
    assert rec["d3_backend"] == "pins" and any("env d3" in n for n in rec["notes"])
    scf = np.sqrt(3) * 1e-9 * KCAL
    assert rec["scf_noise_kcal"] == pytest.approx(scf, rel=1e-12)
    rows = {r["gap_A"]: r for r in rec["rows"]}
    assert [r["registered"] for r in rec["rows"]] == [False, True, True]
    for g, gap in enumerate((7.0, 12.0, 30.0)):
        ref, d3 = [], []
        for n in (1, 2):
            for q in range(2):
                v = inter[n][q][g]
                if np.isfinite(v):
                    ref.append(v)
                    d3.append(_d3_loop(arr[f"c{n}_A"][q], arr[f"c{n}_B"][q, g]) * KCAL)
        r = rows[gap]
        assert r["pairs"] == len(ref)
        assert r["signal_rms_kcal"] == pytest.approx(np.sqrt(np.mean(np.square(ref))), rel=1e-9)
        assert r["d3_rms_kcal"] == pytest.approx(np.sqrt(np.mean(np.square(d3))), rel=1e-9)
        noise = np.hypot(scf, r["d3_rms_kcal"])
        assert r["noise_kcal"] == pytest.approx(noise, rel=1e-12)
        assert r["ratio"] == pytest.approx(r["signal_rms_kcal"] / noise, rel=1e-12)
        assert r["band_floor"] == pytest.approx(3 * noise / r["signal_rms_kcal"], rel=1e-12)
        assert r["keep"] == E.rule_3x(r["signal_rms_kcal"], noise)
    assert rows[7.0]["pairs"] == 3 and rows[12.0]["keep"] == "keep" and rows[30.0]["keep"] == "drop"
    assert rec["verdict"] == "partial" and rec["drop_gaps_A"] == [30.0] and rec["worst_gap_A"] == 30.0
    assert rec["ratio"] == pytest.approx(rows[30.0]["ratio"]) and rec["band"] == pytest.approx(rows[30.0]["band_floor"])
    assert rows[12.0]["band_floor"] > 0.10                  # D3's share at 12 A here puts the floor above 10 %
    # everything kept, the floors low: the registered 10 % stands
    inter2 = {1: [[1e-2, 0.2, 1e-2], [-1e-2, -0.2, -1e-2]], 2: [[3e-2, 0.4, 2e-2], [np.nan, -0.4, -2e-2]]}
    p2, _ = _pairs(tmp_path / "pairs2.npz", inter2)
    rec2 = E.t1_effect(p2, pins, d3="pins")
    assert rec2["verdict"] == "keep" and rec2["band"] == 0.10 and rec2["drop_gaps_A"] == []
    # missing inputs: reported, no crash; --d3 lib without the library stops
    assert E.t1_effect(None, pins)["verdict"] == "pending"
    assert E.t1_effect(p, None, d3="pins")["missing"]
    with pytest.raises(SystemExit):
        E.t1_effect(p, pins, d3="lib")


def test_d3_lib_against_pins():
    """in env d3: simple-dftd3's two-body D3(0) of two far monomers equals the pins' C6/C8 sum (damping 1, each atom
    at the isolated monomer's coordination number)."""
    pytest.importorskip("dftd3")
    import e4_a1 as A1
    c6, c8 = A1.d3_monomer_coefficients(MONO)
    B_ = MONO @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]) + [20.0, 2.0, -1.0]
    lib = E.d3_lib_pair(MONO, B_, E.D3_NO_CUTOFF)
    pins = E.d3_pins_pair(MONO, B_, c6, c8, A1.D3_PARAMS["zero"]["s6"], A1.D3_PARAMS["zero"]["s8"])
    assert lib == pytest.approx(pins, rel=1e-5)


# ---------------------------------------------------------------------------------------------------------------- T2
def test_t2(tmp_path):
    labels = tmp_path / "labels"
    (labels / "calibration").mkdir(parents=True)
    (labels / "match").mkdir()
    a0 = 9.65                                                            # au, the monomer's alpha_iso
    np.savez(labels / "match" / "monomer.npz", alpha=np.diag([a0 - 0.3, a0, a0 + 0.3]))
    keys = ["calibration/0", "calibration/1", "calibration/2", "calibration/3"]
    size = {"calibration/0": 2, "calibration/1": 2, "calibration/2": 3, "calibration/3": 3}
    x = {"calibration/0": 0.010, "calibration/1": -0.004, "calibration/2": 0.002, "calibration/3": 0.0}
    alpha = [np.eye(3) * size[k] * a0 * (1 + x[k]) for k in keys]
    alpha[3] = np.full((3, 3), np.nan)                                   # not labelled: left out
    np.savez(labels / "calibration" / "chunk_0000.npz", keys=np.array(keys), energy=np.zeros(4),
             dipole=np.zeros((4, 3)), alpha=np.array(alpha), forces=np.zeros((0, 3)), offsets=np.zeros(5, int),
             grid_response=np.zeros(4, bool), error=np.array(["", "", "", ""]), seconds=np.zeros(4))
    pos = [np.concatenate([MONO + [3.0 * m, 0, 0] for m in range(size[k])]) for k in keys]
    off = np.concatenate([[0], np.cumsum([len(p) for p in pos])])
    d3 = tmp_path / "calibration_d3.npz"
    np.savez(d3, keys=np.array(keys), energy=np.zeros((4, 4)), gradient=np.zeros((off[-1], 4, 3)), offsets=off,
             positions=np.concatenate(pos), variants=np.array(["zero", "zero_atm", "bj", "bj_atm"]))
    rec = E.t2_effect(str(labels), str(d3))
    per = {k: a0 * (1 + x[k]) * BOHR ** 3 for k in keys[:3]}
    sig = np.mean(list(per.values()))
    assert rec["clusters"] == 3 and rec["signal"] == pytest.approx(sig, rel=1e-12)
    assert rec["noise"] == pytest.approx(3e-5 * sig, rel=1e-12) and rec["ratio"] == pytest.approx(1 / 3e-5, rel=1e-9)
    assert rec["verdict"] == "keep" and rec["band"] == 0.05
    rows = {r["size"]: r for r in rec["rows"]}
    assert rows[2]["clusters"] == 2 and rows[3]["clusters"] == 1
    assert rows[2]["alpha_iso_per_mol_A3"] == pytest.approx((per[keys[0]] + per[keys[1]]) / 2, rel=1e-12)
    assert rows[2]["nonadditive_mean"] == pytest.approx(0.003, abs=1e-12)
    assert rec["monomer_alpha_iso_A3"] == pytest.approx(a0 * BOHR ** 3, rel=1e-12)
    assert rec["nonadditive_max_abs"] == pytest.approx(0.010, abs=1e-12)
    assert any("no local field" in n for n in rec["notes"])
    # sizes from job 18's clusters file instead of the D3 file
    cl = tmp_path / "job18.npz"
    np.savez(cl, train_offsets=np.array([0, 6, 12, 21, 30]))
    assert E.cluster_sizes(keys, None, str(cl)) == size
    assert E.t2_effect(None)["verdict"] == "pending"


# --------------------------------------------------------------------------------------------------------------- T3a
def test_t3a(tmp_path):
    d = tmp_path / "eps"
    d.mkdir()
    chis = [0.70, 0.72, 0.74]
    for k, c in enumerate(chis):
        e = np.eye(3) * (1 + c)
        e[0, 1], e[1, 0] = 0.003, 0.003 + 1e-4 * (k + 1)
        with open(d / f"eps_{k}.json", "w") as fh:
            json.dump({"cell": k, "eps_inf": e.tolist(), "eps_iso": 1 + c}, fh)
    with open(d / "eps_7.failed.json", "w") as fh:                          # a failed run: not read
        json.dump({"cell": 7, "why": ["no OUTCAR"]}, fh)
    rec = E.t3a_effect(str(d))
    assert rec["cells"] == 3
    assert rec["signal"] == pytest.approx(0.72) and rec["noise"] == pytest.approx(np.std(chis, ddof=1))
    assert rec["ratio"] == pytest.approx(0.72 / np.std(chis, ddof=1)) and rec["verdict"] == "keep"
    assert rec["tensor_asymmetry_max"] == pytest.approx(3e-4, rel=1e-9)
    assert rec["band"] == pytest.approx(3 * 0.02 / 0.72) and rec["band"] > 0.05        # the spread widens the band
    assert rec["se_10_cells"] == pytest.approx(np.std(chis, ddof=1) / np.sqrt(10))
    (d / "eps_3.json").write_text(json.dumps({"eps_inf": (np.eye(3) * 1.72).tolist(), "eps_iso": 1.72}))
    for k, c in enumerate((0.719, 0.720, 0.721)):
        (d / f"eps_{k}.json").write_text(json.dumps({"eps_inf": (np.eye(3) * (1 + c)).tolist(), "eps_iso": 1 + c}))
    assert E.t3a_effect(str(d))["band"] == 0.05                                       # a tight spread: 5 % stands
    assert E.t3a_effect(None)["missing"] and E.t3a_effect(str(tmp_path / "none"))["verdict"] == "pending"


# --------------------------------------------------------------------------------------------------------------- T3b
def _t3b_tree(root, drift_les=-0.006, drift_ours=0.0005, scatter=0.004, tail=(3.0, 7.0)):
    """MB-pol's frames (30 at 64, 15 + 15 at 128), MACE-LES's energies (seeds 0, 1), its tails, E4's model's json."""
    rng = np.random.default_rng(0)
    data = root / "data" / "e4"
    data.mkdir(parents=True)
    truth = {}
    for n, split, f in ((64, "test", 30), (128, "test", 15), (128, "valid", 15)):
        truth[(n, split)] = rng.normal(-5.0, 0.3, f) * n / KCAL                     # hartree
        np.savez(data / f"{split}_n{n}.npz", energy=truth[(n, split)])
    noise = {s: {k: rng.normal(0, scatter, len(v)) for k, v in truth.items()} for s in (0, 1)}
    err = {}
    for s in (0, 1):
        stem = f"maceles_n64_s{s}"
        d = root / "results" / "e4_baselines" / stem
        d.mkdir(parents=True)
        z, t = {}, {}
        for (n, split), e in truth.items():
            x = noise[s][(n, split)] + (drift_les if n == 128 else 0.0) + 0.001 * s
            err[(s, n, split)] = x
            z[f"{split}_n{n}__energy"] = (e + x * n / KCAL) * E.EV_PER_HARTREE
            t[f"{split}_n{n}__tail"] = np.full(len(e), tail[0] if n == 64 else tail[1])
        np.savez(d / f"{stem}_stagetwo_job16_5.npz", **z)
        (root / "results" / "e4_job16_6").mkdir(parents=True, exist_ok=True)
        np.savez(root / "results" / "e4_job16_6" / f"{stem}_tails.npz", **t)
    j = root / "results" / "e4_job12"
    j.mkdir(parents=True)
    ours = {}
    for s in (0, 1):
        cells = {"64": {"test": {}}, "128": {"test": {}, "valid": {}, "train": {}}}
        for (n, split), e in truth.items():
            x = 0.5 * noise[s][(n, split)] + (drift_ours if n == 128 else 0.0)
            ours[(s, n, split)] = x
            cells[str(n)][split] = {"energy_per_molecule_errors": x.tolist(), "frames": len(x)}
        with open(j / f"M_16C2pm_us_d20_seed{s}.json", "w") as fh:
            json.dump({"rung": "M_16C2pm_us_d20", "seed": s, "readings": {"cells": cells}}, fh)
    with open(j / "M_other_seed0.json", "w") as fh:                                # another rung: not read
        json.dump({"rung": "M_other", "seed": 0}, fh)
    return err, ours


def _drift(err, s, kind=None):
    e64 = err[(s, 64, "test")]
    e128 = np.concatenate([err[(s, 128, "test")], err[(s, 128, "valid")]])
    return e64, e128


def test_t3b(tmp_path):
    err, ours = _t3b_tree(tmp_path)
    rec = E.t3b_effect((str(tmp_path),))
    rows = {r["key"]: r for r in rec["rows"]}
    assert set(rows) == {"maceles", "maceles_tail", "ours"}
    for key, src in (("maceles", err), ("ours", ours)):
        d, se = [], []
        for s in (0, 1):
            e64, e128 = _drift(src, s)
            d.append(e128.mean() - e64.mean())
            se.append(np.sqrt(np.var(e64, ddof=1) / 30 + np.var(e128, ddof=1) / 30))
        assert rows[key]["drift"] == pytest.approx(np.mean(d), abs=1e-12)
        assert rows[key]["se_phase_a"] == pytest.approx(np.mean(se), rel=1e-9)
        assert rows[key]["frames"] == {"64": 30, "128": 30} and rows[key]["seeds"] == [0, 1]
    shift = (7.0 / 128 - 3.0 / 64) * E.EV_KCAL                                        # the tail's own drift
    assert rows["maceles_tail"]["drift"] == pytest.approx(rows["maceles"]["drift"] + shift, abs=1e-12)
    noise = max(r["se_phase_a"] for r in rows.values())
    assert rec["signal"] == pytest.approx(abs(rows["maceles"]["drift"])) and rec["noise"] == pytest.approx(noise)
    assert rec["band"] == pytest.approx(max(0.01, 3 * noise))
    assert rec["verdict"] == E.rule_3x(rec["signal"], noise) == "keep"
    assert rec["signal_over_band"] == pytest.approx(rec["signal"] / rec["band"])
    assert any("mace_n64_s0" in m for m in rec["missing"]) and any("e4_job11" in m for m in rec["missing"])
    # a drift below 3 se: dropped; below the band: said so
    drift_stats = E.drift_stats(np.array([0.0, 0.01, -0.01]), np.array([0.001, 0.011, -0.009]))
    assert drift_stats["drift"] == pytest.approx(0.001)
    assert drift_stats["se_phase_a"] == pytest.approx(0.01 * np.sqrt(2 / 30))
    assert drift_stats["se_here"] == pytest.approx(0.01 * np.sqrt(2 / 3))


def test_t3b_small_drift_and_nothing(tmp_path):
    _t3b_tree(tmp_path, drift_les=-0.001, scatter=0.02)
    rec = E.t3b_effect((str(tmp_path),))
    assert rec["verdict"] == "drop" and rec["band"] > 0.01
    assert any("cannot see" in n for n in rec["notes"])
    none = E.t3b_effect((str(tmp_path / "empty"),))
    assert none["verdict"] == "pending" and none["signal"] is None and none["band"] is None
    assert any("test_n64.npz" in m for m in none["missing"])


# --------------------------------------------------------------------------------------------------------------- T4a
def test_site_dipoles_and_yeh_berkowitz():
    L = 10.0
    cell = np.eye(3) * L
    q_H, q_M, g = FIT["q_H"], FIT["q_M"], FIT["gamma"]
    m1 = MONO + [2.0, 2.0, 2.0]
    m2 = MONO @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]]) + [5.0, 5.0, 9.7]    # its H past z = L
    P = np.concatenate([m1, m2])[None]
    wrapped = P.copy()
    wrapped[0, 4:6, 2] -= L * (wrapped[0, 4:6, 2] >= L)                             # H wrapped into the cell
    exp = sum(q_H * (m[1] + m[2]) + q_M * (m[0] + g / 2 * (m[1] + m[2] - 2 * m[0])) for m in (m1, m2))
    np.testing.assert_allclose(E.site_dipoles(wrapped, cell, q_H, q_M, g)[0], exp, atol=1e-12)
    np.testing.assert_allclose(E.site_dipoles(P + [0, 0, L], cell, q_H, q_M, g)[0], exp, atol=1e-12)   # O moved
    with pytest.raises(ValueError):
        E.site_dipoles(P, cell, 0.5, -0.9, g)
    ev = 2 * np.pi * 14.399645 * 3.0 ** 2 / (100.0 * 30.0) * E.EV_KCAL              # eV, M in e A, V in A^3
    assert E.yeh_berkowitz_kcal(3.0, 100.0, 30.0) == pytest.approx(ev, rel=1e-6)


def test_t4a(tmp_path):
    L = 12.0
    rng = np.random.default_rng(3)
    P = np.stack([np.concatenate([MONO @ np.linalg.qr(rng.normal(size=(3, 3)))[0].T + rng.uniform(1, 11, 3)
                                  for _ in range(4)]) for _ in range(3)])
    path = tmp_path / "test_n64.npz"
    np.savez(path, positions=P, cell=np.eye(3) * L)                                   # positions only: no label there
    pins = _pins(tmp_path / "pins.json")
    rec = E.t4a_effect(str(path), pins, t4a=(0, 1))
    M = E.site_dipoles(P, np.eye(3) * L, FIT["q_H"], FIT["q_M"], FIT["gamma"])[:, 2]
    yb = lambda m, gap: E.yeh_berkowitz_kcal(m, L * L, L + gap) / 4                 # noqa: E731
    assert len(rec["rows"]) == 3 and [r["t4a"] for r in rec["rows"]] == [True, True, False]
    for f, r in enumerate(rec["rows"]):
        assert r["Mz_eA"] == pytest.approx(M[f])
        assert r["d_9_24"] == pytest.approx(yb(M[f], 9) - yb(M[f], 24), rel=1e-12)
        assert r["d_24_15"] < 0 < r["d_9_15"]
    sig = min(min(abs(r["d_9_15"]), abs(r["d_24_15"])) for r in rec["rows"][:2])
    assert rec["signal"] == pytest.approx(sig) and rec["band"] == pytest.approx(max(0.01, 0.2 * sig))
    assert rec["verdict"] == "pending" and rec["noise"] is None and rec["ratio"] is None
    assert rec["largest_Mz_frames"] == sorted(range(3), key=lambda f: -abs(M[f]))[:2]
    small = tmp_path / "small.npz"                                                   # a small dipole: band not below it
    np.savez(small, positions=np.stack([np.concatenate([MONO + [3, 3, 3], -MONO + [8, 8, 8]])] * 2),
             cell=np.eye(3) * L)
    r2 = E.t4a_effect(str(small), pins, t4a=(0,))
    assert r2["band"] == 0.01 and any("inside it" in n for n in r2["notes"])
    assert E.t4a_effect(None, pins)["missing"] and E.t4a_effect(str(path), pins, t4a=(5,))["missing"]


# --------------------------------------------------------------------------------------------------------- T4b, T5
def test_t4b_t5(tmp_path):
    r = E.t4b_effect(None)
    assert r["signal"] == 0.375 and r["noise"] == 1e-3 and r["ratio"] == pytest.approx(375) and r["verdict"] == "keep"
    assert r["band"] == 0.10
    a0 = tmp_path / "read.json"
    a0.write_text(json.dumps({"slab": {}, "a0c": {"slab": {"dmu_z_eA": 0.4}}}))
    assert E.t4b_effect(str(a0))["signal"] == 0.4
    t = E.t5_effect(None)
    assert t["verdict"] == "pending" and t["missing"]
    rp = tmp_path / "t5.json"
    rp.write_text(json.dumps({"converged": True, "chi_check": True, "torque_rms_eV": 0.05,
                              "noise_torque_rms_eV": 0.01, "torque_signal_over_noise": 5.0}))
    assert E.t5_effect(str(rp))["verdict"] == "keep"
    rp.write_text(json.dumps({"converged": True, "chi_check": True, "torque_rms_eV": 0.02,
                              "noise_torque_rms_eV": 0.01, "torque_signal_over_noise": 2.0}))
    assert E.t5_effect(str(rp))["verdict"] == "drop"
    rp.write_text(json.dumps({"converged": True, "chi_check": False, "torque_signal_over_noise": 9.0,
                              "torque_rms_eV": 0.09, "noise_torque_rms_eV": 0.01}))
    assert E.t5_effect(str(rp))["verdict"] == "drop"


# ------------------------------------------------------------------------------------------------------ end to end
def test_effect_sizes_command(tmp_path, monkeypatch, capsys):
    root = tmp_path / "clone"
    a1 = root / "results" / "e4_a1"
    (a1 / "eps").mkdir(parents=True)
    _pins(a1 / "pins.json")
    for k, c in enumerate((0.71, 0.72)):
        (a1 / "eps" / f"eps_{k}.json").write_text(json.dumps({"eps_inf": (np.eye(3) * (1 + c)).tolist(),
                                                              "eps_iso": 1 + c}))
    _t3b_tree(root)
    t64 = root / "data" / "e4" / "test_n64.npz"                                      # MB-pol's energies and positions
    d = dict(np.load(t64))
    d.update(positions=np.stack([np.concatenate([MONO + [1.0 + 3 * m, 2.0, 2.0 + m] for m in range(4)])] * 30),
             cell=np.eye(3) * 12.0)
    np.savez(t64, **d)
    other = tmp_path / "other"                                                       # the second root holds the pairs
    (other / "data" / "e4").mkdir(parents=True)
    _pairs(other / "data" / "e4" / "job17_wb97mv.npz", {1: [[1e-2, 2e-3, 1e-3]] * 2, 2: [[3e-2, 4e-3, 2e-3]] * 2})
    monkeypatch.chdir(root)
    monkeypatch.setitem(sys.modules, "dftd3", None)
    out = root / "results" / "e4_a2" / "effect_sizes.json"
    monkeypatch.setattr(sys, "argv", ["e4_a2.py", "effect-sizes", "--roots", str(root), str(other), "--out", str(out)])
    E.main()
    text = capsys.readouterr().out
    rep = json.load(open(out))
    assert set(rep["tests"]) == {"T1", "T2", "T3a", "T3b", "T4a", "T4b", "T5"}
    T = rep["tests"]
    assert T["T1"]["verdict"] == "keep" and T["T1"]["d3_backend"] == "pins"
    assert T["T3a"]["verdict"] == "keep" and T["T3b"]["verdict"] == "keep" and T["T4b"]["verdict"] == "keep"
    assert T["T2"]["verdict"] == "pending" and T["T4a"]["verdict"] == "pending" and T["T5"]["verdict"] == "pending"
    assert len(T["T4a"]["rows"]) == 8 and T["T4a"]["band"] >= 0.01 and not T["T4a"]["missing"]
    assert any("labels" in m for m in T["T2"]["missing"])
    assert len(T["T3b"]["missing"]) == len(set(T["T3b"]["missing"]))
    for k in ("T1", "T2", "T3a", "T3b", "T4a", "T4b", "T5", "T0", "T7", "T8", "MISSING", "written"):
        assert k in text
    assert "3x rule" in text
    json.dumps(rep, allow_nan=False)                                                  # strict json: no NaN or inf


# ------------------------------------------------------------------------------------------- T5's dry-run helpers
def test_t5_helpers_still_work():
    P = np.concatenate([MONO, MONO + [3.0, 0, 0]])
    F = np.zeros_like(P)
    F[1] = [0.0, 0.0, 1.0]
    net, tau = E.molecule_terms(F, P)
    m = np.array([15.999, 1.008, 1.008])
    com = (m[:, None] * MONO).sum(0) / m.sum()
    np.testing.assert_allclose(net[0], [0, 0, 1.0])
    np.testing.assert_allclose(tau[0], np.cross(MONO[1] - com, [0, 0, 1.0]), atol=1e-14)
    np.testing.assert_allclose(net[1], 0)
    np.testing.assert_allclose(tau[1], 0)
    cell = np.eye(3) * 12.0
    np.testing.assert_allclose(E.branch_change([12.1, -11.95, 0.2], cell), [0.1, 0.05, 0.2], atol=1e-12)
    assert "EFIELD_PEAD" in E.dry_incar(0.03)
    assert "LPEAD_RELAX = .TRUE." in E.dry_incar(0.03)
    t = E.dry_incar(0.03)
    for tag in ("ALGO = All", "NSW = 1", "IBRION = 1", "ISIF = 0"):                    # 6.5.1 prints no forces under Normal
        assert tag in t
    assert "ALGO = Normal" not in t
