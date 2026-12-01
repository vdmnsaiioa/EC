"""E4 job 17R (notes/e4-job17r-preregistration.md): the structures and the readings K17R.0-K17R.4
(scripts/e4_job17r.py).  NumPy only: the models and the reference run elsewhere."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

import e4_job17 as J17                                    # noqa: E402
import e4_job17r as R                                     # noqa: E402


def test_structures():
    """every pair at its gap exactly; each system its own random stream; rotations proper."""
    S = R.systems(pairs_path="no such file")
    assert set(S) == {f"{a}-{b}" for a, b in R.CONTROLS + R.HETERO} | set(R.IONS)
    assert R.check_frames(S) < 1e-9
    for n, s in S.items():
        if s["kind"] == "ion":
            assert np.allclose(np.linalg.norm(s["positions"][:, 1] - s["positions"][:, 0], axis=1), s["R"])
            assert s["R"][0] == R.IONS[n] and s["R"][-1] == 1000.0
            continue
        assert s["A"].shape == (R.ORIENTATIONS, len(s["symbols_A"]), 3)
        assert s["B"].shape == (R.ORIENTATIONS, len(R.GAPS), len(s["symbols_B"]), 3)
        for k in range(R.ORIENTATIONS):            # B moves rigidly along u: the same shape at every gap
            d = s["B"][k] - s["B"][k, :1]
            assert np.allclose(d, d[:, :1])
            assert np.allclose(np.cross(d[:, 0], s["u"][k]), 0, atol=1e-9)
    name, again = R.pair_system("H2O", "NH3")
    assert np.array_equal(again["B"], S[name]["B"])
    _, other = R.pair_system("H2O", "CH3OH")
    assert not np.allclose(other["u"], S[name]["u"])
    rng = np.random.default_rng(0)
    for _ in range(5):
        M = R.rotation(rng)
        assert np.allclose(M @ M.T, np.eye(3)) and np.isclose(np.linalg.det(M), 1.0)
    sym, P = R.rotated("CH3COCH3", 8)
    D = lambda p: np.sort(np.linalg.norm(p[:, None] - p[None], axis=-1).ravel())
    assert len(sym) == 10 and all(np.allclose(D(P[k]), D(P[0])) for k in range(8))


def test_clusters(tmp_path):
    """job 17's clusters with one molecule: the first four A's of each size, the molecule placed at each gap."""
    rng = np.random.default_rng(1)
    gaps = np.array([7.0, 10.0])
    meta = {"sizes": [8, 16], "hash": "t"}
    arr = {"meta": np.array(json.dumps(meta)), "gaps": gaps}
    for n in (8, 16):
        A = rng.normal(scale=4.0, size=(5, 3 * n, 3))
        arr.update({f"c{n}_A": A, f"c{n}_B": np.repeat(A[:, None], 2, 1), f"c{n}_R": np.zeros((5, 2)),
                    f"c{n}_u": np.tile([1.0, 0, 0], (5, 1)), f"c{n}_src": np.zeros((5, 4)), f"c{n}_E_A": np.zeros(5),
                    f"c{n}_E_B": np.zeros(5), f"c{n}_E_AB": np.zeros((5, 2)),
                    **{f"c{n}_int_{t}": np.zeros((5, 2)) for t in J17.TERMS}})
    path = str(tmp_path / "pairs.npz")
    np.savez(path, **arr)
    C = R.cluster_systems(path)
    assert set(C) == {f"W{n}+{m}" for n in (8, 16) for m in R.CLUSTER_PARTNERS}
    assert np.array_equal(C["W16+CH3COCH3"]["A"], arr["c16_A"][:4])
    assert R.check_frames(C) < 1e-9


def _model_npz(path, plateau, q_metal, spread):
    """a stand-in model's output: controls separable, hetero pairs keeping `plateau`, ions with `q_metal`."""
    out = {"multipoles_l": np.array(1), "field_l": np.array(1)}
    for m in ("H2O", "NH3"):
        out[f"rot|{m}|energy"] = -100.0 + spread * np.linspace(0, 1, 8)
        out[f"rot|{m}|electrostatic_energy"] = -1.0 + spread * np.linspace(0, 1, 8)
    G = len(R.GAPS)
    for a, b in R.CONTROLS + R.HETERO:
        n = f"{a}-{b}"
        E = 1.0 / np.asarray(R.GAPS) ** 3 * np.ones((R.ORIENTATIONS, 1))
        q = np.zeros((R.ORIENTATIONS, G))
        if a != b:
            E = E + plateau
            q += 0.002
        out.update({f"{n}|kind": np.array("control" if a == b else "hetero"), f"{n}|gaps": np.asarray(R.GAPS),
                    f"{n}|interaction": E, f"{n}|net_A": q, f"{n}|interaction_energy": 0 * E,
                    f"{n}|electrostatic_energy": E})
    for ion in R.IONS:
        Rs = R.ion_system(ion)["R"]
        out.update({f"{ion}|kind": np.array("ion"), f"{ion}|R": Rs,
                    **{f"{ion}|{k}_m{m}": np.full(len(Rs), v) for m in (1, 3)
                       for k, v in (("interaction", 5.0), ("q_metal", q_metal), ("spin_metal", 0.5))}})
    np.savez(path, **out)


def _dft_json(path, far_pair, q_far):
    C = {}
    for a, b in R.DFT_PAIRS:
        for d in R.DFT_GAPS:
            C[f"{a}-{b}|AB|{d:g}"] = {"E": 0.0, "converged": True, "net_A": 0.0,
                                      "E_int_kcal": far_pair if d == 100 else 0.1}
    for ion in R.IONS:
        for Rr in [R.IONS[ion]] + list(R.DFT_ION_R):
            C[f"{ion}|{Rr:g}|singlet, neutral atoms (broken symmetry)"] = {
                "E": -1.0, "converged": True, "q_metal": q_far, "spin_metal": 1.0, "E_int_kcal": 0.01}
            C[f"{ion}|{Rr:g}|singlet, ions"] = {"E": -2.0, "converged": False, "q_metal": 0.9, "spin_metal": 0.0,
                                                "E_int_kcal": -50.0}
            C[f"{ion}|{Rr:g}|triplet"] = {"E": -1.0, "converged": True, "q_metal": 0.0, "spin_metal": 1.0,
                                          "E_int_kcal": 0.01}
    json.dump({"info": {}, "calcs": C}, open(path, "w"))


def test_readings(tmp_path):
    """both branches of every registered reading; an unconverged singlet is never the one kept."""
    for case, (plateau, q_metal, spread, far_pair, q_far) in {
            "as predicted": (0.01, 0.3, 1e-3, 1e-5, 0.0),
            "the other way": (0.0, 0.01, 0.0, 1e-2, 0.5)}.items():
        d = tmp_path / case.replace(" ", "_")
        d.mkdir()
        _model_npz(str(d / "polar-1-m.npz"), plateau, q_metal, spread)
        _dft_json(str(d / "dft.json"), far_pair, q_far)
        R.read(SimpleNamespace(out_dir=str(d), out=str(d / "r.json")))
        V = json.load(open(d / "r.json"))["verdicts"]
        assert set(V) == {"K17R.0", "K17R.1", "K17R.2", "K17R.3", "K17R.4"}
        assert V["K17R.1"]["holds"]                       # the controls separable in both
        want = case == "the other way"
        assert V["K17R.0"]["holds"] == want and V["K17R.2"]["holds"] == want and V["K17R.3"]["holds"] == want
        assert V["K17R.4"]["holds"] == (not want) and V["K17R.4"]["complete"]
    low, other = R.lowest_singlet(json.load(open(d / "dft.json"))["calcs"], "NaCl", 50.0)
    assert low["converged"] and low["E"] == -1.0 and not other["converged"]
