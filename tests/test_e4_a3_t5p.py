"""T5′'s reading (scripts/e4_a3_t5p.py; notes/e4-a3-t5p-registration.md): the measures, the verdict against the band
and the qualitative edge, the reading of predictions against assembled labels, and the seeds' agreement. NumPy only."""
import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import e4_a3_t5p as T  # noqa: E402


def test_registered_models_and_cells():
    assert T.FRAMES == tuple(range(10, 20)) and T.FIELD == 0.03 and T.BAND == 0.10 and T.QUAL == (0.5, 2.0)
    assert T.BULK["recipe"] == ("adam30kew1w3", "ours_born", "a05ce0fe8106cac9")          # section 3's sha256
    assert T.BULK["recipe_w0.1"] == ("ew1", "ours_born", "c5294e8e6b852dda")
    assert T.HEADLINE == "recipe"


def test_measures_and_verdict():
    rng = np.random.default_rng(0)
    tt = rng.normal(size=(640, 3))
    r = T.measures(tt.copy(), tt)
    assert r["rel_rms"] == 0 and r["rms_ratio"] == 1 and r["slope"] == 1 and T.verdict(r) == "pass"
    r = T.measures(1.08 * tt, tt)                                                          # a scale error alone
    assert abs(r["rel_rms"] - 0.08) < 1e-12 and abs(r["scatter"]) < 1e-12 and T.verdict(r) == "pass"
    assert T.verdict(T.measures(1.2 * tt, tt)) == "fail"
    assert T.verdict(T.measures(2.5 * tt, tt)) == "qualitative failure"
    assert T.verdict(T.measures(0 * tt, tt)) == "qualitative failure"


def test_read_against_labels(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    n = 10
    P = rng.normal(size=(30, 192, 3)) * 5
    monkeypatch.setattr(T.A3, "load_frames", lambda key: {"positions": P})
    monkeypatch.setattr(T.A3, "require_set", lambda *a, **k: {"registered": True})
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(T, "OUT", str(out))
    F0 = rng.normal(size=(n, 192, 3))
    dF = 0.01 * rng.normal(size=(n, 192, 3))
    labels = tmp_path / "a3_t5p.npz"
    np.savez(labels, frame=np.arange(10, 20), field=np.full(n, 0.03), forces=F0 + dF, forces_zero=F0,
             forces_zero_gam=F0 + 1e-5 * rng.normal(size=F0.shape))
    meta = lambda m, s: np.array(json.dumps({"model": m, "seed": s}))                     # noqa: E731
    for s in (0, 1):                                                                       # the headline: exact, twice
        np.savez(out / f"pred_recipe_seed{s}.npz", frame=np.arange(10, 20), field_V_A=np.array(0.03),
                 meta=meta("recipe", s), forces_0=np.zeros_like(F0), forces_E=dF)
    np.savez(out / "pred_a3_dagger_seed0.npz", frame=np.arange(10, 20), field_V_A=np.array(0.03),
             meta=meta("a3:dagger", 0), forces_0=np.zeros_like(F0), forces_E=0.8 * dF)
    T.run_read(type("A", (), {"labels": str(labels)}))
    res = json.load(open(out / "read.json"))
    assert res["molecules"] == 640 and res["frames"] == list(range(10, 20))
    assert res["headline"]["verdict"] == "pass" and res["headline"]["rel_rms"] < 1e-12
    assert res["models"]["recipe"]["seeds_agree"]["within"]
    d = res["models"]["a3:dagger"]["0"]
    assert abs(d["rms_ratio"] - 0.8) < 1e-9 and d["verdict"] == "fail"
    assert res["truth_zero_std_against_gam"]["rel_rms"] < 0.05
    np.savez(labels, frame=np.arange(10, 19).tolist() + [21], field=np.full(n, 0.03), forces=F0 + dF,
             forces_zero=F0, forces_zero_gam=F0)
    with pytest.raises(SystemExit, match="not T5′'s"):
        T.run_read(type("A", (), {"labels": str(labels)}))
