"""scripts/film_read.py: our electrostatics on a toy film, and a new arm added to the file without touching what is
there."""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "scripts")]
from test_ours_c import made, slab                                                     # noqa: E402
import film_read as FR                                                                 # noqa: E402
import ours_c as OC                                                                    # noqa: E402
import transfer as TR                                                                  # noqa: E402


def test_a_new_arm_is_added(tmp_path, monkeypatch, capsys):
    f, b = made()
    x, cell = slab(4)
    np.savez(tmp_path / "film1.npz", positions=np.stack([x, x + 0.3]), cell=cell, source=np.array(["a", "b"]))
    monkeypatch.setattr(OC, "load_fit", lambda side: f)
    monkeypatch.setattr(TR, "base", lambda: b)
    for arm in OC.ARMS:                                                     # a hand-over that the toy cell has room for
        monkeypatch.setitem(OC.ARMS, arm, (2.0, 3.0))
    late = OC.ARMS["ourse"]
    monkeypatch.delitem(OC.ARMS, "ourse")
    a = argparse.Namespace(films=[1], films_path=str(tmp_path / "film{}.npz"), out=str(tmp_path / "ours.npz"))
    FR.run_ours(a)
    old = dict(np.load(a.out))
    assert "f1_E_ourse" not in old and old["f1_Z"].shape == (2, 3, 12, 3) and "response" in capsys.readouterr().out
    monkeypatch.setitem(OC.ARMS, "ourse", late)
    FR.run_ours(a)
    new, said = dict(np.load(a.out)), capsys.readouterr().out
    assert "response" not in said and "oursd at zero" not in said and "ourse at zero" in said
    assert all(np.array_equal(old[k], new[k]) for k in old if k not in ("arms", "seconds"))
    assert np.abs(new["f1_E_ourse"] - new["f1_E_oursd"]).max() > 1e-4 and np.allclose(*new["f1_E_ourse"], atol=1e-8)
    assert new["arms"].tolist() == list(OC.ARMS)
