"""scripts/handover.py (notes/interface-comparison.md section 11): its near energy is the one the arms' labels hold, the
forces of a changed taper are that energy's, and the fit takes off what is a changed taper and nothing else."""
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
from test_flexible import SURF, flexed                                                 # noqa: E402
from test_ours_c import BOX, made                                                      # noqa: E402
import handover as HO                                                                  # noqa: E402
import ours_c as OC                                                                    # noqa: E402
import phaseb_read as PR                                                               # noqa: E402
import transfer as TR                                                                  # noqa: E402

ON, OFF = 2.0, 3.2


def test_the_near_energy(monkeypatch):
    f, b = made()
    monkeypatch.setitem(OC.ARMS, "near", (ON, OFF))
    monkeypatch.setitem(OC.ARMS, "none", (0.0, 0.0))                                       # nothing handed over
    cell, P = np.eye(3) * BOX, flexed(8, 97, box=BOX, cell=True)
    whole, held = (TR.lr_labels(OC.electrostatics(f, b, arm), [(P, None, None, cell, None)])[0][0]
                   for arm in ("none", "near"))
    x = PR.whole(P, cell).reshape(-1, 3)
    g, e = HO.near_fn(f, SURF, cell / OC.BOHR, ON, OFF), np.zeros(2 * HO.NK)
    assert float(g(jnp.asarray(x / OC.BOHR), e)) == pytest.approx(whole - held, abs=1e-8) and abs(whole - held) > 1e-4
    p = HO.patterns(f, SURF, [x], cell, ON, OFF)[0]
    assert p.shape == (24, 3, 2 * HO.NK) and np.abs(p[..., 2:]).max((0, 1)).min() > 0    # no molecule at the first two
    v, h = np.random.default_rng(0).normal(size=2 * HO.NK), 1e-4
    F = [-np.asarray(jax.grad(g)(jnp.asarray(x / OC.BOHR), s * h * v)) for s in (1, -1)]
    num = (F[0] - F[1]) / (2 * h) * PR.HARTREE_KCAL / OC.BOHR
    assert np.abs(p @ v - num).max() < 1e-5 * np.abs(num).max()


def test_the_fit():
    rng = np.random.default_rng(1)
    P, w = rng.normal(size=(10, 60, 3, 14)), rng.normal(size=14)
    noise = 0.1 * rng.normal(size=(10, 60, 3))
    assert np.allclose(HO.fitted(P @ w, P), w) and HO.rms(HO.left(P @ w, P)) < 1e-12
    assert HO.rms(HO.left(P @ w + noise, P)) == pytest.approx(0.1, abs=0.01)
    assert HO.rms(HO.left(noise, P)) >= HO.rms(noise)                 # read on structures not fitted: no gain by chance
