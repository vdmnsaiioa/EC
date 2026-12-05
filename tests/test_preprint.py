"""The label-free preprint's scripts (baselines/mace/preprint_*.py): the pieces that need no MACE install."""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "baselines", "mace"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import e4_job17 as J17                                        # noqa: E402
import preprint_radicals as PR                                # noqa: E402
import preprint_sweep as PS                                   # noqa: E402
import e4_job17r as R17                                       # noqa: E402


def test_limit_recovers_c0_and_c1():
    for c0, c1 in ((0.0, -22.0), (26.5, -300.0), (-10.0, 5.0)):
        E = [c0 + c1 / R for R in PR.DIST]
        got0, got1 = PR.limit(E)
        assert abs(got0 - c0) < 1e-9 and abs(got1 - c1) < 1e-6


def test_radicals_are_doublets_and_controls_identical():
    Z = {"H": 1, "C": 6, "O": 8, "F": 9, "Na": 11, "Cl": 17, "Li": 3}
    for name, (sym, pos) in PR.RADICALS.items():
        assert sum(Z[s] for s in sym) % 2 == 1, name           # an odd electron count: a doublet when neutral
        assert np.asarray(pos).shape == (len(sym), 3)
    assert all(a == b for a, b in PR.CONTROLS)
    assert all(a != b for a, b in PR.HETERO)
    assert PR.DIST[-1] >= 1e4 and list(PR.DIST) == sorted(PR.DIST)


def test_sweep_grid_and_frames():
    g = np.array(PS.GRID)
    assert abs(g[0] - 2.5) < 1e-9 and abs(g[-1] - 1e4) < 1e-6 and np.all(np.diff(g) > 0)
    for a, b in PS.MOLECULE_PAIRS:
        _, s = R17.pair_system(a, b, gaps=PS.GRID)
        for k in range(len(s["A"])):
            for i, d in enumerate(PS.GRID):
                assert abs(J17.min_distance(s["A"][k], s["B"][k, i]) - d) < 1e-6
        _, s17 = R17.pair_system(a, b)                          # the same orientations as job 17R
        assert np.allclose(s["A"], s17["A"])
