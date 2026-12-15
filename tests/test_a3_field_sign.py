"""PolarMACE's field sign (15 Dec, after A3's reading, ee0f3ed): baselines/mace/a3_periodic.py passes mace-polar minus
the physical field, and scripts/e4_a3_read.py reads no PolarMACE field output written without external_field_sign.
No mace-polar needed."""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "baselines", "mace"))
pytest.importorskip("ase")
import a3_periodic as AP                                  # noqa: E402
import e4_a3_read as RD                                   # noqa: E402


def test_atoms_cell_passes_minus_the_physical_field():
    a = AP.atoms_cell(np.zeros((3, 3)), 10 * np.eye(3), [0.0, 0.0, 0.03])
    assert np.allclose(a.info["external_field"], [0.0, 0.0, -0.03])
    assert "external_field" not in AP.atoms_cell(np.zeros((3, 3)), 10 * np.eye(3)).info


@pytest.mark.parametrize("sign, read", [(None, False), (-1, True)])
def test_reader_needs_the_sign(tmp_path, sign, read):
    n = 6
    arrays = dict(mono_E=np.array(-10.0), cell_E=np.zeros(10), cell_F=np.zeros((10, n, 3)), slab_E=np.zeros(12),
                  field_V_A=np.array(0.03), field_F0=np.zeros((10, n, 3)), field_FE=np.ones((10, n, 3)))
    if sign is not None:
        arrays["external_field_sign"] = np.array(sign)
    np.savez(tmp_path / "p.npz", **arrays)
    q = RD.arm_quantities("polarmace", {"mace_periodic": np.load(tmp_path / "p.npz")}, {}, {})
    assert ("dF" in q) is read
    if read:
        assert np.allclose(q["dF"], 1.0 / RD.EV_A_PER_HARTREE_BOHR)
