"""Exploratory, 16 Dec 2026: the MD campaign's driver (scripts/e4_a3_md.py, configs/e4_a3_md.yaml, run_a3_md.sh) -- the
config, the fixed-D boundary as the slab term on a bulk cell, and the dielectric estimators."""
import math
import os
import subprocess
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)
import e4_a3_md as MDR                                    # noqa: E402

CFG = os.path.join(REPO, MDR.MD_CONFIG)


def test_config_and_batch_script(monkeypatch, tmp_path):
    monkeypatch.chdir(REPO)
    cfg = MDR.load_md(CFG)
    assert len({r["label"] for r in cfg["runs"]}) == len(cfg["runs"])
    head = [ln for ln in open(os.path.join(REPO, "run_a3_md.sh")) if ln.startswith("#SBATCH --array=")][0]
    assert head.strip() == f"#SBATCH --array=0-{len(cfg['runs']) - 1}"
    assert "#SBATCH --mem=18G\n" in open(os.path.join(REPO, "run_a3_md.sh")).read()
    assert subprocess.run(["bash", "-n", os.path.join(REPO, "run_a3_md.sh")]).returncode == 0
    for r in cfg["runs"]:
        assert r["model"] in cfg["models"]
        if r["boundary"] == "fixedD":
            assert cfg["models"][r["model"]]["engine"] == "harness"
    import yaml
    bad = yaml.safe_load(open(CFG))
    bad["runs"] = [{"label": "x", "model": "mace", "boundary": "fixedD", "D_V_A": 0.5}]
    p = tmp_path / "m.yaml"
    yaml.safe_dump(bad, open(p, "w"))
    with pytest.raises(SystemExit, match="our model's own dipole"):
        MDR.load_md(str(p))
    pos, cell, _, _ = MDR.start_cell(0, (2, 2, 1))
    assert pos.shape == (4 * 192, 3) and np.allclose(np.diag(cell)[:2], 2 * np.diag(MDR.start_cell(0, (1, 1, 1))[1])[:2])
    with pytest.raises(SystemExit, match="not a training frame"):
        MDR.start_cell(12, (1, 1, 1))


def test_eps_estimates():
    rng = np.random.default_rng(0)
    V, T = 1920.0, 300.0
    C = 4 * math.pi * MDR.KE / (V * MDR.KB_EV * T)
    t = np.arange(4000) * 0.05                                                   # ps, 20 blocks of 10 ps
    M = rng.normal(0.0, 2.0, (len(t), 3))
    e = MDR.eps_estimates(M, t, V, "tinfoil", 0.0, eps_inf=1.7)
    assert e["eps_s"][0] == pytest.approx(1.7 + C / 3 * float(np.sum(np.var(M, axis=0))))
    assert np.isfinite(e["eps_s"][1]) and e["eps_s"][1] > 0
    Mz = np.zeros((len(t), 3))
    Mz[:, 2] = 20.0
    e = MDR.eps_estimates(Mz, t, V, "fixedD", 0.8)
    Ez = 0.8 - 4 * math.pi * MDR.KE * 20.0 / V
    assert e["E_z_V_A"][0] == pytest.approx(Ez) and e["eps_s"][0] == pytest.approx(0.8 / Ez)


def test_fixed_D_is_the_slab_term_on_a_bulk_cell(monkeypatch):
    """without a response: E(fixed D) = E(tin-foil) + (2 pi / V) M_z^2 - D M_z, M the pinned sources' dipole (the
    molecules whole), which is the constant-D Hamiltonian; the dipole the driver records is that M."""
    monkeypatch.chdir(REPO)
    from dataclasses import replace
    import json
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    import e4_a3_bulk as B
    import e4_a3_train as TR
    import e4_water as E4
    from sseft import model as M, water as W
    from sseft.structure import pad_batch
    cfg, j18, a3 = TR.load_config(os.path.join(REPO, "configs/e4_a3.yaml"))
    K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
    X = TR.cell_arrays(a3["cells"], a3["d3"])
    d3 = json.load(open(a3["pins"]))["d3"]
    rung, _ = (TR.with_d3(r) for r in E4.rungs_for("M_16pm_us_d20", cfg, W.ang_to_bohr(X["cell"])))
    st = B.wp5_pin(X, d3, K, om)([X["positions"][0]], X["cell"])[0]
    b = {k: jnp.asarray(v[0]) for k, v in pad_batch([st], n_freq=K).items()}
    p = M.init_params(jax.random.PRNGKey(0), rung, energy_scale=1e-3)
    D = jnp.array([0.0, 0.0, 0.8 / MDR.V_A_PER_AU])
    z = jnp.zeros(3)
    E_tf = float(M.energy_single(p, rung, {**b, "E_ext": z})[0])
    E_D = float(M.energy_single(p, replace(rung, slab_dipole_correction=True), {**b, "E_ext": D})[0])
    Mv = -jax.grad(lambda e: M.energy_single(p, replace(rung, field_on_permanent=True), {**b, "E_ext": e})[0])(z)
    V = float(abs(np.linalg.det(np.asarray(b["cell"]))))
    want = E_tf + 2 * math.pi / V * float(Mv[2]) ** 2 - float(D[2]) * float(Mv[2])
    assert E_D == pytest.approx(want, rel=1e-10, abs=1e-12)
    MD = -jax.grad(lambda e: M.energy_single(p, replace(rung, slab_dipole_correction=True), {**b, "E_ext": e})[0])(D)
    np.testing.assert_allclose(np.asarray(MD), np.asarray(Mv), rtol=1e-10)


def test_mace_engine_with_a_stand_in(monkeypatch):
    """MaceEngine's units and plumbing, with ASE's Lennard-Jones standing in for MACECalculator (no mace-torch here)."""
    import types
    pytest.importorskip("ase")
    from ase.calculators.lj import LennardJones
    calls = {}

    class FakeMACE(LennardJones):
        def __init__(self, model_paths, device, default_dtype):
            calls.update(model_paths=model_paths, device=device, dtype=default_dtype)
            super().__init__(sigma=2.5, epsilon=0.005, rc=6.0)
    mods = {"mace": types.ModuleType("mace"), "mace.calculators": types.ModuleType("mace.calculators")}
    mods["mace.calculators"].MACECalculator = FakeMACE
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    for k, v in {**mods, "torch": torch}.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.chdir(REPO)
    pos, cell, _, _ = MDR.start_cell(0, (1, 1, 1))
    eng = MDR.MaceEngine({"engine": "mace", "path": "m.model", "dtype": "float32"}, pos, cell)
    assert calls == {"model_paths": "m.model", "device": "cpu", "dtype": "float32"}
    E, F = eng.force(pos + 0.01, cell)
    ref = LennardJones(sigma=2.5, epsilon=0.005, rc=6.0)
    from ase import Atoms
    at = Atoms("OHH" * 64, positions=pos + 0.01, cell=cell, pbc=True)
    at.calc = ref
    assert E == pytest.approx(at.get_potential_energy() * MDR.EV_KCAL)
    np.testing.assert_allclose(F, at.get_forces() * MDR.EV_KCAL)
    assert eng.observe(pos, cell) == {}
