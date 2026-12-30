"""Phase B's MACELES-uiu arms (baselines/mace/les_uiu.yaml, train.sh's backbone overrides, run_flex_uiu.sh) and the
reading's route from a MACE-LES model to polarisabilities and Born charges (baselines/mace/phaseb_read.py
latent_response). On CPU, tiny models with untrained weights, toy waters:
  - les_uiu.yaml is the published water model's file plus LES's defaults;
  - both backbones build, with latent dipoles and an anisotropic polarisability;
  - the latent Born charges are the latent polarisation's derivative by the positions, its index first (central
    differences on an open cluster; in a cell, scaled, MACECalculator's own Born-charge forces under a field);
  - a model without induced dipoles gives alpha 0 and still gives Born charges;
  - train.sh's command: unchanged without the overrides, the published backbone with run_flex_uiu.sh's;
  - train_uiu.py trains every multipole read-out, and applies zero_net_charge and self_consistent where the yaml has
    them: only those models' molecules are neutral, only those dipoles solved together;
  - the leak check (uiu_leak.py): it moves the latent charges and nothing else, and clusters made neutral do not
    interact at 1000 A.
Runs where torch, les and mace-torch are installed (the mace-les / mace-polar envs); skipped elsewhere.
"""
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("les")
pytest.importorskip("mace")
yaml = pytest.importorskip("yaml")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_les_patch import BASE, R_MAX, _env, _toy_labels, _train_sh, atoms, les_args, waters    # noqa: E402

PUBLISHED = {"use_dipole": True, "use_induced_charge": False, "use_induced_dipole": True,
             "use_anisotropic_polarizability": True, "alpha_irreps": "0e+1o+2e", "alpha_1o_nonlinear_readout": False,
             "make_alpha_positive": False, "alpha_1o_linear_w_pos": False}
DEFAULTS = {"use_quad": False, "use_atomwise": False, "sigma": 1.0, "dl": 2.0, "remove_self_interaction": True,
            "output_scale": 0.1, "alpha_scale": 0.01}


@pytest.fixture(scope="module")
def reader():
    spec = importlib.util.spec_from_file_location("mace_phaseb_read", os.path.join(BASE, "phaseb_read.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def build(args, layers, irreps, seed=0):
    from e3nn import o3
    from mace import modules
    from mace.modules.extensions import MACELES
    torch.manual_seed(seed)
    blk = modules.interaction_classes["RealAgnosticResidualInteractionBlock"]
    return MACELES(les_arguments=dict(args), r_max=R_MAX, num_bessel=4, num_polynomial_cutoff=5, max_ell=3,
                   interaction_cls=blk, interaction_cls_first=blk, num_interactions=layers, num_elements=2,
                   hidden_irreps=o3.Irreps(irreps), MLP_irreps=o3.Irreps("4x0e"), gate=torch.nn.functional.silu,
                   atomic_energies=np.zeros(2), avg_num_neighbors=4.0, atomic_numbers=[1, 8], correlation=2,
                   atomic_inter_scale=1.0, atomic_inter_shift=0.0).double()


def calculator(model, tmp_path, **kw):
    from mace.calculators import MACECalculator
    p = str(tmp_path / "toy.model")
    torch.save(model, p)
    return MACECalculator(model_paths=p, device="cpu", default_dtype="float64", compute_stress=False, **kw)


BACKBONES = {"r45": (1, "8x0e+8x1o+8x2e"), "r6": (2, "8x0e+8x1o")}


def test_config():
    a = les_args("les_uiu.yaml")
    assert a == {**PUBLISHED, **DEFAULTS}
    assert les_args("les_uiu_neutral.yaml") == {**a, "zero_net_charge": "molecule"}     # one key apart


@pytest.mark.parametrize("arm", sorted(BACKBONES))
def test_latent_response(arm, reader, tmp_path):
    from mace.tools import torch_tools
    calc = calculator(build(les_args("les_uiu.yaml"), *BACKBONES[arm]), tmp_path)
    m = calc.models[0]
    assert m.use_dipoles and m.use_induced_dipoles and m.use_anisotropic_polarizability
    at = atoms(waters(3, seed=5))
    Z, al = reader.latent_response(m, calc, at)
    assert Z.shape == (9, 3, 3) and np.abs(Z).max() > 1e-6 and np.abs(al).max() > 1e-6
    assert np.abs(al - np.diag(np.diag(al))).max() > 1e-9                         # anisotropic

    def P(pos):
        """the latent polarisation: the charges less their mean, and every latent dipole (the induced ones in them)."""
        b = calc._atoms_to_batch(atoms(pos))
        with torch_tools.default_dtype("float64"):
            out = m(b.to_dict(), compute_force=False, compute_bec=True)
        q = out["latent_charges"].detach().numpy().reshape(len(pos), -1).sum(1)
        return (q - q.mean()) @ pos + out["latent_dipoles"].detach().numpy().reshape(-1, 3).sum(0)

    p0, h = at.get_positions(), 1e-4
    num = np.zeros((9, 3, 3))
    for i in range(9):
        for j in range(3):
            d = np.zeros_like(p0); d[i, j] = h
            num[i, :, j] = (P(p0 + d) - P(p0 - d)) / (2 * h)
    assert np.abs(num - Z).max() < 1e-6 * max(1, np.abs(Z).max()), np.abs(num - Z).max()


def test_field_forces_are_maces_own(reader, tmp_path):
    """in a cell, Z . E at the reading's scale is the Born-charge force MACECalculator adds under external_field. Its
    forces also carry the field's part in LES's own energy, the same without compute_bec: taken off here, and never in
    the reading, which applies the field as the paper does, through the Born charges alone."""
    import phaseb_read as PR
    model = build(les_args("les_uiu.yaml"), *BACKBONES["r45"], seed=1)
    cell = np.eye(3) * 6.2
    at = atoms(waters(8, spacing=3.1, seed=4, jitter=0.1) + 0.8, cell=cell)
    calc = calculator(model, tmp_path)
    Z, al = reader.latent_response(calc.models[0], calc, at)
    E = np.array([0.01, -0.02, 0.03])
    F = {}
    for born in (True, False):
        for sign in (1, -1):                                       # odd in the field: the Born charges move with it too
            a = at.copy()
            a.calc = calculator(model, tmp_path, compute_bec=born, eps_infty=1.75, external_field=list(sign * E))
            F[born, sign] = a.get_forces()
    z = {"les_Z": Z[None], "les_alpha_cell": al[None], "cell_volume": np.array(6.2 ** 3)}
    Zp, eps_e = PR.les_born(z, 1.75)
    want = np.einsum("nij,i->nj", Zp[0], E)
    got = (F[True, 1] - F[True, -1] - F[False, 1] + F[False, -1]) / 2
    s = np.sign(np.sum(want * got))                                                # les_born fixes the arbitrary sign
    assert np.abs(got - s * want).max() < 1e-6 * np.abs(want).max(), np.abs(got - s * want).max()
    assert abs(eps_e[0] - 1.75) > 1e-6


def test_monopoles_only(reader, tmp_path):
    calc = calculator(build(les_args("les.yaml"), *BACKBONES["r6"]), tmp_path)
    Z, al = reader.latent_response(calc.models[0], calc, atoms(waters(3, seed=5)))
    assert Z.shape == (9, 3, 3) and np.abs(Z).max() > 0 and np.all(al == 0)


def test_train_sh_backbone(tmp_path):
    a = _train_sh(tmp_path, MODEL="MACELES").stdout
    assert a.startswith("mace_run_train ")
    for x in ("--r_max=6.0 ", "--num_interactions=2 ", "--num_channels=64 ", "--max_L=1 "):
        assert x in a
    b = _train_sh(tmp_path, MODEL="MACELES_UIU", RMAX="4.5", LAYERS="1", CHANNELS="128", MAXL="2").stdout
    assert b.startswith("python -u baselines/mace/train_uiu.py ") and "--model=MACELES " in b
    for x in ("--r_max=4.5 ", "--num_interactions=1 ", "--num_channels=128 ", "--max_L=2 ",
              "--les_arguments=baselines/mace/les_uiu.yaml"):
        assert x in b
    c = _train_sh(tmp_path, MODEL="MACELES_UIU", LES="baselines/mace/les_uiu_neutral.yaml").stdout
    assert c.startswith("python -u baselines/mace/train_uiu.py ") and "les_uiu_neutral.yaml" in c
    r = _train_sh(tmp_path, MODEL="MACELES", LES="baselines/mace/les_uiu_neutral.yaml")
    assert r.returncode == 1 and r.stdout == ""                                   # it would train the unpatched model


@pytest.mark.parametrize("arm, les", [("r45", "les_uiu.yaml"), ("r6", "les_uiu.yaml"), ("r6", "les_uiu_neutral.yaml"),
                                      ("r6", "les_uiu_neutral_sc.yaml"), ("r6", "les_uiu_neutral_sc_fine.yaml")])
def test_training_moves_every_readout(arm, les, tmp_path):
    """train_uiu.py, 3 epochs (stage two from 2) of a tiny model on toy clusters and a cell: every read-out's weights
    move from where a run at learning rate 0 leaves them, and the saved model loads without the wrapper."""
    from ase.io import write
    layers = BACKBONES[arm][0]
    fr = _toy_labels([atoms(waters(n, seed=10 + i)) for i, n in enumerate((2, 2, 3, 3, 4))])
    write(str(tmp_path / "train.extxyz"), fr)
    write(str(tmp_path / "valid.extxyz"), _toy_labels([atoms(waters(2, seed=20))]))

    def run(epochs, lr, out):
        cmd = [sys.executable, os.path.join(BASE, "train_uiu.py"), "--name=toy", f"--work_dir={tmp_path / out}",
               "--model=MACELES", f"--les_arguments={os.path.join(BASE, les)}",
               f"--train_file={tmp_path / 'train.extxyz'}", f"--valid_file={tmp_path / 'valid.extxyz'}",
               "--energy_key=REF_energy", "--forces_key=REF_forces", "--E0s={1: 0.0, 8: 0.0}", f"--r_max={R_MAX}",
               f"--num_interactions={layers}", "--num_channels=8", f"--max_L={2 if arm == 'r45' else 1}",
               "--correlation=2", "--batch_size=2", "--valid_batch_size=2", f"--max_num_epochs={epochs}", "--swa",
               "--start_swa=2", f"--lr={lr}", f"--swa_lr={lr}", "--ema", "--ema_decay=0.5", "--default_dtype=float64",
               "--device=cpu", "--seed=0", "--save_cpu"]
        r = subprocess.run(cmd, capture_output=True, text=True, env=_env(), timeout=900, cwd=str(tmp_path))
        assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
        if "neutral" in les and BASE not in sys.path:
            sys.path.insert(0, BASE)                                              # its les is les_patch's class
        return torch.load(tmp_path / out / "toy_stagetwo.model", map_location="cpu", weights_only=False)

    still, moved = run(3, 0.0, "still"), run(3, 0.01, "moved")
    a, b = dict(still.named_parameters()), dict(moved.named_parameters())
    names = [n for n in b if n.startswith("les_")]
    assert {n.split(".")[0] for n in names} >= {"les_readouts", "les_u_readouts", "les_alpha_readouts",
                                                "les_alpha_1o_readouts"}
    assert ("les_alpha_2e_readouts.0.linear.weight" in names) == (arm == "r45")
    for n in names:
        assert float((a[n] - b[n]).abs().max()) > 1e-6, f"{n} did not move"
    calc = calculator(moved, tmp_path)
    m = calc.models[0]
    b = calc._atoms_to_batch(atoms(waters(3, seed=6)))
    q = m(b.to_dict(), compute_force=False)["latent_charges"].detach().numpy().reshape(3, 3).sum(1)
    assert (np.abs(q).max() < 1e-14) == ("neutral" in les) and str(getattr(m.les, "neutral_per", "none")) == (
        "molecule" if "neutral" in les else "none")
    assert (type(m.les).__name__ == "SelfConsistentLes") == ("_sc" in les)               # les_sc.py's, trained as such


def test_leak_check(tmp_path):
    spec = importlib.util.spec_from_file_location("uiu_leak", os.path.join(BASE, "uiu_leak.py"))
    UL = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(UL)
    items = []
    for p in range(2):
        A, B = waters(3, seed=30 + p), waters(3, seed=40 + p)
        u = np.array([1.0, 0.3 * p, 0.2])
        u /= np.linalg.norm(u)
        places = [UL.PR.FD.place_at_gap(A, B, u, g) for g in (12.0, 20.0, 30.0)]
        items += [{"set": "test_singles", "role": "A", "pair": p, "gap": np.nan, "positions": A, "n": 3},
                  {"set": "test_singles", "role": "B", "pair": p, "gap": np.nan, "positions": places[0], "n": 3}]
        items += [{"set": "test_pairs", "role": "pair", "pair": p, "gap": g, "positions": np.concatenate([A, x]),
                   "n": 6} for g, x in zip((12.0, 20.0, 30.0), places)]
    calc = calculator(build(les_args("les_uiu.yaml"), *BACKBONES["r6"], seed=2), tmp_path)
    m = calc.models[0]
    r, net, short = UL.interactions(m, calc, items)
    assert short < 1e-9 and np.abs(net).min() > 1e-4 and "forward" not in vars(m.les)      # the hook is taken off
    e = lambda x: float(m(calc._atoms_to_batch(atoms(x)).to_dict(), compute_force=False)["energy"].sum())   # noqa: E731
    want = (e(items[3]["positions"]) - e(items[0]["positions"]) - e(items[1]["positions"])) * UL.PR.KCAL_PER_EV
    assert abs(r["trained"][0, 1] - want) < 1e-9
    far, _, _ = UL.interactions(m, calc, items, t0_gap=True)
    k = 332.0637 * net[:, 0] * net[:, 1] / 1000
    assert np.allclose(far["trained"][:, 0], k, rtol=0.05)                        # the net charges' own interaction
    assert max(np.abs(far["clusters"]).max(), np.abs(far["molecules"]).max()) < 1e-2 * np.abs(k).min()
    assert np.abs(r["clusters"] - r["molecules"]).max() > 1e-9                    # charge moved inside a cluster
