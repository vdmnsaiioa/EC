"""baselines/mace/train_resp.py (the control of notes/interface-comparison.md section 7: neutral uiu trained on response
labels too) on tiny models and toy labels: the labels' own model has no loss on them, a cell's Born charges are the
polarisation's derivative, the training step is mace-torch's plus the term, and a short training learns the labels.
The first two also for dipoles solved together (les_sc.py).
Runs where torch, les and mace-torch are installed; skipped elsewhere."""
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("les")
pytest.importorskip("mace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_les_patch import BASE, R_MAX, _env, _toy_labels, _train_sh, atoms, les_args, waters    # noqa: E402
from test_les_sc import model as together                                                        # noqa: E402
from test_les_uiu import BACKBONES, build                                                        # noqa: E402

sys.path.insert(0, BASE)
import les_patch                                                                       # noqa: E402
import train_resp as TR                                                                # noqa: E402

BOX = 6.2


def neutral(seed=0):
    from mace.tools import torch_tools
    torch_tools.set_default_dtype("float64")
    return les_patch.patch_model(build(les_args("les_uiu.yaml"), *BACKBONES["r6"], seed=seed), "molecule")


def labels(path, model=None, scale=1.0):
    """toy labels: positions, and the responses of a model (or numbers of about water's size)."""
    P = [waters(n, seed=30 + i) for i, n in enumerate((2, 3, 3, 4, 2))]
    C = np.stack([waters(8, spacing=3.1, seed=40 + i, jitter=0.1) + 0.8 for i in range(3)])
    rng, off = np.random.default_rng(0), np.cumsum([0] + [len(p) for p in P])
    d = dict(cluster_pos=np.concatenate(P), cluster_offsets=off, cluster_dipole=rng.normal(size=(5, 3)) * 0.1,
             cluster_alpha=np.stack([np.eye(3) * 1.45 * len(p) / 3 for p in P]), cluster_held=np.arange(5) == 4,
             cell_pos=C, cell_Z=rng.normal(size=(3, 3, 24, 3)) * 0.1, cell_chi=np.full(3, 0.7),
             cell_number=np.arange(3), cell_held=np.arange(3) == 2, cell=np.eye(3) * BOX, mu_rms=0.1, alpha_mean=1.45)
    np.savez(path, **d)
    if model is None:
        return d
    r = TR.Response(path, model, "cpu")
    M, A = r.cluster_values(model, list(range(5)), False)
    v = [r.cell_values(model, i, [0, 1, 2], False) for i in range(3)]
    d.update(cluster_dipole=M.detach().numpy(), cluster_alpha=A.detach().numpy(),
             cell_Z=np.stack([torch.stack(z).detach().numpy() for z, _ in v]),
             cell_chi=np.array([float(c) for _, c in v]))
    np.savez(path, **d)
    return d


KINDS = {"one step": neutral, "together": together}               # LES's own induced dipoles, and les_sc.py's


@pytest.mark.parametrize("kind", KINDS)
def test_the_labels_own_model(kind, tmp_path):
    m, p = KINDS[kind](), str(tmp_path / "r.npz")
    labels(p, m)
    r = TR.Response(p, m, "cpu")
    assert float(r.cluster_loss(m, [0, 2, 3])) < 1e-20 and float(r.cell_loss(m, 1, 2)) < 1e-20
    e = r.errors(m, True)
    assert e["clusters"] == 1 and e["cells"] == 1 and max(e["dipole"], e["alpha"], e["Z"], abs(e["chi"])) < 1e-9
    assert e["loss"] < 1e-18
    other = KINDS[kind](seed=3)
    q = TR.Response(p, other, "cpu")
    a, c = q.cluster_loss(other, [0, 1]), q.cell_loss(other, 0, 0)
    assert float(a) > 1e-4 and float(c) > 1e-4
    mean = q.cluster_loss(other, [0, 1, 2, 3]) + sum(q.cell_loss(other, i, j) for i in (0, 1) for j in range(3)) / 6
    assert q.errors(other, False)["loss"] == pytest.approx(float(mean), rel=1e-9)
    (a + c).backward()                                             # through the derivative too: second derivatives
    g = {n.split(".")[0] for n, x in other.named_parameters() if x.grad is not None and float(x.grad.abs().max()) > 0}
    assert {"les_readouts", "les_u_readouts", "les_alpha_readouts", "interactions"} <= g


@pytest.mark.parametrize("kind", KINDS)
def test_born_charges_are_the_derivative(kind, tmp_path):
    """in a cell, the molecules whole: P = sum q r + sum u, and dP_j / dx against differences."""
    m, p = KINDS[kind](seed=1), str(tmp_path / "r.npz")
    d = labels(p)
    r = TR.Response(p, m, "cpu")
    Z = torch.stack(r.cell_values(m, 0, [0, 1, 2], False)[0]).detach().numpy()

    def P(pos):
        b = TR.Batches([(pos, d["cell"])], m)([0], "cpu").to_dict()
        q, u, _ = TR.latents(m(b, compute_force=False), len(pos))
        return (q.detach().numpy() @ pos) + u.detach().numpy().sum(0)
    for i, a in ((0, 0), (4, 2), (11, 1)):
        x = [d["cell_pos"][0].copy(), d["cell_pos"][0].copy()]
        x[0][i, a] += 1e-4
        x[1][i, a] -= 1e-4
        assert np.abs((P(x[0]) - P(x[1])) / 2e-4 - Z[:, i, a]).max() < 1e-7
    assert np.abs(Z.sum(1)).max() < 1e-9                                               # a shift of the whole cell


def run(tmp_path, out, script, epochs=8, **env):
    from ase.io import write
    if not os.path.exists(tmp_path / "train.extxyz"):
        write(str(tmp_path / "train.extxyz"),
              _toy_labels([atoms(waters(n, seed=10 + i)) for i, n in enumerate((2, 2, 3, 3, 4, 2, 3, 2))]))
        write(str(tmp_path / "valid.extxyz"), _toy_labels([atoms(waters(2, seed=20))]))
    cmd = [sys.executable, os.path.join(BASE, script), "--name=toy", f"--work_dir={tmp_path / out}", "--model=MACELES",
           f"--les_arguments={os.path.join(BASE, 'les_uiu_neutral.yaml')}", f"--train_file={tmp_path / 'train.extxyz'}",
           f"--valid_file={tmp_path / 'valid.extxyz'}", "--energy_key=REF_energy", "--forces_key=REF_forces",
           "--E0s={1: 0.0, 8: 0.0}", f"--r_max={R_MAX}", "--num_interactions=2", "--num_channels=8", "--max_L=1",
           "--correlation=2", "--batch_size=2", "--valid_batch_size=2", f"--max_num_epochs={epochs}", "--swa",
           f"--start_swa={epochs - 2}", "--lr=0.01", "--ema", "--ema_decay=0.5", "--default_dtype=float64",
           "--energy_weight=10", "--forces_weight=1000", "--device=cpu", "--seed=0", "--save_cpu"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=_env(**env), timeout=900, cwd=str(tmp_path))
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    return torch.load(tmp_path / out / "toy_stagetwo.model", map_location="cpu", weights_only=False)


def test_training(tmp_path):
    """at weight 0 the run is train_uiu.py's to the last bit; at 100 it learns the labels."""
    p = str(tmp_path / "r.npz")
    labels(p)
    plain = run(tmp_path, "plain", "train_uiu.py")
    zero = run(tmp_path, "zero", "train_resp.py", RESP=p, RESP_WEIGHT="0")
    for (n, a), (_, b) in zip(plain.named_parameters(), zero.named_parameters()):
        assert torch.equal(a, b), n
    more = run(tmp_path, "more", "train_resp.py", RESP=p, RESP_WEIGHT="100", RESP_EVERY="1", RESP_CLUSTERS="4")
    e = {k: TR.Response(p, m, "cpu").errors(m, False) for k, m in (("plain", plain), ("more", more))}
    assert e["more"]["alpha"] < 0.6 * e["plain"]["alpha"] and abs(e["more"]["chi"]) < 0.6 * abs(e["plain"]["chi"]), e
    assert les_patch.is_patched(more) and more.les.neutral_per == "molecule"


def test_train_sh(tmp_path):
    a = _train_sh(tmp_path, MODEL="MACELES_RESP", RESP="x.npz").stdout
    assert a.startswith("python -u baselines/mace/train_resp.py ") and "les_uiu_neutral.yaml" in a
    assert "--model=MACELES " in a
    r = _train_sh(tmp_path, MODEL="MACELES_RESP")
    assert r.returncode != 0 and r.stdout == "" and "RESP" in r.stderr
