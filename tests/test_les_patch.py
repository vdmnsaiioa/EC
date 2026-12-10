"""Phase A's "MACE-LES, patched" (baselines/mace/les_patch.py, les_patched.yaml): dl = 1 A and the latent charges
neutral per structure.  On CPU, tiny models, toy rigid-water clusters and one toy cell (no data/e4 needed):
  - the projection itself; the charges of a built, patched MACELES sum to zero per structure, batched or alone;
  - dl = 1 A read back from the model and in effect (its LES energy on a cell is LES's sum at dl 1, not at dl 2);
  - energies and forces finite, forces = -grad E by central differences, on a cluster and on the cell;
  - the unpatched arm unchanged: les.yaml as it was, a model built from it identical with les_patch imported or not,
    train.sh's MODEL=MACELES command unchanged in kind and refusing les_patched.yaml;
  - a saved patched model loads patched (les_patch importable) or not at all (not importable);
  - train.sh's selection, MODEL=MACELES_PATCHED, end to end: les_patch.py trains 2 epochs of a tiny model, saves it
    patched with dl 1, and refuses les.yaml;
  - the exploratory per-molecule mode (zero_net_charge: molecule): each molecule neutral; other orders refused.
Runs where torch, les and mace-torch are installed (the mace-les / mace-polar envs); skipped elsewhere.
"""
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("les")
pytest.importorskip("mace")
yaml = pytest.importorskip("yaml")

from les import Les                                        # noqa: E402
from les.module.ewald import Ewald                         # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(REPO, "baselines", "mace")
HERE = os.path.dirname(os.path.abspath(__file__))
R_MAX = 4.0


def lp():
    """baselines/mace/les_patch.py, imported as les_patch (the name its class pickles under).  Imported here, not at
    the module's top, so that a fresh process can build the helpers' models without it (test_unpatched_unchanged)."""
    if BASE not in sys.path:
        sys.path.insert(0, BASE)
    import les_patch
    return les_patch


def les_args(name):
    with open(os.path.join(BASE, name)) as fh:
        return yaml.safe_load(fh)


def waters(n, spacing=3.0, seed=0, jitter=0.15):
    """n rigid waters (O, H, H; 0.9572 A, 104.52 deg), randomly oriented, on a jittered cubic grid: (3n, 3) A."""
    rng = np.random.default_rng(seed)
    th = np.deg2rad(104.52)
    mol = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [0.9572 * np.cos(th), 0.9572 * np.sin(th), 0.0]])
    m = int(np.ceil(n ** (1 / 3)))
    sites = np.array([[i, j, k] for i in range(m) for j in range(m) for k in range(m)][:n], float) * spacing
    out = []
    for s in sites:
        Q, R = np.linalg.qr(rng.normal(size=(3, 3)))
        Q = Q * np.sign(np.diag(R))
        out.append((mol - mol.mean(0)) @ Q.T + s + rng.normal(scale=jitter, size=3))
    return np.concatenate(out)


def atoms(pos, cell=None):
    from ase import Atoms
    if cell is None:
        return Atoms("OHH" * (len(pos) // 3), positions=pos, pbc=False)
    return Atoms("OHH" * (len(pos) // 3), positions=pos, cell=cell, pbc=True)


def toy_set():
    """three open clusters (2, 4, 5 molecules) and a periodic cell of 8 molecules (6.2 A, about 1 g/cm3)."""
    return [atoms(waters(2, seed=1)), atoms(waters(4, seed=2)), atoms(waters(5, seed=3)),
            atoms(waters(8, spacing=3.1, seed=4, jitter=0.1) + 0.8, cell=np.eye(3) * 6.2)]


def build(args, seed=0):
    """a tiny MACELES (8 channels, max_ell 2, 2 layers) on LES options args, float64."""
    from e3nn import o3
    from mace import modules
    from mace.modules.extensions import MACELES
    torch.manual_seed(seed)
    blk = modules.interaction_classes["RealAgnosticResidualInteractionBlock"]
    return MACELES(les_arguments=dict(args), r_max=R_MAX, num_bessel=4, num_polynomial_cutoff=5, max_ell=2,
                   interaction_cls=blk, interaction_cls_first=blk, num_interactions=2, num_elements=2,
                   hidden_irreps=o3.Irreps("8x0e+8x1o"), MLP_irreps=o3.Irreps("4x0e"),
                   gate=torch.nn.functional.silu, atomic_energies=np.zeros(2), avg_num_neighbors=4.0,
                   atomic_numbers=[1, 8], correlation=2, atomic_inter_scale=1.0, atomic_inter_shift=0.0).double()


def batch_of(frames):
    """one batch of the frames, float64, as mace-torch's data pipeline builds it."""
    from mace import data as D
    from mace.tools import torch_geometric, torch_tools, utils
    z = utils.AtomicNumberTable([1, 8])
    with torch_tools.default_dtype(torch.float64):
        g = [D.AtomicData.from_config(D.config_from_atoms(a), z_table=z, cutoff=R_MAX, heads=["Default"])
             for a in frames]
        return next(iter(torch_geometric.dataloader.DataLoader(g, batch_size=len(g), shuffle=False))).to_dict()


def run(model, frames, forces=True):
    out = model(batch_of(frames), compute_force=forces, compute_stress=False)
    return {k: v.detach() for k, v in out.items() if isinstance(v, torch.Tensor)}


def per_structure(q, frames):
    n = np.cumsum([0] + [len(a) for a in frames])
    return np.array([float(q[n[i]:n[i + 1]].sum()) for i in range(len(frames))])


@pytest.fixture(scope="module")
def models():
    torch.set_default_dtype(torch.float64)
    plain = build(les_args("les_patched.yaml"))                       # dl 1, not yet patched
    patched = lp().patch_model(build(les_args("les_patched.yaml")))    # the same weights (the same seed), patched
    return plain, patched


def test_projection():
    """each structure's charges sum to zero; differences within a structure are kept; idempotent; 1-D and 2-D."""
    rng = np.random.default_rng(0)
    batch = torch.tensor([0] * 5 + [1] * 3 + [2] * 9)
    for shape in ((17,), (17, 2)):
        q = torch.tensor(rng.normal(size=shape))
        p = lp().zero_net_charge(q, batch)
        for s in range(3):
            m = batch == s
            assert torch.all(p[m].sum(0).abs() < 1e-14)
            assert torch.allclose(p[m] - p[m][0], q[m] - q[m][0], atol=1e-14)
        assert torch.allclose(lp().zero_net_charge(p, batch), p, atol=1e-15)
    q = torch.tensor(rng.normal(size=6))
    assert abs(float(lp().zero_net_charge(q).sum())) < 1e-15


def test_patch_marks_and_refuses(models):
    plain, patched = models
    assert type(plain.les) is Les and not lp().is_patched(plain)
    assert type(patched.les) is lp().ZeroNetChargeLes and lp().is_patched(patched)
    assert type(patched).__name__ == "MACELES"                        # mace-torch and the repo test this name
    assert lp().patch_model(patched) is patched                         # idempotent
    assert sorted(patched.state_dict()) == sorted(plain.state_dict())  # no state of its own
    with pytest.raises(TypeError):
        lp().patch_model(torch.nn.Linear(2, 2))
    fixed = build(dict(les_args("les_patched.yaml"), use_fixed_atomic_charges=True))
    with pytest.raises(ValueError):
        lp().patch_model(fixed)
    with pytest.raises(ValueError):
        lp().patch_model(patched, "molecule")                          # one mode per model
    with pytest.raises(ValueError):
        lp().patch_model(build(les_args("les_patched.yaml")), "atom")


def test_per_molecule_option():
    """zero_net_charge: molecule (exploratory, not the registered arm): every molecule's charges sum to zero, batched
    or alone; frames not in O, H, H order are refused."""
    torch.set_default_dtype(torch.float64)
    m = lp().patch_model(build(les_args("les_patched.yaml")), "molecule")
    frames = toy_set()
    out = run(m, frames)
    q = out["latent_charges"].numpy()
    assert np.abs(q.reshape(-1, 3).sum(1)).max() < 1e-15
    assert np.all(np.isfinite(out["forces"].numpy()))
    alone = run(m, [frames[3]], forces=False)
    assert np.allclose(alone["latent_charges"].numpy(), q[-len(frames[3]):], atol=1e-15)
    from ase import Atoms
    a = frames[1]
    with pytest.raises(ValueError):
        run(m, [Atoms("HOH" * (len(a) // 3), positions=a.get_positions())], forces=False)


def test_charges_sum_to_zero(models):
    plain, patched = models
    frames = toy_set()
    q0 = run(plain, frames, forces=False)["latent_charges"].numpy()
    q1 = run(patched, frames, forces=False)["latent_charges"].numpy()
    net0, net1 = per_structure(q0, frames), per_structure(q1, frames)
    assert np.all(np.abs(net0) > 1e-6)                                # the unpatched model's are not neutral
    assert np.all(np.abs(net1) < 1e-14 * max(1.0, np.abs(q0).sum()))
    n = np.cumsum([0] + [len(a) for a in frames])
    for i, a in enumerate(frames):                                    # the shift is the structure's own mean
        assert np.allclose(q1[n[i]:n[i + 1]], q0[n[i]:n[i + 1]] - net0[i] / len(a), atol=1e-15)
        alone = run(patched, [a], forces=False)                       # batching does not mix structures
        assert np.allclose(alone["latent_charges"].numpy(), q1[n[i]:n[i + 1]], atol=1e-14)
        assert float(alone["energy"][0]) == pytest.approx(float(run(patched, frames, False)["energy"][i]), abs=1e-12)


def test_dl_in_effect(models):
    _, patched = models
    s = lp().les_settings(patched)
    assert s["dl"] == 1.0 and s["les_dl"] == 1.0 and s["k_max"] == pytest.approx(2 * np.pi)
    assert s["legacy_ewald"] and s["sigma"] == 1.0 and s["remove_self_interaction"] and s["output_scale"] == 0.1
    assert s["zero_net_charge"] == "structure" and s["les_class"] == "ZeroNetChargeLes"
    cell = toy_set()[3]
    out = run(patched, [cell], forces=False)
    q, r, c = out["latent_charges"], torch.tensor(cell.get_positions()), torch.tensor(cell.cell.array)[None]
    e = {dl: float(Ewald(dl=dl, sigma=1.0)(q, r, c)[0][0]) for dl in (0.5, 1.0, 2.0)}
    assert float(out["les_energy"][0]) == pytest.approx(e[1.0], rel=1e-12, abs=1e-14)
    assert abs(e[1.0] - e[0.5]) < 1e-7 * abs(e[0.5])                   # converged at dl 1
    assert abs(e[2.0] - e[0.5]) > 1e-4 * abs(e[0.5])                   # and not at dl 2: dl matters here
    assert les_args("les.yaml")["dl"] == 2.0


def fd_check(model, a, h=1e-4, n_comp=None):
    """max |F + dE/dx| over the components (central differences), and max |F|."""
    out = run(model, [a])
    f = out["forces"].numpy()
    assert np.isfinite(float(out["energy"][0])) and np.all(np.isfinite(f))
    pos = a.get_positions()
    comps = [(i, k) for i in range(len(a)) for k in range(3)][:n_comp]
    err = 0.0
    for i, k in comps:
        e = []
        for d in (h, -h):
            b = a.copy()
            p = pos.copy()
            p[i, k] += d
            b.set_positions(p)
            e.append(float(run(model, [b], forces=False)["energy"][0]))
        err = max(err, abs(f[i, k] + (e[0] - e[1]) / (2 * h)))
    return err, np.abs(f).max()


def test_forces_are_minus_grad(models):
    plain, patched = models
    frames = toy_set()
    for a in (frames[1], frames[3]):                                  # a 4-molecule cluster; the periodic cell
        err, fmax = fd_check(patched, a, n_comp=None if len(a) < 20 else 36)
        assert err < 1e-6 * max(1.0, fmax), (err, fmax)
        f0, f1 = run(plain, [a])["forces"], run(patched, [a])["forces"]
        assert float((f1 - f0).abs().max()) > 1e-9                     # the projection reaches the forces


def test_unpatched_unchanged(tmp_path):
    """les.yaml is les.yaml; Les.forward and MACELES.forward are upstream's own; a model built from les.yaml is plain
    Les, and gives bit for bit the energy and forces of the same model built in a fresh process that never imports
    les_patch."""
    args = les_args("les.yaml")
    assert args == dict(use_atomwise=False, sigma=1.0, dl=2.0, remove_self_interaction=True, output_scale=0.1)
    from mace.modules import extensions
    lp()                                                              # imported here, on purpose
    assert Les.forward.__module__ == "les.les" and extensions.MACELES.forward.__module__ == "mace.modules.extensions"
    torch.set_default_dtype(torch.float64)
    m = build(args, seed=7)
    assert type(m.les) is Les and not lp().is_patched(m)
    out = run(m, [toy_set()[2]])
    here = np.concatenate([out["energy"].numpy().ravel(), out["forces"].numpy().ravel()])
    dest = str(tmp_path / "fresh.npy")
    code = f"""
import sys
sys.path.insert(0, {HERE!r})
import numpy as np, torch
import test_les_patch as T
torch.set_default_dtype(torch.float64)
out = T.run(T.build(T.les_args("les.yaml"), seed=7), [T.toy_set()[2]])
assert "les_patch" not in sys.modules
np.save({dest!r}, np.concatenate([out["energy"].numpy().ravel(), out["forces"].numpy().ravel()]))
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=_env(), timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert np.array_equal(np.load(dest), here)


def _env(**extra):
    """the environment of a child process: baselines/mace kept off its PYTHONPATH (it adds it itself, or must not
    have it)."""
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONNOUSERSITE="1")
    keep = [p for p in env.get("PYTHONPATH", "").split(os.pathsep)
            if p and os.path.abspath(p) != os.path.abspath(BASE)]
    env["PYTHONPATH"] = os.pathsep.join(keep)
    env.update(extra)
    return env


def test_save_and_load(models, tmp_path):
    """a saved patched model loads patched where les_patch is importable, and does not load where it is not."""
    _, patched = models
    path = str(tmp_path / "patched.model")
    torch.save(patched, path)
    frames = toy_set()
    code = f"""
import sys
sys.path.insert(0, {BASE!r})
import numpy as np, torch
from mace.calculators import MACECalculator
import les_patch
c = MACECalculator(model_paths={path!r}, device='cpu', default_dtype='float64', compute_stress=False)
m = c.models[0]
from ase.io import read
a = read({str(tmp_path / 'cell.extxyz')!r})
b = c._atoms_to_batch(a)
q = m(b.to_dict(), compute_force=False)['latent_charges'].detach().numpy()
print(les_patch.is_patched(m), les_patch.les_settings(m)['dl'], abs(q.sum()))
"""
    from ase.io import write
    write(str(tmp_path / "cell.extxyz"), frames[3])
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=_env(), timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    ok, dl, net = r.stdout.split()[-3:]
    assert ok == "True" and float(dl) == 1.0 and float(net) < 1e-13
    bare = f"import torch; torch.load({path!r}, weights_only=False)"
    r = subprocess.run([sys.executable, "-c", bare], capture_output=True, text=True, env=_env(), timeout=600,
                       cwd=str(tmp_path))
    assert r.returncode != 0 and "les_patch" in r.stderr


def _fake_runner(tmp_path):
    """mace_run_train and python stand-ins that print their arguments: train.sh's command lines, nothing trained."""
    d = tmp_path / "bin"
    d.mkdir(exist_ok=True)
    for name in ("mace_run_train", "python"):
        (d / name).write_text("#!/bin/sh\necho " + name + " \"$@\"\n")
        (d / name).chmod(0o755)
    return str(d)


def _train_sh(tmp_path, **env):
    base = dict(NAME="t", OUT=str(tmp_path / "out"), N0="0", SEED="0", EPOCHS="1", SWA="1", DEVICE="cpu")
    e = _env(**base, **env)
    e["PATH"] = _fake_runner(tmp_path) + os.pathsep + e["PATH"]
    return subprocess.run(["bash", os.path.join(BASE, "train.sh")], capture_output=True, text=True, env=e, cwd=REPO,
                          timeout=60)


def test_train_sh_selects(tmp_path):
    r = _train_sh(tmp_path, MODEL="MACELES")
    assert r.returncode == 0 and r.stdout.startswith("mace_run_train ")
    assert "--model=MACELES" in r.stdout and "--les_arguments=baselines/mace/les.yaml" in r.stdout
    r = _train_sh(tmp_path, MODEL="MACELES_PATCHED")
    assert r.returncode == 0 and r.stdout.startswith("python -u baselines/mace/les_patch.py ")
    assert "--model=MACELES " in r.stdout and "--les_arguments=baselines/mace/les_patched.yaml" in r.stdout
    for model, extra in (("MACELES", {}), ("MACELES_DIPOLE", {"DIPOLE": "1000"})):
        r = _train_sh(tmp_path, MODEL=model, LES="baselines/mace/les_patched.yaml", **extra)
        assert r.returncode == 1 and r.stdout == "" and "MACELES_PATCHED" in r.stderr


def _toy_labels(frames):
    """toy labels: the Coulomb energy (eV) and forces of TIP3P-like charges between different molecules."""
    k = 14.3996454784255
    for a in frames:
        q = np.tile([-0.834, 0.417, 0.417], len(a) // 3)
        r = a.get_positions()
        mol = np.arange(len(a)) // 3
        e, f = 0.0, np.zeros_like(r)
        for i in range(len(a)):
            for j in range(i + 1, len(a)):
                if mol[i] == mol[j]:
                    continue
                d = r[i] - r[j]
                x = np.linalg.norm(d)
                e += k * q[i] * q[j] / x
                f[i] += k * q[i] * q[j] * d / x ** 3
                f[j] -= k * q[i] * q[j] * d / x ** 3
        a.info["REF_energy"] = e
        a.arrays["REF_forces"] = f
    return frames


def test_training_entry(tmp_path):
    """train.sh's MODEL=MACELES_PATCHED path (les_patch.py around mace_run_train), 2 epochs of a tiny model on toy
    clusters: the saved models are patched, with dl 1; les.yaml is refused."""
    from ase.io import write
    train = _toy_labels([atoms(waters(n, seed=10 + i)) for i, n in enumerate((1, 2, 2, 3, 3, 4))])
    valid = _toy_labels([atoms(waters(n, seed=20 + i)) for i, n in enumerate((2, 3))])
    write(str(tmp_path / "train.extxyz"), train)
    write(str(tmp_path / "valid.extxyz"), valid)

    def cmd(les):
        return [sys.executable, os.path.join(BASE, "les_patch.py"), "--name=toy", f"--work_dir={tmp_path}",
                "--model=MACELES", f"--les_arguments={os.path.join(BASE, les)}",
                f"--train_file={tmp_path / 'train.extxyz'}", f"--valid_file={tmp_path / 'valid.extxyz'}",
                "--energy_key=REF_energy", "--forces_key=REF_forces", "--E0s={1: 0.0, 8: 0.0}", f"--r_max={R_MAX}",
                "--num_interactions=2", "--num_channels=8", "--max_L=1", "--correlation=2", "--batch_size=2",
                "--valid_batch_size=2", "--max_num_epochs=2", "--swa", "--start_swa=1", "--ema",
                "--default_dtype=float64", "--device=cpu", "--seed=0", "--save_cpu"]

    r = subprocess.run(cmd("les.yaml"), capture_output=True, text=True, env=_env(), timeout=900, cwd=str(tmp_path))
    assert r.returncode != 0 and "zero_net_charge" in (r.stderr + r.stdout)
    r = subprocess.run(cmd("les_patched.yaml"), capture_output=True, text=True, env=_env(), timeout=900,
                       cwd=str(tmp_path))
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    from mace.calculators import MACECalculator
    lp()                                                              # importable: baselines/mace on sys.path
    for name in ("toy.model", "toy_stagetwo.model"):
        c = MACECalculator(model_paths=str(tmp_path / name), device="cpu", default_dtype="float64",
                           compute_stress=False)
        m = c.models[0]
        assert lp().is_patched(m) and lp().les_settings(m)["dl"] == 1.0
        out = run(m, valid + toy_set()[3:])
        net = per_structure(out["latent_charges"].numpy(), valid + toy_set()[3:])
        assert np.all(np.abs(net) < 1e-13)
        assert np.all(np.isfinite(out["energy"].numpy())) and np.all(np.isfinite(out["forces"].numpy()))


def test_registered_mode_is_per_molecule():
    """Vadic, 10 Dec: the patched arm's latent charges are neutral per molecule (local), not per structure."""
    import yaml
    from pathlib import Path
    y = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "baselines" / "mace" / "les_patched.yaml"))
    assert y["zero_net_charge"] == "molecule" and y["dl"] == 1.0
