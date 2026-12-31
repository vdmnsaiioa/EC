"""baselines/mace/les_sc.py, neutral uiu's induced dipoles solved together, on toy waters and tiny untrained models:
  - the dipoles' field at each other is LES's own, and the energy is LES's own energy of all dipoles, the induced ones
    in, plus their cost u . alpha^-1 . u / 2; to first order in alpha it is the one-step energy;
  - the answers to a uniform field are the derivative of the dipole by that field (and Silberstein's for two atoms);
  - the guard leaves an atom of water's alpha alone and keeps the equations solvable for any other, whose rest answers
    in one step;
  - forces and their derivative by the parameters, against differences, open and periodic;
  - a slab by itself in vacuum does not depend on its box, and its dM_z/dx is its forces' answer to a field;
  - the model saves, loads and copies, keeps nothing from a pass, and only a neutral uiu is changed.
Runs where torch, les and mace-torch are installed (the mace-les / mace-polar envs); skipped elsewhere."""
import copy
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("les")
pytest.importorskip("mace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "baselines", "mace"))
from test_les_patch import atoms, les_args, waters                                     # noqa: E402
from test_les_uiu import BACKBONES, build, calculator                                  # noqa: E402

import les_patch                                                                       # noqa: E402
import les_sc                                                                          # noqa: E402
from les.module.ewald import Ewald                                                     # noqa: E402

L, D = 6.2, torch.float64


def ewald(together=False, **kw):
    e = Ewald(**kw)
    if together:
        e.__class__, e.answers = les_sc.SelfConsistentEwald, []
    return e


def liquid(n=8, seed=3):
    """(r, q, u, alpha (n, 3, 3)) of n toy waters: neutral molecules, random dipoles, alphas of an atom's size."""
    rng = np.random.default_rng(seed)
    r = torch.tensor(waters(n, spacing=3.1, seed=seed, jitter=0.1) + 0.8, dtype=D)
    v = torch.tensor(rng.normal(size=(3 * n, 3, 2)), dtype=D)
    a = torch.tensor(np.tile([0.07, 0.02, 0.02], n), dtype=D)[:, None, None] * torch.eye(3, dtype=D)
    return (r, torch.tensor(np.tile([-0.8, 0.4, 0.4], n), dtype=D), torch.tensor(rng.normal(size=(3 * n, 3)) * 0.05),
            a + 0.003 * torch.einsum("iak,ibk->iab", v, v))


BOX = {"cell": torch.eye(3, dtype=D)[None] * L, "open": torch.zeros(1, 3, 3, dtype=D)}


@pytest.mark.parametrize("box", BOX)
def test_against_les_itself(box, monkeypatch):
    monkeypatch.setattr(les_sc, "guarded", lambda x, _: x)                              # the bare equations
    r, q, u, a = liquid()
    one, two = ewald(), ewald(True)
    e = lambda m, u, a=None: m(q=q, r=r, cell=BOX[box], u=u, alpha=a)                                # noqa: E731
    E, _, ind = e(two, u, a)
    cost = 0.5 * torch.einsum("ic,icd,id->", ind, torch.linalg.inv(a), ind)
    assert float(E) == pytest.approx(float(e(one, u + ind)[0] + cost), abs=1e-10)                  # LES's own energy
    for h in (1e-3, 1e-4):                                                                         # the first order
        x, o = float(e(one, u, h * a)[0]), float(e(one, u)[0])
        assert abs(float(e(two, u, h * a)[0]) - x) < 5 * h * abs(x - o)
    assert abs(float(e(two, u, a)[0]) - float(e(one, u, a)[0])) > 1e-2                              # and not beyond it
    if box == "cell":                                                              # no eigenvalue above the self term
        assert float(torch.linalg.eigvalsh(two.dipole_tensor(r, BOX[box][0]))[-1]) < 3.8299


@pytest.mark.parametrize("box", BOX)
def test_answers_to_a_uniform_field(box):
    r, q, u, a = liquid(4)
    m = ewald(True)

    def dip(F):
        return m.solve({"field": F.expand(len(r), 3), "pot": torch.zeros(1, dtype=D)}, a, T)["u_induced"]
    m(q=q, r=r, cell=BOX[box], u=u, alpha=a)
    A = m.answers[0]
    from les.module.make_kernels import make_kernels
    T = (m.dipole_tensor(r, BOX[box][0]) if box == "cell"
         else make_kernels(r, 1.0, m.norm_factor / m.twopi)[2].permute(0, 2, 1, 3).reshape(3 * len(r), -1))
    for j in range(3):
        assert np.allclose(dip(torch.eye(3, dtype=D)[j]), A[:, :, j], atol=1e-13)
    S = A.sum(0)
    assert np.allclose(S, S.T, atol=1e-12) and not np.allclose(S, a.sum(0), atol=1e-3)


def test_one_inversion_is_enough():
    """solved()'s value and first and second derivatives, by the matrix too, are torch.linalg.solve's."""
    rng = np.random.default_rng(0)
    A0, dA, b0, db, w = (torch.tensor(rng.normal(size=x), dtype=D) for x in ((9, 9), (9, 9), (9, 2), (9, 2), (9, 2)))
    A0 = 4 * torch.eye(9, dtype=D) + 0.5 * A0

    def three(solve):
        t, s = (torch.zeros((), dtype=D, requires_grad=True) for _ in range(2))
        y = (w * solve(A0 + torch.sin(t + s) * dA + t * s * A0, b0 + torch.sin(t - s) * db)).sum()
        g = torch.autograd.grad(y, (t, s), create_graph=True)
        return [float(x) for x in (y, *g, *(h for f in g for h in torch.autograd.grad(f, (t, s), retain_graph=True)))]
    assert three(les_sc.solved) == pytest.approx(three(torch.linalg.solve), rel=1e-10, abs=1e-12)


def test_two_atoms_far_apart():
    """Silberstein (1917): along the axis 2 a / (1 - 2 a k / d^3), across it 2 a / (1 + a k / d^3)."""
    m, d, a, k = ewald(True), 9.0, les_sc.MID / les_sc.K_E, 90.4756 / (2 * np.pi)     # an alpha the guard keeps exactly
    r = torch.tensor([[0, 0, 0], [0, 0, d]], dtype=D)
    m(q=torch.tensor([0.3, -0.3], dtype=D), r=r, cell=BOX["open"], alpha=torch.full((2,), a, dtype=D))
    S = m.answers[0].sum(0).numpy()
    x = a * k / d ** 3
    assert np.allclose(np.diag(S), [2 * a / (1 + x), 2 * a / (1 + x), 2 * a / (1 - 2 * x)], rtol=1e-12)


def test_the_guard():
    """no read-out makes 1 - alpha T singular, an atom of water's alpha passes unchanged, and nothing folds back."""
    k, eye = les_sc.K_E, torch.eye(3, dtype=D)
    f = lambda x: les_sc.guarded(x[:, None, None] * eye / k)[:, 0, 0] * k                              # noqa: E731
    x = torch.linspace(-0.1, 2.3, 200, dtype=D)
    assert float((f(x) - x).abs().max()) < 0.03 and float((f(x[25:180]) - x[25:180]).abs().max()) < 0.006
    H = torch.diag(torch.tensor([0.15, 0.25, 0.85], dtype=D))[None] / k                # along O-H and across it
    assert float((les_sc.guarded(H) - H).abs().max()) * k < 0.01
    y = f(torch.linspace(-9, 11, 20001, dtype=D))
    assert bool((y[1:] >= y[:-1]).all()) and -0.41 < float(y[0]) < -0.39 and 2.69 < float(y[-1]) < 2.71
    r, m = liquid(seed=4)[0], ewald(True)
    T = m.dipole_tensor(r, BOX["cell"][0])
    for scale in (0.5, 2.0, 5.0, 50.0):                                                        # A^3, of random tensors
        a = torch.tensor(np.random.default_rng(int(10 * scale)).normal(size=(len(r), 3, 3)) * scale / k, dtype=D)
        g = les_sc.guarded((a + a.transpose(1, 2)) / 2)
        w = torch.linalg.eigvalsh(g) * k
        assert -0.706 < float(w.min()) and float(w.max()) < 3.007
        A = torch.eye(3 * len(r), dtype=D) - torch.einsum("icd,idj->icj", g, T.reshape(len(r), 3, -1)).reshape(T.shape)
        assert float(torch.linalg.svdvals(A)[-1]) > 0.1
    for x in (0.7 * eye, -2 * eye + 0.3):                                             # three equal eigenvalues, and out
        assert torch.autograd.gradgradcheck(lambda a: les_sc.guarded((a + a.transpose(1, 2)) / 2) * k,
                                            ((x / k)[None].requires_grad_(True),))


def model(seed=0, scale=1.0):
    """a tiny neutral uiu, its dipoles solved together; scale: on its latent polarisabilities, to make them matter."""
    m = build(les_args("les_uiu_neutral_sc.yaml"), *BACKBONES["r6"], seed=seed)
    m.les_alpha_scale *= scale
    return les_sc.patch_model(les_patch.patch_model(m, "molecule"))


def boxed(pos, gap=0.0):
    return atoms(pos + [0, 0, gap / 2], cell=np.diag([L, L, L + gap]))


def test_a_read_out_far_out_answers_in_one_step():
    """what the guard leaves of alpha is LES's own one step: the energy has the slope -E^2 / 2 far out, no dead end, and
    the answers to a uniform field are still the dipoles' derivative by it."""
    r, q, u, a = liquid(4)
    one, two = ewald(), ewald(True)
    E = one(q=q, r=r, cell=BOX["cell"], u=u, alpha=torch.zeros(len(r), dtype=D))[0]

    def far(m, x):
        al = torch.full((len(r),), x / les_sc.K_E, dtype=D)
        return float((m(q=q, r=r, cell=BOX["cell"], u=u, alpha=al)[0] - E)[0])
    assert far(two, -20.0) - far(two, -21.0) == pytest.approx(far(one, -20.0) - far(one, -21.0), rel=1e-6)
    assert abs(far(two, 0.02) / far(one, 0.02) - 1) < 0.03 and abs(far(two, 1.0) / far(one, 1.0) - 1) > 0.05
    two.answers = []
    al = torch.full((len(r),), -3.0 / les_sc.K_E, dtype=D)
    two(q=q, r=r, cell=BOX["cell"], u=u, alpha=al)
    T, z = two.dipole_tensor(r, BOX["cell"][0]), torch.tensor([0, 0, 1.0], dtype=D)
    d = two.solve({"field": z.expand(len(r), 3), "pot": torch.zeros(1, dtype=D)}, les_sc.matrix(al), T)["u_induced"]
    assert np.allclose(d, two.answers[0][:, :, 2], atol=1e-13)


def test_config():
    assert les_args("les_uiu_neutral_sc.yaml") == {**les_args("les_uiu_neutral.yaml"), "self_consistent": True}
    for name in ("les_uiu_neutral", "les_uiu_neutral_sc"):                              # dl alone for the finer sum
        assert les_args(f"{name}_fine.yaml") == {**les_args(f"{name}.yaml"), "dl": 1.25}


@pytest.mark.parametrize("periodic", [True, False])
def test_forces_and_their_derivative(periodic, tmp_path):
    m = model(seed=1, scale=8.0)
    calc = calculator(m, tmp_path)
    m = calc.models[0]
    for p in m.parameters():
        p.requires_grad_(True)
    pos = waters(4 if periodic else 3, spacing=3.1, seed=5, jitter=0.1) + 0.8

    def run(x, training=False):
        at = boxed(x) if periodic else atoms(x)
        return m(calc._atoms_to_batch(at).to_dict(), training=training, compute_force=True)
    out = run(pos, True)
    F, h = out["forces"], 1e-4
    a = out["latent_alphas"].detach().numpy().sum(0) * 14.4 / len(pos)
    assert np.abs(a).max() > 0.05                                                      # A^3 an atom: enough to matter
    for i, j in ((0, 2), (4, 0), (8, 1)):
        d = np.zeros_like(pos)
        d[i, j] = h
        e = [float(run(pos + s * d)["energy"].detach()) for s in (1, -1)]
        assert float(F[i, j]) == pytest.approx(-(e[0] - e[1]) / (2 * h), abs=2e-7)
    v = torch.tensor(np.random.default_rng(0).normal(size=pos.shape))
    names = [n for n, _ in m.named_parameters() if n.startswith("les_") and n.endswith(("weight", "bias"))]
    ps = dict(m.named_parameters())
    g = dict(zip(names, torch.autograd.grad((F * v).sum(), [ps[n] for n in names], allow_unused=True)))
    seen = 0
    for n in names:                                                        # each long-range read-out's largest slope
        if g[n] is None or float(g[n].abs().max()) == 0:
            continue
        k, p = int(g[n].abs().argmax()), ps[n].data.reshape(-1)
        old, f = float(p[k]), []
        for s in (1, -1):
            p[k] = old + s * h
            f.append(float((run(pos)["forces"].detach() * v).sum()))
        p[k] = old
        assert float(g[n].reshape(-1)[k]) == pytest.approx((f[0] - f[1]) / (2 * h), rel=1e-4, abs=1e-7), n
        seen += "alpha" in n
    assert seen >= 2


def test_isolated_slab(tmp_path):
    """by itself in vacuum: the same energy, forces, dipole, dM_z/dx and polarisability in any box; without isolated()
    not."""
    m = model(seed=2, scale=8.0)
    calc = calculator(m, tmp_path)
    m, pos, out = calc.models[0], waters(4, spacing=3.1, seed=7, jitter=0.1) + 0.8, {}
    m.les.ewald.dl, m.les.ewald.k_sq_max = 1.0, (2 * np.pi) ** 2      # converged: at dl 2 A 1e-5 eV hang on the k grid

    def read(gap, isolated):
        d = calc._atoms_to_batch(boxed(pos, gap)).to_dict()
        d["positions"].requires_grad_(True)
        r = m(d, compute_force=True, training=True)
        q, u = r["latent_charges"].reshape(-1), r["latent_dipoles"].reshape(-1, 3)
        M = (q * d["positions"][:, 2]).sum() + u[:, 2].sum()
        dM = torch.autograd.grad(M, d["positions"])[0]
        return [x.detach().numpy() for x in (r["energy"], r["forces"], M, dM, r["latent_alphas"].sum(0)[2, 2])]
    for gap in (20.0, 60.0):
        out[gap, False] = read(gap, False)
        with les_sc.isolated(m) as on:
            assert on
            out[gap, True] = read(gap, True)
    assert "slab" not in vars(m.les.ewald) and not m.les.ewald.slab
    for i in range(5):
        a, b, c, d = (np.asarray(out[g, s][i]) for s in (True, False) for g in (20.0, 60.0))
        assert np.abs(a - b).max() < 1e-4 * np.abs(c - d).max() + 1e-9, i


def test_a_slabs_forces_in_a_field():
    """dM_z/dx of the slab by itself is what a field E along z adds to its forces, per E: the field's work on charges
    and permanent dipoles is put in by hand, its action on the induced ones through solve()."""
    r, q, u, a = liquid(4, seed=7)
    m = ewald(True)
    m.slab, solve = True, m.solve
    cell = torch.diag(torch.tensor([L, L, L + 20.0], dtype=D))[None]

    def run(E):
        x = r.clone().requires_grad_(True)
        z = torch.tensor([0.0, 0.0, E], dtype=D)
        m.solve = lambda out, al, T, f: solve(out, al, T, f + z)
        e, _, ind = m(q=q, r=x, cell=cell, u=u, alpha=a)
        M0 = (q * x[:, 2]).sum() + u[:, 2].sum()
        F = -torch.autograd.grad(e.sum() - E * M0, x, retain_graph=True)[0]
        return F.numpy(), torch.autograd.grad(M0 + ind[:, 2].sum(), x)[0].numpy()
    h = 1e-3
    got = (run(h)[0] - run(-h)[0]) / (2 * h)
    assert np.abs(got - run(0.0)[1]).max() < 1e-6 * np.abs(got).max()
    assert np.abs(got.sum(0)).max() < 1e-9                                            # a neutral slab as a whole: none


def test_saved_and_copied(tmp_path):
    m = model(seed=3)
    b = calculator(m, tmp_path)._atoms_to_batch(atoms(waters(3, seed=6))).to_dict()
    e = float(m(b, compute_force=False)["energy"].detach())
    assert "answers" not in vars(m.les.ewald)
    c = copy.deepcopy(m)                                                             # after a pass: nothing of it kept
    torch.save(m, tmp_path / "a.model")
    s = torch.load(tmp_path / "a.model", map_location="cpu", weights_only=False)
    for x in (c, s):
        assert les_sc.is_self_consistent(x) and x.les.neutral_per == "molecule" and type(x).__name__ == "MACELES"
        assert float(x(b, compute_force=False)["energy"].detach()) == pytest.approx(e, abs=1e-12)
    st = les_patch.les_settings(m)
    assert st["les_class"] == "SelfConsistentLes" and st["zero_net_charge"] == "molecule" and st["legacy_ewald"]
    plain = les_patch.patch_model(build(les_args("les_uiu_neutral.yaml"), *BACKBONES["r6"], seed=3), "molecule")
    assert set(plain.state_dict()) == set(m.state_dict())                              # no parameter or buffer more
    assert not les_sc.is_self_consistent(plain)
    with les_sc.isolated(plain) as on:
        assert not on and "slab" not in vars(plain.les.ewald)
    b2 = calculator(plain, tmp_path)._atoms_to_batch(boxed(waters(4, seed=6) + 0.8)).to_dict()
    a = [float(x(b2, compute_force=False)["energy"].detach()) for x in (plain, m)]
    assert a[0] != a[1] and a[0] == pytest.approx(a[1], abs=1e-2)                     # the same read-outs, near alpha 0


def test_only_a_neutral_uiu():
    with pytest.raises(TypeError):
        les_sc.patch_model(build(les_args("les_uiu.yaml"), *BACKBONES["r6"]))
    with pytest.raises(ValueError):
        les_sc.patch_model(les_patch.patch_model(build(les_args("les.yaml"), *BACKBONES["r6"]), "molecule"))
    m = model()
    assert les_sc.patch_model(m) is m
    b = {"q": torch.zeros(3, dtype=D), "r": torch.eye(3, dtype=D), "cell": BOX["open"]}
    with pytest.raises(ValueError):
        ewald(True)(**b, alpha=torch.ones(3, dtype=D), e_ext=torch.ones(3, dtype=D))
