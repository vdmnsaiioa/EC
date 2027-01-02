"""The learned models on HfO2 (notes/hfo2-films.md sections 14 to 16) with toy weights: the LES settings are the water
ones but for what is said; the guard's bounds, what it refuses, and that it travels with the model; the answers in DFT's
box are the box's dipole's slope; the reader's file is one the scorer takes; the one number of section 15: the model's
own eps_inf, of bulk cells alone, and the steps take it where it is told; and the response labels of section 16: the
Born charges that the loss sees are the reader's, and the steps lower it.  Where torch, les and mace are."""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("les")
pytest.importorskip("mace")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(REPO, "baselines", "mace"), HERE]
from test_les_patch import les_args                                                    # noqa: E402

import hfo2_read as RD                                                                 # noqa: E402
import hfo2_film as HF                                                                 # noqa: E402  (its path's)
import les_patch                                                                       # noqa: E402
import les_sc                                                                          # noqa: E402
from large_cell import answers, latent                                                 # noqa: E402

ONE, SC, SCE = (les_args(f"les_hfo2_{a}.yaml") for a in ("one", "sc", "sce"))


def toy(args, scale=8.0, seed=5):
    m = fresh(args, scale, seed)
    les_patch.patch_model(m, args["zero_net_charge"])
    return les_sc.patch_model(m, args["guard"]) if args.get("self_consistent") else m


def fresh(args, scale=8.0, seed=5):
    """as mace-torch builds it."""
    from e3nn import o3
    from mace import modules
    from mace.modules.extensions import MACELES
    torch.manual_seed(seed)
    blk = modules.interaction_classes["RealAgnosticResidualInteractionBlock"]
    m = MACELES(les_arguments=dict(args), r_max=5.0, num_bessel=4, num_polynomial_cutoff=5, max_ell=2,
                interaction_cls=blk, interaction_cls_first=blk, num_interactions=2, num_elements=2,
                hidden_irreps=o3.Irreps("4x0e+4x1o"), MLP_irreps=o3.Irreps("4x0e"), gate=torch.nn.functional.silu,
                atomic_energies=np.zeros(2), avg_num_neighbors=40.0, atomic_numbers=[8, 72], correlation=2,
                atomic_inter_scale=1.0, atomic_inter_shift=0.0).double()
    with torch.no_grad():                                  # with this seed 2.2 A^3 on Hf and 1.9 on O, as in HfO2
        for p in m.les_alpha_readouts.parameters():
            p.mul_(scale)
        for p in m.les_alpha_1o_readouts.parameters():                                      # and tensors, not numbers
            p.mul_(40.0)
    return m


def calculator(m, path):
    from mace.calculators import MACECalculator
    torch.save(m, path)
    return MACECalculator(model_paths=str(path), device="cpu", default_dtype="float64", compute_stress=False)


def test_the_settings():
    assert ONE == {**les_args("les_uiu_neutral_fine.yaml"), "zero_net_charge": "structure"}
    assert SC == {**ONE, "self_consistent": True, "guard": [1.6, 1.754, 1.3]}
    assert SCE == {**SC, "eps_inf": RD.EPS_INF, "eps_weight": 100.0}
    fine = les_args("les_uiu_neutral_sc_fine.yaml")
    assert les_args("les_uiu_neutral_sc_fine_eps.yaml") == {**fine, "eps_inf": 1.753, "eps_weight": 100.0}


def test_one_number(tmp_path, monkeypatch):
    import types
    import train_uiu as TU
    m, term = toy(SC), TU.OneNumber(3.0)
    calc, bulk, film = calculator(m, tmp_path / "m.model"), HF.unit("bulk", 0), HF.unit("film", 0)
    u = {k: RD.atoms_of(v["x"], v["cell"], v["hf"]) for k, v in (("bulk", bulk), ("film", film))}
    d, out = answers(calc, u["bulk"], False)
    chi = float(term.chis(out, d)[0])
    assert chi == pytest.approx(4 * np.pi * RD.one(calc, u["bulk"], True)[2].mean() / np.linalg.det(bulk["cell"]))
    assert float(term(out, d, 100.0)) == pytest.approx(10.0 * (chi / 2.0 - 1) ** 2)            # stage two's tenth
    assert abs(chi / 2.0 - 1) > 0.3                                                       # far off to begin with
    d, out = answers(calc, u["film"], False)
    assert len(term.chis(out, d)) == 0 and term(out, d, 1000.0) == 0.0                     # a film has no eps_inf

    class Loss(torch.nn.Module):
        forces_weight = torch.tensor(1000.0)

        def forward(self, pred, ref):
            return 1e-6 * (pred["forces"] ** 2).mean()
    step, model = TU.step_with(term), calc.models[0]
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    from mace.tools import torch_tools
    with torch_tools.default_dtype("float64"):
        for _ in range(40):
            step(model, Loss(), calc._atoms_to_batch(u["bulk"]), opt, None,
                 {"forces": True, "virials": False, "stress": False}, 10.0, "cpu")
    assert 1 + np.mean(term.seen[-5:]) == pytest.approx(3.0, abs=0.1)
    import importlib
    train = importlib.import_module("mace.tools.train")
    monkeypatch.setattr(train, "take_step", train.take_step)
    monkeypatch.setattr(TU, "_configure_model", lambda args, *a, **kw: (fresh(ONE), {}))
    TU.configure_model(types.SimpleNamespace(les_arguments=SCE))
    assert train.take_step.__qualname__.startswith("step_with")
    with pytest.raises(SystemExit, match="solved together"):
        TU.configure_model(types.SimpleNamespace(les_arguments={**ONE, "eps_inf": 5.0}))


@pytest.mark.parametrize("args", (ONE, SC), ids=("one", "sc"))
def test_response_labels(args, tmp_path, monkeypatch):
    import train_resp as TR
    monkeypatch.chdir(REPO)
    z = np.load("results/hfo2/response_thin.npz")
    o, film = z["offsets"], HF.unit("film", 2)
    assert len(o) == 17 and np.array_equal(z["x"][o[14]:o[15]], film["x"])
    assert np.abs(np.add.reduceat(z["Z"], o[:-1]).round(6)).max() < 2e-3                         # the sum rule
    model = toy(args)
    calc, ions = calculator(model, tmp_path / "m.model"), TR.Ions("results/hfo2/response_thin.npz", model, "cpu")
    with_all = RD.born(calc, film["x"], film["cell"], np.where(film["hf"], 72, 8), film=True)
    for c, j in ((3, 2), (20, 0), (11, 1)):
        near, Z, eps = ions.values(model, 14, j, c, False)
        near = near.numpy()
        assert near[c] and 3 <= near.sum() <= 10
        assert np.abs(Z.detach().numpy() - with_all[j][near]).max() < 0.02 * np.abs(with_all).max()
    _, out = answers(calc, RD.atoms_of(film["x"], film["cell"], film["hf"]), False)
    a = out["latent_alphas"].detach().numpy().reshape(24, 3, 3).sum(0) * les_sc.K_E
    assert np.allclose(eps.detach().numpy(), np.eye(3) + 4 * np.pi * a / np.linalg.det(film["cell"]))

    class Loss:
        forces_weight = torch.tensor(1000.0)
    for p in model.parameters():
        p.requires_grad_(True)
    term, opt = TR.Term("results/hfo2/response_bulk.npz", 1.0, every=1), torch.optim.Adam(model.parameters(), lr=0.03)
    from mace.tools import torch_tools
    with torch_tools.default_dtype("float64"):
        for _ in range(120):
            opt.zero_grad(set_to_none=True)
            term.backward(model, Loss(), "cpu")
            opt.step()
    log = [c for _, c in term.log]
    assert len(log) == 120 and np.mean(log[-15:]) < 0.25 * np.mean(log[:15])


def test_the_guard(tmp_path):
    lo, hi = les_sc.bounds(SC["guard"])
    assert -0.46 < lo < -0.44 and 3.64 < hi < 3.66 < les_sc.HIGHEST
    rng = np.random.default_rng(0)
    a = torch.tensor(rng.normal(size=(400, 3, 3)) * rng.choice([0.3, 3, 30], 400)[:, None, None])
    a = (a + a.transpose(1, 2)) / 2 / les_sc.K_E
    w = torch.linalg.eigvalsh(les_sc.guarded(a, SC["guard"])) * les_sc.K_E
    assert lo < float(w.min()) and float(w.max()) < hi
    mild = torch.diag_embed(torch.tensor(rng.uniform(0.5, 2.6, (50, 1)) + rng.uniform(-0.4, 0.4, (50, 3)))) / les_sc.K_E
    assert float((les_sc.guarded(mild, SC["guard"]) - mild).abs().max()) * les_sc.K_E < 0.05
    E = les_sc.SelfConsistentEwald(sigma=1.0, dl=1.25)                      # nothing it lets through can blow up
    for w_, k in (("film", 0), ("film", 9)):
        u = HF.unit(w_, k)
        t = torch.linalg.eigvalsh(E.dipole_tensor(torch.tensor(u["x"]), torch.tensor(u["cell"]))) / les_sc.K_E
        assert float(t[-1]) < 1 / hi and float(t[0]) > -1 / abs(lo) / 2
    m = toy(SC)
    assert calculator(m, tmp_path / "m.model").models[0].les.ewald.guard == tuple(SC["guard"])
    water = toy({**SC, "guard": None})
    assert water.les.ewald.guard == (les_sc.MID, les_sc.WIDE, les_sc.SKEW)
    for g in ([2.0, 1.754, 1.3], [1.0, 1.754, 1.3]):
        with pytest.raises(ValueError, match="not safe"):
            les_sc.patch_model(toy(ONE), g)


def test_the_answers_in_dfts_box(tmp_path):
    calc, u, h = calculator(toy(SC), tmp_path / "m.model"), HF.unit("film", 0), 1e-3
    kinds = np.where(u["hf"], 72, 8)

    def dipole(x):
        at, q, d = latent(calc, x, u["cell"], kinds)
        return (q.detach().numpy() @ x + d.detach().numpy().sum(0))[2], float(q.detach().sum())
    r = RD.in_dfts_box(calc, calc, u)
    e = np.diag(r["eps"])
    assert abs(r["charge"]) < 1e-9 and e[0] > 1.7 and 1.15 < e[2] < 1.35                    # DFT: 2.05, 2.05, 1.25
    for i, c in ((3, 2), (20, 0), (11, 2)):
        x = np.repeat(u["x"][None], 2, 0)
        x[:, i, c] += [h, -h]
        slope = (dipole(x[0])[0] - dipole(x[1])[0]) / (2 * h)
        assert r["Z"][2, i, c] == pytest.approx(slope, abs=2e-4 + 1e-3 * abs(slope))


@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, HF.NEW)), reason="no faces here")
def test_the_readers_file(tmp_path, monkeypatch):
    import hfo2_blind as BL
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(HF, "PRED", str(tmp_path))
    monkeypatch.setattr(HF, "SETS", {**HF.SETS, "film": 1, "new": 1})
    monkeypatch.setattr(BL, "SETS", {"new": [("new", 0)], "thicker": [("film", 0)]})
    for name, args in (("hf_bulk_one_s0", ONE), ("hf_bulk_sc_s0", SC)):
        torch.save(toy(args), tmp_path / f"{name}_stagetwo.model")
        monkeypatch.setattr(sys, "argv", ["x", "trained", str(tmp_path / f"{name}_stagetwo.model"), "--device", "cpu",
                                          "--cells", "1"])
        RD.main()
        x = BL.arm(str(tmp_path / f"{name}.npz"))
        z = np.load(tmp_path / f"{name}.npz")
        assert set(x) == {("new", 0), ("film", 0)} and ("told" in x[("new", 0)]) == (args is ONE)
        assert z["cell_Z"].shape == (1, 3, 96, 3) and z["cell_chi"][0] > 0.2
        if args is ONE:                                                    # the atoms' own tensors, summed; one step
            seen, u, calc = [], HF.unit("new", 0), calculator(toy(ONE), tmp_path / "again.model")
            calc.models[0].les.register_forward_pre_hook(
                lambda _, a, kw, seen=seen: seen.append(kw["latent_alphas"].detach()), with_kwargs=True)
            answers(calc, RD.atoms_of(u["x"], u["cell"], u["hf"]), False)
            w = seen[-1].reshape(24, 3, 3).sum(0).diagonal().numpy() * les_sc.K_E
            assert np.allclose(z["new0_alphas"], [w[:2].mean(), w[2]]) and abs(w[0] / w[2] - 1) > 0.01
        assert x[("film", 0)]["fields"]["told nothing"].shape == (3, 24, 3) and np.isfinite(x[("film", 0)]["E"])
