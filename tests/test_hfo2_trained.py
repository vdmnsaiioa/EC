"""The learned models on HfO2 (notes/hfo2-films.md section 14) with toy weights: the two LES settings are the water
ones but for what is said; the guard's bounds, what it refuses, and that it travels with the model; the answers in DFT's
box are the box's dipole's slope; and the reader's file is one the scorer takes.  Where torch, les and mace are."""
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

ONE, SC = les_args("les_hfo2_one.yaml"), les_args("les_hfo2_sc.yaml")


def toy(args, scale=8.0, seed=5):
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
    les_patch.patch_model(m, args["zero_net_charge"])
    return les_sc.patch_model(m, args["guard"]) if args.get("self_consistent") else m


def calculator(m, path):
    from mace.calculators import MACECalculator
    torch.save(m, path)
    return MACECalculator(model_paths=str(path), device="cpu", default_dtype="float64", compute_stress=False)


def test_the_settings():
    assert ONE == {**les_args("les_uiu_neutral_fine.yaml"), "zero_net_charge": "structure"}
    assert SC == {**ONE, "self_consistent": True, "guard": [1.6, 1.754, 1.3]}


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
