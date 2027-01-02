"""MACELES-uiu trained with every read-out in the optimiser (Phase B, 24 Dec 2026): mace_run_train with one change, made
here without editing mace-torch.

    python baselines/mace/train_uiu.py <mace_run_train's arguments> --model=MACELES --les_arguments=<les_uiu.yaml>

mace-torch 0.3.18 at the pinned commit (7215fad) builds MACELES's latent dipole and polarisability read-outs but leaves
them out of the optimiser's parameter groups, and get_params_options refuses the model for it. Its authors added them on
6 Dec 2026 (ACEsuit/mace ba5ea86, "Register multipolar MACELES readouts in optimizer groups"); this file gives them the
same groups in the pinned version: each its own, at the run's learning rate, no weight decay. The model saved is
mace-torch's own MACELES: a fresh process loads it without this file.

The published models were trained before that change, with these read-outs left at their random initial values: the
dipole read-outs of five of them (ChengUCB/extended_les_fit d407ec5, MLIPs/MACE-LES: water u, uiq, uiqiu and uiu, and
interfacial_water uiu, two training sets) are bit-identical. So our arm trains what theirs held fixed.

A LES yaml with zero_net_charge (les_uiu_neutral.yaml) also gets les_patch.py's constraint, applied where the model is
built, fresh or restarted. Such a model pickles its les as les_patch.ZeroNetChargeLes: loading it needs baselines/mace
on sys.path, as every script here has.  With self_consistent besides (les_uiu_neutral_sc.yaml) its induced dipoles are
solved together, by les_sc.py.

ONE NUMBER GIVEN (2 Jan 2027; notes/hfo2-films.md section 15).  Energies and forces fix how charges pull on each other
through the material, Z / sqrt(eps_inf), and leave the two apart.  A LES yaml with eps_inf gives the second: the loss
gets eps_weight (100) times the forces weight's share of its start (1000) times the square of the relative error of the
mean chi = eps_inf - 1 over a batch's bulk cells (OneNumber), the model's own chi, sum alpha / (eps_0 V), from the same
pass.  Films and clusters have none and are left out.  For a model whose dipoles are solved together: in one step a chi
above 1 would turn the field inside round.
"""
import importlib
import logging
import math
import sys
import time

import torch
from mace.cli import run_train

READOUTS = ("les_u_readouts", "les_quad_1o_readouts", "les_quad_2e_readouts", "les_alpha_readouts",
            "les_alpha_1o_readouts", "les_alpha_2e_readouts", "les_kappa_readouts")    # ba5ea86's list
_get_params_options = run_train.get_params_options
_configure_model = run_train.configure_model


K_E = 14.3996454784255                                                                 # eV A / e^2
DENSE, FORCES, SHOW = 20.0, 1000.0, 500         # A^3 an atom: a bulk cell has less; the weight's unit; steps a log line


class OneNumber:
    """the loss term of eps_inf (see the top), for a batch the model has just answered."""

    def __init__(self, eps_inf, weight=100.0):
        self.chi, self.weight, self.seen = float(eps_inf) - 1.0, float(weight), []
        if self.chi <= 0 or self.weight <= 0:
            raise ValueError(f"eps_inf {eps_inf} and weight {weight}?")

    def chis(self, out, batch):
        """chi of the batch's bulk cells, with the graph."""
        n, V = batch["ptr"][1:] - batch["ptr"][:-1], torch.linalg.det(batch["cell"].reshape(-1, 3, 3)).abs()
        a = out["latent_alphas"].reshape(len(batch["batch"]), -1)
        a = a[:, 0] if a.shape[1] == 1 else a[:, [0, 4, 8]].sum(1) / 3
        total = torch.zeros(len(n), dtype=a.dtype, device=a.device).index_add(0, batch["batch"], a)
        bulk = (V > 1.0) & (V < DENSE * n)
        return total[bulk] * 4 * math.pi * K_E / V[bulk]

    def __call__(self, out, batch, forces_weight):
        chi = self.chis(out, batch)
        if not len(chi):
            return 0.0
        self.seen.append(float(chi.mean().detach()))
        if len(self.seen) == SHOW:
            logging.info(f"train_uiu.py: eps_inf {1 + sum(self.seen) / SHOW:.3f} over the last {SHOW} batches' bulk "
                         f"cells ({1 + self.chi:.3f} given)")
            self.seen = []
        return self.weight * forces_weight / FORCES * (chi.mean() / self.chi - 1) ** 2


def step_with(term):
    """mace.tools.train.take_step with the term in the loss that is differentiated; the loss reported is without it."""
    from mace.tools.torch_tools import to_numpy

    def take_step(model, loss_fn, batch, optimizer, ema, output_args, max_grad_norm, device):
        t0 = time.time()
        batch = batch.to(device)
        d = batch.to_dict()
        optimizer.zero_grad(set_to_none=True)
        out = model(d, training=True, compute_force=output_args["forces"], compute_virials=output_args["virials"],
                    compute_stress=output_args["stress"])
        loss = loss_fn(pred=out, ref=batch)
        (loss + term(out, d, float(loss_fn.forces_weight))).backward()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        optimizer.step()
        if ema is not None:
            ema.update()
        return loss, {"loss": to_numpy(loss), "time": time.time() - t0}
    return take_step


def configure_model(args, *a, **kw):
    """mace-torch's, with les_patch.py's neutral charges, les_sc.py's dipoles and OneNumber where the LES yaml asks for
    them."""
    model, output_args = _configure_model(args, *a, **kw)
    mode, together = ((args.les_arguments or {}).get(k) for k in ("zero_net_charge", "self_consistent"))
    if mode is not None:
        import les_patch                                             # by this name: the saved model pickles its class
        les_patch.patch_model(model, mode)
        logging.info(f"train_uiu.py: latent charges neutral per {mode} ({les_patch.les_settings(model)})")
    if together:
        import les_sc
        les_sc.patch_model(model, args.les_arguments.get("guard"))
        logging.info(f"train_uiu.py: induced dipoles solved together ({les_patch.les_settings(model)})")
    eps = (args.les_arguments or {}).get("eps_inf")
    if eps is not None:
        if not together:
            raise SystemExit("eps_inf in the loss is for dipoles solved together (self_consistent: True)")
        train = importlib.import_module("mace.tools.train")       # the module; the attribute of that name is a function
        assert callable(train.take_step)
        train.take_step = step_with(OneNumber(eps, args.les_arguments.get("eps_weight", 100.0)))
        logging.info(f"train_uiu.py: eps_inf = {float(eps):.3f} in the loss, one number")
    return model, output_args


def get_params_options(args, model):
    """mace-torch's groups plus one for each of MACELES's multipole read-outs that it leaves out."""
    if type(model).__name__ != "MACELES" or not getattr(model, "use_induced_dipoles", False):
        raise SystemExit("train_uiu.py trains MACELES with use_induced_dipole (baselines/mace/les_uiu.yaml) only")
    extra = {n: list(getattr(model, n).parameters()) for n in READOUTS if hasattr(model, n)}
    extra = {n: p for n, p in extra.items() if p}
    every = [p for ps in extra.values() for p in ps]
    if not all(p.requires_grad for p in every):
        raise SystemExit("a multipole read-out is frozen already")
    for p in every:                                                  # off for mace-torch's check of unclaimed ones
        p.requires_grad_(False)
    try:
        options = _get_params_options(args, model)
    finally:
        for p in every:
            p.requires_grad_(True)
    claimed = {id(p) for g in options["params"] for p in g["params"]}
    for n, ps in extra.items():                                      # a mace-torch that has ba5ea86 claims them itself
        ps = [p for p in ps if id(p) not in claimed]
        if ps:
            options["params"].append({"name": n, "params": ps, "weight_decay": 0.0})
            logging.info(f"train_uiu.py: {n} in the optimiser ({sum(p.numel() for p in ps)} parameters)")
    left = [n for n, p in model.named_parameters()
            if p.requires_grad and id(p) not in {id(x) for g in options["params"] for x in g["params"]}]
    if left:
        raise SystemExit(f"parameters outside the optimiser: {left}")
    return options


def main():
    run_train.get_params_options = get_params_options
    run_train.configure_model = configure_model
    run_train.main()


if __name__ == "__main__":
    sys.exit(main())
