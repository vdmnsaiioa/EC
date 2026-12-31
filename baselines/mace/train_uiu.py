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
"""
import logging
import sys

from mace.cli import run_train

READOUTS = ("les_u_readouts", "les_quad_1o_readouts", "les_quad_2e_readouts", "les_alpha_readouts",
            "les_alpha_1o_readouts", "les_alpha_2e_readouts", "les_kappa_readouts")    # ba5ea86's list
_get_params_options = run_train.get_params_options
_configure_model = run_train.configure_model


def configure_model(args, *a, **kw):
    """mace-torch's, with les_patch.py's neutral charges and les_sc.py's dipoles where the LES yaml asks for them."""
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
