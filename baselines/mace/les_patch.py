"""MACE-LES, patched (Phase A; notes/programme-plan.md section 4.2, notes/e4-a2-registration.md section 3): MACE-LES
with its latent charges made neutral in every water molecule (Vadic, 10 Dec; per structure is the exploratory mode), and
LES's dl at 1 A (the latter is configuration only: les_patched.yaml).

    python baselines/mace/les_patch.py <mace_run_train's arguments> --model=MACELES \
        --les_arguments=baselines/mace/les_patched.yaml          # what train.sh runs for MODEL=MACELES_PATCHED

THE CONSTRAINT (`zero_net_charge: structure`, first proposed; exploratory since 10 Dec).  For every structure s of N_s atoms,
q_i <- q_i - (sum_{j in s} q_j) / N_s: the same shift on every atom of the structure, O and H alike.  It is applied
inside the model, to the charges MACELES hands LES, before LES's long-range energy.  So the energy, the forces and the
stress (autograd through the projection, which is linear), the "latent_charges" output (eval.py's net charges and
dipoles, response.py's and train_dipole.py's sum_i q_i r_i) and LES's BEC all see neutral charges.  LES 0.2.0 and
mace-torch 0.3.18 have no such option (LES's BEC has remove_mean, for the BEC alone).
  The shift is not local: an atom's charge depends on every atom of its structure, however far.  Two clusters 1000 A
apart get other shifts together than alone, so E(AB) - E(A) - E(B) does not vanish (job 19's T0a): it is the shift's
change times the sum of the potentials each cluster's own charges make at its atoms.
  `zero_net_charge: molecule` (the patched arm's, Vadic, 10 Dec) instead makes every molecule neutral: rigid waters,
the atoms O, H, H in order (scripts/e4_data.py's frames; anything else is refused).  That constraint is local: about
1e-7 kcal/mol at 1000 A.  Ions (A2b) will need each ion as its own group at its declared charge.

THE HOOK.  mace-torch's MACELES.forward calls self.les(latent_charges=..., batch=data["batch"],
atomic_numbers=data["atomic_numbers"], ...), self.les a les.Les, every argument by keyword.  ZeroNetChargeLes is
les.Les with one change at the top of its forward: those charges are projected.  patch_model(model) turns a built
MACELES's les into one by changing its class (and setting the mode, neutral_per, a plain attribute): ZeroNetChargeLes
adds no parameter or buffer, so state dicts, checkpoints (--restart_latest), EMA and SWA are untouched, and type(model)
stays MACELES (mace-torch and this repo test the model's class name).

SELECTION.  `zero_net_charge: molecule` in the LES yaml (les_patched.yaml; `structure` is accepted, exploratory).  MACELES and Les read their options with
.get and ignore the key, so `mace_run_train --model=MACELES --les_arguments=les_patched.yaml` would build the UNPATCHED
model: train.sh's MODEL=MACELES (and MACELES_DIPOLE) refuses such a yaml, and MODEL=MACELES_PATCHED runs this file,
which wraps run_train.configure_model so that the model is patched where it is built, fresh or restarted, and refuses
a yaml without the key.

LOADING.  The saved model pickles its les as les_patch.ZeroNetChargeLes.  A process that loads it must be able to
import les_patch, i.e. have baselines/mace on sys.path: every script in baselines/mace has it (sys.path[0]); anything
else adds it (or PYTHONPATH).  Without it torch.load fails ("No module named 'les_patch'"): a patched model can never
load as an unpatched one.  is_patched(model) and les_settings(model) say what a loaded model is.

Not covered: LES's own MLP route (desc without latent_charges) and options that add charge after the projection
(use_fixed_atomic_charges, MACELES's use_induced_charge): patch_model refuses them.  MACELES does not
TorchScript-compile in mace-torch 0.3.18 with les 0.2.0, patched or not (its "_compiled.model" is never written).
A model rebuilt from mace-torch's extracted config (cuEquivariance conversion) loses les_arguments, both the patch and
dl: train.sh never enables cuEquivariance.
"""
import logging
import sys

import torch
from les import Les
from les.module.ewald import Ewald

MODES = ("structure", "molecule")


def zero_net_charge(q: torch.Tensor, group=None) -> torch.Tensor:
    """q (n,) or (n, n_q), group (n,) the index of each atom's group, a structure or a molecule (None: one group):
    q_i less its group's mean, so that every group's charges sum to zero (each channel's).  Linear, so differentiable
    as it is."""
    if group is None:
        return q - q.mean(dim=0, keepdim=True)
    group = group.to(device=q.device, dtype=torch.long)
    n = int(group.max().item()) + 1 if group.numel() else 0
    total = torch.zeros((n,) + tuple(q.shape[1:]), dtype=q.dtype, device=q.device).index_add(0, group, q)
    count = torch.zeros(n, dtype=q.dtype, device=q.device).index_add(
        0, group, torch.ones(group.shape[0], dtype=q.dtype, device=q.device))
    mean = total / count.clamp(min=1).reshape((n,) + (1,) * (q.dim() - 1))
    return q - mean[group]


def water_molecules(atomic_numbers: torch.Tensor, batch=None) -> torch.Tensor:
    """each atom's molecule (index // 3) in frames of rigid waters, atoms O, H, H in order; refuses anything else."""
    z = atomic_numbers.reshape(-1)
    ok = z.numel() % 3 == 0 and bool((z.reshape(-1, 3) == torch.tensor([8, 1, 1], device=z.device)).all())
    if ok and batch is not None:
        b = batch.reshape(-1, 3)
        ok = bool((b == b[:, :1]).all())
    if not ok:
        raise ValueError("zero_net_charge: molecule needs frames of waters, atoms O, H, H in order")
    return torch.arange(z.numel(), device=z.device) // 3


class ZeroNetChargeLes(Les):
    """les.Les whose latent charges are made neutral per structure (or per molecule: the mode) before anything else.
    No parameter or buffer of its own: patch_model sets it as the class of a built MACELES's Les."""

    neutral_per = "structure"                     # the mode; patch_model sets it on the instance

    def forward(self, *args, **kwargs):
        q = kwargs.get("latent_charges")
        if args or q is None:
            raise TypeError("ZeroNetChargeLes needs latent_charges, and every argument by keyword, as MACELES passes "
                            "them (mace-torch 0.3.18); LES's own MLP route (desc) is not patched")
        if self.neutral_per == "molecule":
            group = water_molecules(kwargs["atomic_numbers"], kwargs.get("batch"))
        else:
            group = kwargs.get("batch")
        kwargs["latent_charges"] = zero_net_charge(q, group)
        return super().forward(**kwargs)

    def __repr__(self):
        return f"ZeroNetChargeLes(per {self.neutral_per}, {super().__repr__()})"


def is_patched(model) -> bool:
    return isinstance(getattr(model, "les", None), ZeroNetChargeLes)


def patch_model(model, mode: str = "structure"):
    """Make a built MACELES's latent charges neutral per structure (mode "structure") or per molecule ("molecule"), in
    place; idempotent for the same mode.  Returns the model."""
    if mode not in MODES:
        raise ValueError(f"zero_net_charge must be one of {MODES}, got {mode!r}")
    les = getattr(model, "les", None)
    if not isinstance(les, Les):
        raise TypeError(f"patch_model needs a MACELES (a model with a les.Les as .les), got {type(model).__name__}")
    if isinstance(les, ZeroNetChargeLes):
        if les.neutral_per != mode:
            raise ValueError(f"already patched per {les.neutral_per}, not per {mode}")
        return model
    if type(les) is not Les:
        raise TypeError(f"model.les is a {type(les).__name__}, not les.Les: not patched")
    if getattr(les, "use_fixed_atomic_charges", False) or getattr(model, "use_induced_charges", False):
        raise ValueError("use_fixed_atomic_charges / use_induced_charge add charge after the projection: the total "
                         "would not stay zero; not patched")
    les.__class__ = ZeroNetChargeLes
    les.neutral_per = mode
    return model


def les_settings(model) -> dict:
    """What the built model's LES actually uses, read back from its modules (not from the yaml)."""
    les = model.les
    return dict(les_class=type(les).__name__, zero_net_charge=les.neutral_per if is_patched(model) else None,
                dl=float(les.ewald.dl), les_dl=float(les.dl), k_max=float(les.ewald.k_sq_max) ** 0.5,
                sigma=float(les.ewald.sigma), remove_self_interaction=bool(les.ewald.remove_self_interaction),
                legacy_ewald=isinstance(les.ewald, Ewald),
                output_scale=float(getattr(model, "les_output_scale", float("nan"))))


def main():
    """mace_run_train with the model patched where run_train builds it (configure_model).  Refuses to run unless the
    model is MACELES and its LES yaml sets zero_net_charge (structure or molecule)."""
    from mace.cli import run_train
    configure = run_train.configure_model

    def configure_patched(args, *a, **kw):
        mode = (args.les_arguments or {}).get("zero_net_charge")
        if args.model != "MACELES" or mode not in MODES:
            raise SystemExit(f"les_patch.py trains MACE-LES, patched only: --model=MACELES and a --les_arguments yaml "
                             f"with zero_net_charge: one of {MODES} (got --model={args.model}, zero_net_charge="
                             f"{mode!r})")
        model, output_args = configure(args, *a, **kw)
        patch_model(model, mode)
        logging.info(f"MACE-LES, patched (baselines/mace/les_patch.py): {les_settings(model)}")
        return model, output_args

    run_train.configure_model = configure_patched
    run_train.main()


if __name__ == "__main__":
    # Run as a script this file is __main__; the model must pickle its class as les_patch.ZeroNetChargeLes, so run
    # the module imported by that name (baselines/mace is sys.path[0]).
    import les_patch
    sys.exit(les_patch.main())
