"""MACE-LES trained on energies, forces and dipoles (E4 job 19, v0.0.48): mace_run_train with two changes, made here
without editing mace-torch.

    python baselines/mace/train_dipole.py <mace_run_train's arguments> --model=MACELES --loss=energy_forces_dipole \
        --dipole_key=REF_dipole --dipole_weight=<w> ...

mace-torch 0.3.18 trains on dipoles only for EnergyDipolesMACE and PolarMACE: run_train leaves compute_dipole off for
MACELES, get_loss_fn then refuses energy_forces_dipole, and MACELES's output has no "dipole".  Here:
  - MACELES's output gains "dipole", sum_i q_i r_i over each structure's atoms with its latent charges (e A, LES's
    units).  It is the frames' dipole only for open frames (job 19's clusters); a charged cluster's depends on the
    origin, as the reference's does;
  - get_loss_fn returns WeightedEnergyForcesDipoleLoss for MACELES with that loss (stage two already does).
The model saved is mace-torch's own MACELES: a fresh process loads it without this file.
"""
import sys

import torch

from mace.cli import run_train
from mace.modules import extensions, loss as L
from mace.tools import scripts_utils as SU

_forward = extensions.MACELES.forward


def _forward_with_dipole(self, data, *args, **kwargs):
    out = _forward(self, data, *args, **kwargs)
    q = out["latent_charges"]
    q = q.reshape(q.shape[0], -1).sum(dim=1)                      # one charge channel (les.yaml); summed if more
    n = int(data["ptr"].numel() - 1)
    mu = torch.zeros((n, 3), dtype=data["positions"].dtype, device=data["positions"].device)
    out["dipole"] = mu.index_add(0, data["batch"], q[:, None] * data["positions"])
    return out


_get_loss_fn = SU.get_loss_fn


def _get_loss_fn(args, dipole_only, compute_dipole):
    if args.model == "MACELES" and args.loss == "energy_forces_dipole":
        return L.WeightedEnergyForcesDipoleLoss(energy_weight=args.energy_weight, forces_weight=args.forces_weight,
                                                dipole_weight=args.dipole_weight)
    return _get_loss_fn(args, dipole_only, compute_dipole)


def main():
    extensions.MACELES.forward = _forward_with_dipole
    run_train.get_loss_fn = _get_loss_fn
    run_train.main()


if __name__ == "__main__":
    sys.exit(main())
