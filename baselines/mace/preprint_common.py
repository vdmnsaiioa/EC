"""Shared pieces of the label-free preprint's runs (v0.0.51; the Project's paper plan, "Label-free failures of learned
long-range electrostatics"): loading a model as its documentation says, one structure's energy and charges.

MACE-POLAR-1's guide loads the foundation models with mace.calculators.mace_polar(model, device, default_dtype,
pbc_handling="auto"), which is MACECalculator(model_paths=..., model_type="PolarMACE", ...).  Jobs 17Q/17R used
MACECalculator without model_type, so the calculator never called set_electrostatic_pbcs: the model kept the
electrostatics handling stored in its checkpoint.  preprint_verify.py compares the two.  Charge and spin are read from
atoms.info["charge"] and atoms.info["spin"] in both (MACECalculator's default info_keys: total_charge <- "charge",
total_spin <- "spin"); the guide sets spin = 1 for water, the multiplicity.
"""
import hashlib
import os

import numpy as np

KCAL_PER_EV = 23.060547830619026
FOUNDATION = ("polar-1-s", "polar-1-m", "polar-1-l")
PARTS = ("interaction_energy", "electrostatic_energy", "electron_energy")


def checkpoint_path(model):
    if model in FOUNDATION:
        from mace.calculators.foundations_models import download_mace_polar_checkpoint
        return download_mace_polar_checkpoint(model)
    return model


def tag_of(model):
    if model in FOUNDATION:
        return model
    b = os.path.basename(model)
    return b[:-len(".model")] if b.endswith(".model") else b


def sha256(path, n=16):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def load(model, device=None, documented=True):
    """a calculator for a foundation name or a model file.  documented: the guide's loader for MACE-POLAR-1
    (mace_polar, pbc_handling "auto"), and for a model file MACECalculator with the model_type its class says;
    otherwise jobs 17Q/17R's MACECalculator(model_paths=..., default_dtype="float64") without model_type."""
    import torch
    from mace.calculators import MACECalculator
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = checkpoint_path(model)
    if not documented:
        return MACECalculator(model_paths=path, device=device, default_dtype="float64", compute_stress=False)
    if model in FOUNDATION:
        from mace.calculators import mace_polar
        return mace_polar(model=model, device=device, default_dtype="float64", pbc_handling="auto")
    kind = type(torch.load(path, map_location="cpu", weights_only=False)).__name__
    kw = {"model_type": "PolarMACE", "pbc_handling": "auto"} if kind == "PolarMACE" else {}
    return MACECalculator(model_paths=path, device=device, default_dtype="float64", compute_stress=False, **kw)


def atoms_of(symbols, pos, charge=0, spin=1, keys=True):
    from ase import Atoms
    a = Atoms(symbols, positions=np.asarray(pos, float), pbc=False)
    if keys:
        a.info["charge"], a.info["spin"] = charge, spin
    return a


def ase_energy(calc, symbols, pos, charge=0, spin=1, keys=True):
    """(energy eV, per-atom charges or None) through ASE's interface, as a user would."""
    a = atoms_of(symbols, pos, charge, spin, keys)
    a.calc = calc
    e = float(a.get_potential_energy())
    q = calc.results.get("charges")
    if q is not None:
        q = np.asarray(q, float)
        q = q.reshape(q.shape[0], -1)[:, 0] if q.ndim > 1 else q
    return e, q


def raw_energy(calc, symbols, pos, charge=0, spin=1):
    """(energy eV, {part: eV}, per-atom charges or None, per-atom spins or None): one call of the model on the
    calculator's batch (jobs 17Q/17R's model_call; the charges summed over the density's components as there)."""
    import torch
    from mace.tools import torch_tools
    batch = calc._atoms_to_batch(atoms_of(symbols, pos, charge, spin))
    with torch_tools.default_dtype("float64"):
        out = calc.models[0](batch.to_dict(), compute_force=False, compute_stress=False)
    n = len(symbols)
    e = float(out["energy"].detach().cpu()[0])
    parts = {k: float(out[k].detach().cpu()[0]) for k in PARTS
             if out.get(k) is not None and isinstance(out[k], torch.Tensor)}
    polar = type(calc.models[0]).__name__ == "PolarMACE"

    def per_atom(key):
        v = out.get(key)
        if v is None or not isinstance(v, torch.Tensor):
            return None
        v = v.detach().cpu().numpy()[:n]
        return v.reshape(v.shape[0], -1).sum(axis=1)
    return e, parts, per_atom("charges" if polar else "latent_charges"), per_atom("spins") if polar else None


def environment():
    out = {}
    for mod in ("mace", "torch", "e3nn", "ase", "graph_longrange", "numpy"):
        try:
            m = __import__(mod)
            out[mod] = str(getattr(m, "__version__", "?"))
        except Exception as exc:                                # noqa: BLE001
            out[mod] = f"missing ({type(exc).__name__})"
    try:
        from importlib.metadata import version
        out["graph_electrostatics (dist)"] = version("graph_electrostatics")
    except Exception:                                           # noqa: BLE001
        pass
    return out
