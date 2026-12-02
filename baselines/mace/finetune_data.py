"""MACE-POLAR-1 fine-tuned on job 19's reference (E4 job 19, v0.0.50): its training files on the foundation model's
energy scale.

    python baselines/mace/finetune_data.py polar-1-s data/e4/job19_train.extxyz data/e4/job19_valid.extxyz

Runs in the mace-polar env.  Job 19's files (scripts/e4_job19.py assemble) carry the reference's interaction energy,
REF_energy = E - n E_1 with E_1 the reference's rigid monomer, so that a model trained from scratch with E0s 0 has a
monomer of about 0.  A foundation model has its own atomic energies and its own monomer; fine-tuned on interaction
energies it would have to move its whole energy by n E_1 at once.  So each frame's REF_energy becomes
REF_energy + n E_1(model), E_1(model) the foundation's energy of the same rigid monomer (open, charge 0, spin 1, in E4's
orientation of the first frame), and the fine-tuning keeps the foundation's E0s (--E0s=foundation): only the
interactions are learned.  Forces and dipoles are unchanged.  Writes <file stem>_<model>.extxyz beside each file and
prints E_1(model) and the foundation's zero-shot error on the interactions (its E - n E_1 against REF_energy).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from separability import FOUNDATION, KCAL_PER_EV, atoms_of, model_call        # noqa: E402


def shifted(frames, e1):
    """the frames with REF_energy + n e1 (eV), n the frame's molecules; nothing else changed."""
    out = []
    for f in frames:
        g = f.copy()
        g.info["REF_energy"] = float(f.info["REF_energy"]) + len(f) // 3 * e1
        out.append(g)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="polar-1-s, polar-1-m, polar-1-l or a model file")
    p.add_argument("files", nargs="+")
    p.add_argument("--device", default=None)
    p.add_argument("--zero_shot", type=int, default=200, help="frames of the first file read zero-shot (0: none)")
    a = p.parse_args()
    import torch
    from ase.io import read, write
    from mace.calculators import MACECalculator
    if a.model in FOUNDATION:
        from mace.calculators.foundations_models import download_mace_polar_checkpoint
        path, tag = download_mace_polar_checkpoint(a.model), a.model
    else:
        path = a.model
        tag = os.path.basename(path).replace(".model", "")
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    calc = MACECalculator(model_paths=path, device=device, default_dtype="float64", compute_stress=False)
    for k, fn in enumerate(a.files):
        frames = read(fn, index=":", format="extxyz")
        if k == 0:
            mono = frames[0].positions[:3]
            e1 = model_call(calc, atoms_of(mono))[0]
            print(f"{tag}: the rigid monomer's energy E_1 = {e1:.6f} eV ({path}, {type(calc.models[0]).__name__})",
                  flush=True)
            if a.zero_shot:
                sel = frames[:a.zero_shot]
                err = np.array([(model_call(calc, atoms_of(f.positions))[0] - len(f) // 3 * e1
                                 - float(f.info["REF_energy"])) * KCAL_PER_EV / max(1, len(f) // 3) for f in sel])
                print(f"  zero-shot on the first {len(sel)} frames of {fn}: interaction error per molecule rms "
                      f"{np.sqrt(np.mean(err ** 2)):.4f}, mean {np.mean(err):+.4f} kcal/mol", flush=True)
        stem = fn[:-len(".extxyz")] if fn.endswith(".extxyz") else fn
        out = f"{stem}_{tag}.extxyz"
        write(out, shifted(frames, e1), format="extxyz")
        print(f"  {fn} -> {out}: {len(frames)} frames, REF_energy + n E_1", flush=True)


if __name__ == "__main__":
    main()
