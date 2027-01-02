#!/usr/bin/env python
"""hfo2_train.py -- the training files of the learned models on HfO2 (31 Dec 2026; notes/hfo2-films.md section 14).
Login node, env ec, a minute each:

    python scripts/hfo2_train.py bulk --public ~/extended_les_fit    # data/hfo2/bulk_{train,valid}.extxyz
    python scripts/hfo2_train.py thin --public ~/extended_les_fit    # data/hfo2/thin_{train,valid}.extxyz, once the
                                                                     # thin films' DFT is parsed
    python scripts/hfo2_train.py response                            # results/hfo2/response_{bulk,thin}.npz, committed

bulk: the 3,131 public cells of 96 and 108 atoms the published models were trained on, energies and forces (Park et al.,
arXiv:2605.05746), one in twenty held out for validation (seed 0).
thin: the same split, and films of two (111) layers, 24 atoms: the four that calibrated our electrostatics (hfo2_film's
film 0-3) and thirty-six of the forty made for this (thin 0-35; 36-39 go to the validation).  Their energies and forces
are DFT's in the same periodic box, without a dipole correction, which is what a model has to give there: film 0-3's r
run, thin's f.  A film is a quarter of a cell and there are few, so each stands in the file COPIES times and counts
WEIGHT times: a tenth of the forces' loss is theirs.
response (2 Jan 2027; the note's section 16): the labels our electrostatics is calibrated on, for the learned models'
trainings that get them too (baselines/mace/train_resp.py's Ions): Born charges and eps_inf of ions_c.py's 12 bulk
cells; thin: and of film 0-3, with ions_width.py's weights."""
import argparse
import io
import os
import re
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import hfo2_film as HF                                                                 # noqa: E402

DATA, HELD, COPIES, WEIGHT, N_VALID = "data/hfo2", 20, 10, 3.0, 4


def public(root):
    """[(cell, hf, x, F, E)] of train_HfO2.xyz, unzipped or not."""
    p = os.path.join(os.path.expanduser(root), "data-sets", "train_HfO2.xyz")
    if os.path.exists(p):
        fh = open(p)
    else:
        z = zipfile.ZipFile(p + ".zip")
        fh = io.TextIOWrapper(z.open("train_HfO2.xyz"))
    out = []
    with fh:
        while True:
            line = fh.readline()
            if not line.strip():
                return out
            head, rows = fh.readline(), [fh.readline().split() for _ in range(int(line))]
            assert "pos:R:3:forces:R:3:new_forces:R:3" in head
            v = np.array([[float(q) for q in r[1:10]] for r in rows])
            out.append((np.array(re.search(r'Lattice="([^"]+)"', head).group(1).split(), float).reshape(3, 3),
                        np.array([r[0] == "Hf" for r in rows]), v[:, :3], v[:, 6:9],
                        float(re.search(r"Force_consistent_energy=(\S+)", head).group(1))))


def films():
    """(to train on, to validate on): the thin films as public() has the cells."""
    def one(which, k, s):
        z = np.load(os.path.join(HF.DFT, f"{which}_{k}.npz"))
        return z["cell"], z["hf"], z["x"], z[f"{s}_F"], float(z[f"{s}_E"])
    there = [k for k in range(HF.SETS["thin"]) if os.path.exists(os.path.join(HF.DFT, f"thin_{k}.npz"))]
    if len(there) < HF.SETS["thin"]:
        raise SystemExit(f"{len(there)} of {HF.SETS['thin']} thin films parsed (sbatch --array=23,24 run_hfo2_vasp.sh)")
    new = [one("thin", k, "f") for k in there]
    return [one("film", k, "r") for k in range(HF.FRAMES)] + new[:-N_VALID], new[-N_VALID:]


def write(path, frames):
    """frames: [(cell, hf, x, F, E, weight)]."""
    with open(path + ".tmp", "w") as fh:
        for cell, hf, x, F, E, w in frames:
            fh.write(f'{len(x)}\nLattice="{" ".join(f"{v:.9f}" for v in np.ravel(cell))}" '
                     f'Properties=species:S:1:pos:R:3:REF_forces:R:3 REF_energy={E:.8f} config_weight={w:g} '
                     'pbc="T T T"\n')
            fh.writelines(f"{'Hf' if h else 'O'} " + " ".join(f"{v:.8f}" for v in (*p, *f)) + "\n"
                          for h, p, f in zip(hf, x, F))
    os.replace(path + ".tmp", path)


def response():
    import ions_c as I
    import ions_width as W
    C = I.cells("fit")
    for side, S in (("bulk", C), ("thin", C + W.labelled(range(HF.FRAMES)))):
        path = os.path.join(HF.OUT, f"response_{side}.npz")
        one = [np.broadcast_to(np.ravel(c.get("wZ", 1.0)), 3) for c in S]
        np.savez_compressed(
            path, offsets=np.cumsum([0] + [len(c["x"]) for c in S]), x=np.concatenate([c["x"] for c in S]),
            hf=np.concatenate([c["hf"] for c in S]), Z=np.concatenate([np.moveaxis(c["Z"], 1, 0) for c in S]),
            cell=np.stack([c["cell"] for c in S]), eps=np.stack([c["eps"] for c in S]), wZ=np.stack(one),
            we=np.array([c.get("we", 1.0) for c in S]), size=np.sqrt(np.mean([np.mean(c["Z"] ** 2) for c in C])),
            eps_bulk=np.mean([np.trace(c["eps"]) / 3 for c in C]))
        print(f"{path}: {len(S)} structures")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("side", choices=("bulk", "thin", "response"))
    ap.add_argument("--public", help="a clone of ChengUCB/extended_les_fit")
    a = ap.parse_args()
    os.chdir(REPO)
    if a.side == "response":
        return response()
    if not a.public:
        ap.error("bulk and thin need --public")
    os.makedirs(DATA, exist_ok=True)
    C = public(a.public)
    held = np.zeros(len(C), bool)
    held[np.random.default_rng(0).permutation(len(C))[:len(C) // HELD]] = True
    train, valid = ([(*c, 1.0) for c, h in zip(C, held) if h == s] for s in (False, True))
    if a.side == "thin":
        t, v = films()
        train += [(*f, WEIGHT) for f in t] * COPIES
        valid += [(*f, 1.0) for f in v]
    for part, frames in (("train", train), ("valid", valid)):
        write(os.path.join(DATA, f"{a.side}_{part}.extxyz"), frames)
    atoms = np.array([[len(f[1]) * f[5], len(f[1]) == 24] for f in train])
    per = np.mean([c[4] / c[1].sum() for c in C])
    print(f"{a.side}: {len(train)} to train on, {len(valid)} held out; the public cells' mean {per:.2f} eV a formula "
          f"unit; the thin films' share of the forces' loss {atoms.prod(1).sum() / atoms[:, 0].sum():.3f}")


if __name__ == "__main__":
    main()
