"""fix_cell_energies.py IN.extxyz OUT.extxyz [more pairs]: the bulk cells' energies without hybrid DFT's
finite-size error (26 Dec 2026).  At one k point exact exchange is too low by k / V a molecule in a box of volume V.
Our cells (1920 A^3) are taken against a monomer in a 20 A box (8000 A^3), so they are labelled k (1/V - 1/8000) = 0.25
kcal/mol a molecule too low; the clusters (PySCF, open) are not.  k = 27.3 eV A^3, revPBE0: one, two and six molecules
in 20 and 25 A boxes (results/e4_a0) 26.9, 27.6, 27.3; slabs with 9-24 A of vacuum 27.0-28.8; one molecule's orbitals,
nothing fitted, 27.4.  Forces are left (0.1 kcal/mol/A along each O-H).  Open frames are copied as they are."""
import os
import re
import sys

K, V_MONOMER, KCAL = 27.3, 8000.0, 23.0605


def det(a):
    return a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) + a[2] * (a[3] * a[7] - a[4] * a[6])


def fix(src, dst):
    shift, other = [], 0
    with open(src) as f, open(dst + ".tmp", "w") as g:
        while True:
            line = f.readline()
            if not line.strip():
                break
            n, head = int(line), f.readline()
            if 'pbc="T T T"' in head:
                V = abs(det([float(x) for x in re.search(r'Lattice="([^"]+)"', head).group(1).split()]))
                s = K * (1.0 / V - 1.0 / V_MONOMER)
                raised = lambda q: f"REF_energy={float(q.group(1)) + n // 3 * s:.12f}"
                head, m = re.subn(r"REF_energy=(\S+)", raised, head)
                assert m == 1, f"{src}: a cell without one REF_energy"
                shift.append(s * KCAL)
            else:
                other += 1
            g.write(line + head)
            for _ in range(n):
                g.write(f.readline())
    os.replace(dst + ".tmp", dst)
    mean = sum(shift) / max(len(shift), 1)
    print(f"{dst}: {len(shift)} cells raised by {mean:.4f} kcal/mol a molecule, {other} others kept")


for i in range(1, len(sys.argv) - 1, 2):
    fix(sys.argv[i], sys.argv[i + 1])
