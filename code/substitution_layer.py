"""Atoms of the TiO2 layer through Sn in the 80-atom CaTiO3 Ti->Sn cell. figs/fig2_compose.py imports layer_atoms
(Fig. 2c-e) and panels_decay.py the path SUBSTITUTION of the response field (Supplementary Fig. 1); both read
data/field_sectors/dispersion/real_field.npz."""
import numpy as np

from common import _D

SUBSTITUTION = _D / "field_sectors" / "dispersion" / "real_field.npz"

BOND_MAX = 2.4        # A, Ti/Sn-O bond cutoff (3D) for the drawn framework


def layer_atoms(window=6.6):
    """Atoms of the TiO2 layer through Sn (|y| < 1 A, periodic images) in the in-plane frame (x, z) centred on Sn:
    list of (index, species, x, z) and the Ti/Sn-O bonds as pairs of in-plane points."""
    z = np.load(SUBSTITUTION)
    L, fr, sp, sn = z["lattice"], z["frac"], z["species"], int(z["sn"])
    atoms = []
    imgs = [np.array([a, 0, c]) for a in (-2, -1, 0, 1, 2) for c in (-2, -1, 0, 1, 2)]
    for j in range(len(sp)):
        if sp[j] == "Ca":
            continue
        d0 = fr[j] - fr[sn]
        d0 = d0 - np.round(d0)
        for im in imgs:
            r = (d0 + im) @ L
            if abs(r[1]) <= 1.0 and abs(r[0]) <= window and abs(r[2]) <= window:
                atoms.append((j, str(sp[j]), r))
    bonds = []
    for a, (_, sa, ra) in enumerate(atoms):
        for _, sb, rb in atoms[a + 1:]:
            if (sa == "O") != (sb == "O") and np.linalg.norm(ra - rb) < BOND_MAX:
                bonds.append(((ra[0], ra[2]), (rb[0], rb[2])))
    return atoms, bonds
