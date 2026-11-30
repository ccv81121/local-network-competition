"""Tutorial 1: the bond-preserving split of the x = 0.75 spinel Mg(Sc0.25Sb0.75)2Se4 (equations (2)-(3) of the paper).

Reads the start structure and the DFT force on it (4 -> 5 GPa step), builds the bond-length Jacobian C of the 96 B-Se
bonds, takes its null space as the bond-preserving subspace, and measures how much of the force on the framework lies in
it (the force fraction s_f).  Nothing is fitted and no DFT is run.

usage: python tutorials/01_bond_preserving_split.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
STEP = DATA / "spinel_pressure_path" / "force_balance"      # start structure and force of the 4 -> 5 GPa step
BONDS = DATA / "force_balance_reference" / "inputs" / "pressure_bond_accommodation.json"
STORED = STEP / "outputs" / "force_balance_prediction.json"


def check(name, computed, paper, tol, where):
    """Print a computed value next to the paper value and assert agreement within the absolute tolerance tol."""
    print(f"{name:<46s} computed {computed:11.5f}   paper {paper:9.3f}   ({where})")
    assert abs(computed - paper) <= tol, f"{name}: {computed} differs from {paper} by more than {tol}"


# ---------------------------------------------------------------------------------------------------------------
# Step 1: the start structure and the force on it
# ---------------------------------------------------------------------------------------------------------------
meta = json.loads((STEP / "meta.json").read_text())
lattice = np.array(meta["lattice_5GPa"])               # rows are lattice vectors (Angstrom), the 5-GPa cell
frac = np.array(meta["frac_start"])                    # fractional coordinates of the 4-GPa relaxed structure
species = np.repeat(meta["species"], meta["counts"])  # one label per atom: 8 Mg, 12 Sb, 4 Sc, 32 Se
n_atoms = len(species)
force = np.load(STEP / "forces" / "ref.npy")           # (56, 3) DFT force at the start structure, eV/Angstrom
print(f"{n_atoms} atoms, species {dict(zip(meta['species'], meta['counts']))}")
print(f"rms force on the start structure: {np.sqrt(np.mean(np.sum(force ** 2, axis=1))):.4f} eV/Angstrom")

# The framework is the set of B (Sc, Sb) and X (Se) atoms; the A site (Mg) is not part of the bond network.
framework = np.flatnonzero(np.isin(species, ["Sc", "Sb", "Se"]))       # 48 atoms
column = {int(atom): c for c, atom in enumerate(framework)}            # atom index -> block of columns in C

# ---------------------------------------------------------------------------------------------------------------
# Step 2: the bond network and its Jacobian C
# ---------------------------------------------------------------------------------------------------------------
# Each bond is (B atom i, Se atom j, image shift): the Se is taken in the periodic image shifted by `image` cells.
bonds = json.loads(BONDS.read_text())["bonds"]
vectors = np.array([(frac[j] - frac[i] + np.array(image)) @ lattice for i, j, image in bonds])
lengths = np.linalg.norm(vectors, axis=1)
print(f"{len(bonds)} B-Se bonds, length {lengths.min():.3f}-{lengths.max():.3f} Angstrom")

# To first order a displacement u changes the length of bond (i, j) by e_ij . (u_j - u_i), e_ij the unit vector from
# B to Se.  Row r of C holds -e_ij in the columns of atom i and +e_ij in those of atom j, so C u is the vector of
# bond-length changes.
C = np.zeros((len(bonds), 3 * len(framework)))
for r, (i, j, _) in enumerate(bonds):
    e = vectors[r] / lengths[r]
    C[r, 3 * column[i]:3 * column[i] + 3] = -e
    C[r, 3 * column[j]:3 * column[j] + 3] = e

# ---------------------------------------------------------------------------------------------------------------
# Step 3: rank, null space and the projector P_b
# ---------------------------------------------------------------------------------------------------------------
# The right singular vectors of C with nonzero singular value span the row space of C (bond-changing motion);
# the remaining ones span the null space (motion that keeps every bond length to first order).
_, s, Vt = np.linalg.svd(C)
rank = int(np.sum(s > s[0] * 1e-10))
null_space = Vt[rank:]                                  # orthonormal rows spanning the null space
print(f"C is {C.shape[0]} x {C.shape[1]}, rank {rank}, null space of dimension {null_space.shape[0]}")

# Three of the null directions are whole-crystal translations of the framework.  Remove them to get the
# nontranslational bond-preserving directions.
translations = np.zeros((3, 3 * len(framework)))
for a in range(3):
    translations[a, a::3] = 1 / np.sqrt(len(framework))
assert np.allclose(C @ translations.T, 0)               # translations are in the null space, as they must be
P_b = null_space.T @ null_space - translations.T @ translations   # projector onto the bond-preserving motions
n_directions = int(round(np.trace(P_b)))
print(f"bond-preserving, nontranslational directions: {n_directions}")

# ---------------------------------------------------------------------------------------------------------------
# Step 4: the force fraction s_f
# ---------------------------------------------------------------------------------------------------------------
# f_N is the force on the framework atoms with its translation (the mean force) removed.
f_N = force[framework]
f_N = (f_N - f_N.mean(axis=0)).ravel()
s_f = float(np.sum((P_b @ f_N) ** 2) / np.sum(f_N ** 2))
print(f"s_f = |P_b f|^2 / |f_N|^2 = {100 * s_f:.3f} %,  ceiling 1/s_f = {1 / s_f:.1f}")

# A force with no relation to the bonds would put the fraction n_directions / (3 N - 3) of its squared length into
# P_b; the actual force puts far less there, because bond tensions explain nearly all of it.
random_share = n_directions / (3 * len(framework) - 3)
print(f"a random force would give s_f = {100 * random_share:.1f} %, the actual force {random_share / s_f:.0f} times less")

# ---------------------------------------------------------------------------------------------------------------
# Step 5: the same number as the residual of a least-squares fit by bond tensions (equation (2))
# ---------------------------------------------------------------------------------------------------------------
# Central bond tensions t exert the force -C^T t.  Fit f_N = -C^T t + f_nc by least squares in t; the leftover
# f_nc is the non-central part.  Because C P_b = 0, the leftover is exactly P_b f_N.
t, *_ = np.linalg.lstsq(-C.T, f_N, rcond=None)
f_nc = f_N + C.T @ t
s_f_fit = float(np.sum(f_nc ** 2) / np.sum(f_N ** 2))
print(f"relative squared residual of the tension fit = {100 * s_f_fit:.3f} %  "
      f"(rms tension {np.sqrt(np.mean(t ** 2)):.3f} eV/Angstrom)")
assert np.allclose(f_nc, P_b @ f_N, atol=1e-10)         # equation (3): P_b f = P_b f_nc

# ---------------------------------------------------------------------------------------------------------------
# Checks against the paper and the stored analysis
# ---------------------------------------------------------------------------------------------------------------
stored = json.loads(STORED.read_text())["bond_preserving_fraction"]["of_the_drive_force"]
check("rank of C", rank, 96, 0, "Methods, force constants and the split")
check("nontranslational bond-preserving directions", n_directions, 45, 0, "Methods, same paragraph")
check("s_f (percent)", 100 * s_f, 0.54, 0.005, "Results, 'Local-network competition...'")
assert 1 / s_f > 180                                    # Results, 'Local-network competition...': 'the ceiling exceeds 180'
print(f"{'ceiling 1/s_f':<46s} computed {1 / s_f:11.1f}   paper   > 180   (Results, 'Local-network competition...')")
check("s_f from the tension fit (percent)", 100 * s_f_fit, 0.54, 0.005, "Methods: s_f is the fit residual")
assert abs(s_f - stored) < 1e-9, (s_f, stored)
print(f"{'s_f against the stored analysis':<46s} computed {s_f:11.6f}   stored {stored:.6f}   (force_balance/outputs)")
print("tutorial 1 passed")
