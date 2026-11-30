"""Tutorial 2: the force-balance prediction u = H^+ f of the 4 -> 5 GPa step of the x = 0.75 spinel.

Builds the force-constant matrix H from central finite differences of DFT forces, predicts the relaxation from the
force on the start structure, compares it with the relaxed 5-GPa structure (cosine, bond-preserving share s_u,
enrichment epsilon = s_u / s_f), and splits the predicted bending into the direct response to its own force and the
drag of the complement (equation (4) of the paper).  Nothing is fitted.

usage: python tutorials/02_force_balance_prediction.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
HESSIAN = DATA / "force_balance_reference"                 # forces of the 336 displaced runs, +-0.01 Angstrom
STEP = DATA / "spinel_pressure_path" / "force_balance"      # start structure, 5-GPa structure, force at the start
BONDS = HESSIAN / "inputs" / "pressure_bond_accommodation.json"
STORED = STEP / "outputs" / "force_balance_prediction.json"
STORED_BLOCKS = DATA / "bending_amplitude" / "symmetric_sector_blocks.json"
STORED_POSCAR = DATA / "spinel_pressure_path" / "poscar_pred_tight"


def check(name, computed, paper, tol, where):
    """Print a computed value next to the paper value and assert agreement within the absolute tolerance tol."""
    print(f"{name:<46s} computed {computed:11.4f}   paper {paper:9.4f}   ({where})")
    assert abs(computed - paper) <= tol, f"{name}: {computed} differs from {paper} by more than {tol}"


def cosine(a, b):
    """Return the cosine of the angle between the vectors a and b."""
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


# ---------------------------------------------------------------------------------------------------------------
# Step 1: H from central differences (Methods, 'Force constants and the bond-preserving split')
# ---------------------------------------------------------------------------------------------------------------
meta_h = json.loads((HESSIAN / "meta.json").read_text())
delta = meta_h["delta_A"]                                  # 0.01 Angstrom
species = np.repeat(meta_h["species"], meta_h["counts"])   # 8 Mg, 12 Sb, 4 Sc, 32 Se
n_atoms = len(species)
dof = 3 * n_atoms                                          # 168 Cartesian coordinates

# File d07yp holds the forces (56 x 3, eV/Angstrom) after atom 7 is moved by +0.01 Angstrom along y, d07ym by -0.01.
# H_{i alpha, j beta} = -d f_{i alpha} / d r_{j beta}; one displaced coordinate gives one row.
H = np.zeros((dof, dof))
for i in range(n_atoms):
    for a, axis in enumerate("xyz"):
        f_plus = np.load(HESSIAN / "forces" / f"d{i:02d}{axis}p.npy")
        f_minus = np.load(HESSIAN / "forces" / f"d{i:02d}{axis}m.npy")
        H[3 * i + a] = -(f_plus - f_minus).ravel() / (2 * delta)
asymmetry = np.linalg.norm(H - H.T) / np.linalg.norm(H)
H = 0.5 * (H + H.T)                                        # the true matrix is symmetric; remove the noise
T = np.zeros((dof, 3))                                     # the three rigid translations of the whole crystal
for a in range(3):
    T[a::3, a] = 1 / np.sqrt(n_atoms)
Q = np.eye(dof) - T @ T.T                                  # projector that removes them
print(f"antisymmetric part of H before symmetrizing: {100 * asymmetry:.2f} % of its norm "
      f"(Supplementary Note 3: 0.8 %)")
print(f"acoustic sum rule: |H T| / |H| = {np.linalg.norm(H @ T) / np.linalg.norm(H):.1e}  (Supplementary Note 3: 4e-4)")

# Eigenmodes of H without translations.  The three eigenvalues closest to zero belong to the translations.
w, V = np.linalg.eigh(Q @ H @ Q)
keep = np.argsort(np.abs(w))[3:]
w, V = w[keep], V[:, keep]                                 # 165 modes
print(f"{len(w)} nontranslational eigenvalues, {w.min():.2f} to {w.max():.2f} eV/Angstrom^2, "
      f"{int(np.sum(w < 0))} negative  (Supplementary Note 3: 165, 0.20-17.8, none)")

# ---------------------------------------------------------------------------------------------------------------
# Step 2: the force on the start structure and the prediction u = H^+ f (equation (1))
# ---------------------------------------------------------------------------------------------------------------
meta = json.loads((STEP / "meta.json").read_text())        # tight 4- and 5-GPa structures (lattice of 5 GPa)
lattice = np.array(meta["lattice_5GPa"])
frac_start = np.array(meta["frac_start"])
frac_5 = np.array(meta["frac_5GPa"])
f = np.load(STEP / "forces" / "ref.npy").ravel()           # force at the start structure, eV/Angstrom
f_q = Q @ f


def apply_pinv(force):
    """Return H^+ force: divide each mode amplitude of the force by the eigenvalue of that mode."""
    return V @ ((V.T @ (Q @ force)) / w)


u_pred = apply_pinv(f)                                     # Angstrom, 168 numbers

# The relaxed displacement between the two tight structures, in the 5-GPa lattice, translations removed.
d_frac = frac_5 - frac_start
d_frac -= np.round(d_frac)                                 # shortest periodic image
u_act = Q @ (d_frac @ lattice).ravel()

kappa = cosine(f_q, u_pred)
print(f"cosine(H^+ f, relaxed u) = {cosine(u_pred, u_act):.4f},  cosine(f, relaxed u) = {cosine(f_q, u_act):.4f}")
print(f"|u_pred| / |u_act| = {np.linalg.norm(u_pred) / np.linalg.norm(u_act):.3f}")

# ---------------------------------------------------------------------------------------------------------------
# Step 3: the bond-preserving shares s_f, s_u of force, prediction and relaxation, and the enrichment epsilon
# ---------------------------------------------------------------------------------------------------------------
framework = np.flatnonzero(np.isin(species, ["Sc", "Sb", "Se"]))
column = {int(atom): c for c, atom in enumerate(framework)}
bonds = json.loads(BONDS.read_text())["bonds"]
vectors = np.array([(frac_start[j] - frac_start[i] + np.array(image)) @ lattice for i, j, image in bonds])
C = np.zeros((len(bonds), 3 * len(framework)))             # bond-length Jacobian, as in tutorial 1
for r, (i, j, _) in enumerate(bonds):
    e = vectors[r] / np.linalg.norm(vectors[r])
    C[r, 3 * column[i]:3 * column[i] + 3] = -e
    C[r, 3 * column[j]:3 * column[j] + 3] = e
_, s, Vt = np.linalg.svd(C)
rank = int(np.sum(s > s[0] * 1e-10))
rows = Vt[:rank]                                           # bond-changing motion of the framework


def framework_part(x):
    """Return the framework part of a 168-vector x with the framework translation removed."""
    v = x.reshape(-1, 3)[framework]
    return (v - v.mean(axis=0)).ravel()


def share(x):
    """Return the bond-preserving share |P_b x_N|^2 / |x_N|^2 of the framework part of x."""
    v = framework_part(x)
    return float(1 - np.sum((rows @ v) ** 2) / np.sum(v ** 2))   # P_b v = v - rows^T rows v


s_f, s_pred, s_u = share(f), share(u_pred), share(u_act)
epsilon = s_u / s_f
print(f"bond-preserving share: force {100 * s_f:.3f} %, predicted {100 * s_pred:.1f} %, relaxed {100 * s_u:.1f} %")
print(f"enrichment epsilon = s_u / s_f = {epsilon:.1f},  ceiling 1/s_f = {1 / s_f:.1f}")

# ---------------------------------------------------------------------------------------------------------------
# Step 4: the drag split u_b = H_bb^-1 f_b - H_bb^-1 H_br u_r (equation (4))
# ---------------------------------------------------------------------------------------------------------------
# b: the 45 bond-preserving framework motions with the A sites (Mg) held fixed.  r: everything else that is not a
# translation, including the A-site motion.  Both are written in the 168 Cartesian coordinates.
translations = np.zeros((3, 3 * len(framework)))
for a in range(3):
    translations[a, a::3] = 1 / np.sqrt(len(framework))
null_space = Vt[rank:]                                     # motion of the framework that keeps all bond lengths
P_b = null_space.T @ null_space - translations.T @ translations
w_b, V_b = np.linalg.eigh(P_b)
b_framework = V_b[:, w_b > 0.5]                            # 45 orthonormal columns
Bb = np.zeros((dof, 45))                                   # embed in 168 coordinates, zero on the Mg atoms
for k, atom in enumerate(framework):
    Bb[3 * atom:3 * atom + 3] = b_framework[3 * k:3 * k + 3]
assert np.allclose(Bb.T @ Bb, np.eye(45)) and np.allclose(Bb.T @ T, 0)
# r: orthonormal basis of the translation-free space orthogonal to b
w_r, V_r = np.linalg.eigh(Q - Bb @ Bb.T)
Rr = V_r[:, w_r > 0.5]                                     # 165 - 45 = 120 columns
print(f"b: {Bb.shape[1]} directions, r: {Rr.shape[1]} directions")

H_bb, H_br = Bb.T @ H @ Bb, Bb.T @ H @ Rr
f_b = Bb.T @ f
u_r = Rr.T @ u_pred
b_direct = np.linalg.solve(H_bb, f_b)                      # response of b to its own force
b_drag = -np.linalg.solve(H_bb, H_br @ u_r)                # drag of the complement through H_br
b_total = Bb.T @ u_pred
assert np.allclose(b_direct + b_drag, b_total, atol=1e-12)  # equation (4) is an identity
direct_share = float(b_direct @ b_total / (b_total @ b_total))
drag_share = float(b_drag @ b_total / (b_total @ b_total))
print(f"direct response {100 * direct_share:.1f} %, drag {100 * drag_share:.1f} % of the predicted bending")
# The ratio |u_b| / |u_r| of the paper compares bending with the bond-changing motion of the framework alone.
u_r_framework = np.sqrt(np.sum(framework_part(u_pred) ** 2) - b_total @ b_total)
ratio_direct, ratio_full = np.linalg.norm(b_direct) / u_r_framework, np.linalg.norm(b_total) / u_r_framework
print(f"|u_b| / |u_r| from the direct term alone {ratio_direct:.2f}, with the drag {ratio_full:.2f}")

# The 20 softest modes: how much force they receive, how much response they carry, how bond-preserving they are.
amplitude_f = V.T @ f_q                                    # amplitude of the force in each mode (modes sorted soft first)
amplitude_u = amplitude_f / w
mode_share = [1 - np.sum((rows @ framework_part(V[:, k])) ** 2) / np.sum(framework_part(V[:, k]) ** 2) for k in range(20)]
soft_force = np.sum(amplitude_f[:20] ** 2) / np.sum(amplitude_f ** 2)
soft_response = np.sum(amplitude_u[:20] ** 2) / np.sum(amplitude_u ** 2)
print(f"20 softest modes: {100 * np.mean(mode_share):.1f} % bond-preserving, {100 * soft_force:.2f} % of the squared "
      f"force, {100 * soft_response:.1f} % of the squared response")

# Energy: the harmonic relaxation energy is -f.u/2.  Only the force on b does work on b.
u_b_full = Bb @ b_total
energy = -0.5 * f_q @ u_pred * 1000                       # meV per cell
energy_b = -0.5 * f_q @ u_b_full * 1000
print(f"harmonic energy lowering {energy:.2f} meV per cell, of which bending {energy_b:.2f} meV "
      f"({100 * energy_b / energy:.0f} %)")

# ---------------------------------------------------------------------------------------------------------------
# Step 5: the predicted structure
# ---------------------------------------------------------------------------------------------------------------
frac_pred = frac_start + u_pred.reshape(-1, 3) @ np.linalg.inv(lattice)
rms_error = np.sqrt(np.mean(np.sum((u_pred - u_act).reshape(-1, 3) ** 2, axis=1)))
print(f"rms displacement: relaxed {np.sqrt(np.mean(np.sum(u_act.reshape(-1, 3) ** 2, axis=1))):.4f}, "
      f"error of the prediction {rms_error:.4f} Angstrom")
lines = STORED_POSCAR.read_text().splitlines()
stored_frac = np.array([[float(x) for x in line.split()[:3]] for line in lines[8:8 + n_atoms]])
print(f"largest difference to the stored predicted structure: {np.abs(frac_pred % 1 - stored_frac).max():.1e} (fractional)")

# ---------------------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------------------
stored = json.loads(STORED.read_text())
blocks = json.loads(STORED_BLOCKS.read_text())[0]
check("cosine(H^+ f, relaxed u)", cosine(u_pred, u_act), 0.9893, 5e-5, "Supplementary Table 1")
check("s_f (percent)", 100 * s_f, 0.54, 0.005, "Results, 'Local-network competition...'")
check("predicted bond-preserving share (percent)", 100 * s_pred, 31.4, 0.05, "Supplementary Table 1")
check("relaxed bond-preserving share s_u (percent)", 100 * s_u, 32.9, 0.05, "Results, 'A force-starved bend...'")
check("enrichment s_u / s_f", epsilon, 60.5, 0.05, "Supplementary Table 1")
check("|u_b|/|u_r|, direct term only", ratio_direct, 0.27, 0.005, "Supplementary Note 3")
check("|u_b|/|u_r|, with the drag", ratio_full, 0.68, 0.005, "Supplementary Note 3")
check("20 softest modes, bond-preserving (percent)", 100 * np.mean(mode_share), 98.6, 0.05, "Supplementary Note 3")
check("20 softest modes, share of squared force (percent)", 100 * soft_force, 0.25, 0.005, "Supplementary Note 3")
check("20 softest modes, share of squared response (percent)", 100 * soft_response, 31.1, 0.05, "Supplementary Note 3")
check("drag share of the predicted bending (percent)", 100 * drag_share, 71.5, 0.05, "Results, 'A force-starved bend...'")
assert abs(cosine(u_pred, u_act) - stored["displacement"]["cosine_pred_vs_actual"]) < 1e-9
assert abs(s_u - stored["bond_preserving_fraction"]["actual"]) < 1e-9
assert abs(s_pred - stored["bond_preserving_fraction"]["predicted"]) < 1e-9
assert abs(energy - stored["harmonic_energy_lowering_meV_per_cell"]["predicted"]) < 1e-6
assert abs(drag_share - blocks["coupling_fraction"]) < 1e-9
assert np.abs(frac_pred % 1 - stored_frac).max() < 1e-8
print("agrees with the stored analyses (force_balance/outputs, bending_amplitude, poscar_pred_tight)")
print("tutorial 2 passed")
