"""Tutorial 3: the four-state split of the 4 -> 5 GPa change of the x = 0.75 spinel into bending and its complement.

Builds the four structures 00, 10, 01, 11 from the start and the relaxed structure with the bond-preserving projector of
tutorial 1 and checks them against the deposited POSCAR files.  The first-principles results of the four states (total
energies, conduction margins) are read from the deposited files, and the script does the arithmetic of the split:
the bond-preserving contribution averaged over both orders, the complement, the coupling remainder, the shares.

usage: python tutorials/03_four_states.py
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PATH = DATA / "spinel_pressure_path"
BONDS = DATA / "force_balance_reference" / "inputs" / "pressure_bond_accommodation.json"
STATES = ("00", "10", "01", "11")


def check(name, computed, paper, tol, where):
    """Print a computed value next to the paper value and assert agreement within the absolute tolerance tol."""
    print(f"{name:<46s} computed {computed:10.3f}   paper {paper:8.3f}   ({where})")
    assert abs(computed - paper) <= tol, f"{name}: {computed} differs from {paper} by more than {tol}"


def read_poscar(path):
    """Return the lattice (Angstrom) and the fractional coordinates of a VASP POSCAR in direct coordinates."""
    lines = Path(path).read_text().splitlines()
    lattice = np.array([[float(x) for x in lines[i].split()] for i in (2, 3, 4)]) * float(lines[1])
    n = sum(int(x) for x in lines[6].split())
    first = 8 + (lines[7].strip()[0] in "sS")
    return lattice, np.array([[float(x) for x in lines[first + i].split()[:3]] for i in range(n)])


# ---------------------------------------------------------------------------------------------------------------
# Step 1: build the four structures (Methods, 'Four states and higher order')
# ---------------------------------------------------------------------------------------------------------------
meta = json.loads((PATH / "force_balance" / "meta.json").read_text())
lattice = np.array(meta["lattice_5GPa"])                    # all four states use the 5-GPa lattice
frac_start = np.array(meta["frac_start"])                   # relaxed 4-GPa fractional coordinates
frac_end = np.array(meta["frac_5GPa"])                      # relaxed 5-GPa fractional coordinates
species = np.repeat(meta["species"], meta["counts"])
framework = np.flatnonzero(np.isin(species, ["Sc", "Sb", "Se"]))     # the 48 B and X atoms; Mg stays at its final site
column = {int(a): c for c, a in enumerate(framework)}

# Bond-length Jacobian at the start structure and its row space (tutorial 1).
bonds = json.loads(BONDS.read_text())["bonds"]
vectors = np.array([(frac_start[j] - frac_start[i] + np.array(img)) @ lattice for i, j, img in bonds])
C = np.zeros((len(bonds), 3 * len(framework)))
for r, (i, j, _) in enumerate(bonds):
    e = vectors[r] / np.linalg.norm(vectors[r])
    C[r, 3 * column[i]:3 * column[i] + 3] = -e
    C[r, 3 * column[j]:3 * column[j] + 3] = e
rows = np.linalg.svd(C)[2][:96]                              # bond-changing directions

# The framework displacement between the end points, with its mean (the framework translation) removed.
shift = frac_end[framework] - frac_start[framework]
shift -= np.round(shift)                                     # shortest periodic image
u_cart = shift @ lattice
centroid = u_cart.mean(axis=0)
u = (u_cart - centroid).ravel()
u_r = rows.T @ (rows @ u)                                    # complement: what changes bond lengths
u_b = u - u_r                                                # bending: what keeps every bond length to first order
print(f"framework displacement {np.linalg.norm(u):.4f} Angstrom (norm); bending share |u_b|^2/|u|^2 = "
      f"{100 * (u_b @ u_b) / (u @ u):.1f} %  (paper 32.9 %)")

# State 00 is the start framework in the common cell (its centroid placed at the end-point centroid); the A sites (Mg)
# are at their final positions in every state.
to_frac = np.linalg.inv(lattice)
base = frac_start[framework] + centroid @ to_frac
built = {"00": base, "10": base + u_b.reshape(-1, 3) @ to_frac, "01": base + u_r.reshape(-1, 3) @ to_frac,
         "11": base + u.reshape(-1, 3) @ to_frac}
deposited = {s: read_poscar(PATH / "fourstate" / f"state{s}" / "POSCAR") for s in STATES}
worst = 0.0
for s in STATES:
    lat_s, frac_s = deposited[s]
    assert np.allclose(lat_s, lattice)
    assert np.abs(frac_s[species == "Mg"] - frac_end[species == "Mg"]).max() < 1e-12      # Mg at its final site
    worst = max(worst, np.abs(((built[s] - frac_s[framework] + 0.5) % 1.0) - 0.5).max())
print(f"largest difference between the built and the deposited framework coordinates: {worst:.1e} (fractional)")
assert worst < 1e-9


def bond_lengths(frac):
    """Return the 96 B-Se bond lengths (Angstrom) of the structure with fractional coordinates frac (56 x 3)."""
    return np.array([np.linalg.norm((frac[j] - frac[i] + np.array(img)) @ lattice) for i, j, img in bonds])


length = {s: bond_lengths(deposited[s][1]) for s in STATES}
rms_10 = np.sqrt(np.mean((length["10"] - length["00"]) ** 2))
rms_01 = np.sqrt(np.mean((length["01"] - length["00"]) ** 2))
print(f"rms change of the 96 bond lengths: state 10 {rms_10:.1e} Angstrom, state 01 {rms_01:.2e} Angstrom")

# ---------------------------------------------------------------------------------------------------------------
# Step 2: the first-principles results of the four states
# ---------------------------------------------------------------------------------------------------------------
summary = json.loads((PATH / "tight_summary.json").read_text())
margin = summary["four_state_k6"]["Lambda_C_meV"]            # conduction margin Lambda_C of each state, meV (6x6x6 mesh)
energy = {}
for s in STATES:
    text = (PATH / "fourstate" / f"state{s}" / "toten.txt").read_text()
    energy[s] = float(re.search(r"TOTEN\s*=\s*(-?\d+\.\d+)", text).group(1))
energy = {s: 1000 * (energy[s] - energy["00"]) for s in STATES}  # meV per 56-atom cell, relative to state 00
print("state   Lambda_C (meV)   E - E_00 (meV per cell)")
for s in STATES:
    print(f"  {s}     {margin['state' + s]:8.2f}         {energy[s]:8.2f}")


# ---------------------------------------------------------------------------------------------------------------
# Step 3: the split of any property P (Methods)
# ---------------------------------------------------------------------------------------------------------------
def split(P):
    """Return the bending and complement contributions of property P (dict state -> value), added in each of the two
    orders and averaged, and the coupling remainder."""
    bend_first, bend_second = P["10"] - P["00"], P["11"] - P["01"]        # bending added before / after the complement
    comp_first, comp_second = P["01"] - P["00"], P["11"] - P["10"]
    bend, comp = 0.5 * (bend_first + bend_second), 0.5 * (comp_first + comp_second)
    remainder = P["11"] - P["10"] - P["01"] + P["00"]
    assert abs(bend + comp - (P["11"] - P["00"])) < 1e-12                 # the two always add up exactly
    return bend, comp, remainder, (bend_first, bend_second, comp_first, comp_second)


lam = {s: margin["state" + s] for s in STATES}
bend, comp, remainder, (b1, b2, c1, c2) = split(lam)
total = lam["11"] - lam["00"]
phi = bend / total
print(f"\nLambda_C: bending added first {b1:.2f}, last {b2:.2f}; complement first {c1:.2f}, last {c2:.2f} meV")
print(f"averaged: bending {bend:.2f}, complement {comp:.2f}, sum {bend + comp:.2f} = 11 - 00 = {total:.2f} meV;"
      f" coupling remainder {remainder:.2f} meV")
print(f"bending share of the rise of Lambda_C: first {100 * b1 / total:.1f} %, last {100 * b2 / total:.1f} %, "
      f"averaged {100 * phi:.1f} %")

e_bend, e_comp, e_remainder, (eb1, eb2, ec1, ec2) = split(energy)
print(f"energy: bending first {eb1:.2f}, last {eb2:.2f}; complement first {ec1:.2f}, last {ec2:.2f} meV;"
      f" remainder {e_remainder:.2f} meV")

# The structures predicted by H^+ f of tutorial 2, read out by the same DFT calculation (6x6x6 mesh, tetrahedra).
stars = summary["force_balance_stars_k6"]
lam_aff = stars["r_aff"]["Lambda_C_meV"]
lam_pred = stars["prediction_r_aff_plus_Hpf"]["Lambda_C_meV"]
lam_relaxed = stars["actual_5GPa_static_k6"]["Lambda_C_meV"]
print(f"\nLambda_C of the start structure {lam_aff:.2f}, of the predicted structure {lam_pred:.2f}, of the relaxed "
      f"structure {lam_relaxed:.2f} meV")

# ---------------------------------------------------------------------------------------------------------------
# Checks against the paper
# ---------------------------------------------------------------------------------------------------------------
check("bending share of the rise of Lambda_C (%)", 100 * phi, 90.2, 0.1, "Results, 'A force-starved bend...'; Supp. Note 6")
check("bending, state 00 -> 10 (meV)", b1, 5.83, 0.005, "Supplementary Note 6")
check("bending, state 01 -> 11 (meV)", b2, 5.79, 0.005, "Supplementary Note 6")
check("complement, state 00 -> 01 (meV)", c1, 0.65, 0.005, "Supplementary Note 6")
check("complement, state 10 -> 11 (meV)", c2, 0.61, 0.005, "Supplementary Note 6")
check("total rise of Lambda_C, 11 - 00 (meV)", total, 6.44, 0.005, "Supplementary Note 6")
assert abs(remainder) < 0.1                                  # Supplementary Note 6: 'below 0.1 meV'
check("bending energy (meV per cell)", -e_bend, 1.0, 0.1, "Results, 'A force-starved bend...': 'only 1 meV'")
check("complement energy (meV per cell)", -e_comp, 6.3, 0.05, "Results, 'A force-starved bend...'")
check("Lambda_C, predicted structure (meV)", lam_pred, 6.8, 0.05, "Supplementary Note 3")
check("Lambda_C, relaxed structure (meV)", lam_relaxed, 7.0, 0.05, "Supplementary Note 3")
assert abs(lam_pred - lam_relaxed) < 0.3                      # Results, 'A force-starved bend...': 'within 0.3 meV'
assert rms_10 < 1e-5 and abs(rms_01 - 4.27e-3) < 1e-4         # Supplementary Note 6: 3.9e-6 and 4.27e-3 Angstrom
print("tutorial 3 passed")
