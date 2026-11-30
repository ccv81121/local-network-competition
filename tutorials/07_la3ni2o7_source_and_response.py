"""Tutorial 7: affine and relaxation parts of the changes of E_gamma and t_perp in La3Ni2O7 (Results, 'The gamma pocket follows the source and the coupling
the response').

Every change of a read-out under pressure or on a strained lattice splits exactly into an affine part (the lattice
changes, the fractional coordinates do not) and a relaxation part (the atoms then move).  The script (1) reads the
structures and measures the c axis, the Ni-O2 bond and the Ni-O1-Ni angle of the bridge in the relaxed and the affine
cells, (2) does the arithmetic of the split of E_gamma and t_perp from the deposited first-principles read-outs, and
(3) fits the relaxation part of t_perp against the straightening of the bridge.

usage: python tutorials/07_la3ni2o7_source_and_response.py
"""
import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LA = ROOT / "data" / "la3ni2o7"
GRID = LA / "drive_plane_grid"
T_PERP_0 = 0.9745                                            # t_perp of the relaxed 0-GPa cell, eV (grid README)
POINTS = ["A0C0", "A0C2", "A1C0", "A1C1", "A1C2", "A2C0", "A2C1", "A2C2", "film"]   # 8 grid points and the film lattice


def check(name, computed, paper, tol, where):
    """Print a computed value next to the paper value and assert agreement within the absolute tolerance tol."""
    print(f"{name:<50s} computed {computed:9.2f}   paper {paper:8.2f}   ({where})")
    assert abs(computed - paper) <= tol, f"{name}: {computed} differs from {paper} by more than {tol}"


def read_poscar(path):
    """Return the lattice (rows, Angstrom), the element of each atom and the fractional coordinates of a POSCAR."""
    lines = Path(path).read_text().splitlines()
    lattice = np.array([[float(x) for x in lines[i].split()] for i in (2, 3, 4)]) * float(lines[1])
    names, counts = lines[5].split(), [int(x) for x in lines[6].split()]
    first = 8 + (lines[7].strip()[0] in "sS")
    frac = np.array([[float(x) for x in lines[first + i].split()[:3]] for i in range(sum(counts))])
    return lattice, np.repeat(names, counts), frac


def bridge_geometry(path):
    """Return the c axis (Angstrom), the mean Ni-O1-Ni angle (degrees) and the mean Ni-O2 length (Angstrom).

    An oxygen with two Ni neighbours within 2.4 Angstrom whose bonds are both mostly along c is an inner apical O1; an
    oxygen with a single Ni neighbour along c is an outer apical O2."""
    lattice, element, frac = read_poscar(path)
    ni, oxygen = np.flatnonzero(element == "Ni"), np.flatnonzero(element == "O")
    angles, o2_lengths = [], []
    for o in oxygen:
        d = frac[ni] - frac[o]
        d -= np.round(d)                                     # minimum image (the cell is nearly orthorhombic)
        vectors = d @ lattice                                # vectors from O to each Ni
        length = np.linalg.norm(vectors, axis=1)
        near = np.flatnonzero(length < 2.4)
        axial = [k for k in near if abs(vectors[k, 2]) > 0.8 * length[k]]
        if len(near) == 2 and len(axial) == 2:               # O1: Ni-O1-Ni angle between the two bonds
            v1, v2 = vectors[near[0]], vectors[near[1]]
            angles.append(np.degrees(np.arccos(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2))))
        elif len(near) == 1 and len(axial) == 1:             # O2: outer apical bond
            o2_lengths.append(length[near[0]])
    assert len(angles) == 4 and len(o2_lengths) == 8, (len(angles), len(o2_lengths))
    return float(np.linalg.norm(lattice[2])), float(np.mean(angles)), float(np.mean(o2_lengths))


# ---------------------------------------------------------------------------------------------------------------
# Step 1: structures: 0 GPa, 8 GPa and the film lattice
# ---------------------------------------------------------------------------------------------------------------
geometry = {name: bridge_geometry(GRID / f"{name}_contcar") for name in ("p0", "p2", "film")}
c0 = geometry["p0"][0]
for name, label in (("p0", "0 GPa"), ("p2", "8 GPa"), ("film", "film lattice")):
    c, theta, o2 = geometry[name]
    print(f"{label:<13s} c = {c:6.3f} A ({100 * (c / c0 - 1):+5.2f} %), Ni-O1-Ni = {theta:7.2f} deg, Ni-O2 = {o2:.3f} A")

# ---------------------------------------------------------------------------------------------------------------
# Step 2: E_gamma, pressure.  R = top of the d_z2 bonding pair at Gamma relative to E_F (meV), four-state read-outs.
# ---------------------------------------------------------------------------------------------------------------
readout = json.loads((LA / "four_state" / "readout.json").read_text())
affine_json = json.loads((LA / "wannier" / "affine.json").read_text())
r0 = {"U4": 1000 * affine_json["P0start_u4"]["R"], "PBE": 1000 * affine_json["P0start_pbe"]["R"]}   # 0 GPa


def pressure_split(group, r_start):
    """Return the affine, relaxation and total change of R (meV) from 0 to 8 GPa as the sum of the two intervals
    0-4 and 4-8 GPa: the affine step of an interval is R(state 00) minus R of the relaxed start, the relaxation is
    R(state 11) minus R(state 00)."""
    affine = internal = 0.0
    start = r_start
    for interval in ("P1", "P2"):
        s = readout[f"{group}/{interval}"]["states"]
        r00, r11 = 1000 * s["00"]["R"], 1000 * s["11"]["R"]
        affine += r00 - start
        internal += r11 - r00
        start = r11
    return affine, internal, affine + internal


e_u4 = pressure_split("runs_U", r0["U4"])
e_pbe = pressure_split("runs", r0["PBE"])
print(f"\nE_gamma at 8 GPa, U_eff = 4 eV: affine {e_u4[0]:.1f} + relaxation {e_u4[1]:.1f} = {e_u4[2]:.1f} meV "
      f"({100 * e_u4[0] / e_u4[2]:.0f} % affine)")
print(f"E_gamma at 8 GPa, no U_eff:    affine {e_pbe[0]:.1f} + relaxation {e_pbe[1]:.1f} = {e_pbe[2]:.1f} meV")

# Film lattice and grid: stored splits of the directly relaxed cells (meV).
rows = {}
for line in (GRID / "attribution.txt").read_text().splitlines()[1:]:
    cells = [c.strip() for c in line.split("|")]
    numbers = [list(map(float, re.findall(r"-?\d+\.\d+", cell))) for cell in cells[1:5]]
    rows[cells[0]] = dict(pbe=numbers[0], u4=numbers[1], t_perp=numbers[2], angle=numbers[3][0])
for name, (pbe, u4, tp) in {k: (v["pbe"], v["u4"], v["t_perp"]) for k, v in rows.items()}.items():
    assert abs(u4[0] - (u4[1] + u4[2])) < 0.15 and abs(tp[0] - (tp[1] + tp[2])) < 0.15   # total = affine + relaxation
film = rows["film"]["u4"]
print(f"E_gamma on the film lattice, U_eff = 4 eV: affine {film[1]:.1f} + relaxation {film[2]:.1f} = {film[0]:.1f} meV")
affine_share = [100 * v["u4"][1] / v["u4"][0] for k, v in rows.items() if abs(v["u4"][0]) > 50]
print(f"affine share of E_gamma where |change| > 50 meV (U_eff = 4 eV): {min(affine_share):.0f}-{max(affine_share):.0f} % "
      f"over {len(affine_share)} points")

# ---------------------------------------------------------------------------------------------------------------
# Step 3: t_perp.  Affine part from the affine cell's t_perp, relaxation part stored; pressure from the figure data.
# ---------------------------------------------------------------------------------------------------------------
t_aff = {}
for line in (GRID / "tperp_aff.txt").read_text().splitlines():
    fields = line.split()
    if fields and fields[0].startswith("aff_"):
        t_aff[fields[0][4:]] = float(fields[1])             # t_perp at E_F (eV) of the affine cell
for name in POINTS:
    affine_pct = 100 * (t_aff[name] / T_PERP_0 - 1)
    stored = rows[name]["t_perp"][1]
    assert abs(affine_pct - stored) < 0.1, (name, affine_pct, stored)    # affine part recomputed from t_perp of the cell
print(f"affine t_perp of the nine cells recomputed from tperp_aff.txt (t_perp = {T_PERP_0} eV at 0 GPa): agrees to 0.1 %")
figure = {(r["panel"], r["item"]): r for r in csv.DictReader(open(LA / "fig_la327_unified_data.csv", encoding="utf-8"))}
t_pressure = [float(figure[("d", "Pressure")][k]) for k in ("affine", "internal", "total")]
t_film = [float(figure[("d", "Film")][k]) for k in ("affine", "internal", "total")]
print(f"t_perp at 8 GPa: affine {t_pressure[0]:+.1f} % + relaxation {t_pressure[1]:+.1f} % = {t_pressure[2]:+.1f} %;"
      f" on the film lattice {t_film[0]:+.1f} % + {t_film[1]:+.1f} % = {t_film[2]:+.1f} %")

# ---------------------------------------------------------------------------------------------------------------
# Step 4: the relaxation part of t_perp against the straightening of Ni-O1-Ni
# ---------------------------------------------------------------------------------------------------------------
straightening, relaxation = [], []
for name in POINTS:
    key = name.lower()
    relaxed = bridge_geometry(GRID / f"{key}_contcar")[1]
    affine = bridge_geometry(GRID / f"aff_{key}_contcar")[1]
    straightening.append(relaxed - affine)                   # degrees: relaxed minus affine angle
    relaxation.append(rows[name]["t_perp"][2])               # percent
    print(f"  {name:<5s} angle {affine:7.2f} -> {relaxed:7.2f} deg, straightening {straightening[-1]:5.2f} deg, "
          f"relaxation t_perp {relaxation[-1]:+5.1f} %")
slope, intercept = np.polyfit(straightening, relaxation, 1)
r = np.corrcoef(straightening, relaxation)[0, 1]
print(f"least-squares slope {slope:.2f} % per degree, r = {r:.2f}")

# ---------------------------------------------------------------------------------------------------------------
# Checks against the paper
# ---------------------------------------------------------------------------------------------------------------
print()
check("c axis, 8 GPa (percent)", 100 * (geometry["p2"][0] / c0 - 1), -1.9, 0.1, "Results, 'The gamma pocket follows...'")
check("c axis, film lattice (percent)", 100 * (geometry["film"][0] / c0 - 1), 1.7, 0.1, "Results, 'The gamma pocket follows...'")
check("Ni-O1-Ni at 0 GPa (deg)", geometry["p0"][1], 165.0, 0.05, "Methods")
check("Ni-O1-Ni at 8 GPa (deg)", geometry["p2"][1], 170.4, 0.05, "Fig. 3a,b; Supp. Table 2")
check("Ni-O1-Ni on the film lattice (deg)", geometry["film"][1], 171.0, 0.05, "Supp. Table 2")
check("E_gamma at 8 GPa, U_eff = 4 eV (meV)", e_u4[2], 40, 1.0, "Results, 'The gamma pocket follows...': +40 meV")
check("   affine part (meV)", e_u4[0], 29, 0.5, "Results, 'The gamma pocket follows...': 29 of the 40 meV")
check("E_gamma on the film lattice, U_eff = 4 eV (meV)", film[0], -321, 1.0, "Results, 'The gamma pocket follows...'")
assert 63.5 < min(affine_share) and max(affine_share) < 85.5                     # '64-85 %' of the shift is affine
check("lowest affine share (percent)", min(affine_share), 64, 0.5, "Results, 'The gamma pocket follows...': 64-85 %")
check("highest affine share (percent)", max(affine_share), 85, 0.5, "Results, 'The gamma pocket follows...': 64-85 %")
check("t_perp at 8 GPa (percent)", t_pressure[2], 11, 0.1, "Results, 'The gamma pocket follows...'")
check("t_perp on the film lattice (percent)", t_film[2], 5.4, 0.05, "Results, 'The gamma pocket follows...'")
assert t_film[0] < 0 < t_film[1]                                                  # affine loss, relaxation gain
check("slope of relaxation t_perp (percent per degree)", slope, 1.3, 0.05, "Results, 'The gamma pocket follows...'")
check("correlation coefficient r", r, 0.89, 0.01, "Results, 'The gamma pocket follows...'")
print("tutorial 7 passed")
