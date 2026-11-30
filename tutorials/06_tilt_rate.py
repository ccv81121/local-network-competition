"""Tutorial 6: why CaTiO3 tilts faster than CaSnO3 under pressure (Results, 'Softness orders the tilt and the source selects
the symmetry').

Reads the relaxed structures under pressure to get the tilt rates (mean B-O-B angle per GPa), and the force and force
constants at the start structure of the 0 -> 5 GPa step to get the force along the tilt coordinate and the tilt
stiffness with all other coordinates relaxed.  Force over stiffness gives the predicted ratio of the rates, and the
counterfactual with the stiffness of CaSnO3 reproduces the order that the tolerance factor predicts.

usage: python tutorials/06_tilt_rate.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
STRUCTURES = DATA / "tilt_pressure" / "inputs"                      # relaxed CONTCARs at 0, 5, 10, 15, 20 GPa
CASES = DATA / "bending_enrichment" / "full_force_balance"          # force, force constants and start structure
MATERIALS = {"CaTiO3": "ca_tio3", "CaSnO3": "ca_sno3"}
PRESSURES = (0, 5, 10, 15, 20)
# Measured rates, degrees per GPa (decrease of the B-O-B angle): CaSnO3 single crystal, Zhao et al. (2004); CaTiO3
# range spanned by the estimates of Zhao et al. and Guennou et al. (2010)
MEASURED = {"CaSnO3": (0.104, 0.016), "CaTiO3": (0.131, 0.134, 0.160)}


def check(name, computed, paper, tol, where):
    """Print a computed value next to the paper value and assert agreement within the absolute tolerance tol."""
    print(f"{name:<52s} computed {computed:9.4f}   paper {paper:8.4f}   ({where})")
    assert abs(computed - paper) <= tol, f"{name}: {computed} differs from {paper} by more than {tol}"


def read_poscar(path):
    """Return the lattice (rows, Angstrom), species per atom and fractional coordinates of a POSCAR or CONTCAR."""
    lines = Path(path).read_text().splitlines()
    lattice = np.array([[float(x) for x in lines[i].split()] for i in (2, 3, 4)]) * float(lines[1])
    names, counts = lines[5].split(), [int(x) for x in lines[6].split()]
    first = 8 + (lines[7].strip()[0] in "sS")
    frac = np.array([[float(x) for x in lines[first + i].split()[:3]] for i in range(sum(counts))])
    return lattice, np.repeat(names, counts), frac


def tilt_pairs(lattice, species, frac):
    """For every oxygen return the two nearest B cations as (O index, B index, B image) twice.  The B atoms are
    the atoms that are neither Ca nor O; images -1, 0, 1 along each axis are searched."""
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    pairs = []
    for o in np.flatnonzero(species == "O"):
        candidates = []
        for b in np.flatnonzero(~np.isin(species, ["Ca", "O"])):
            for s in shifts:
                candidates.append((np.linalg.norm((frac[b] + s - frac[o]) @ lattice), b, tuple(s)))
        candidates.sort()
        d_first, d_second, d_third = candidates[0][0], candidates[1][0], candidates[2][0]
        assert d_third - d_second > 0.5, "an oxygen must have exactly two B neighbours"
        pairs.append((o, candidates[0][1:], candidates[1][1:]))
    return pairs


def mean_angle(positions, lattice, pairs):
    """Return the mean B-O-B angle (degrees) for Cartesian positions (Angstrom)."""
    angles = []
    for o, (b1, s1), (b2, s2) in pairs:
        d1 = positions[b1] + np.array(s1) @ lattice - positions[o]
        d2 = positions[b2] + np.array(s2) @ lattice - positions[o]
        angles.append(np.degrees(np.arccos(d1 @ d2 / np.linalg.norm(d1) / np.linalg.norm(d2))))
    return float(np.mean(angles))


# ---------------------------------------------------------------------------------------------------------------
# Step 1: the tilt rates from the relaxed structures under pressure
# ---------------------------------------------------------------------------------------------------------------
angle = {}
for name, folder in MATERIALS.items():
    values = []
    for p in PRESSURES:
        lattice, species, frac = read_poscar(STRUCTURES / folder / f"p{p:02d}_contcar")
        values.append(mean_angle(frac @ lattice, lattice, tilt_pairs(lattice, species, frac)))
    angle[name] = np.array(values)
    print(f"{name}: mean B-O-B angle at {PRESSURES} GPa = " + ", ".join(f"{v:.2f}" for v in values) + " deg")
rate = {name: (a[0] - a[1]) / 5.0 for name, a in angle.items()}      # 0 -> 5 GPa, degrees per GPa
print(f"tilt rate 0-5 GPa: CaTiO3 {rate['CaTiO3']:.3f}, CaSnO3 {rate['CaSnO3']:.3f} deg/GPa; "
      f"CaTiO3 is {100 * (rate['CaTiO3'] / rate['CaSnO3'] - 1):.1f} % faster")

# ---------------------------------------------------------------------------------------------------------------
# Step 2: force along the tilt and the relaxed tilt stiffness at the start structure of the 0 -> 5 GPa step
# ---------------------------------------------------------------------------------------------------------------
force_tilt, stiffness, clamped, o_o = {}, {}, {}, {}
for name, folder in MATERIALS.items():
    case = CASES / folder / "p0_p5"
    meta = json.loads((case / "meta.json").read_text())
    lattice = np.array(meta["lattice_P2"])                  # 5-GPa lattice, fixed in this step
    frac = np.array(meta["frac_start"])                     # 0-GPa fractional coordinates: the start structure
    species = np.repeat(meta["species"], meta["counts"])
    n_atoms = len(species)
    pairs = tilt_pairs(lattice, species, frac)
    r_aff = frac @ lattice
    # Tilt coordinate theta(r) = mean B-O-B angle; its gradient g at r_aff by central differences (1e-4 Angstrom).
    g = np.zeros(3 * n_atoms)
    for k in range(3 * n_atoms):
        up, down = r_aff.copy(), r_aff.copy()
        up[k // 3, k % 3] += 1e-4
        down[k // 3, k % 3] -= 1e-4
        g[k] = (mean_angle(up, lattice, pairs) - mean_angle(down, lattice, pairs)) / 2e-4
    # Force-constant matrix, force at the start structure; remove the three translations as in tutorial 2.
    H = np.load(case / "H.npy")
    f = np.load(case / "hessian" / "ref" / "forces.npy").ravel()
    T = np.zeros((3 * n_atoms, 3))
    for a in range(3):
        T[a::3, a] = 1 / np.sqrt(n_atoms)
    Q = np.eye(3 * n_atoms) - T @ T.T
    w, V = np.linalg.eigh(Q @ H @ Q)
    keep = np.argsort(np.abs(w))[3:]
    H_plus = V[:, keep] @ np.diag(1 / w[keep]) @ V[:, keep].T       # pseudoinverse without translations
    f, g = Q @ f, Q @ g
    e = g / np.linalg.norm(g)                                        # unit tilt direction
    force_tilt[name] = e @ f                                         # force along the tilt, eV/Angstrom
    stiffness[name] = 1 / (e @ H_plus @ e)                           # tilt stiffness, all other coordinates relaxed
    clamped[name] = e @ (Q @ H @ Q) @ e                              # tilt stiffness with all others clamped
    E = e.reshape(-1, 3)
    HB = (Q @ H @ Q).reshape(n_atoms, 3, n_atoms, 3)
    o_o[name] = (sum(E[i] @ HB[i, :, i, :] @ E[i] for i in range(n_atoms)),                       # on-site terms
                 sum(E[i] @ HB[i, :, j, :] @ E[j] for i in range(n_atoms) for j in range(n_atoms) if i != j))
    assert np.allclose(E[species != "O"], 0, atol=1e-9)              # the tilt moves only the oxygens
    predicted = g @ H_plus @ f                                       # predicted change of the mean angle, degrees
    print(f"{name}: force along tilt {force_tilt[name]:.4f} eV/A, relaxed stiffness {stiffness[name]:.2f} eV/A^2, "
          f"clamped {clamped[name]:.2f}; predicted angle change {predicted:.3f} deg")

# ---------------------------------------------------------------------------------------------------------------
# Step 3: force over stiffness, and the counterfactual with the stiffness of CaSnO3
# ---------------------------------------------------------------------------------------------------------------
push = {n: abs(force_tilt[n]) / stiffness[n] for n in MATERIALS}                 # displacement along the tilt, Angstrom
ratio_push = push["CaTiO3"] / push["CaSnO3"]
print(f"\nforce / stiffness: CaTiO3 {push['CaTiO3']:.4f}, CaSnO3 {push['CaSnO3']:.4f} A; ratio {ratio_push:.3f}")
ratio_force = force_tilt["CaTiO3"] / force_tilt["CaSnO3"]
# With the stiffness of CaSnO3 the tilt follows the push alone: scale the CaSnO3 rate by the ratio of the forces.
rate_equal_stiffness = rate["CaSnO3"] * ratio_force
print(f"force ratio CaTiO3 / CaSnO3 = {ratio_force:.3f}; CaTiO3 at the stiffness of CaSnO3 would tilt at "
      f"{rate_equal_stiffness:.4f} deg/GPa, against {rate['CaSnO3']:.4f} for CaSnO3")
print(f"clamped stiffness: CaTiO3 {clamped['CaTiO3']:.2f}, CaSnO3 {clamped['CaSnO3']:.2f} eV/A^2 "
      f"({100 * (1 - clamped['CaTiO3'] / clamped['CaSnO3']):.0f} % lower); on-site O terms "
      f"{o_o['CaTiO3'][0]:.2f} / {o_o['CaSnO3'][0]:.2f}, O-O coupling {o_o['CaTiO3'][1]:.2f} / {o_o['CaSnO3'][1]:.2f}")

# ---------------------------------------------------------------------------------------------------------------
# Checks against the paper
# ---------------------------------------------------------------------------------------------------------------
check("force along the tilt, CaTiO3 (eV/A)", force_tilt["CaTiO3"], -0.191, 0.0005, "Results, 'Softness orders the tilt...'")
check("force along the tilt, CaSnO3 (eV/A)", force_tilt["CaSnO3"], -0.201, 0.0005, "Results, 'Softness orders the tilt...'")
check("relaxed tilt stiffness, CaTiO3 (eV/A^2)", stiffness["CaTiO3"], 4.34, 0.005, "Results, 'Softness orders the tilt...'")
check("relaxed tilt stiffness, CaSnO3 (eV/A^2)", stiffness["CaSnO3"], 5.74, 0.005, "Results, 'Softness orders the tilt...'")
check("force/stiffness, CaTiO3 faster by (percent)", 100 * (ratio_push - 1), 26, 0.5, "Results, 'Softness orders the tilt...'")
check("tilt rate CaTiO3 (deg/GPa)", rate["CaTiO3"], 0.132, 0.0005, "Results, 'Softness orders the tilt...'")
check("tilt rate CaSnO3 (deg/GPa)", rate["CaSnO3"], 0.108, 0.0005, "Results, 'Softness orders the tilt...'")
check("full calculation, CaTiO3 faster by (percent)", 100 * (rate["CaTiO3"] / rate["CaSnO3"] - 1), 22, 1.0,
      "Results, 'Softness orders the tilt...' (22 % is 0.132 / 0.108)")
check("angle change 0-5 GPa, CaTiO3 (deg)", -5 * rate["CaTiO3"], -0.660, 0.0005, "Supplementary Note 3")
check("angle change 0-5 GPa, CaSnO3 (deg)", -5 * rate["CaSnO3"], -0.538, 0.0005, "Supplementary Note 3")
assert 0.13 <= rate["CaTiO3"] <= 0.16                                 # within the measured 0.13-0.16 deg/GPa
assert abs(rate["CaSnO3"] - MEASURED["CaSnO3"][0]) <= MEASURED["CaSnO3"][1]   # within 0.104(16) deg/GPa
assert rate_equal_stiffness < rate["CaSnO3"]                          # tolerance-factor order restored
check("clamped tilt stiffness, CaTiO3 (eV/A^2)", clamped["CaTiO3"], 5.01, 0.005, "Supplementary Note 3")
check("clamped tilt stiffness, CaSnO3 (eV/A^2)", clamped["CaSnO3"], 6.50, 0.005, "Supplementary Note 3")
check("O-O coupling part, CaTiO3 (eV/A^2)", o_o["CaTiO3"][1], -2.96, 0.005, "Supplementary Note 3")
check("O-O coupling part, CaSnO3 (eV/A^2)", o_o["CaSnO3"][1], -2.08, 0.005, "Supplementary Note 3")
print("tutorial 6 passed")
