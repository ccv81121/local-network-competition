"""Constants and structure helpers of Fig. 3 (La3Ni2O7 under pressure and in the film); the panels themselves are
drawn in figs/fig3_compose.py, which imports the constants, bilayer() and interpolate().
The constants hold the 3 x 3 grid of in-plane lattice parameter a_p and c axis (E_gamma and t_perp from PBE+U with
U = 4 eV, relaxed structures in data/la3ni2o7), the affine and relaxation parts of the changes, and the Ni-O1-Ni
straightening; the comments at each constant name the data file it is typed from."""
import numpy as np

# 3x3 lattice grid (PBE+U, U = 4 eV): grid point A<i>C<j> takes a_p in order of increasing compression (A0..A2) and c in
# order of increasing length (C0..C2); A0C1 is the relaxed 0-GPa cell.
# R_U4_MEV is E_gamma (U = 4 eV, meV) on the grid: the "dR U4 total" column of data/la3ni2o7/drive_plane_grid/
# attribution.txt plus the A0C1 value (-24.1), e.g. A0C0: 102.1 - 24.1 = 78.0.
# T_PERP is t_perp of the relaxed cells from the same folder, T_PERP_0 * (1 + "dt_perp % total" / 100) with T_PERP_0 the
# value at A0C1; tperp_aff.txt holds t_perp of the affine cells.
A_P = np.array([3.8522, 3.804, 3.756])
C_AXIS = np.array([19.926, 20.376, 20.826])
R_U4_MEV = np.array([[78.0, -24.1, -222.2], [40.2, -108.5, -300.9], [-14.3, -195.7, -382.5]])
T_PERP = np.array([[1.0031, 0.9745, 0.9408], [1.0620, 1.0246, 0.9657], [1.1232, 1.0766, 0.9821]])
T_PERP_0 = 0.9745
END_LATTICE = {"P2": (3.7930, 19.983), "film": (3.756, 20.720)}    # relaxed pressure end state, film (a_p, c)

# affine step and internal relaxation of the gamma-band top E_gamma (meV, U = 4 eV; pbe: total without U) and of
# t_perp (%); the values are in data/la3ni2o7/fig_la327_unified_data.csv and drive_plane_grid/attribution.txt
GAMMA_SHIFT_MEV = {"Pressure": dict(affine=29.0, relaxation=10.7, pbe=-9.0),
                   "Film": dict(affine=-247.8, relaxation=-72.8, pbe=-145.6)}
T_PERP_CHANGE_PCT = {"Pressure": dict(affine=5.07, relaxation=5.95), "Film": dict(affine=-3.99, relaxation=9.39)}
# Ni-O1-Ni straightening (deg) and relaxation part of the t_perp change (%) on the grid and in the film; the e rows of
# data/la3ni2o7/fig_la327_unified_data.csv hold the same numbers
STRAIGHTENING = {"A0C0": (0.12, -2.4), "A0C2": (-0.53, 1.1), "A1C1": (2.77, 4.6), "A2C1": (5.55, 9.3),
                 "A1C0": (3.41, 3.2), "A1C2": (1.53, 3.7), "A2C0": (8.06, 9.0), "A2C2": (3.54, 6.3),
                 "film": (5.27, 9.4)}
STRAIGHTENING_PRESSURE = (5.42, 5.95)            # sum of the 0 -> P1 and P1 -> P2 intervals, not fitted
STRUCTURES = {"0 GPa": "la327_p0", "Pressure": "la327_p2", "Film": "la327_film"}


def read_poscar(path):
    """Lattice (rows), fractional coordinates and element symbols of a VASP 5 POSCAR/CONTCAR."""
    lines = path.read_text().splitlines()
    lattice = np.array([[float(x) for x in lines[i].split()] for i in (2, 3, 4)])
    counts = [int(x) for x in lines[6].split()]
    symbols = [s for s, n in zip(lines[5].split(), counts) for _ in range(n)]
    frac = np.array([[float(x) for x in lines[8 + i].split()[:3]] for i in range(sum(counts))])
    return lattice, frac, symbols


def oxygen_sites(lattice, frac, symbols):
    """Ni indices and O indices by site: O1 inner apical (two Ni along c), O2 outer apical (one Ni along c),
    Op planar. Neighbours within 2.4 A, minimum image by rounding (exact for the orthorhombic cells used here)."""
    ni = [i for i, s in enumerate(symbols) if s == "Ni"]
    out = {"Ni": ni, "O1": [], "O2": [], "Op": []}
    for i, s in enumerate(symbols):
        if s != "O":
            continue
        d = frac[ni] - frac[i]
        d = (d - np.round(d)) @ lattice
        near = [v for v in d if np.linalg.norm(v) < 2.4]
        axial = [v for v in near if abs(v[2]) > 0.8 * np.linalg.norm(v)]
        key = "O1" if len(near) == 2 and len(axial) == 2 else "O2" if len(near) == 1 and len(axial) == 1 else "Op"
        out[key].append(i)
    return out


def bilayer(path):
    """One bilayer (two NiO6 sharing O1) projected on the plane of the Ni-O1-Ni bend, in A relative to O1.
    Returns the two octahedra (lower first) and the Ni-O1-Ni angle in degrees."""
    lattice, frac, symbols = read_poscar(path)
    sites = oxygen_sites(lattice, frac, symbols)
    o1 = sites["O1"][0]

    def rel(i, ref):
        d = frac[i] - frac[ref]
        return (d - np.round(d)) @ lattice

    ni = sorted(sites["Ni"], key=lambda i: np.linalg.norm(rel(i, o1)))[:2]
    octs = []
    for a in ni:
        ra = rel(a, o1)
        o2 = min(sites["O2"], key=lambda j: np.linalg.norm(rel(j, a)))
        op = sorted(sites["Op"], key=lambda j: np.linalg.norm(rel(j, a)))[:4]
        octs.append(dict(Ni=ra, O2=ra + rel(o2, a), Op=[ra + rel(j, a) for j in op]))
    mid = (octs[0]["Ni"] + octs[1]["Ni"]) / 2
    ez = np.array([0, 0, 1.0])
    side = -mid
    side[2] = 0
    ex = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([1.0, 0, 0])

    def project(v):
        return np.array([v @ ex, v @ ez])

    out = []
    for o in sorted(octs, key=lambda o: o["Ni"][2]):
        out.append(dict(Ni=project(o["Ni"]), O1=project(np.zeros(3)), O2=project(o["O2"]),
                        Op=[project(v) for v in o["Op"]], d_ni_o2=float(np.linalg.norm(o["O2"] - o["Ni"]))))
    v1, v2 = -octs[0]["Ni"], -octs[1]["Ni"]
    angle = float(np.degrees(np.arccos(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2))))
    return out, angle


def _lagrange(x, nodes):
    """Return the three quadratic Lagrange basis polynomials on nodes, evaluated at x (shape (3, ...))."""
    return np.array([np.prod([(x - nodes[m]) / (nodes[k] - nodes[m]) for m in range(3) if m != k], axis=0)
                     for k in range(3)])


def interpolate(grid, a_p, c):
    """Biquadratic interpolation through the 3x3 lattice grid."""
    return np.einsum("i...,ij,j...->...", _lagrange(a_p, A_P), grid, _lagrange(c, C_AXIS))


ORBITAL_KEY = {"0 GPa": "p0", "Pressure": "p2", "Film": "film"}
