"""Tutorial 5: the exact local-network split of a band-edge margin (Fig. 4b, Methods 'Wannier Hamiltonians').

A Wannier Hamiltonian is a sum of blocks, so every band energy is exactly the sum of the expectation values of the
blocks.  Grouping the blocks into local (on-site and intraoctahedral B-X), network (all other hopping) and A-X parts
splits a margin into parts.  The script (1) shows on a small random model why the split is exact and why its parts
depend on the basis while the margin does not, and (2) reads the deposited block expectation values of the 5-GPa
conduction margin of the x = 0.75 spinel in two Wannier bases and does the arithmetic of the near cancellation.

The Hamiltonians themselves (wannier90_hr.dat) are not deposited, so step 2 starts from the stored expectation values.

usage: python tutorials/05_local_network_split_of_a_margin.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WANNIER = ROOT / "data" / "spinel_wannier_soc" / "results"
BASES = {"maximally localized": WANNIER / "wannier_mlwf_converged" / "wpart.json",
         "projected": WANNIER / "wannier_proj_converged" / "wpart.json"}


def check(name, computed, paper, tol, where):
    """Print a computed value next to the paper value and assert agreement within the absolute tolerance tol."""
    print(f"{name:<54s} computed {computed:10.2f}   paper {paper:9.2f}   ({where})")
    assert abs(computed - paper) <= tol, f"{name}: {computed} differs from {paper} by more than {tol}"


# ---------------------------------------------------------------------------------------------------------------
# Step 1: a toy model.  H = H_local + H_hop, three sites with two orbitals each.
# ---------------------------------------------------------------------------------------------------------------
rng = np.random.default_rng(1)
n_site, n_orb = 3, 2
dim = n_site * n_orb
A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
H = 0.5 * (A + A.conj().T)                                   # a Hermitian Hamiltonian (eV)
site = np.repeat(np.arange(n_site), n_orb)
same_site = site[:, None] == site[None, :]
H_local = np.where(same_site, H, 0)                          # the blocks within a site
H_hop = np.where(same_site, 0, H)                            # the blocks between sites
assert np.allclose(H, H_local + H_hop)                       # linearity: H is the sum of its blocks


def edge_parts(Hk, level):
    """Return the energy of the given level of Hk and its local and hopping parts <psi|H_g|psi>."""
    w, V = np.linalg.eigh(Hk)
    psi = V[:, level]
    local = np.real(psi.conj() @ np.where(same_site, Hk, 0) @ psi)      # same-site blocks of Hk
    hop = np.real(psi.conj() @ np.where(same_site, 0, Hk) @ psi)        # between-site blocks of Hk
    return w[level], local, hop


# Two levels compete (a stand-in for the valleys alpha and beta); their energy difference is a margin.  A unitary
# exp(i theta G) with G mixing the sites changes the basis, and with it the blocks, but not the crystal.
G = rng.normal(size=(dim, dim))
G = 0.5 * (G + G.T)
g_val, g_vec = np.linalg.eigh(G)
print("toy model, margin = E_3 - E_2 (eV)")
print(f"{'basis':<22s}{'margin':>9s}{'local part':>12s}{'hopping part':>14s}")
for theta in (0.0, 0.3, 0.6):
    U = (g_vec * np.exp(1j * theta * g_val)) @ g_vec.conj().T           # unitary change of basis
    Hb = U.conj().T @ H @ U                                             # the same crystal in the new basis
    e3, l3, h3 = edge_parts(Hb, 3)
    e2, l2, h2 = edge_parts(Hb, 2)
    assert abs(e3 - l3 - h3) < 1e-12 and abs(e2 - l2 - h2) < 1e-12      # exact split of each level
    print(f"{'rotation ' + str(theta):<22s}{e3 - e2:9.4f}{l3 - l2:12.4f}{h3 - h2:14.4f}")
    if theta == 0.0:
        margin0 = e3 - e2
    assert abs((e3 - e2) - margin0) < 1e-12                             # the margin does not depend on the basis
print("the margin is the same in every basis; the local and hopping parts are not")
print()

# ---------------------------------------------------------------------------------------------------------------
# Step 2: the 5-GPa conduction margin of the x = 0.75 spinel in two Wannier bases
# ---------------------------------------------------------------------------------------------------------------
results = {}
for name, path in BASES.items():
    d = json.loads(path.read_text())
    lam = d["Lambda_C"]                                      # all entries in meV: E_C(R) - E_C(Gamma), split by block
    results[name] = d
    local = lam["onsite"] + lam["BX_oct"]
    network = lam["network"]
    a_x = lam["AX_link"]
    onsite_fine = lam["onsite_A"] + lam["onsite_B"] + lam["onsite_X"]
    network_fine = lam["net_XX"] + lam["net_BB"] + lam["net_BX_remote"] + lam["net_A_other"]
    assert abs(local - lam["local_L"]) < 1e-9 and abs(onsite_fine - lam["onsite"]) < 1e-9
    assert abs(network_fine - network) < 1e-9
    assert abs(local + network + a_x - lam["Lambda_meV"]) < 1e-9           # the split is exact
    print(f"{name} basis (Wannier90, {d['nocc']} occupied bands)")
    print(f"  on-site {lam['onsite']:9.1f}  (A {lam['onsite_A']:.1f}, B {lam['onsite_B']:.1f}, X {lam['onsite_X']:.1f})")
    print(f"  intraoctahedral B-X {lam['BX_oct']:9.1f}")
    print(f"  local = {local:9.1f}")
    print(f"  network = {network:9.1f}  (X-X {lam['net_XX']:.1f}, B-B {lam['net_BB']:.1f}, "
          f"remote B-X {lam['net_BX_remote']:.1f}, other A {lam['net_A_other']:.1f})")
    print(f"  A-X nearest = {a_x:9.1f}")
    print(f"  sum = {local + network + a_x:.3f} meV;  DFT margin {d['DFT_Lambda_C_meV']:.3f} meV;  "
          f"margin / local = {100 * abs(lam['Lambda_meV'] / local):.2f} %, margin / network = "
          f"{100 * abs(lam['Lambda_meV'] / network):.2f} %")
    print(f"  validation: 24 DFT edge levels reproduced within {d['validation_edge24_match_max_abs_eV']:.1e} eV, "
          f"{d['ingap_ghost_states_max']} in-gap states")
    assert d["valid"] and d["validation_edge24_match_max_abs_eV"] < 2e-5 and d["ingap_ghost_states_max"] == 0
    assert abs(lam["Lambda_meV"] - d["DFT_Lambda_C_meV"]) < 0.01          # Wannier margin vs DFT, meV

# ---------------------------------------------------------------------------------------------------------------
# Checks against the paper
# ---------------------------------------------------------------------------------------------------------------
print()
local_values = [results[n]["Lambda_C"]["local_L"] for n in BASES]
network_values = [results[n]["Lambda_C"]["network_N"] for n in BASES]
check("margin, maximally localized basis (meV)", results["maximally localized"]["Lambda_C"]["Lambda_meV"], 6.8, 0.05,
      "Results, 'A force-starved bend...'")
check("margin, projected basis (meV)", results["projected"]["Lambda_C"]["Lambda_meV"], 6.8, 0.05, "Results, 'A force-starved bend...'")
check("local part, maximally localized (meV)", results["maximally localized"]["Lambda_C"]["local_L"], -861.4, 0.05,
      "Supplementary Note 6")
check("network part, maximally localized (meV)", results["maximally localized"]["Lambda_C"]["network_N"], 927.2, 0.05,
      "Supplementary Note 6")
check("A-X part, maximally localized (meV)", results["maximally localized"]["Lambda_C"]["A_link"], -59.0, 0.05,
      "Supplementary Note 6")
check("local part, projected (meV)", results["projected"]["Lambda_C"]["local_L"], -1034.6, 0.05, "Supplementary Note 6")
check("network part, projected (meV)", results["projected"]["Lambda_C"]["network_N"], 1023.3, 0.05, "Supplementary Note 6")
check("A-X part, projected (meV)", results["projected"]["Lambda_C"]["A_link"], 18.2, 0.05, "Supplementary Note 6")
assert -1100 < min(local_values) and max(local_values) < -800        # 'near -1 eV': -0.86 to -1.03 eV
assert 900 < min(network_values) and max(network_values) < 1100      # 'near +1 eV': +0.93 to +1.02 eV
assert all(abs(results[n]["Lambda_C"]["Lambda_meV"]) < 0.01 * min(abs(l), abs(m))
           for n, l, m in zip(BASES, local_values, network_values))   # margin under 1 % of either part
print("margin below 1 % of the local and of the network part in both bases")
print("tutorial 5 passed")
