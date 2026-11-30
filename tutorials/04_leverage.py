"""Tutorial 4: the leverage of the bond-preserving motion and the share it predicts (equation (5) of the paper).

For eight compressions and two substitution steps the script takes the force-balance response H^+ f split into its
bond-preserving part u_b and the rest u_c, the gradients of a band-edge margin along both parts (central differences of
deposited first-principles margins), forms the geometric factor |u_b|/|u_c|, the property factor g_b/g_c and the
leverage l, and compares phi = l / (1 + l) from the start structure with the four-state share.  The contrast between
the x = 0.75 and the x = 0.5 spinel (equal bending, very different share) is worked out at the end.  The share of
each structure is the stored four-state share phi that Fig. 4d and Fig. 5a,b plot (data/four_state_leverage/
evaluation.json, key rows.<case>.phi_actual_signed, equal to key phase.<case>.phi of data/field_sectors/
energy_bound.json).  In the code the rest of the response is called u_c; it is the paper's u_r with the A-cation
motion included.

usage: python tutorials/04_leverage.py
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LEVERAGE = DATA / "four_state_leverage"
CALC = LEVERAGE / "calculations"

# folder name, label, connectivity.  k12_t45 = x = 0.75 spinel Mg(Sc0.25Sb0.75)2Se4 between 4 and 5 GPa, k12_05 = the same
# spinel between 0 and 5 GPa, k08 = the x = 0.5 spinel; the substitution steps S5 -> S6 and S11 -> S12 are read from
# data/alloy_leverage below.
COMPRESSIONS = [("k12_t45", "x=0.75 spinel, 4-5 GPa", "edge"), ("k12_05", "x=0.75 spinel, 0-5 GPa", "edge"),
                ("k08", "x=0.5 spinel, 0-5 GPa", "edge"), ("layered_na_sc_ino2", "Na(Sc,In)O2", "edge"),
                ("ca_tio3", "CaTiO3", "corner"), ("ca_sno3", "CaSnO3", "corner"),
                ("ca2_sn_tio6_rs", "Ca2SnTiO6", "corner"), ("ca8_sn6_ti2o24", "Ca8Sn6Ti2O24", "corner")]
EVALUATION_KEY = {"k12_t45": "k12_t45", "k12_05": "k12_05", "k08": "k08", "layered_na_sc_ino2": "Layered_NaScInO2",
                  "ca_tio3": "CaTiO3", "ca_sno3": "CaSnO3", "ca2_sn_tio6_rs": "Ca2SnTiO6_rs",
                  "ca8_sn6_ti2o24": "Ca8Sn6Ti2O24"}


def check(name, computed, paper, tol, where):
    """Print a computed value next to the paper value and assert agreement within the absolute tolerance tol."""
    print(f"{name:<50s} computed {computed:9.3f}   paper {paper:8.3f}   ({where})")
    assert abs(computed - paper) <= tol, f"{name}: {computed} differs from {paper} by more than {tol}"


def stored_share(case):
    """Return the stored four-state share phi of the case (the one that Fig. 4d and Fig. 5a,b plot)."""
    return evaluation[EVALUATION_KEY[case]]["phi_actual_signed"]


def margin_share(case):
    """Return the bending share of the change of the margin from the four deposited margins of the case (both
    addition orders averaged, as in tutorial 3)."""
    path = LEVERAGE / "group_a_fourstate" / case / "phi.json"
    path_b = CALC / case / "fourstate" / "phi.json"
    for p in (path, path_b):
        if p.exists():
            lam = json.loads(p.read_text())["Lambda_meV"]
            bend = 0.5 * ((lam["state10"] - lam["state00"]) + (lam["state11"] - lam["state01"]))
            return bend / (lam["state11"] - lam["state00"])
    raise FileNotFoundError(case)


evaluation = json.loads((LEVERAGE / "evaluation.json").read_text())["rows"]
rows = {}

# ---------------------------------------------------------------------------------------------------------------
# Step 1: geometric factor, property factor and leverage of eight compressions
# ---------------------------------------------------------------------------------------------------------------
for case, label, connectivity in COMPRESSIONS:
    u_b = np.load(CALC / case / "u_b.npy")                 # bond-preserving part of H^+ f (Angstrom, 3N numbers)
    u_c = np.load(CALC / case / "u_c.npy")                 # the rest of H^+ f, including the A-cation motion
    stored = json.loads((CALC / case / "leverage.json").read_text())
    margin = stored["Lambda_meV"]                          # margin of the statics at r_aff +- 0.25 |u_i| along u_i
    # Gradient of the margin along each unit direction: central difference over the step 2 x 0.25 |u_i|.
    g_b = (margin["bp"] - margin["bm"]) / (2 * 0.25 * np.linalg.norm(u_b))        # meV per Angstrom
    g_c = (margin["cp"] - margin["cm"]) / (2 * 0.25 * np.linalg.norm(u_c))
    assert abs(g_b - stored["g_b_meV_per_A"]) < 1e-6 and abs(g_c - stored["g_c_meV_per_A"]) < 1e-6
    geometric = np.linalg.norm(u_b) / np.linalg.norm(u_c)   # |u_b| / |u_c|
    prop = g_b / g_c                                        # signed property factor
    ell = prop * geometric                                  # leverage, equation (5)
    phi_pred = ell / (1 + ell)
    assert abs(phi_pred - stored["phi_pred"]) < 1e-9
    rows[case] = dict(label=label, connectivity=connectivity, geometric=geometric, property=prop, ell=ell,
                      phi_pred=phi_pred, phi_four=stored_share(case), g_b=g_b, g_c=g_c)

# The substitution steps S5 -> S6 and S11 -> S12 are stored as finished gradients and norms.
alloy = json.loads((DATA / "alloy_leverage" / "al_result.json").read_text())
for step, label in (("i0506", "S5 -> S6 substitution"), ("i1112", "S11 -> S12 substitution")):
    edge = alloy[step]["edge"]
    meta, res = alloy[step]["pred_meta"], alloy[step][edge]
    geometric = meta["u_b_norm"] / meta["u_c_norm"]
    prop = res["g_b"] / res["g_c"]
    ell = prop * geometric
    assert abs(ell / (1 + ell) - res["phi_pred"]) < 1e-9
    rows[step] = dict(label=label, connectivity="edge", geometric=geometric, property=prop, ell=ell,
                      phi_pred=ell / (1 + ell), phi_four=res["phi_meas"], g_b=res["g_b"], g_c=res["g_c"])

# ---------------------------------------------------------------------------------------------------------------
# Step 2: does the start structure name the carrier?  Same sign as the four-state share and same side of one half
# (Results, 'The start structure names the carrier')
# ---------------------------------------------------------------------------------------------------------------
def names_carrier(r):
    """Return True if the predicted share has the sign of the four-state share and lies on the same side of 1/2."""
    return np.sign(r["phi_pred"]) == np.sign(r["phi_four"]) and (r["phi_pred"] > 0.5) == (r["phi_four"] > 0.5)


print(f"{'structure and lever':<26s}{'|u_b|/|u_r|':>12s}{'g_b/g_r':>10s}{'leverage':>10s}{'phi=l/(1+l)':>13s}"
      f"{'names carrier':>15s}")
for r in rows.values():
    print(f"{r['label']:<26s}{r['geometric']:12.3f}{r['property']:10.3f}{r['ell']:10.3f}{100 * r['phi_pred']:12.1f}%"
          f"{'yes' if names_carrier(r) else 'no':>15s}")
named = [names_carrier(r) for r in rows.values()]
print(f"\nleverage names the carrier (sign and side of one half) in {sum(named)} of {len(named)} steps")
assert all(named) and len(named) == 10
four = [r["phi_four"] for r in rows.values()]

# ---------------------------------------------------------------------------------------------------------------
# Step 3: the contrast x = 0.75 against x = 0.5 (Results, 'A force-starved bend carries the band edge'), with the shares
# recomputed from the four deposited margins of each spinel
# ---------------------------------------------------------------------------------------------------------------
enrichment = {r["system"]: float(r["enrichment_actual"]) for r in
              csv.DictReader(open(DATA / "bending_enrichment" / "enrichment_all_systems.csv", encoding="utf-8"))}
eps_075 = enrichment["MgSc0.5Sb1.5Se4 (k12, tight)"]
eps_05 = enrichment["MgScSbSe4 (k08 ordering)"]
print("\n                          x=0.75 (4-5 GPa)   x=0.5 (0-5 GPa)")
print(f"enrichment of bending     {eps_075:16.1f}   {eps_05:15.1f}")
print(f"g_b (meV per Angstrom)    {rows['k12_t45']['g_b']:16.3f}   {rows['k08']['g_b']:15.3f}")
print(f"g_r (meV per Angstrom)    {rows['k12_t45']['g_c']:16.1f}   {rows['k08']['g_c']:15.1f}")
print(f"geometric factor          {rows['k12_t45']['geometric']:16.3f}   {rows['k08']['geometric']:15.3f}")
print(f"property factor           {rows['k12_t45']['property']:16.3f}   {rows['k08']['property']:15.4f}")
print(f"four-state share          {100 * margin_share('k12_t45'):15.1f}%   {100 * margin_share('k08'):14.1f}%")
spread_geometric = rows["k12_t45"]["geometric"] / rows["k08"]["geometric"]
spread_property = abs(rows["k12_t45"]["property"] / rows["k08"]["property"])
print(f"geometric factors differ by {spread_geometric:.1f}, property factors by {spread_property:.0f}")

# ---------------------------------------------------------------------------------------------------------------
# Checks against the paper
# ---------------------------------------------------------------------------------------------------------------
check("x=0.5 enrichment of bending", eps_05, 17, 0.5, "Results, 'A force-starved bend carries the band edge': 17-fold")
check("x=0.5 four-state share (percent)", 100 * margin_share("k08"), -1.5, 0.05, "Results, 'A force-starved bend...'")
check("x=0.75 four-state share (percent)", 100 * margin_share("k12_t45"), 90.2, 0.05, "Supplementary Table 3")
check("g_b at x=0.75 (meV per Angstrom)", rows["k12_t45"]["g_b"], 200, 5, "Supplementary Note 6: 0.20 eV/Angstrom")
check("g_b at x=0.5 (meV per Angstrom)", rows["k08"]["g_b"], 0.2, 0.05, "Supplementary Note 6: 0.2 meV/Angstrom")
check("geometric factor, x=0.5", rows["k08"]["geometric"], 0.25, 0.005, "Supplementary Note 6")
assert spread_geometric < 3 and spread_property > 500          # 'within threefold' and 'three orders of magnitude'
check("highest four-state share (percent)", 100 * max(four), 121.5, 0.05, "Supplementary Table 3, Ca2SnTiO6")
shift = max(abs(r["phi_pred"] - r["phi_four"]) for r in rows.values())
check("largest shift of the share by relaxation (points)", 100 * shift, 64, 1.5, "Results, 'The start structure names the carrier'")
check("Na(Sc,In)O2 property factor", rows["layered_na_sc_ino2"]["property"], 7.2, 0.05, "Results, 'A force-starved bend...'")
check("Na(Sc,In)O2 four-state share (percent)", 100 * rows["layered_na_sc_ino2"]["phi_four"], 8.7, 0.05, "Supplementary Table 3")
check("Na(Sc,In)O2 geometric factor", rows["layered_na_sc_ino2"]["geometric"], 0.03, 0.005, "Results, 'A force-starved bend...'")
print("tutorial 4 passed")
