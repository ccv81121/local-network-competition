# Symmetry-sector (field) form of local-network competition

Supports Supplementary Note 1: the sector sum rule and self-stress counts and the energy-share bound of equation (6), together with the geometric and property factors of Fig. 4d and Fig. 5a,b (`energy_bound.json`, key `phase`; Tutorial 4 reads this file), the symmetry sectors of Fig. 2b (`closed_loop.json`) and the Ti→Sn fields of Fig. 2c–e and Supplementary Fig. 1 (`dispersion/real_field.npz`). Numpy and spglib; the scripts only read other `data/` folders, each runs in under a minute and writes its json next to itself.

- `checks.py` -> `checks.json`: validation of the force-balance analysis (`analyse`, `full_H`) on the x = 0.75 spinel (`k12`) 4-5 GPa, CaTiO3/CaSnO3 0-5 GPa and the alloy-leverage runs. `closed_loop.py` imports its definitions.
- `closed_loop.py` -> `closed_loop.json`: space-group (Pnma, 20 atoms, 8 operations) sector decomposition of the single-Ti breathing force and response in CaTiO3 and CaSnO3; sector sum rule (`single_site_sumrule_s_u` vs `single_site_direct_s_u`), per-sector `f2_frac`, `u2_net_frac`, `s_u`, Schur stiffness `Sb_min`, rigid-octahedron overlap `soft_rot_overlap`, Ag weight of uniform compression (`compression_f2_by_irrep`).
- `selfstress.py` -> `selfstress.json`: self-stress counts of the cubic B-X bond network at Gamma, X, M, R, and B-O-B bend angles with `tan2_half_mean` of the tilted cells; prints the Ag/B3g force-weight ratio from `closed_loop.json` (run after it).

Inputs (all under `data/`): `spinel_pressure_path/force_balance/{meta.json,forces/ref.npy}`, `force_balance_reference/{forces/*.npy,inputs/pressure_bond_accommodation.json}`, `bending_enrichment/full_force_balance/{ca_tio3,ca_sno3}/p0_p5/{meta.json,hessian/*/forces.npy}`, `alloy_leverage/runs/<iv>/{H.npy,f.npy}`.

Rerun from the repository root (`selfstress.py` reads `closed_loop.json`, so it runs after `closed_loop.py`):

    python -I data/field_sectors/checks.py
    python -I data/field_sectors/closed_loop.py
    python -I data/field_sectors/selfstress.py

The three jsons reproduce byte-identically. The numbers feed Supplementary Note 1 and the 95% quoted in the main text, which is the B1g value of `u2_net_frac*s_u` divided by its sum over sectors.

- `energy_bound.py` → `energy_bound.json`: the energy-share bound e_b ≤ (s_f s_u)^{1/2}/γ (Cauchy–Schwarz, equation (6); γ is the cosine κ of the paper; Supplementary Note 1) and its corollary φ/(1−φ) ≥ (g_b/g_r) γ e_b s_f^{−1/2}, checked on the six compressed structures with force constants (`bound`). The table also has the geometric and property factors of eight compressions and two substitution steps for Fig. 4d and Fig. 5a,b (`phase`), and checks that their product reproduces φ_pred. Inputs: `four_state_leverage/calculations/*/{F_raff,u_b,u_c,u_pred}.npy` and `leverage.json`, `bending_enrichment/enrichment_all_systems.csv`, `four_state_leverage/evaluation.json`, `alloy_leverage/al_result.json`. Run: `python -I data/field_sectors/energy_bound.py`.
- `response_fields.py` → `response_fields.npz`: real-space response of the 20-atom CaTiO3 cell to a breathing force on one Ti (bond-preserving part and remainder); s_u = 10.31%, rigid-rotation share of the bond-preserving part 97.5%. The file holds the lattice, the fractional coordinates and species, the bond list, the driven Ti and the arrays f, u, u_b (bond-preserving part) and u_r (remainder).
- `dispersion/`: 80-atom force-constant matrix of the dispersive host and the Ti→Sn response, with `real_field.npz` for Fig. 2c–e and Supplementary Fig. 1 (Supplementary Note 1); see its README.
