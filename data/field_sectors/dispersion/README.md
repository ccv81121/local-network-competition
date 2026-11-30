# Dispersive host force constants and the Ti→Sn response (Supplementary Note 1)

Supports the dispersion paragraph of Supplementary Note 1 and the Ti→Sn fields of Fig. 2c–e (`real_field.npz`) and Supplementary Fig. 1 (decay length and wavevector distribution of the response).

- **Calculation:** 80-atom 2×1×2 Pnma CaTiO3 cell at the parent geometry of `alloy_local_geometry` case `ca_tio3_ti2_sn`.
  - 24 central displacements of ±0.01 Å plus a reference; the full force-constant matrix H is rebuilt by the 32 operations.
  - The calculations ran on the cluster (queue and worker scripts here; inputs from `build_dispersion.py`, `s0_POSCAR.vasp`).
- **Analysis:** `analyse_dispersion.py` writes `dispersion_result.json` and `arrays.npz` (H_s0, upred_s1, uact_s1, f_s1). It reads the forces and POSCARs in `raw/`.
- **Result:** `RESULT.md`.
  - The predicted displacement has cosine 0.993 with the relaxed one, and s_u is 25.3% against 24.8%.
  - The relaxed displacement decays over 1.71 Å and the predicted one over 1.86 Å; the bare kernel gives no decay length at this cell size.
  - 96% of the bond-preserving weight of the predicted displacement is at the zone boundary. Rigid rotation makes up 0.52 of it at X, 0.92 at U and 0.26 at Z.
- `real_field.py` → `real_field.npz`: Ti→Sn fields for the real-field panels (force, H⁺f, relaxed u and its bond-preserving part, shell averages and fits).
