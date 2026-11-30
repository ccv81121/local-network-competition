# Rigid-rotation part of the bond-preserving force

The fraction of the bond-preserving part of the force along rigid octahedral rotations, quoted in Supplementary Note 3 as 38–47% in the perovskites. `drive_bp_rigid_frac` is written to `MECHANISM.json` by the function `rigid_split` of `mechanism.py`, which splits the bond-preserving force into rigid rotations of each polyhedron and a remainder. The script reads inputs from the cluster that are not deposited; the table is the stored record.

| structure | drive_bp_rigid_frac |
|---|---|
| CaTiO3 | 0.473 |
| CaSnO3 | 0.455 |
| Ca2SnTiO6 | 0.462 |
| Ca8Sn6Ti2O24 | 0.376 |
| spinel x=0.75 | 0.122 |
| spinel x=0.5 | 0.054 |

The four perovskites give 38–47%; the two spinels give 12% and 5%.
