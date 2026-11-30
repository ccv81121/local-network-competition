# La3Ni2O7: Wannier decomposition of the top of the d_z² bonding band (meV)

Band top: exact at Γ, split by class of matrix element (the absolute reference shift of each VASP run is removed; on-site changes are taken relative to their mean).
E_F: totals from the VASP read-outs (12×12×3 mesh, tetrahedron method). R = band top − E_F.

## P1 (check at Γ 0.013 meV, check on the 6×6×2 mesh 0.017 meV)

| Band-top term | Δb | Δc | 01ip-00 | 01ap-00 | 10-00 | 11-01 | 01-00 | 11-10 |
|---|---|---|---|---|---|---|---|---|
| t⊥ path: hop Ni-O1 (inner apical) | -9.2 | -1.4 | -0.1 | -1.5 | -9.4 | -8.9 | -1.7 | -1.1 |
| hop Ni-O2 (outer apical) | -0.6 | +29.7 | +2.7 | +27.3 | -0.9 | -0.4 | +29.7 | +29.8 |
| hop Ni-O in-plane | +0.7 | +5.9 | +3.7 | +2.1 | +0.7 | +0.8 | +5.9 | +6.0 |
| longer-range hops (Ni-O far, O-O, Ni-Ni) | -23.4 | +8.6 | +1.1 | +8.1 | -23.0 | -23.7 | +8.7 | +8.5 |
| onsite Ni d_z2 | +2.2 | +15.7 | +8.4 | +10.4 | +5.0 | -0.7 | +18.6 | +12.8 |
| onsite Ni other d | -1.5 | -0.6 | -0.9 | +0.5 | -1.6 | -1.3 | -0.6 | -0.5 |
| onsite apical O (O1 + O2) | +7.4 | -13.3 | -3.8 | -12.5 | +4.6 | +10.1 | -16.0 | -10.5 |
| onsite in-plane O | -1.1 | +1.1 | +0.1 | +1.5 | -0.5 | -1.7 | +1.6 | +0.5 |
| Reference shift (all on-site terms) | +0.4 | +27.4 | +13.2 | +17.9 | +4.2 | -3.4 | +31.2 | +23.6 |
| **Δ band top (model)** | **-25.1** | **+73.2** | **+24.4** | **+53.7** | **-21.0** | **-29.2** | **+77.3** | **+69.1** |
| Δ band top (VASP) | -25.3 | +73.5 | +23.0 | +54.3 | -21.5 | -29.2 | +77.4 | +69.7 |
| ΔE_F (VASP) | -12.5 | +66.4 | +23.7 | +46.0 | -8.6 | -16.4 | +70.3 | +62.5 |
| **ΔR (VASP)** | **-12.8** | **+7.1** | **-0.7** | **+8.3** | **-12.9** | **-12.8** | **+7.1** | **+7.2** |

Affine step (state 00 − 0-GPa start), band top +385.9: t⊥ path: hop Ni-O1 (inner apical) +2.4, hop Ni-O2 (outer apical) +30.3, hop Ni-O in-plane +9.3, longer-range hops (Ni-O far, O-O, Ni-Ni) +46.6, onsite Ni d_z2 +41.2, onsite Ni other d +1.5, onsite apical O (O1 + O2) -4.2, onsite in-plane O -2.4

## P2 (check at Γ 0.013 meV, check on the 6×6×2 mesh 0.017 meV)

| Band-top term | Δb | Δc | 01ip-00 | 01ap-00 | 10-00 | 11-01 | 01-00 | 11-10 |
|---|---|---|---|---|---|---|---|---|
| t⊥ path: hop Ni-O1 (inner apical) | -10.5 | -0.8 | -0.2 | -0.8 | -10.6 | -10.5 | -1.0 | -0.7 |
| hop Ni-O2 (outer apical) | -1.3 | +19.8 | +2.5 | +17.5 | -1.6 | -1.1 | +19.9 | +19.6 |
| hop Ni-O in-plane | +0.8 | +4.8 | +3.2 | +1.7 | +0.8 | +0.8 | +4.8 | +4.8 |
| longer-range hops (Ni-O far, O-O, Ni-Ni) | -27.8 | +7.8 | +1.0 | +7.1 | -27.3 | -28.3 | +7.8 | +7.7 |
| onsite Ni d_z2 | +5.0 | +11.2 | +5.4 | +7.4 | +6.7 | +3.4 | +12.8 | +9.6 |
| onsite Ni other d | -1.5 | -0.5 | -0.7 | +0.3 | -1.8 | -1.2 | -0.5 | -0.4 |
| onsite apical O (O1 + O2) | +3.7 | -7.6 | -1.3 | -8.0 | +2.1 | +5.3 | -9.3 | -5.8 |
| onsite in-plane O | -0.7 | +0.7 | -0.0 | +1.1 | -0.3 | -1.1 | +1.1 | +0.3 |
| Reference shift (all on-site terms) | +3.4 | +19.5 | +9.3 | +12.6 | +5.8 | +1.0 | +21.9 | +17.1 |
| **Δ band top (model)** | **-28.9** | **+54.9** | **+19.1** | **+38.8** | **-26.2** | **-31.6** | **+57.6** | **+52.2** |
| Δ band top (VASP) | -29.9 | +56.4 | +18.9 | +39.8 | -27.5 | -32.4 | +58.9 | +53.9 |
| ΔE_F (VASP) | -12.8 | +52.5 | +19.9 | +34.6 | -10.4 | -15.2 | +54.9 | +50.1 |
| **ΔR (VASP)** | **-17.1** | **+3.9** | **-1.0** | **+5.2** | **-17.1** | **-17.2** | **+4.0** | **+3.8** |

## S1 (check at Γ 0.013 meV, check on the 6×6×2 mesh 0.017 meV)

| Band-top term | Δb | Δc | 01ip-00 | 01ap-00 | 10-00 | 11-01 | 01-00 | 11-10 |
|---|---|---|---|---|---|---|---|---|
| t⊥ path: hop Ni-O1 (inner apical) | -5.1 | +0.1 | -0.3 | +0.8 | -4.8 | -5.4 | +0.4 | -0.2 |
| hop Ni-O2 (outer apical) | -0.6 | -22.4 | +0.2 | -22.3 | -0.3 | -0.8 | -22.1 | -22.7 |
| hop Ni-O in-plane | +0.3 | -0.4 | +0.3 | -0.6 | +0.4 | +0.3 | -0.4 | -0.5 |
| longer-range hops (Ni-O far, O-O, Ni-Ni) | -10.8 | +1.0 | -0.3 | +1.5 | -10.6 | -10.9 | +1.2 | +0.8 |
| onsite Ni d_z2 | +4.8 | -0.4 | +0.6 | -3.7 | +2.0 | +7.6 | -3.2 | +2.4 |
| onsite Ni other d | -0.6 | -0.2 | -0.1 | -0.3 | -0.7 | -0.4 | -0.3 | -0.1 |
| onsite apical O (O1 + O2) | -1.3 | +9.3 | -0.4 | +12.0 | +1.1 | -3.7 | +11.6 | +7.0 |
| onsite in-plane O | +0.2 | -0.1 | +0.1 | -0.6 | -0.1 | +0.6 | -0.5 | +0.3 |
| Reference shift (all on-site terms) | +6.2 | -3.9 | +1.0 | -8.8 | +2.3 | +10.0 | -7.8 | -0.1 |
| **Δ band top (model)** | **-6.8** | **-17.1** | **+1.0** | **-22.2** | **-10.9** | **-2.7** | **-21.1** | **-13.0** |
| Δ band top (VASP) | -6.6 | -16.7 | +1.0 | -21.8 | -10.7 | -2.6 | -20.8 | -12.7 |
| ΔE_F (VASP) | +0.8 | -6.4 | +1.0 | -12.9 | -4.8 | +6.4 | -12.0 | -0.8 |
| **ΔR (VASP)** | **-7.4** | **-10.3** | **+0.0** | **-8.9** | **-5.9** | **-9.0** | **-8.8** | **-11.9** |

Affine step (state 00 − 0-GPa start), band top +14.3: t⊥ path: hop Ni-O1 (inner apical) -2.4, hop Ni-O2 (outer apical) -13.9, hop Ni-O in-plane -0.4, longer-range hops (Ni-O far, O-O, Ni-Ni) -33.8, onsite Ni d_z2 +0.3, onsite Ni other d -0.8, onsite apical O (O1 + O2) +7.7, onsite in-plane O -4.0

## S2 (check at Γ 0.012 meV, check on the 6×6×2 mesh 0.016 meV)

| Band-top term | Δb | Δc | 01ip-00 | 01ap-00 | 10-00 | 11-01 | 01-00 | 11-10 |
|---|---|---|---|---|---|---|---|---|
| t⊥ path: hop Ni-O1 (inner apical) | -2.6 | +0.1 | +0.1 | +0.3 | -2.4 | -2.8 | +0.3 | -0.1 |
| hop Ni-O2 (outer apical) | -0.8 | -17.9 | -0.3 | -17.3 | -0.4 | -1.1 | -17.6 | -18.2 |
| hop Ni-O in-plane | +0.2 | -0.9 | -0.5 | -0.4 | +0.2 | +0.1 | -0.9 | -1.0 |
| longer-range hops (Ni-O far, O-O, Ni-Ni) | -6.9 | +0.6 | -0.1 | +0.9 | -6.7 | -7.1 | +0.8 | +0.3 |
| onsite Ni d_z2 | +3.0 | -1.6 | -1.0 | -2.7 | +0.8 | +5.2 | -3.8 | +0.6 |
| onsite Ni other d | -0.4 | +0.1 | +0.1 | -0.2 | -0.6 | -0.1 | -0.1 | +0.3 |
| onsite apical O (O1 + O2) | -1.6 | +7.1 | +0.6 | +9.0 | +1.0 | -4.2 | +9.7 | +4.5 |
| onsite in-plane O | +0.4 | +0.2 | -0.1 | -0.1 | -0.1 | +0.8 | -0.2 | +0.7 |
| Reference shift (all on-site terms) | +6.3 | -2.7 | -1.7 | -4.9 | +2.3 | +10.2 | -6.7 | +1.2 |
| **Δ band top (model)** | **-2.4** | **-15.0** | **-2.8** | **-15.4** | **-5.7** | **+0.9** | **-18.3** | **-11.7** |
| Δ band top (VASP) | -2.4 | -15.0 | -2.9 | -15.3 | -5.7 | +0.9 | -18.3 | -11.7 |
| ΔE_F (VASP) | +8.8 | +8.7 | -1.4 | +2.7 | +1.4 | +16.2 | +1.3 | +16.1 |
| **ΔR (VASP)** | **-11.2** | **-23.7** | **-1.5** | **-18.0** | **-7.1** | **-15.3** | **-19.6** | **-27.8** |
