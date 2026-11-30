# Dispersive host force constants and the Ti→Sn response: results

Analysis script `analyse_dispersion.py`; numbers in `dispersion_result.json`.

Host H rebuilt from 24 displacements (±0.01 Å, amplitude verified from the POSCARs) by the 32 operations. Orbit-fill spread (same H block reached by different operations) 1.2e-4 of max |H|; asymmetry before symmetrizing 2.1e-4 (Frobenius, relative); acoustic-sum-rule row sums 1.7e-4 of max |H| (Frobenius ratio 8e-5). Translations are removed by the Q projector as in `checks.py`. Reference forces are 7e-4 eV/Å at most.
The shares on the stored data are s_f = 0.0891 % and s_u(actual) = 24.80 % (both reproduce `geometry.json`).

| Quantity | Value |
|---|---|
| Direction and size of the predicted response | cos(u_pred, u_actual) = 0.993 over all 80 atoms; \|u_pred\|/\|u_act\| = 1.17 |
| Bond-preserving share of u_pred | s_u(u_pred) = 25.3 %; actual 24.8 %; s_f = 0.089 %, so enrichment 284 against the measured 278 |
| Decay length of the relaxed displacement | exp ξ = 1.71 Å, R² = 0.995 (power law n = 1.89, R² = 0.987) |
| Decay length of the kernel (Fourier-interpolated H(q), 6×10×6 q mesh, same 0–8.6 Å range) | exp ξ = 6.29 Å, R² = 0.797 |
| Dominant wavevector of the bond-preserving weight of u_pred | X20 (1/2,0,0), 51.2 % of s_u; then Z20 25.8 %, U20 19.3 %, Gamma20 3.6 % |

**Direction and size.** The host response to a pure source reproduces the relaxed displacement in direction (0.993) and to 17 % in magnitude. The force of the substitution therefore predicts the relaxed displacement in direction and to 17 % in magnitude.

**Shares.** The 20-atom Gamma-only value (10.3 %) is replaced by 25.3 % once the supercell H is used, so the factor-2.4 gap comes from the Gamma-only sampling of H. Nine eigenvalues of the host H are negative (−1.36 to −0.01 eV/Å²; Ti-dominated, Gamma20 and U20 sectors, Pnma at the parent lattice) but f has no weight in them (fraction of f² below 1e-29), so u_pred is unchanged when they are dropped or inverted in absolute value (cos 0.993, s_u 25.34 % in both).

**Decay length.** The kernel gives ξ = 6.29 Å, longer than half the shortest cell edge (3.84 Å), with R² = 0.797, so it does not give a decay length at this cell size. The kernel is a poor object here: 309 of 360 q points have a negative eigenvalue of the interpolated H(q) (minimum −1.33 eV/Å², Ti off-centring branch), so the signed inverse has near-singular denominators, and the kernel plateaus near 0.2 Å beyond 5 Å rather than decaying. The actual u decays fast (ξ 1.71 Å, R² 0.995) but only 7 shells up to 8.6 Å are available, and with images of the source in the periodic cell. Inverting H(q) with |w| gives ξ = 3.64 Å, R² = 0.94 over the same range, a ratio of 2.1 to the actual decay length; over 0–20 Å it has R² = 0.79 and ξ = 6.4 Å. A larger cell is required for a decay-length statement.

**Wavevector sectors.** The Gamma-X-M-R labels of the cubic aristotype are all folded onto Gamma of the 20-atom cell; the 2×1×2 supercell adds the three zone-boundary points of the 20-atom cell (X20 = (1/2,0,0), Z20 = (0,0,1/2), U20 = (1/2,0,1/2); qy = 0 only). Sector weights (network-centred vectors, pi = weight, s = bond-preserving share inside the sector):

| sector | pi_f | pi_u | s_u | bond-preserving weight / s_u total | bond-preserving part in rotation span |
|---|---|---|---|---|---|
| Gamma20 | 0.251 | 0.164 | 0.056 | 3.6 % | 0.97 |
| X20 | 0.248 | 0.392 | 0.331 | 51.2 % | 0.52 |
| Z20 | 0.248 | 0.214 | 0.305 | 25.8 % | 0.26 |
| U20 | 0.253 | 0.229 | 0.214 | 19.3 % | 0.92 |

The actual u gives the same picture (X20 47.5 %, Z20 27.4 %, U20 20.9 %, Gamma20 4.2 %). Sum rule: sum of pi s = 25.34 % = s_u(u_pred) exactly; projectors idempotent, complete, commuting with H (8.9e-16) and with the bond-kernel projector (6e-16). The rotation-span overlap (single-octahedron rotations about B, as `closed_loop.py`; random-direction baseline 0.31) is 0.52 at the dominant X20, 0.92 at U20 and 0.26 at Z20. The bond-preserving response is therefore carried by zone-boundary sectors and not by Gamma; at X20 the sector is about half rotation-like and half other bond-preserving motion.
Inside Gamma20 the response splits as Ag-type (eps = +++) pi 0.072 and (--+) pi 0.059 with s = 0.137; zone-boundary weight is 84 %.
