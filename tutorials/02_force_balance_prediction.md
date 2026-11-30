# Tutorial 2: predicting the relaxation from the force and the force constants

Script: [`02_force_balance_prediction.py`](02_force_balance_prediction.py) (run time about 1 s).

## The question

Before the crystal relaxes, the force $f$ on the start structure and the force-constant matrix $H=K+L$ already fix the
relaxation: $Hu=f$ (equation (1)). Can $u=H^{-1}f$ predict both the displacement and the enrichment
$\varepsilon=s_u/s_f$ of the force-starved bond-preserving motion (equation (3))? And where does that motion come from
if it receives almost no force? Equation (4) answers with

$$u_b=H_{bb}^{-1}f_b-H_{bb}^{-1}H_{br}u_r ,$$

the direct response to its own small force plus the drag of the complement $u_r$ through the coupling stiffness
$H_{br}$. This tutorial tests the prediction on the 4 to 5 GPa step of Mg(Sc$_{0.25}$Sb$_{0.75}$)$_2$Se$_4$
(Supplementary Note 3 and Supplementary Table 1). It uses the split of tutorial 1.

## Data

| File (under `data/`) | Content |
|---|---|
| `force_balance_reference/forces/dNNxp.npy`, `dNNxm.npy` (and `y`, `z`) | forces ($56\times3$, eV Å$^{-1}$) after displacing atom `NN` by $\pm0.01$ Å along one Cartesian axis: 336 files |
| `force_balance_reference/meta.json` | displacement step `delta_A`, species and counts |
| `spinel_pressure_path/force_balance/meta.json` | lattice and fractional coordinates of the tight 4- and 5-GPa structures |
| `spinel_pressure_path/force_balance/forces/ref.npy` | force on the start structure (the source $f$) |
| `force_balance_reference/inputs/pressure_bond_accommodation.json` | the 96 bonds |

$H$ comes from the force-constant calculation at the start structure of the loosely relaxed pressure path (forces below
0.02 eV Å$^{-1}$, Methods); the source $f$ and the relaxed structure come from the tightly relaxed path (forces below
$10^{-3}$ eV Å$^{-1}$). The paper uses this pairing.

## Steps

**1. Build $H$.** One displaced coordinate gives one row, $H_{i\alpha,j\beta}=-\partial f_{i\alpha}/\partial r_{j\beta}$,
by a central difference:

```python
H[3*i + a] = -(f_plus - f_minus).ravel() / (2 * delta)
H = 0.5 * (H + H.T)
```

The antisymmetric part before symmetrizing is 0.8 % of the norm, and the acoustic sum rule holds to $4\times10^{-4}$.
The projector $Q$ removes the three translations. The 165 remaining eigenvalues are all positive, 0.20 to
17.8 eV Å$^{-2}$ (Supplementary Note 3).

**2. Predict.** $u_{\mathrm{pred}}=H^{+}f$ divides the amplitude of each eigenmode of $f$ by its eigenvalue:

```python
u_pred = V @ ((V.T @ (Q @ f)) / w)
```

**3. Compare with the relaxed structure.** The relaxed displacement is the change of fractional coordinates between the
tight 4- and 5-GPa structures, converted with the 5-GPa lattice and taken over the shortest periodic image.

**4. Shares and enrichment.** With the Jacobian of tutorial 1, the bond-preserving share of the framework part of any
displacement is $1-\lVert\text{row-space part}\rVert^2/\lVert u_N\rVert^2$. Applied to $f$, $u_{\mathrm{pred}}$ and
$u_{\mathrm{act}}$ it gives $s_f$, the predicted share and $s_u$, and then $\varepsilon=s_u/s_f$.

**5. The drag split.** $\mathbf b$ holds the 45 bond-preserving framework motions with the Mg atoms fixed, and
$\mathbf r$ holds the rest of the translation-free space (120 directions, including all Mg motion):

```python
H_bb, H_br = Bb.T @ H @ Bb, Bb.T @ H @ Rr
b_direct = np.linalg.solve(H_bb, Bb.T @ f)
b_drag   = -np.linalg.solve(H_bb, H_br @ (Rr.T @ u_pred))
```

The script checks that `b_direct + b_drag` equals $B^{\mathsf T}u_{\mathrm{pred}}$ to $10^{-12}$, since equation (4) is an
identity. The share of each term is its projection on the full bending response,
$b_i^{\mathsf T}b/(b^{\mathsf T}b)$.

## Output

| Quantity | Computed | Paper |
|---|---|---|
| cosine of $H^{+}f$ with the relaxed displacement | 0.9893 | 0.9893 (Supplementary Table 1) |
| cosine of $f$ with the relaxed displacement | 0.7330 | 0.733 (Supplementary Note 3) |
| $s_f$ | 0.544 % | 0.54 % |
| bond-preserving share of $H^{+}f$ | 31.4 % | 31.4 % (Supplementary Table 1) |
| $s_u$, relaxed | 32.9 % | 32.9 % (Results, "A force-starved bend carries the band edge") |
| enrichment $\varepsilon=s_u/s_f$ | 60.5 | 60.5 (Supplementary Table 1) |
| drag share of the predicted bending | 71.5 % | 71.5 % (Results, "A force-starved bend carries the band edge") |
| $\lvert u_b\rvert/\lvert u_r\rvert$, direct term / full | 0.27 / 0.68 | 0.27 / 0.68 (Supplementary Note 3) |
| 20 softest modes: bond-preserving, force share, response share | 98.6 %, 0.25 %, 31.1 % | 98.6 %, 0.25 %, 31.1 % (Supplementary Note 3) |

The script also compares the predicted fractional coordinates with the stored
`spinel_pressure_path/poscar_pred_tight` (agreement to $10^{-8}$) and the shares and cosine with
`force_balance/outputs/force_balance_prediction.json` and `bending_amplitude/symmetric_sector_blocks.json`.

What the numbers say. The force points in a different direction from the relaxation (cosine 0.73), and $H^{+}f$ rotates
it onto the relaxation (cosine 0.989) with no fitted parameter. The bond-preserving motions receive 0.54 % of the
squared force and make up 32.9 % of the squared displacement, an enrichment of 60.5 against the ceiling of 184. Of the
predicted bending, 28.5 % is the response to its own force and 71.5 % is the drag of the complement. Both terms carry
$H_{bb}^{-1}$, so the drag is large because bending is soft: the stored `network_stiffness_eV_A2` entry of
`force_balance_prediction.json` gives a mean network stiffness of 2.5 eV Å$^{-2}$ on the bond-preserving subspace and
8.5 on the bond-changing subspace.

The script also prints a harmonic energy estimate, $-\tfrac12f^{\mathsf T}u=-6.6$ meV per cell, of which bending
supplies 0.23 meV. This is the estimate from the start structure. The four-state DFT energies of tutorial 3 (1 meV for
bending, 6.3 meV for the complement) are the values quoted in the paper.

The predicted structure is not tested electronically here. The fixed-ion band edges of the predicted structure (the
conduction margin within 0.3 meV of the relaxed one, Supplementary Note 3) need DFT; their stored read-outs are in
`spinel_pressure_path/static_k6_pred`.

## Try this

- **Remove the drag.** Keep only `b_direct`. Its amplitude is 41 % of the full bending, and its cosine with the
  relaxed bending motion `Bb @ (Bb.T @ u_act)` is 0.67, against 0.97 with the drag. The force on the bending motions
  alone does not predict how they move.
- **Fewer modes.** Keep only the $n$ softest modes in `apply_pinv` (slice `V[:, :n]` and `w[:n]`). With $n=20$ the
  prediction is 99.3 % bond-preserving and carries 31 % of the squared full response, but its cosine with the relaxed
  displacement is only 0.56. The cosine reaches 0.89 at $n=100$ and 0.989 at all 165 modes. The softest modes are the
  bending modes, and the stiff modes place the rest.
- **A noisier $H$.** Add Gaussian noise with a standard deviation of 1 % and then 5 % of the rms element of $H$,
  `np.linalg.norm(H) / 168`, before symmetrizing. The cosine stays at 0.989 at 1 % and falls to 0.947 at 5 %, where the
  smallest eigenvalue has dropped from 0.20 to 0.11 eV Å$^{-2}$. The prediction is limited by the softest modes. Exact
  values depend on the random draw.
