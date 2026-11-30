# Tutorial 4: the leverage names the carrier

Script: [`04_leverage.py`](04_leverage.py) (run time about 1 s).

## The question

A motion can receive almost no force and still carry most of a property change. Which motion carries a given property
can be read from the start structure: the share $\phi$ of a property change carried by the bond-preserving motion obeys
(equation (5))

$$\frac{\phi}{1-\phi}=\frac{g_b}{g_r}\left(\frac{\varepsilon s_f}{1-\varepsilon s_f}\right)^{1/2}=\frac{g_b}{g_r}\,\frac{|u_b|}{|u_r|}=\ell,
\qquad \phi=\frac{\ell}{1+\ell}.$$

In the script the rest of the response, $u_r$ of the paper, is called `u_c`, its gradient `g_c`, and it includes the
motion of the $A$ cation.

The first factor is the property factor, the ratio of the signed gradients of the property along $u_b$ and along the
rest of the response. The second is the geometric factor, which the force and the softness set. The energy does not
enter. This tutorial evaluates $\ell$ for eight compressions and two substitution steps, compares $\phi=\ell/(1+\ell)$
with the four-state share of tutorial 3, and works out the contrast between the $x=0.75$ and $x=0.5$ spinels, where
bending is enriched 17-fold at $x=0.5$ yet carries a share of $-1.5$ % (Results, "A force-starved bend carries the band edge"; Fig. 4d and Fig. 5a,b).

## Data

| File (under `data/`) | Content |
|---|---|
| `four_state_leverage/calculations/<case>/u_b.npy`, `u_c.npy` | the force-balance response $H^{+}f$ split into its bond-preserving part and the rest (Å, $3N$ numbers); the rest includes the $A$-cation motion |
| `four_state_leverage/calculations/<case>/leverage.json` | band-edge margin $\Lambda$ (meV) of single-point calculations (a fixed structure, no relaxation) at $r_{\mathrm{aff}}\pm0.25\,\lvert u_i\rvert$ along $u_b$ (`bp`, `bm`) and $u_c$ (`cp`, `cm`) |
| `four_state_leverage/group_a_fourstate/<case>/phi.json`, `calculations/<case>/fourstate/phi.json` | margins of the four states 00, 10, 01, 11 (read for the two spinels of the contrast below) |
| `four_state_leverage/evaluation.json` | stored four-state share $\phi$ of the eight compressions (key `rows.<case>.phi_actual_signed`) |
| `alloy_leverage/al_result.json` | the same quantities for the substitution steps $S_5\to S_6$ and $S_{11}\to S_{12}$, with their four-state shares |
| `bending_enrichment/enrichment_all_systems.csv` | $s_f$, shares and enrichments of each structure |

The eight cases are the spinels Mg(Sc$_{1-x}$Sb$_x$)$_2$Se$_4$ at $x=0.75$ (4–5 and 0–5 GPa) and $x=0.5$, layered
Na(Sc,In)O$_2$, CaTiO$_3$, CaSnO$_3$, Ca$_2$SnTiO$_6$ and Ca$_8$Sn$_6$Ti$_2$O$_{24}$. The margin is the one that
changes sign or competes in each: $\Lambda_{\mathrm C}$ for the spinels and $\Lambda_{\mathrm V}$ for the others. The
folder names are `k12_t45` ($x=0.75$ spinel, 4–5 GPa), `k12_05` (the same spinel, 0–5 GPa) and `k08` (the $x=0.5$
spinel); $S_k$ is the structure of the substitution path with $x=k/16$. The grid labels $r_{\mathrm{aff}}$ and
$r_{\mathrm{aff}}\pm0.25\,\lvert u_i\rvert$ name the affine start structure and the two displaced single-point
structures along each direction.

## Steps

**1. The factors.** The gradient of the margin along a unit direction comes from the two single-point calculations
displaced by $\pm0.25\lvert u_i\rvert$ from $r_{\mathrm{aff}}$:

```python
g_b = (margin["bp"] - margin["bm"]) / (2 * 0.25 * np.linalg.norm(u_b))     # meV per Angstrom
g_c = (margin["cp"] - margin["cm"]) / (2 * 0.25 * np.linalg.norm(u_c))
geometric = np.linalg.norm(u_b) / np.linalg.norm(u_c)
ell = (g_b / g_c) * geometric
phi_pred = ell / (1 + ell)
```

The script checks that these reproduce the gradients and $\phi_{\mathrm{pred}}$ stored in `leverage.json`. The
complement $u_c$ here includes the Mg motion of the spinels (it is the "rest of the response"), as in the figure
scripts.

**2. The four-state share.** The share is the stored $\phi$ of each case: the order-averaged bending contribution
divided by the total, as in tutorial 3. It is the share that Fig. 4d and Fig. 5a,b plot, and it is stored under
`phase.<case>.phi` in `field_sectors/energy_bound.json` as well. For the two spinels of the contrast below, the script
forms the share again from the four deposited margins.

**3. Which motion carries the change.** The start structure names the carrier if $\phi_{\mathrm{pred}}$ has the sign
of the four-state share and lies on the same side of one half.

## Output

| structure and lever | $\lvert u_b\rvert/\lvert u_r\rvert$ | $g_b/g_r$ | $\ell$ | $\phi=\ell/(1+\ell)$ | names the carrier |
|---|---|---|---|---|---|
| $x=0.75$, 4–5 GPa | 0.623 | 3.46 | 2.16 | 68.4 % | yes |
| $x=0.75$, 0–5 GPa | 0.628 | 2.30 | 1.44 | 59.1 % | yes |
| $x=0.5$, 0–5 GPa | 0.251 | $-0.0039$ | $-0.001$ | $-0.1$ % | yes |
| Na(Sc,In)O$_2$ | 0.029 | 7.15 | 0.21 | 17.4 % | yes |
| CaTiO$_3$ | 0.360 | $-0.12$ | $-0.044$ | $-4.6$ % | yes |
| CaSnO$_3$ | 0.528 | $-0.021$ | $-0.011$ | $-1.1$ % | yes |
| Ca$_2$SnTiO$_6$ | 0.413 | $-17.6$ | $-7.26$ | 116.0 % | yes |
| Ca$_8$Sn$_6$Ti$_2$O$_{24}$ | 0.590 | $-0.99$ | $-0.58$ | $-139.1$ % | yes |
| $S_5\to S_6$ substitution | 0.703 | $-0.26$ | $-0.18$ | $-22.6$ % | yes |
| $S_{11}\to S_{12}$ substitution | 0.474 | 1.28 | 0.61 | 37.8 % | yes |

In all ten steps the predicted share has the sign of the four-state share and lies on the same side of one half, as
the paper states for the eight compression steps and the two substitution steps (Results, "The start structure names
the carrier"). Where the two parts move the margin in opposite directions ($\ell<0$), a share outside 0 to 100 % is
possible: for Ca$_2$SnTiO$_6$ bending carries more than the whole change. Relaxation moves the share away from the
predicted one by up to 64 percentage points (Ca$_8$Sn$_6$Ti$_2$O$_{24}$). The script asserts that all ten steps agree
in sign and side, the largest share and the numbers quoted below. For the two spinels the table below forms the
four-state share from their four deposited margins.

**The two spinels.**

| | $x=0.75$ (4–5 GPa) | $x=0.5$ (0–5 GPa) | paper |
|---|---|---|---|
| enrichment $\varepsilon$ of bending | 60.5 | 16.8 | 17-fold at $x=0.5$ |
| $g_b$ (meV Å$^{-1}$) | 202 | 0.19 | 0.20 eV and 0.2 meV Å$^{-1}$ |
| geometric factor | 0.62 | 0.25 | |
| property factor $g_b/g_r$ | 3.46 | $-0.0039$ | |
| four-state share | 90.2 % | $-1.5$ % | $-1.5$ % at $x=0.5$ |

The geometric factors differ by a factor of 2.5 and the property factors by about 880. Bending lowers the $\Gamma$
valley in both crystals. At $x=0.75$ the rival R valley (Sb and Se) rises, so $\Lambda_{\mathrm C}$ moves by 0.2 eV per
Å of bending. At $x=0.5$ the rival valley is Sc $d$ as well and falls together with $\Gamma$, so the margin barely
moves. The probe, not the force or the softness, decides the share. Na(Sc,In)O$_2$ shows the opposite case: a large
property factor (7.2) held to a share of 8.7 % (17 % predicted) by a geometric factor of 0.03.

## Try this

- **Move the leverage by hand.** In step 1 multiply `g_b` of the $x=0.5$ spinel by 1000. Its leverage becomes
  $\ell=-0.99$ and $\phi=\ell/(1+\ell)=-91$, a share of $-9100$ %. A share outside 0 to 100 % needs a negative
  property factor, and it diverges at $\ell=-1$, where the two parts of the change cancel.
- **Compare with the energy.** `evaluation.json` stores the harmonic energy share `E_share_harmonic` of each case.
  For the $x=0.75$ spinel bending releases 3.5 % of the harmonic energy and carries 90 % of the margin change; for
  CaTiO$_3$ it releases 7.4 % and carries $-4$ %. The energy share does not rank the carriers of the margin
  (Results, "The start structure names the carrier").
