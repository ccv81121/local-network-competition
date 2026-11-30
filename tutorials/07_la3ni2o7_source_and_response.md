# Tutorial 7: source and response in La$_3$Ni$_2$O$_7$

Script: [`07_la3ni2o7_source_and_response.py`](07_la3ni2o7_source_and_response.py) (run time under 1 s).

## The question

Pressure and compressive strain straighten the Ni–O1–Ni bridge of La$_3$Ni$_2$O$_7$ alike, yet pressure creates the
$\gamma$ pocket and strain removes it. The paper separates source from response (Results, "The $\gamma$ pocket follows the source and the coupling the response"). Each change of a
read-out splits exactly into an affine part, reached at the start structure when the lattice has changed and the
fractional coordinates have not, and a relaxation part, $\Delta P=\Delta P_{\mathrm{aff}}+\Delta P_{\mathrm{rel}}$. The
top $E_\gamma$ of the $d_{z^2}$ bonding pair at $\Gamma$, relative to $E_{\mathrm F}$, reads the Ni–O2 bond that the $c$
axis fixes, so it is set mostly in the affine step. The effective hopping $t_\perp$ between the two Ni of a bilayer
reads the shared O1, so its relaxation part follows the bond-preserving straightening of the bridge. This tutorial
checks the numbers: $E_\gamma$ changes by $+40$ meV under 8 GPa and $-321$ meV on the film lattice with
$U_{\mathrm{eff}}=4$ eV, 64–85 % of it affine; $t_\perp$ rises by 11 % and 5.4 %; and the relaxation part of $t_\perp$
grows by 1.3 % per degree of straightening ($r=0.89$).

## Data

| File (under `data/la3ni2o7/`) | Content |
|---|---|
| `drive_plane_grid/{p0,p2,film}_contcar` | relaxed 48-atom $Amam$ cells at 0 GPa, 8 GPa and on the film lattice |
| `drive_plane_grid/{a?c?}_contcar`, `aff_{a?c?}_contcar` | relaxed and affine cells of the lattice-parameter grid; `aff_film_contcar` for the film. Grid point A$i$C$j$ takes $a_p$ in order of increasing compression ($i=0,1,2$: 3.852, 3.804, 3.756 Å) and $c$ in order of increasing length ($j=0,1,2$: 19.93, 20.38, 20.83 Å); A0C1 is the relaxed 0-GPa cell, the reference of every change, so it has no split of its own |
| `four_state/readout.json` | $E_\gamma-E_{\mathrm F}$ (key `R`, eV) of the four states 00, 10, 01, 11 of each pressure interval (0→4 GPa `P1`, 4→8 GPa `P2`), without (`runs/`) and with (`runs_U/`) $U_{\mathrm{eff}}=4$ eV |
| `wannier/affine.json` | $E_\gamma-E_{\mathrm F}$ of the relaxed 0-GPa cell (`P0start_pbe`, `P0start_u4`) |
| `drive_plane_grid/attribution.txt` | affine and relaxation parts of $E_\gamma$ and $t_\perp$ of the grid cells and the film lattice (meV, %) |
| `drive_plane_grid/tperp_aff.txt` | $t_\perp$ of each affine cell (eV) |
| `fig_la327_unified_data.csv` | the numbers plotted in Fig. 3 |

The $\gamma$ read-out is $R=E_\gamma-E_{\mathrm F}$ on a $12\times12\times3$ mesh; the bonding pair is the one with
Ni $d_{z^2}$ weight and no O1 $p_z$ weight. The first-principles results for the cells (band tops, $t_\perp$ from the
Wannier Hamiltonians) are read from the files above; the Wannier Hamiltonians themselves are not deposited.

## Steps

**1. Geometry.** An oxygen with two Ni neighbours within 2.4 Å, both bonds mostly along $c$, is an inner apical O1;
an oxygen with one Ni neighbour along $c$ is an outer apical O2. The script averages the Ni–O1–Ni angle over the four
O1 and the Ni–O2 length over the eight O2:

| | $c$ (Å) | $c$ change | Ni–O1–Ni | Ni–O2 |
|---|---|---|---|---|
| 0 GPa | 20.376 | | 164.99° | 2.241 Å |
| 8 GPa | 19.983 | $-1.9$ % | 170.42° | 2.150 Å |
| film lattice | 20.720 | $+1.7$ % | 170.97° | 2.304 Å |

Pressure shortens $c$ and the Ni–O2 bond, the film lengthens both, and both straighten the bridge.

**2. The split of $E_\gamma$.** For pressure the 8-GPa change is the sum of two intervals, each from the relaxed
structure of the previous pressure. In each interval the affine step is $R(\text{state }00)$ minus $R$ of the start,
and the relaxation is $R(\text{state }11)-R(\text{state }00)$:

```python
affine   += r00 - start
internal += r11 - r00
start = r11
```

With $U_{\mathrm{eff}}=4$ eV this gives $+29.0$ meV affine and $+10.8$ meV relaxation, $+39.7$ meV in total. Without
$U_{\mathrm{eff}}$ the relaxation ($-18.9$ meV) opposes the affine rise ($+9.9$ meV). On the film lattice the
stored split is $-247.8$ meV affine and $-72.8$ meV relaxation, $-320.6$ meV in total, relaxation adding the same
sign. Over the eight cells where the change exceeds 50 meV the affine share lies between 64 % and 85 %.

**3. The split of $t_\perp$.** The affine part of each grid cell is recomputed from the $t_\perp$ of its affine cell,
$100\,(t_\perp^{\mathrm{aff}}/0.9745\ \mathrm{eV}-1)$, and agrees with `attribution.txt` to 0.1 %. Under pressure
$t_\perp$ rises by $+5.1$ % affine and $+6.0$ % relaxation, 11.0 % in total. On the film lattice the affine part is
$-4.0$ % (the $c$ axis lengthens), and the relaxation, $+9.4$ %, outweighs it: $+5.4$ % in total.

**4. Straightening against relaxation.** For each of the nine cells (eight grid points and the film lattice) the
straightening is the Ni–O1–Ni angle of the relaxed cell minus that of the affine cell, from the structures:

```python
slope, intercept = np.polyfit(straightening, relaxation, 1)
```

The grid points range from $-0.5^\circ$ (A0C2) to $8.1^\circ$ (A2C0). The affine angles stay within 164.7–165.7°, so
the angle enters $t_\perp$ through the relaxation.

## Output

| Quantity | Computed | Paper |
|---|---|---|
| $E_\gamma$ at 8 GPa, $U_{\mathrm{eff}}=4$ eV (meV) | $+39.7$ | $+40$ |
| of which affine (meV) | 29.0 | 29 |
| $E_\gamma$ on the film lattice (meV) | $-320.6$ | $-321$ |
| affine share where the change exceeds 50 meV | 63.9–84.6 % | 64–85 % (Supplementary Note 4) |
| $t_\perp$ at 8 GPa | $+11.0$ % | $+11$ % |
| $t_\perp$ on the film lattice | $+5.4$ % | $+5.4$ % |
| slope of the relaxation part of $t_\perp$ | 1.31 % per degree | 1.3 % per degree |
| correlation coefficient | 0.89 | 0.89 |

The script asserts these values and the lattice and bridge numbers of the table above.

What the numbers say. The Ni–O2 length that the $c$ axis sets drives $E_\gamma$: its sign follows $c$, the affine step
carries about three quarters of it, and the relaxation adds the same sign. The two sources have opposite effects on
$E_\gamma$ because they move $c$ in opposite directions. The relaxation raises $t_\perp$ in both cases, through the
bond-preserving straightening of the shared bridge, and in the film it outweighs the affine loss. Pressure and strain
therefore strengthen the same coupling without producing the same $\gamma$ pocket.

## Try this

- **A small total.** In `affine_share` lower the threshold of 50 meV to 5 meV. The cell A2C0 enters with a total of
  $+9.8$ meV and an affine part of $-1.0$ meV, a share of $-10$ %, because the two parts nearly cancel. Shares of a
  small total are not meaningful, which is why the paper quotes the range only where the change exceeds 50 meV.
- **Add the pressure point.** The csv lists the 8-GPa point as `pressure (not fitted)` with a straightening of
  $5.4^\circ$ and a relaxation of $+5.95$ %. Appending it to the fit gives a slope of 1.26 % per degree and
  $r=0.88$, so the pressure path lies close to the line drawn through the grid and the film lattice.
- **Another property.** Replace `relaxation` by the relaxation part of $E_\gamma$ with $U_{\mathrm{eff}}=4$ eV
  (`rows[name]["u4"][2]`). The correlation with the straightening of the nine cells is $r=0.21$, against 0.89 for
  $t_\perp$. The relaxation of $E_\gamma$ follows the Ni–O2 bond of each octahedron, not the shared bridge.
