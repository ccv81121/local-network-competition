# Tutorial 6: why CaTiO$_3$ tilts faster than CaSnO$_3$

Script: [`06_tilt_rate.py`](06_tilt_rate.py) (run time about 1 s).

## The question

CaTiO$_3$ has the larger tolerance factor and by that measure should tilt more slowly than CaSnO$_3$, yet under
pressure it tilts faster (Introduction; Results, "Softness orders the tilt and the source selects the symmetry"). A faster tilt can come from a larger force or from a
softer tilt, and $u=H^{-1}f$ tells which. This tutorial computes the two ingredients along the tilt coordinate, the
force $f$ and the tilt stiffness with all other coordinates relaxed, $k=(e^{\mathsf T}H^{-1}e)^{-1}$ for the unit tilt
direction $e$, and shows that the crystals differ in the stiffness and hardly in the force. The paper quotes forces of
$-0.191$ and $-0.201$ eV Å$^{-1}$, stiffnesses of 4.34 and 5.74 eV Å$^{-2}$, a tilt that is 26 % faster in CaTiO$_3$ by
force over stiffness and 22 % faster in the full calculation (0.132 and 0.108° per GPa).

## Data

| File (under `data/`) | Content |
|---|---|
| `tilt_pressure/inputs/{ca_tio3,ca_sno3}/p{00,05,10,15,20}_contcar` | relaxed 20-atom structures at 0, 5, 10, 15 and 20 GPa |
| `bending_enrichment/full_force_balance/<material>/p0_p5/meta.json` | 5-GPa lattice and the 0-GPa fractional coordinates, which form the start structure $r_{\mathrm{aff}}$ of the 0→5 GPa step |
| same folder, `H.npy` | force-constant matrix $H$ ($60\times60$, eV Å$^{-2}$) at the start structure, from the same central differences as in tutorial 2 |
| same folder, `hessian/ref/forces.npy` | DFT force on the start structure (eV Å$^{-1}$) |

## Steps

**1. The tilt coordinate and its rate.** The tilt is the mean $B$–O–$B$ angle $\theta$. For each oxygen the script finds
its two nearest $B$ cations, including periodic images, and averages the angle between the two bonds:

```python
d1 = positions[b1] + shift1 @ lattice - positions[o]
d2 = positions[b2] + shift2 @ lattice - positions[o]
angle = degrees(arccos(d1 @ d2 / (norm(d1) * norm(d2))))
```

The rate is the fall of the mean angle between the relaxed 0- and 5-GPa structures divided by 5 GPa. The angles at
0, 5, 10, 15 and 20 GPa are 154.45, 153.79, 153.21, 152.69 and 152.21° for CaTiO$_3$ and 145.53, 144.99, 144.48,
143.99 and 143.51° for CaSnO$_3$. The rates are 0.132 and 0.108° per GPa, 22.5 % faster for CaTiO$_3$ (the paper's 22 % is the
ratio of the rounded rates). They lie within the single-crystal rates quoted in the paper: 0.13–0.16° per GPa for
CaTiO$_3$ (a range) and 0.104(16)° per GPa for CaSnO$_3$. Affine compression leaves the
angles unchanged, so the whole tilt comes from the relaxation of internal coordinates.

**2. The tilt direction.** The gradient $g=\partial\theta/\partial r$ at $r_{\mathrm{aff}}$ comes from central
differences of $\theta$ with a step of $10^{-4}$ Å, and $e=g/\lvert g\rvert$ after the translations are projected out.
The script checks that $e$ has weight only on the oxygens, as the paper says: the tilt moves only the shared oxygens.

**3. Force and stiffness.**

```python
force_tilt = e @ f                       # force along the tilt, eV/Angstrom
stiffness  = 1 / (e @ H_plus @ e)        # tilt stiffness, all other coordinates relaxed
clamped    = e @ H @ e                   # tilt stiffness with every other coordinate clamped
```

The push is $\lvert e\cdot f\rvert/k$, the displacement along the tilt that the force would produce.

**4. The counterfactual.** If the stiffness were the same in both crystals, the tilt would follow the force alone. The
rate of CaTiO$_3$ at the stiffness of CaSnO$_3$ is then the rate of CaSnO$_3$ times the ratio of the forces,
$0.108\times0.191/0.201$ (the dotted line in Fig. 2a).

## Output

| | CaTiO$_3$ | CaSnO$_3$ | paper |
|---|---|---|---|
| force along the tilt (eV Å$^{-1}$) | $-0.1907$ | $-0.2008$ | $-0.191$, $-0.201$ |
| relaxed tilt stiffness (eV Å$^{-2}$) | 4.34 | 5.74 | 4.34, 5.74 |
| force / stiffness (Å) | 0.0439 | 0.0350 | ratio 1.257: 26 % faster |
| tilt rate 0–5 GPa (° per GPa) | 0.132 | 0.108 | 0.132, 0.108 (22 % faster) |
| angle change 0–5 GPa (°) | $-0.660$ | $-0.538$ | $-0.660$, $-0.538$ (Supplementary Note 3) |
| rate with the stiffness of CaSnO$_3$ | 0.102 | 0.108 | slower than CaSnO$_3$ |
| tilt stiffness, other coordinates clamped | 5.01 | 6.50 | 5.01, 6.50 (Supplementary Note 3) |
| O–O coupling part of the clamped stiffness | $-2.96$ | $-2.08$ | $-2.96$, $-2.08$ |

The script asserts all of them. It also prints the predicted angle change of $g^{\mathsf T}H^{-1}f$, $-0.680$ and
$-0.562$°, against $-0.660$ and $-0.538$° relaxed.

What the numbers say. The two crystals have nearly the same source: the force along the tilt differs by 5 %, and it is
slightly larger in CaSnO$_3$, as its smaller tolerance factor suggests. The propagator differs by 32 % (4.34 against
5.74), and it favours CaTiO$_3$. Force over stiffness gives a 26 % faster tilt in CaTiO$_3$, close to the 22 % of
the full calculation. With the stiffness of CaSnO$_3$ the order reverses, as the tolerance factor predicts, so the
resistance of the $B$–O–$B$ bridges decides the rate, and the tolerance factor measures only the push.

The softness is already present with every other coordinate clamped (5.01 against 6.50, 23 % lower). The on-site
terms of the oxygens (7.96 and 8.57 eV Å$^{-2}$) differ by 0.61. The coupling between different oxygens
($-2.96$ and $-2.08$) differs by 0.88 and supplies most of the difference of 1.49, as Supplementary Note 3 states.
The relaxation of the other coordinates softens both crystals by a similar 0.66 and 0.75 eV Å$^{-2}$.

## Try this

- **Rates at higher pressure.** The structures at 10, 15 and 20 GPa are in the same folder. The rate over each
  5-GPa interval falls from 0.132 to 0.116, 0.104 and 0.096° per GPa in CaTiO$_3$ and from 0.108 to 0.102, 0.098 and
  0.096° per GPa in CaSnO$_3$. The faster tilt of CaTiO$_3$ is a low-pressure statement: the two rates are equal to
  the printed precision between 15 and 20 GPa. The force-balance analysis of the paper covers 0–5 GPa only.
- **How much stiffness is needed?** Scale the stiffness of CaTiO$_3$ by $5.74/4.34=1.32$ in `push`. Its push is then
  equal to the one with the CaSnO$_3$ stiffness, 0.0332 Å against 0.0350 Å, and the order reverses. The same
  calculation with a 10 % stiffer CaTiO$_3$ still leaves it faster.
