# Tutorial 3: the four-state split of a property change

Script: [`03_four_states.py`](03_four_states.py) (run time about 1 s).

## The question

Tutorial 2 predicts the displacement. To say how much of a property change the bond-preserving motion carries, the
paper adds the relaxation $u=u_b+u_r$ to the start structure in parts and recomputes the property with first
principles (Methods, "Four states and higher order"; Supplementary Note 6). For the $x=0.75$ spinel between 4 and
5 GPa the property is the conduction margin $\Lambda_{\mathrm C}=E_{\mathrm C}(\mathrm R)-E_{\mathrm C}(\Gamma)$, which
decides whether the conduction minimum is at $\Gamma$. The paper finds that bending supplies 90 % of the rise of
$\Lambda_{\mathrm C}$ yet lowers the energy by only 1 meV per cell, against 6.3 meV for the complement: "the complement
relaxes the energy, and the bending moves the band edge". This tutorial builds the four structures, shows that the two
motions separate exactly, and does the arithmetic of the split.

## Data

| File (under `data/spinel_pressure_path/`) | Content |
|---|---|
| `force_balance/meta.json` | 5-GPa lattice, fractional coordinates of the 4-GPa (`frac_start`) and 5-GPa structures |
| `fourstate/state{00,10,01,11}/POSCAR` | the four structures, all in the 5-GPa lattice |
| `fourstate/state*/toten.txt` | total energy of each state (eV per 56-atom cell, VASP `TOTEN`) |
| `tight_summary.json` (`tight`: relaxed to forces below $10^{-3}$ eV Å$^{-1}$, Methods), key `four_state_k6` | conduction margin $\Lambda_{\mathrm C}$ of each state (meV), from the $6\times6\times6$ band structure |
| `tight_summary.json`, key `force_balance_stars_k6` | $\Lambda_{\mathrm C}$ of the start, predicted and relaxed structures |

The band-structure files of the four states (`EIGENVAL`) are not deposited. The margins are read from
`tight_summary.json`, and the scripts that produced them are `fourstate_margins.py` and `path_edges.py`. The first step
below needs no DFT.

## Steps

**1. Build the states.** The relaxed framework displacement $u$ (the 48 Sc, Sb and Se atoms, mean removed) is split with
the bond-length Jacobian of tutorial 1 into $u_r$, its projection on the row space of $\mathcal C$, and
$u_b=u-u_r$. The four states share the end-point lattice and keep the Mg atoms at their final sites. State 00 places the
framework at its start positions, 11 is the relaxed structure, 10 adds $u_b$ and 01 adds $u_r$:

```python
built = {"00": base, "10": base + u_b..., "01": base + u_r..., "11": base + u...}
```

The built coordinates match the deposited POSCAR files to $2\times10^{-16}$. Bond lengths computed from the POSCAR
files show that state 10 keeps all 96 lengths (rms change $3.9\times10^{-6}$ Å), while state 01 changes them by
$4.27\times10^{-3}$ Å rms (Supplementary Note 6). The bending share of the squared framework displacement is 32.9 %,
the $s_u$ of tutorial 2.

**2. Read the first-principles results.** Each state has a $\Lambda_{\mathrm C}$ and a total energy:

| state | $\Lambda_{\mathrm C}$ (meV) | $E-E_{00}$ (meV per cell) |
|---|---|---|
| 00 | 0.34 | 0.00 |
| 10 (bending) | 6.17 | $-0.94$ |
| 01 (complement) | 0.99 | $-6.18$ |
| 11 (relaxed) | 6.78 | $-7.34$ |

**3. Split.** The bending contribution to a property $P$ can be formed by adding bending to state 00 or to state 01.
The Methods average both orders, and the complement likewise:

```python
bend = 0.5 * ((P["10"] - P["00"]) + (P["11"] - P["01"]))
comp = 0.5 * ((P["01"] - P["00"]) + (P["11"] - P["10"]))
remainder = P["11"] - P["10"] - P["01"] + P["00"]
```

The two always add up to $P_{11}-P_{00}$, and the remainder measures how much the two motions couple.

## Output

| Quantity | Computed | Paper |
|---|---|---|
| bending, added to 00 / to 01 (meV) | 5.83 / 5.79 | 5.83 / 5.79 (Supplementary Note 6) |
| complement, added to 00 / to 10 (meV) | 0.65 / 0.61 | 0.65 / 0.61 (Supplementary Note 6) |
| $\Lambda_{\mathrm C}(11)-\Lambda_{\mathrm C}(00)$ (meV) | 6.44 | 6.44 |
| coupling remainder (meV) | $-0.04$ | below 0.1 |
| bending share of the rise of $\Lambda_{\mathrm C}$ | 90.2 % | 90 % (Results); 90.2 % (Supplementary Note 6) |
| bending energy (meV per cell) | 1.05 | 1 |
| complement energy (meV per cell) | 6.29 | 6.3 |
| $\Lambda_{\mathrm C}$ of start / predicted / relaxed structure (meV) | $-1.07$ / 6.79 / 7.04 | $-1.1$ / 6.8 / 7.0 (Supplementary Note 3) |

The script asserts every row, and it asserts that the predicted and the relaxed structure differ by less than 0.3 meV in
$\Lambda_{\mathrm C}$. The relaxed structure is state 11 of the split, with $\Lambda_{\mathrm C}=6.78$ meV from the
four-state calculation (Gaussian smearing, Supplementary Note 6); the last row reads 7.04 meV for the same structure
from the band-structure calculation with tetrahedron integration used for the force-balance test (Supplementary
Note 3).

Why both orders are averaged. Bending is the same motion whether it is added to state 00 or to state 01, but the
property it changes can depend on what has already moved. For $\Lambda_{\mathrm C}$ the two orders give 90.5 % and
89.9 %, because the remainder is only $-0.04$ meV, and the choice of order hardly matters. For the energy it matters
more: bending lowers it by 0.94 meV when added first and 1.16 meV when added last, and the remainder is $-0.21$ meV.
Averaging gives each motion one number that does not depend on the order, and the shares add to one without a
leftover term. The remainder $P_{11}-P_{10}-P_{01}+P_{00}$ is reported as the coupling of the two motions.

What the numbers say. The relaxation energy of 7.3 meV per cell is nearly all in the complement (86 %), and the rise
of the conduction margin is nearly all in bending (90 %). Bending receives 0.54 % of the force (tutorial 1) and the
energy is a force-weighted quantity, so it releases little energy. The margin is a probe-weighted quantity, and the
probe is large along bending. The predicted structure of tutorial 2, one harmonic step from the start structure,
already carries the margin to 6.79 meV against 7.04 meV for the relaxed one, and moves the conduction minimum from R
to $\Gamma$.

## Try this

- **Use another property.** The polarization of the same four structures is stored as the dipole projected on the
  polar axis, in $\mu$C cm$^{-2}$, in `data/polarization/berry_phase/polarization_result.json` (key `tot`, then
  `proj_uC_cm2`, one value per state). Strip the prefix `state` from the keys (`state00` becomes `00`) and pass the dictionary to `split`. It gives $+0.052$ and $+0.024$ $\mu$C cm$^{-2}$
  for bending and the complement and a bending share of 68 % (Supplementary Note 6), against 90 % for $\Lambda_{\mathrm C}$
  from the same structures. Only the probe differs.
- **Use one order only.** In `split`, take `P["10"] - P["00"]` for bending and `P["11"] - P["10"]` for the complement.
  The sum is still $P_{11}-P_{00}$, but the energies change from 1.05 and 6.29 meV (averaged) to 0.94 meV for bending
  (added first) and 6.40 meV for the complement (added last), because the second motion lowers the energy more once the
  first has moved. The average removes this order dependence.
