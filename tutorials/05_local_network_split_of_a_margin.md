# Tutorial 5: the local–network split of a band-edge margin

Script: [`05_local_network_split_of_a_margin.py`](05_local_network_split_of_a_margin.py) (run time under 1 s).

## The question

On the electronic side, local–network competition sets on-site energies within each polyhedron against hopping
between polyhedra through the shared ligands (paper, Results, "Local–network competition from force to property" and "A force-starved bend carries the band edge").
At a band edge two states compete, and
their energy difference is the margin $\Lambda_e$. How strongly do the local and network terms pull on the margin, and
how can one tell from a calculated Hamiltonian? A Wannier Hamiltonian $\mathcal H(\mathbf k)=\sum_g\mathcal H_g(\mathbf k)$
is linear in its matrix elements, so every band energy is exactly

$$E_{n\mathbf k}=\sum_g\langle\psi_{n\mathbf k}\vert\mathcal H_g(\mathbf k)\vert\psi_{n\mathbf k}\rangle .$$

The blocks are grouped into local (on-site and intraoctahedral $B$–$X$), network (all other hopping, including $X$–$X$)
and nearest-neighbour $A$–$X$ parts (Methods, "Wannier Hamiltonians and local–network relations"). The paper finds that
for the 5-GPa conduction margin of the $x=0.75$ spinel, $\Lambda_{\mathrm C}=E_{\mathrm C}(\mathrm R)-E_{\mathrm C}(\Gamma)=6.8$ meV,
the local and network parts are near $-1$ and $+1$ eV in two different Wannier bases and nearly cancel (Fig. 4b).

## Data

| File (under `data/spinel_wannier_soc/`) | Content |
|---|---|
| `results/wannier_mlwf_converged/wpart.json` | block expectation values of $\Lambda_{\mathrm C}$ and $\Lambda_{\mathrm V}$ (meV) in the maximally localized basis, with the DFT margins and the validation record |
| `results/wannier_proj_converged/wpart.json` | the same in the disentangled projected basis |

The Hamiltonians (`wannier90_hr.dat`) and the DFT band structures are not deposited, so the arithmetic below starts from
the stored expectation values. Each `wpart.json` holds, for each margin, the entries `onsite` (split into `onsite_A`,
`onsite_B`, `onsite_X`), `BX_oct`, `AX_link`, and `network` (split into `net_XX`, `net_BB`, `net_BX_remote`,
`net_A_other`). All are in meV and are differences of the values at R and at $\Gamma$. `validation_edge24_match_max_abs_eV` records how well the model
reproduces the DFT levels.

## Steps

**1. Why the split is exact, and what it depends on.** The script first builds a small random Hamiltonian with three
sites of two orbitals each and splits it into its same-site blocks and its between-site blocks. For two competing
levels the margin is the sum of a local and a hopping difference. A unitary change of basis that mixes the sites changes
the blocks but not the crystal:

```
basis                    margin  local part  hopping part
rotation 0.0             0.3513      0.1213        0.2300
rotation 0.3             0.3513      0.6385       -0.2872
rotation 0.6             0.3513      1.0436       -0.6923
```

The first column is the angle $\theta$ of the unitary $\exp(i\theta G)$, with $G$ a random symmetric matrix that mixes
the orbitals of the three sites; $\theta=0$ is the original basis. The margin is the same in every basis and the parts
are not. This is the sentence of the Methods, "the parts depend on
the basis and the margin does not". It is also why the paper gives the split in two bases and not in one.

**2. The spinel margin.** Local is on-site plus intraoctahedral, network is its own group, and the three add to the
margin to $10^{-9}$ meV in both bases:

```python
local = lam["onsite"] + lam["BX_oct"]
assert abs(local + lam["network"] + lam["AX_link"] - lam["Lambda_meV"]) < 1e-9
```

The finer entries add up in the same way (`onsite_A + onsite_B + onsite_X = onsite`, and the four `net_*` entries add
to `network`).

**3. The cancellation.** The script divides the margin by each part.

## Output

| meV | maximally localized | projected | paper |
|---|---|---|---|
| local (on-site + $B$–$X$) | $-861.4$ | $-1034.6$ | $-861.4$ / $-1034.6$ (Supplementary Note 6) |
| network | $+927.2$ | $+1023.3$ | $+927.2$ / $+1023.3$ |
| $A$–$X$ | $-59.0$ | $+18.2$ | $-59.0$ / $+18.2$ |
| sum $=\Lambda_{\mathrm C}$ | 6.82 | 6.83 | 6.8 (Results) |
| DFT $\Lambda_{\mathrm C}$ | 6.82 | 6.82 | |
| margin / local, margin / network | 0.79 %, 0.74 % | 0.66 %, 0.67 % | under 1 % of either part |

Both bases reproduce the 24 DFT band-edge levels within $1.1\times10^{-5}$ eV and have no in-gap state (the script
asserts this and the agreement of the Wannier margin with the DFT margin to 0.01 meV).

What the numbers say. The local and network parts are each more than a hundred times the margin and the two nearly cancel. The
individual terms change a great deal with the basis: in the projected basis the on-site part is $-1497$ meV and the
intraoctahedral part is $+463$ meV, while in the maximally localized basis they are $-846$ and $-15$ meV. Only the sums
are basis independent. A change of structure that shifts the local and network parts unequally by 0.8 % of either one
reverses the margin, and bond-preserving bending is the kind of displacement that does this, because it changes the
hopping through the shared Se and hardly the bond lengths that set the on-site levels. This is the electronic side of
a force-starved motion carrying the band edge: the property reads the small difference of two large terms.

The script prints the finer parts as well. In the maximally localized basis the $B$ on-site term ($-896$ meV) is
balanced by the $B$–$B$ network term ($+789$ meV) and the remote $B$–$X$ term ($+125$ meV).

## Redoing it from scratch

The split needs a Wannier Hamiltonian, which needs a first-principles calculation. The inputs are in
`data/spinel_wannier_soc/`:

- `inputs/poscar_state11`, `inputs/incar_state11`, `inputs/kpoints_6x6x6` and `inputs/kpoints_4x4x4`: the 5-GPa
  structure and the settings of the self-consistent and the $4\times4\times4$ non-self-consistent calculations (VASP;
  the POTCAR files are not deposited);
- `wannier/basis_map.json`: the 248 Wannier functions, their centres and roles ($A$, $B$, $X$);
- `scripts/run_wannier.sh`, `scripts/disentangle.sh` and `scripts/projected_wannier_basis.py`: the chain that gives the
  maximally localized and the projected bases (Wannier90 3.1.0), with `results/wannier_mlwf_converged/wannier90.win`;
- `scripts/wannier_margin_split.py`: the partition itself. It reads `wannier90_hr.dat`, labels every matrix element
  $(\mathbf R,m,n)$ by group from the sites of the two orbitals and the six nearest $X$ of each $B$ (four nearest $X$ of
  each $A$), builds $\mathcal H(\mathbf k)$ for each group, and evaluates the expectation values at $\Gamma$, R and the
  three X-type points.

## Try this

- **The valence margin.** `wpart.json` also holds $\Lambda_{\mathrm V}$. Print its local, network and $A$–$X$ parts in
  both bases. The total is 135.4 meV. The parts are $-127.6$, $+264.0$ and $-1.0$ meV in the maximally localized basis
  and $+28.2$, $+100.2$ and $+7.0$ meV in the projected basis. The valence margin shows no near cancellation in the
  second basis, a different balance from the conduction margin, which cancels in both.
- **Another seed in the toy model.** Change `default_rng(1)` and the rotation angles. The margin does not change in any
  basis, while the local part moves over a range larger than the margin itself. A local part has no meaning without
  its basis, and the paper therefore reports the split in two bases.
