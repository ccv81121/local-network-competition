# Tutorial 1: the bond-preserving split and the force fraction

Script: [`01_bond_preserving_split.py`](01_bond_preserving_split.py) (run time about 1 s).

## The question

In a ligand-sharing crystal the bond network alone fixes which motions of the framework keep every bond length to first
order, the bond-preserving motions $\mathbf b$, and which change a length, the bond-changing complement $\mathbf r$
(paper, Results, "Local–network competition from force to property"). Central bond tensions $t$ push with the force
$-\mathcal C^{\mathsf T}t$, where $\mathcal C$ is the bond-length Jacobian, so they cannot act on $\mathbf b$. Only the non-central part $f_{\mathrm{nc}}$ of the force does
(equation (2)):

$$f=-\mathcal C^{\mathsf T}t+f_{\mathrm{nc}}\;\Rightarrow\;P_b f=P_b f_{\mathrm{nc}} .$$

The fraction of the squared force that reaches $\mathbf b$ is $s_f=\lVert P_bf\rVert^2/\lVert f_N\rVert^2$. It fixes the
ceiling $\varepsilon\le 1/s_f$ of equation (3). This tutorial computes $s_f$ for the $x=0.75$ spinel
Mg(Sc$_{0.25}$Sb$_{0.75}$)$_2$Se$_4$ between 4 and 5 GPa, where the paper quotes 0.54 % and a ceiling above 180.

## Data

| File (under `data/`) | Content |
|---|---|
| `spinel_pressure_path/force_balance/meta.json` | 5-GPa lattice (rows, Å), fractional coordinates of the 56 atoms of the 4-GPa structure (`frac_start`) and of the 5-GPa structure, species and counts (8 Mg, 12 Sb, 4 Sc, 32 Se) |
| `spinel_pressure_path/force_balance/forces/ref.npy` | DFT force on the start structure, $56\times3$, eV Å$^{-1}$ |
| `force_balance_reference/inputs/pressure_bond_accommodation.json` | the 96 Sc–Se and Sb–Se bonds as `[B atom, Se atom, image shift]` |

The start structure $r_{\mathrm{aff}}$ places the 4-GPa relaxed fractional coordinates in the 5-GPa lattice, so the
imposed compression has acted but the atoms have not moved. Its force is the source $f$.

## Steps

**1. Framework and bonds.** The framework is the 48 Sc, Sb and Se atoms. The Mg atoms (the $A$ sites) are outside the
$B$–Se bond network. The bond vector uses the periodic image listed with the bond:

```python
vectors = np.array([(frac[j] - frac[i] + np.array(image)) @ lattice for i, j, image in bonds])
```

The 96 bonds are 2.66–2.85 Å long.

**2. The Jacobian.** To first order a displacement $u$ changes the length of bond $(i,j)$ by
$\hat e_{ij}\cdot(u_j-u_i)$. Each row of $\mathcal C$ holds $-\hat e_{ij}$ at atom $i$ and $+\hat e_{ij}$ at atom $j$:

```python
C[r, 3*column[i]:3*column[i]+3] = -e
C[r, 3*column[j]:3*column[j]+3] =  e
```

$\mathcal C$ is $96\times144$.

**3. Null space and $P_b$.** The singular value decomposition separates the row space (bond-changing motion) from the
null space. The rank is 96, so the null space has $144-96=48$ dimensions. Three of them are whole-framework
translations, which the script removes, leaving the 45 nontranslational bond-preserving directions:

```python
P_b = null_space.T @ null_space - translations.T @ translations
```

**4. The force fraction.** $f_N$ is the force on the framework atoms with their mean removed:

```python
s_f = np.sum((P_b @ f_N) ** 2) / np.sum(f_N ** 2)
```

**5. The same number as a fit residual.** The Methods define $s_f$ as the relative squared residual of a least-squares
fit of $f_N$ by bond tensions. The script fits $-\mathcal C^{\mathsf T}t$ to $f_N$ with `np.linalg.lstsq` and
checks that the residual equals $P_bf_N$, which is equation (2):

```python
t, *_ = np.linalg.lstsq(-C.T, f_N, rcond=None)
f_nc = f_N + C.T @ t              # equals P_b @ f_N, because C P_b = 0
```

## Output

```
C is 96 x 144, rank 96, null space of dimension 48
bond-preserving, nontranslational directions: 45
s_f = |P_b f|^2 / |f_N|^2 = 0.544 %,  ceiling 1/s_f = 183.7
a random force would give s_f = 31.9 %, the actual force 59 times less
relative squared residual of the tension fit = 0.544 %
```

| Quantity | Computed | Paper |
|---|---|---|
| rank of $\mathcal C$ | 96 | 96 (Methods) |
| nontranslational bond-preserving directions | 45 | 45 (Methods) |
| $s_f$ | 0.544 % | 0.54 % (Results, first subsection) |
| ceiling $1/s_f$ | 183.7 | exceeds 180 (Results, first subsection) |

The script asserts all four, asserts that the tension-fit residual equals $s_f$, and asserts that $s_f$ equals the
value stored in `spinel_pressure_path/force_balance/outputs/force_balance_prediction.json` to $10^{-9}$.

A force unrelated to the bonds would put $45/141=32$ % of its squared length into $\mathbf b$. The compression force
puts 0.54 % there, because bond tensions account for 99.46 % of it. The bond-preserving motions therefore receive almost
no force, and at most $1/s_f\approx184$ times their force share can appear as displacement share. Tutorial 2 shows that
60.5 of those 184 are reached.

## Try this

- **Another force.** Replace `force` by the force on the 4-GPa structure of the loosely relaxed pressure set (forces below 0.02 eV Å$^{-1}$),
  `data/force_balance_reference/forces/ref.npy` with `data/force_balance_reference/meta.json`. The residual force of
  that structure (about 0.01 eV Å$^{-1}$ rms) adds a non-central part, and $s_f$ rises to 3.0 %, as in
  `spinel_pressure_path/bending_shares.json` (key `earlier`). $s_f$ is a sensitive measure of how well a start
  structure has been relaxed before the perturbation.
- **A different tolerance.** Change `1e-10` in the rank test to `1e-3`. The rank stays 96, because the singular values
  of $\mathcal C$ are well separated from zero, which shows that the count of 45 does not depend on the threshold.
