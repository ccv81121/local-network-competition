# Tutorials

Eight short tutorials show how each central quantity of the paper is computed from the deposited data. Each has a page
(`NN_name.md`) that states the question in the paper's terms, lists the files it reads, walks through the steps and
says what the output means, and a script (`NN_name.py`) that the page follows. The scripts read the data files
directly, need only the packages in `requirements.txt`, need no first-principles code, write nothing
into `data/`, `code/` or `figures/`, and print every computed number next to the value the paper quotes. Each ends with
assertions against the paper and, where one exists, against the stored output of the corresponding analysis in `data/`.

| | Tutorial | Reproduces | Time |
|---|---|---|---|
| 1 | [Bond-preserving split](01_bond_preserving_split.md) | bond-length Jacobian (rank 96), 45 bond-preserving directions, force fraction $s_f=0.54\,\%$, ceiling $1/s_f>180$; equations (2)–(3) | 1 s |
| 2 | [Force-balance prediction](02_force_balance_prediction.md) | $H$ from finite differences, $u=H^{+}f$, cosine 0.9893, $s_u=32.9\,\%$, enrichment 60.5, drag 71.5 %; equations (1), (3), (4) | 1 s |
| 3 | [Four states](03_four_states.md) | four-state split of the 4→5 GPa step: bending 90 % of the rise of the conduction margin, 1 meV against 6.3 meV of energy | 1 s |
| 4 | [Leverage](04_leverage.md) | $\ell=(g_b/g_r)|u_b|/|u_r|$ and $\phi=\ell/(1+\ell)$ against the four-state share; $x=0.75$ against $x=0.5$; Fig. 4d, 5a,b | 1 s |
| 5 | [Local–network split of a margin](05_local_network_split_of_a_margin.md) | exact split of a band energy into block expectation values; the 6.8 meV conduction margin as a near cancellation (Fig. 4b) | 1 s |
| 6 | [Tilt rate](06_tilt_rate.md) | CaTiO$_3$ against CaSnO$_3$: forces, tilt stiffnesses, 26 % and 22 % faster tilt | 1 s |
| 7 | [La$_3$Ni$_2$O$_7$](07_la3ni2o7_source_and_response.md) | affine and relaxation parts of $E_\gamma$ and $t_\perp$; 1.3 % per degree, $r=0.89$ (Fig. 3) | 1 s |
| 8 | [Local–network relations](08_local_network_relations.md) | spinel relation on 442 states (93 %), median-replacement test, perovskite records, a reduced symbolic search (Fig. 5c) | 1 s |

Run one tutorial from the repository root with `python tutorials/01_bond_preserving_split.py`, or all of them with

```
python tutorials/run_all.py
```

which prints one line per tutorial with pass or fail and the run time, and exits with code 1 if any fails. The
tutorials build on each other in the order listed: 1 and 2 give the force fraction and the prediction that 3 and 4
use, 5 is the electronic counterpart, 6 and 7 apply the split to two materials, and 8 turns the same descriptors into
explicit relations.

The Hamiltonians behind tutorial 5, the band structures behind tutorials 3, 4 and 7 and the first-principles inputs
generally are not deposited. Those tutorials read the stored results (margins, energies, block expectation values)
and do the arithmetic from them; each page says which files hold them. The symbolic search of tutorial 8 runs on Linux
only (not on Windows or macOS) and is run with `python tutorials/08_local_network_relations.py --search`.
