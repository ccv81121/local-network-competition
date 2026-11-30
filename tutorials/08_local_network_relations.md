# Tutorial 8: the local–network relations that place the band edges

Script: [`08_local_network_relations.py`](08_local_network_relations.py) (run time about 1 s; the optional search
takes longer).

## The question

The same competition that sets a margin on one structure also sorts structures. Local and network descriptors of the
kind that order the spinel valleys decide whether the valence and conduction edges of a crystal share a momentum, and
so whether its gap is direct (Results, "The start structure names the carrier"; Supplementary Note 7). Each framework has its own explicit relation,
an expression in descriptors of the local polyhedra and of the network of shared ligands, found by a symbolic search.
A single threshold on its value sorts the states. The paper quotes 93 % of the spinels, 99 % of the single perovskites
and every double-perovskite valence edge, and states that neither side suffices alone: replacing the local or the
network descriptors by their medians lowers the accuracy. This tutorial evaluates the spinel relation from its
descriptors, does the median replacement, reads the perovskite records and shows how to run a small search.

## Data

| File (under `data/`) | Content |
|---|---|
| `spinel_relations/colocation_relation/raw_features_681x29.npy`, `retained_feature_indices.json`, `feature_scales.npy`, `formula_full_feature_names.json` | descriptors of 681 calculated spinel states, their position among the 214 search descriptors, their scales and names |
| `.../best_performance_formula.json` | the relation $\Pi_col$ as an expression tree (`ast_json`), its threshold ($-114.17$) and orientation ($-1$) |
| `.../labels.npy`, `mask_challenge_*.npy`, `reference_relation_scores.csv` | labels (True: the two edges share a momentum), the split into the 442 states of the search and the others, stored scores |
| `perovskite_relations/dp_dual_oof_4state.csv` | double perovskites, 85 states: edge labels and out-of-fold predictions |
| `number_sources/sp/sp_rank3_out_of_fold_scores.csv` | single perovskites, 136 states: truth and out-of-fold predictions |
| `descriptor_tables/` | descriptor tables from which the searches are rebuilt (`symbolic_regression/README.md`) |

The spinel database holds 1003 calculated states on 62 substitution paths, 321 of them metallic. Of the 682 nonmetallic
states the relation $\Pi_col$ uses 442, of 32 parent compounds; the 240 states of ten other parent compounds are not used,
and 239 of them have a scored margin and are kept with the 442 in the 681 states of the files above
(`spinel_relations/state_selection.txt`).

## Steps

**1. Evaluate the relation.** The relation has 40 operator nodes and uses 19 descriptors, among them
`BXB_angle_min`, the minimum $B$–$X$–$B$ bridge angle, `D_BX6_bond_cv` (bond-length spread within an octahedron) and
`XX_distance_anisotropy` (anisotropy of the $X$–$X$ network). The script divides each descriptor by its scale and walks
the tree, whose nodes are the descriptors themselves and the operators `abs`, `power`, `spower`, `scale`, `add`, `sub`,
`mul`, `sgeometric` and `safe_ratio`:

```python
if op == "safe_ratio":
    denominator = np.abs(b)
    return a / (denominator + eps * np.quantile(denominator, 0.75))
```

The result reproduces the stored scores to $4\times10^{-14}$. The orientation $-1$ means that the edges are predicted
to share a momentum when the score is at most the threshold. The relation places 123 of the 442 states on that side and
is right for 93.4 % of them.

**2. Median replacement.** The 19 descriptors split into 7 network descriptors (`BXB_*`, `D_BXB_*`, `BB_*`, `XX_*`,
the connections between polyhedra) and 12 local ones (single elements, single octahedra). Each group is replaced by its
median over the 442 states, with the orientation fixed and only the threshold refitted:

```python
neutral[names.index(n)] = np.median(scaled[names.index(n)][search])
```

**3. Perovskites.** The single- and double-perovskite relations were fitted by the same kind of search, and their
records are out of fold: each state is predicted by a threshold fitted on folds that exclude its parent compound or
substitution trajectory. The script counts the correct predictions.

## Output

| Quantity | Computed | Paper |
|---|---|---|
| spinel accuracy on the 442 states | 93.4 % | 93 % (Results, "The start structure names the carrier") |
| balanced accuracy change, 7 network descriptors at their medians | $-0.145$ | $-0.145$ (Supplementary Note 7) |
| balanced accuracy change, 12 local descriptors at their medians | $-0.298$ | $-0.298$ |
| single perovskites, out-of-fold accuracy | 99.3 % (136 states) | 99 % |
| double perovskites, valence edge | 100 % (85 states) | every valence edge |

Both groups matter. Losing the local descriptors costs 0.30 of balanced accuracy and losing the network descriptors
0.14, so the relation needs both sides of the competition, the local side more strongly. The paper adds that every
near-optimal single-coordinate spinel relation contains `BXB_angle_min`, which measures compatibility at the shared
ligand (Supplementary Fig. 4); the per-descriptor losses are in
`spinel_relations/sr_singlecoord_feature_ablation_mapped.csv`.

The perovskite scores are stored results. The descriptors of the perovskite relations are computed from the relaxed
structures by `python -m symbolic_regression describe --family sp` (see `data/descriptor_tables/README.md`), and
`data/perovskite_relations/compute_sp_s20_scores.py` replays a single-perovskite relation on nine BaSn$_{1-x}$Ti$_x$O$_3$
states.

## Rerunning a small search

`symbolic_regression/README.md` describes the search: components (short expressions of at most three descriptors)
evolve together with skeletons (trees over components), a score becomes a classifier by one threshold, and parent-grouped
folds give out-of-fold accuracy. The published runs used 32–96 worker processes, about 16 GB of `/dev/shm` and run until
the search saturates or stops at a set generation (the single-perovskite run was finalized after skeleton generation 17).
A reduced run on the 136 single perovskites, from the repository root:

```bash
python -m symbolic_regression prepare --family sp --raw data/descriptor_tables/sp --out prepared/sp
python -m symbolic_regression run --config symbolic_regression/configs/sp.json \
    --protocol prepared/sp/protocol --space prepared/sp/space --outdir runs/sp \
    --jobs 4 --stop-after-skeleton-generation 2
```

`--stop-after-skeleton-generation` ends the run after two of the published 17 skeleton generations, and `--jobs`
reduces the workers. This is a reduced budget, not the published search, so its formulas differ from the published
ones, and the paper numbers above come from the stored published relation, not from this run. The search runs on Linux
only, as the published searches did (forked workers and memory-mapped files in `/dev/shm`); it does not run on
Windows or macOS. On Linux, `python tutorials/08_local_network_relations.py --search` runs the two
commands into `tutorials/output/`. The run writes `top30.csv`, `best_formula.json` and `run_record.json`. To check a
formula against the published one, `python -m symbolic_regression replay` rebuilds a stored relation from its
components and compares every stored field (`symbolic_regression/README.md`, "Replaying a formula").

## Try this

- **One group at a time, one descriptor at a time.** Replace a single descriptor in `groups` by its median, for
  instance `BXB_angle_min`, and print the change of balanced accuracy. Compare with `neutralisation_ablation.csv` in
  `data/relation_ablation/` and with the single-feature losses in `relation_terms.md`.
- **Move the threshold.** Call `predict(score, threshold + delta)` and print the accuracy on the 442 states. Moving
  the cut by $-5$, $+5$ and $+10$ changes the accuracy from 93.4 % to 79 %, 69 % and 50 %. The scores of most states
  lie in a narrow band (5th to 50th percentile: $-119.7$ to $-110.5$), so the fitted threshold sits where the two
  classes separate and the cut is sharp.
