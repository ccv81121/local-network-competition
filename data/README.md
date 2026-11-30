# data

One folder per topic. The README of each folder names the figure panel or Supplementary item it supports; the table
in the top-level [`README.md`](../README.md) maps every panel to its folders. Results are stored as json, csv, npy and
text files; the VASP and Wannier90 inputs and the scripts that prepare and read them are next to them. Large raw
outputs and POTCAR files are not included. Scripts that name a cluster path (`$WORK/...`) ran on the cluster; the
deposited results are the files next to them.

## Labels in folder, file and key names

Folder, file and key names are working names and are kept as they are. The paper's names are used in the text.

| Label | Meaning |
|---|---|
| `k12` | The x = 0.75 spinel Mg(Sc<sub>0.25</sub>Sb<sub>0.75</sub>)<sub>2</sub>Se<sub>4</sub>, 56-atom cell with Sb on 12 of 16 B sites. `k12_t45` is its tight 4→5 GPa step and `k12_05` its 0→5 GPa step |
| `k08` | The ordered x = 0.5 spinel Mg(Sc<sub>0.5</sub>Sb<sub>0.5</sub>)<sub>2</sub>Se<sub>4</sub>, 0→5 GPa |
| `S01` … `S14`, `S5` | S<sub>k</sub>: the relaxed 56-atom structure of the Sc→Sb substitution path with x = k/16 |
| `raff`, r<sub>aff</sub> | The affine start structure: the start fractional coordinates in the lattice of the end structure. Its forces are the force f |
| `state00`, `state10`, `state01`, `state11` | The four states. The first digit is 1 when the bond-preserving part u<sub>b</sub> (bending) has been added to the start structure, the second digit when the complement u<sub>r</sub> has been added; 00 is the start structure and 11 the end structure |
| `bp`, `bc`, `u_bp`, `u_bc` | Bond-preserving and bond-changing parts of a displacement (u<sub>b</sub> and u<sub>r</sub> of the paper); the bond-changing part is the complement |
| `u_c`, `g_c` | The complement of the bond-preserving part: u<sub>r</sub> and g<sub>r</sub> of the paper. In the spinels `u_c` includes the motion of the A cation |
| ΔΛ<sub>perp</sub>, ΔΛ<sub>par</sub> | Change of a margin on adding the bond-preserving part (state 10 minus state 00) and on adding the complement (state 01 minus state 00) |
| `p`, `q`, `A` (`bending_amplitude`) | Bond-preserving network motion, bond-changing network motion and A-cation motion |
| `Hs`, sector | Force-constant matrix in the basis of displacements that keep the space group of the start structure |
| ρ (`electronic_levels`) | Enrichment of the predicted response: the bond-preserving share of H<sup>−1</sup>f divided by that of f. It is the predicted counterpart of the enrichment ε |
| group A, group B (`four_state_leverage`) | Group A: the six structures `k12_t45`, `k12_05`, `k08`, layered NaScInO<sub>2</sub>, CaTiO<sub>3</sub>, CaSnO<sub>3</sub> whose four-state runs are stored in `group_a_fourstate/`; group B: the two rock-salt-ordered perovskites Ca<sub>2</sub>SnTiO<sub>6</sub> and Ca<sub>8</sub>Sn<sub>6</sub>Ti<sub>2</sub>O<sub>24</sub> whose four-state structures `lev_build_group_b.py` builds |
| `earlier`, keys beginning `earlier` | The earlier pressure set, relaxed to forces below 0.02 eV/Å |
| tight | Relaxed to forces below 10<sup>−3</sup> eV/Å (Methods) |
| static | A single-point calculation at a fixed structure |
| `P1`, `P2`, `S1`, `S2` (`la3ni2o7`) | The intervals 0→4 GPa, 4→8 GPa, 0→−1% and −1→−2% biaxial strain |
| A<i>i</i>C<i>j</i> (`la3ni2o7`) | Grid point of the lattice-parameter plane: in-plane parameter a<sub>p</sub> = 3.852, 3.804, 3.756 Å for i = 0, 1, 2 and c = 19.93, 20.38, 20.83 Å for j = 0, 1, 2. A0C1 is the relaxed 0-GPa cell |
| `Pi_S`, `Pi_sp`, `pi_s_*` | The spinel colocation relation Π<sub>col</sub> of Supplementary Table 4a (442 states). Π<sub>V</sub> and Π<sub>C</sub> are the spinel valence and conduction coordinates (440 states) |
| Λ<sub>V</sub>, Λ<sub>C</sub> | Valence and conduction margins: energy difference between the edge and its competing momentum |

## Counts of the spinel database

The database has 1003 calculated spinel states on 62 substitution paths, and 321 of them are metallic and are excluded.
The 682 nonmetallic states divide into the 442 states of 32 parent compounds that the relation Π<sub>col</sub> uses and 240
states of ten further parents; one of these 240 has no scored margin, which leaves 239 and a total of 681 states with a
scored margin. The dual-edge coordinates Π<sub>V</sub> and Π<sub>C</sub> divide the 681 states into 440 development, 224
challenge and 17 excluded states. Fig. 5c shows 663 states: the 442 spinel states, 136 single-perovskite states and
85 double-perovskite states. The selection is listed in `spinel_relations/state_selection.txt`.

## Scripts that rerun on the deposited data

These scripts read only files that are in this repository. Run them from the folder named in the first column, or from
the repository root with the path of the script; each writes its result next to itself. The tutorials in
[`tutorials/`](../tutorials/README.md) read the deposited results of several of these folders and need no first-principles code.

| Folder | Scripts |
|---|---|
| `bending_enrichment` | `enrichment_all.py` |
| `bending_amplitude` | `amplitude.py`, `symmetric_sector_blocks.py` |
| `deepening` | `three_term_split.py`, `krylov_cost.py` |
| `field_sectors` | `checks.py`, `closed_loop.py`, `selfstress.py`, `energy_bound.py`, `response_fields.py` (run `selfstress.py` after `closed_loop.py`) |
| `force_balance_reference/scripts` | `analyze.py`, `soft_modes.py`, `local_stiffness_model.py`, `anisotropy_control.py`, `bend_block_fit.py` |
| `tilt_pressure` | `tilt_vs_p.py`, `tilt_force_balance.py`, `tilt_stiffness_split.py`, `compare_experiment.py` |
| `wannier_channel_response` | `recompute_hamiltonian_responses.py` |
| `spinel_relations` | `state_selection.py`, `colocation_relation/compute_relation_scores.py` |
| `perovskite_relations` | `compute_sp_s20_scores.py` |
| `relation_ablation` | `neutralisation_ablation.py`, `relation_terms.py` |
| `four_state_reanalysis` | the scripts named in its README (they read `inputs/` and `descriptor_tables/structures/`) |
| `descriptor_tables` | `python -m symbolic_regression describe` (see its README) |

The scripts that prepare VASP inputs or read VASP outputs (`*_prepare.py`, `*_readout.py`, `*_job.sh`) need the
calculation folders of the cluster, which are not deposited; their results are the json, csv and text files in the
same folders.
