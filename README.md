# Local–network competition unifies the lattice and electronic response of crystals

Code and data for the manuscript *Local–network competition unifies the lattice and electronic response of crystals*. Every figure is regenerated from the data in
`data/` by one script in `code/figs/`.

## Layout

```
code/                 figure scripts (code/figs, table below), shared style, data paths and helper modules; see code/README.md
data/                 results, structures, VASP/Wannier90 inputs and analysis scripts, one folder per topic; see data/README.md
figures/              the figures of the manuscript and its Supplementary Information; figures/renders holds the
                      rendered structure insets that the figure scripts read
symbolic_regression/  the search that produced the descriptor relations (see its README)
tutorials/            eight short tutorials that compute the central quantities of the paper from the deposited data
```

## Usage

Python 3.11 with the packages in `requirements.txt`; the figures are pixel-reproducible with the pinned versions.
The figure scripts and the tutorials run on Linux, macOS and Windows. The symbolic search in `symbolic_regression/`
runs on Linux only, where the published searches were run: its workers are forked processes that exchange values
through memory-mapped files in `/dev/shm` (see [`symbolic_regression/README.md`](symbolic_regression/README.md)).

```
pip install -r requirements.txt
python code/make_figures.py              # all figures into figures/
python code/make_figures.py Fig4         # one figure (Fig1 … Fig5, SI)
```

The structure insets in `figures/renders` were rendered with Blender by `code/figs/scenes.py` (which starts
`code/figs/blender_scene.py` inside Blender); the figure scripts read them and do not need Blender.

## Figures and tables

Each row names the script that draws the panel, the data folders under `data/` that hold its numbers and the
tutorial that computes its central quantity. Scripts are in `code/`; output files are in `figures/`.

| Panel | Script | Output | Data folders | Tutorial |
|---|---|---|---|---|
| Fig. 1a | `figs/fig1_framework.py`, `figs/fig1_assets.py` | `figures/fig1.pdf` | rendered insets in `figures/renders` | |
| Fig. 1b | `figs/fig1_strip.py` | `figures/fig1.pdf` | none (limits of Supplementary Notes 1–3) | |
| Fig. 1c | `figs/fig1_data.py` | `figures/fig1.pdf` | `bending_enrichment`, `edge_extension`, `alloy_newton`, `alloy_local_geometry` | 1, 2 |
| Fig. 1d | `figs/fig1_data.py` | `figures/fig1.pdf` | `four_state_leverage`, `alloy_leverage`, `polarization` | 3, 4 |
| Fig. 2a | `figs/fig2_compose.py` | `figures/fig2.pdf` | `tilt_pressure` | 6 |
| Fig. 2b | `figs/fig2_compose.py` | `figures/fig2.pdf` | `field_sectors` (`closed_loop.json`) | |
| Fig. 2c–e | `figs/fig2_compose.py`, `substitution_layer.py` | `figures/fig2.pdf` | `field_sectors/dispersion` (`real_field.npz`) | |
| Fig. 3a–e | `figs/fig3_compose.py`, `la3ni2o7_grid.py` | `figures/fig3.pdf` | `la3ni2o7` | 7 |
| Fig. 4a | `figs/fig4_compose.py` | `figures/fig4.pdf` | `wannier_channel_response` | |
| Fig. 4b | `figs/fig4_compose.py` | `figures/fig4.pdf` | `spinel_wannier_soc`, `rendered` | 5 |
| Fig. 4c | `figs/fig4_compose.py` | `figures/fig4.pdf` | `spinel_pressure_path`, `four_state_leverage` | 3 |
| Fig. 4d | `figs/fig4_compose.py` | `figures/fig4.pdf` | `field_sectors` (`energy_bound.json`) | 4 |
| Fig. 5a, b | `figs/fig5_compose.py` | `figures/fig5.pdf` | `field_sectors` (`energy_bound.json`) | 4 |
| Fig. 5c | `figs/fig5_compose.py` | `figures/fig5.pdf` | `spinel_relations`, `number_sources`, `perovskite_relations`, `descriptor_tables` | 8 |
| Supplementary Fig. 1 | `figs/si_figs.py`, `panels_decay.py` | `figures/si/fig_S1_decay.pdf` | `field_sectors` | |
| Supplementary Fig. 2 | `figs/si_figs.py`, `panels_band_edges.py` | `figures/si/fig_S2_bands.pdf` | `spinel_fatbands`, `spinel_pressure_path`, `spinel_wannier_soc` | |
| Supplementary Fig. 3 | `figs/si_figs.py`, `panels_substitution_path.py` | `figures/si/fig_S3_substitution.pdf` | `spinel_relations`, `substitution_path_split` | |
| Supplementary Fig. 4 | `figs/si_figs.py`, `panels_relations.py` | `figures/si/fig_S4_relations.pdf` | `relation_ablation`, `spinel_relations` | 8 |
| Supplementary Fig. 5 | `figs/si_figs.py`, `panels_absorption.py` | `figures/si/fig_S5_absorption.pdf` | `optics` | |
| Supplementary Table 1 | | | `bending_enrichment`, `bending_amplitude`, `edge_extension`, `alloy_leverage`, `alloy_newton`, `alloy_local_geometry`, `force_balance_reference`, `spinel_pressure_path` | 1, 2 |
| Supplementary Table 2 | | | `la3ni2o7` | 7 |
| Supplementary Table 3 | | | `spinel_pressure_path`, `valley_shifts`, `four_state_leverage`, `three_channel`, `polarization`, `electronic_levels`, `epitaxial_strain`, `substitution_path_split`, `four_state_reanalysis` | 3, 4 |
| Supplementary Table 4 | | | `spinel_relations`, `perovskite_relations`, `number_sources`, `relation_ablation`, `descriptor_tables`, `symbolic_regression/` | 8 |
| Supplementary Table 5 | | | `thermal_valley` | |

## Tutorials

`tutorials/` holds eight short tutorials that show, step by step and from the deposited data, how the central
quantities of the paper are computed: the bond-preserving split and force fraction, the force-balance prediction, the
four-state split, the leverage, the local–network split of a margin, the tilt rate, La<sub>3</sub>Ni<sub>2</sub>O<sub>7</sub>
and the explicit relations. Each runs in seconds. See [`tutorials/README.md`](tutorials/README.md); `python tutorials/run_all.py`
runs them all.

## Data

The folder names are working names. [`data/README.md`](data/README.md) explains the labels used inside them (`k12`,
`k08`, `tight`, `static`, ...) and lists the scripts that rerun on the deposited data alone.

| Folder | Content |
|---|---|
| `spinel_pressure_path` | Tightly relaxed Mg(Sc<sub>1−x</sub>Sb<sub>x</sub>)<sub>2</sub>Se<sub>4</sub> (x = 0.75) along pressure: structures, band-edge margins, four-state construction, force-balance prediction |
| `spinel_wannier_soc` | Exact local–network split of the 5-GPa conduction margin (projected and maximally localized Wannier bases) and spin–orbit margins on the same structures |
| `spinel_fatbands` | Orbital-resolved bands at 4 and 5 GPa |
| `spinel_relations` | Single-coordinate colocation relation for spinels, ordering margins along substitution, descriptor ablation |
| `spinel_rvalley` | 112-atom supercell test of the mixing of the Γ and R conduction valleys |
| `perovskite_relations` | Single- and double-perovskite relations and their out-of-fold records |
| `descriptor_tables` | Descriptor tables from which `python -m symbolic_regression prepare` rebuilds the inputs of the spinel, single- and double-perovskite searches |
| `number_sources` | Source records of the perovskite relations, the 1003-state spinel substitution database and the optics settings |
| `relation_ablation` | Neutralization of groups of local and network descriptors, path terms, frozen-phonon deformation potentials |
| `four_state_leverage`, `four_state_reanalysis` | Four-state constructions and bending shares across structures |
| `three_channel` | Three-channel decomposition of the margin increments |
| `bending_amplitude`, `bending_enrichment` | Bending amplitude and enrichment of bond-preserving motion |
| `deepening` | Three-term split of the bond-preserving response (Supplementary Note 3) |
| `field_sectors` | Symmetry-sector form of the competition: energy-share bound, geometric and property factors of Figs. 4d and 5a,b, Ti→Sn fields of Fig. 2c–e |
| `wannier_channel_response` | Margin responses to ±25% scaling of Wannier Hamiltonian channels |
| `valley_shifts` | Shifts of the competing conduction valleys in the four states of the x = 0.75 and x = 0.5 spinels |
| `electronic_levels` | x = 0.5 spinel and MgSc<sub>2</sub>Se<sub>4</sub>: four-state read-outs, redirection index, r<sup>2</sup>SCAN test |
| `force_balance_reference` | Force constants and force-balance response on the affine reference |
| `substitution_path_split` | Swap and relaxation contributions along substitution paths |
| `thermal_valley` | Zero-point and thermal averages of the conduction margin |
| `hull_stability`, `epitaxial_strain`, `tilt_pressure`, `edge_extension` | Hull energies, strain, octahedral tilt under pressure, further band edges |
| `alloy_leverage`, `alloy_local_geometry`, `alloy_newton` | Alloyed perovskites and spinel substitution steps |
| `polarization`, `optics` | Polarization and near-edge optical responses |
| `la3ni2o7` | La<sub>3</sub>Ni<sub>2</sub>O<sub>7</sub> under pressure and strain: structures, read-outs, interlayer hopping |
| `rendered` | Pre-rendered wavefunction images used in Fig. 4b |

Large raw outputs (wavefunctions,
charge densities, Wannier90 matrices and Hamiltonians, full band read-outs) and POTCAR files are not included. The job scripts in `data/` were run on a
cluster; paths in them refer to that machine.

## Licence

Code: MIT (`LICENSE`). Data and figures: CC BY 4.0 (`LICENSE-DATA`).
