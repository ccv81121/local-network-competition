# code

Figure scripts and their helper modules. `python code/make_figures.py [Fig1 … Fig5 | SI]` runs the composite scripts
in `figs/` (each from `code/figs/`) and writes the figures to `figures/` and `figures/si/`. Run all commands from the
repository root. The panel-to-data map is in the top-level [`README.md`](../README.md).

The figures are drawn in `figs/fig1_compose.py` … `figs/fig5_compose.py` and `figs/si_figs.py`. The main figures are
drawn by their composite script alone, apart from `common.py` and two helper modules (`la3ni2o7_grid.py` for Fig. 3 and
`substitution_layer.py` for Fig. 2); the Supplementary Figures take their panels from the `panels_*.py` modules in this
folder, which `si_figs.py` recolours to the style of the main figures. The modules are named after what they hold, not
after figure numbers.

## Modules in this folder

| Module | Holds | Data (under `data/`) | Paper item |
|---|---|---|---|
| `common.py` | `DATA`, the map from a short key to a data file under `data/`, and `read_json` | all | all figures |
| `si_style.py` | type sizes, navy and grey palette, rcParams and mathtext script size of the Supplementary Figures | | Supplementary Figs. 1–5 |
| `la3ni2o7_grid.py` | the 3 × 3 grid of lattice parameters with E<sub>γ</sub> and t<sub>⊥</sub>, the affine and relaxation parts, the Ni–O1–Ni straightening; `bilayer()` and `interpolate()` | `la3ni2o7` | Fig. 3b–e |
| `substitution_layer.py` | `layer_atoms`, the atoms of the TiO<sub>2</sub> layer through Sn, and the path `SUBSTITUTION` of its response field | `field_sectors` | Fig. 2c–e, Supplementary Fig. 1 |
| `panels_decay.py` | decay of the Ti→Sn response with distance from Sn; the wavevector sectors and result file for panel b | `field_sectors` | Supplementary Fig. 1 |
| `panels_band_edges.py` | PBE bands at 4 and 5 GPa with orbital weights; margins against pressure with and without spin–orbit coupling | `spinel_fatbands`, `spinel_pressure_path`, `spinel_wannier_soc` | Supplementary Fig. 2 |
| `panels_substitution_path.py` | margins along the Sc→Sb substitution path; margins at the initial, swapped and relaxed structures | `spinel_relations`, `substitution_path_split` | Supplementary Fig. 3 |
| `panels_relations.py` | loss of balanced accuracy on neutralizing local or network descriptors; median loss on removing each descriptor; the two coordinates along Sc→Sb | `spinel_relations`, `relation_ablation` | Supplementary Fig. 4 |
| `panels_absorption.py` | gap-aligned near-edge absorption of the x = 0.75 spinel at 2 and 5 GPa | `optics` | Supplementary Fig. 5 |
| `make_figures.py` | command-line driver that runs the composites | | all figures |

## Composites in `figs/`

| Script | Draws | Output |
|---|---|---|
| `fig1_compose.py` | Fig. 1: lays out the four panels | `figures/fig1.pdf`, `.png` |
| `fig1_framework.py`, `fig1_assets.py` | Fig. 1a: framework, levers and the two magnified views; lever icons | |
| `fig1_strip.py` | Fig. 1b: known descriptions as limits of the field theory | |
| `fig1_data.py` | Fig. 1c,d: enrichment ceiling; property share against energy share | |
| `fig2_compose.py` | Fig. 2 | `figures/fig2.pdf`, `.png` |
| `fig3_compose.py` | Fig. 3 | `figures/fig3.pdf`, `.png` |
| `fig4_compose.py` | Fig. 4 | `figures/fig4.pdf`, `.png` |
| `fig5_compose.py` | Fig. 5 | `figures/fig5.pdf`, `.png` |
| `si_figs.py` | Supplementary Figs. 1–5 in the style of the main figures | `figures/si/fig_S1_decay` … `fig_S5_absorption` |
| `fig_style.py` | colors, marker and font sizes, the 180 mm figure width and the output folder of the composites; puts `code/` on the import path | |

## Rendered insets

The structure insets in `figures/renders` (`framework`, `zoom_pair`, `edge_pair`, `corner_pair_plain`) are rendered with
Blender. `figs/scenes.py` holds the scene specifications and starts Blender on `figs/blender_scene.py`, which imports
`bpy` and runs only inside Blender; each render is written as `<name>.png` with `<name>.json`, the image coordinates of
its named atoms, next to the scene file `<name>_scene.json`. `framework` and `zoom_pair` are read by
`fig1_framework.py` (Fig. 1a), `edge_pair` and `corner_pair_plain` by `fig1_data.py` (Fig. 1c) and
`corner_pair_plain` by `fig3_compose.py` (Fig. 3a). Fig. 4b reads the VESTA images in `data/rendered`. The figure
scripts read the finished images and need no Blender.
