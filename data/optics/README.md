# Near-edge optical response

Gap-aligned near-edge absorption for Supplementary Note 8 and Supplementary Fig. 5: the 19.4% rise of the integrated absorption of the x = 0.75 spinel Mg(Sc1−xSbx)2Se4 between 2 and 5 GPa (broadening profiles c005 and c010), and the paired spectra of the edge-separated and edge-colocated pairs BaSn1−xTixO3 at x = 0.25 and 0.50 and of double perovskites. Absorption and ε₂ are measured from each spectrum's gap Eg (global sampled-k CBM minus VBM from EIGENVAL), and paired spectra are interpolated onto a common grid.

- `optical_integrals_recomputed_from_primary_grids.csv`: trapezoid integrals over 0–0.3 eV above Eg and their relative change within each pair.
- `optical_pair_aligned_common_grid.csv.gz`, `optical_pair_common_grid.csv.gz`: the paired spectra on the common relative-energy grid.
- `optical_eg_alignment.csv`, `optical_relative_energy_window_0p30.csv`: Eg, minimum vertical gap and edge k points per spectrum, and the grid rows over the first 0.3 eV above the gap; `optical_alignment_provenance.json`: definitions.
- Run settings (LOPTICS, NBANDS 224, CSHIFT 0.05 eV, Γ-centred 4×4×4) are in `../number_sources/optics/`.
