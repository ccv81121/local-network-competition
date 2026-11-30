# Test of the R-valley mixing (Supplementary Note 8)

Supports the 112-atom test of Supplementary Note 8 that R-point bond-preserving motion does not couple the Γ and R conduction valleys. `levels.json` holds the result; the run folders are not deposited and the script `run_rvalley.sh` shows how the runs were set up.

System: the x = 0.75 spinel Mg(Sc0.25Sb0.75)2Se4 (`k12`), tight 5-GPa structure (four-state state11, 56 atoms,
Lambda_C = E_C(R)-E_C(Gamma) = +6.78 meV). The 112-atom supercell A1=a1+a2, A2=a2+a3, A3=a3+a1 folds R=(1/2,1/2,1/2) onto Gamma.
Structures: state11 replicated + s*(-1)^(n1+n2+n3)*d_b, d_b = r(state10)-r(state00) (bending), rms over Sc/Sb/Se atoms
= 0, 0.01, 0.02, 0.04 A (folders a000, a010, a020, a040); Mg not displaced.
Settings: INCAR of state11 + NBANDS=344, LWAVE/LCHARG=.FALSE., ISYM=0. KPOINTS Gamma-centred 5x5x5 (spacing 0.0153 1/A vs 0.0148 for 6x6x6 of the 56-atom cell).
POTCAR: that of four-state state 00 of the tight 4→5 GPa set (POTCAR files are not deposited). VASP 6.5.1 GPU, one job per GPU.
Prediction: split of the two lowest conduction levels at Gamma = sqrt(L1^2 + 4|M d|^2), with L1 the level difference and M the coupling matrix element. The levels were read from EIGENVAL.
Run: run_rvalley.sh GPU DIR ; completion: DONE / FAILED files in each folder.

## Result
- `levels.json` holds the two lowest conduction levels at Γ for a000–a040, read from EIGENVAL.
- The split is 6.78 → 6.72 meV at 0.04 Å, both levels shift together, and |M| is below about 12 meV/Å. No positive M² is found, so no Γ–R coupling is resolved.
