"""Tilt-free starting structure (Fmmm reference) from the Amam cell of make_poscar.py: the y coordinates of La, Ni and
the apical O set to 1/4 (no octahedral tilt), and the two in-plane O heights set to their mean. Relaxed under the
same settings as the Amam endpoints to give H(Fmmm) - H(Amam) at 4 and 8 GPa. Writes poscar_fmmm_start."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_poscar import write_poscar

zin = float(f"{(0.10442 + 0.08837) / 2:.5f}")
SITES = {"La1": (0.25, 0.25, 0.5), "La2": (0.25, 0.25, 0.31886), "Ni1": (0.25, 0.25, 0.09568),
         "O1": (0.25, 0.25, 0.0), "O2": (0.25, 0.25, 0.2038), "O3": (0.0, 0.5, zin), "O4": (0.5, 0.0, zin)}

if __name__ == "__main__":
    write_poscar(SITES, Path(__file__).with_name("poscar_fmmm_start"), "Fmmm start (tilt-free)")
