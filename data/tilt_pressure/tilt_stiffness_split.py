"""Bare and relaxed tilt stiffness of CaTiO3 and CaSnO3 from the force constants.
Runs the analysis of tilt_force_balance.py with extra printouts: the bare stiffness e.H.e of the tilt direction e, the
relaxed stiffness, the softening by the other coordinates, the contributions of the atom-species pairs and the tilt weight
by species. Same inputs as tilt_force_balance.py.
usage: python tilt_stiffness_split.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tilt_force_balance import main

if __name__ == "__main__":
    main(split=True)
