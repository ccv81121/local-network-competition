"""Regenerate the figures of the manuscript and its Supplementary Information.

usage: python code/make_figures.py [FIGURE ...]
FIGURE is Fig1 ... Fig5 or SI (default: all). Each script runs with code/figs as working directory. Figures go to
figures/ (Supplementary Figures to figures/si/). The structure insets of Fig. 1 are read from figures/renders/; Fig. 4b
reads the VESTA images of data/rendered. code/figs/scenes.py (Blender) produces the Fig. 1 insets.

Figure                         script                     output file (.pdf and .png)
Fig. 1                         figs/fig1_compose.py         fig1
Fig. 2                         figs/fig2_compose.py         fig2
Fig. 3                         figs/fig3_compose.py         fig3
Fig. 4                         figs/fig4_compose.py         fig4
Fig. 5                         figs/fig5_compose.py         fig5
Supplementary Figs 1-5         figs/si_figs.py              si/fig_S1_decay ... si/fig_S5_absorption
"""
import argparse
import subprocess
import sys
from pathlib import Path

FIGDIR = Path(__file__).resolve().parent / "figs"
FIGS = {"Fig1": "fig1_compose.py", "Fig2": "fig2_compose.py", "Fig3": "fig3_compose.py",
        "Fig4": "fig4_compose.py", "Fig5": "fig5_compose.py", "SI": "si_figs.py"}


def main():
    """Run the figure scripts named on the command line (all by default), each from code/figs/ in a subprocess."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figures", nargs="*", choices=list(FIGS), metavar="FIGURE")
    args = parser.parse_args()
    for name in args.figures or list(FIGS):
        subprocess.run([sys.executable, str(FIGDIR / FIGS[name])], cwd=FIGDIR, check=True)
        print(f"{name} ({FIGS[name]}) done")


if __name__ == "__main__":
    main()
