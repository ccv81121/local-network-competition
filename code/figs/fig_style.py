"""Figure style shared by the composites in code/figs: one colour per meaning, marker and font sizes, the 180 mm
figure width unit MM, and the output folder OUT (figures/ of the repository).
Importing it also puts code/ on sys.path so that the composites can import the helper modules in code/ (common.py,
la3ni2o7_grid.py, substitution_layer.py, si_style.py, panels_*.py)."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
ROOT = CODE.parent
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# one colour = one meaning, in every figure
BRIDGE = "#2E64A6"        # bond-preserving motion, B-X-B angles, hopping
BOND = "#C0563F"          # bond-changing motion, bond lengths, on-site levels
LIGAND = "#D9A21B"        # the shared ligand only
FORCE = "#333333"
PRESSURE = "#2A8C7A"
STRAIN = "#7B5EA0"
SUBST = "#B5487A"
ENERGY = "#8A8A8A"
INK = "#1A1A1A"

MM = 1 / 25.4
TEXT_PT, NOTE_PT, LETTER_PT = 8.0, 7.0, 9.0

RC = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
      "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
      "mathtext.bf": "Arial:bold", "mathtext.default": "it", "font.size": TEXT_PT,
      "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
      "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
      "xtick.direction": "out", "ytick.direction": "out", "xtick.labelsize": TEXT_PT, "ytick.labelsize": TEXT_PT,
      "lines.linewidth": 1.0, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
      "savefig.dpi": 600, "axes.labelpad": 2.0}
plt.rcParams.update(RC)


def save(fig, name):
    """Write fig as name.pdf and name.png (600 dpi) in OUT and close it."""
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)
