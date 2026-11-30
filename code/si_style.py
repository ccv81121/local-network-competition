"""Style of the Supplementary Figures: type sizes, the navy and grey palette, and the rcParams and mathtext script size
in which figs/si_figs.py draws the panel modules (panels_*.py)."""
import contextlib

import matplotlib

matplotlib.use("Agg")
import matplotlib._mathtext as mathtext_layout  # noqa: E402
from matplotlib.mathtext import MathTextParser  # noqa: E402

NAVY = "#14507E"
NAVY_T = "#9DBEE3"
SKY = "#7FAEDB"
SLATE = "#5B6778"
GREY = "#8A93A0"
LIGHT_GREY = "#C9CED6"
DARK = "#36404D"

TEXT_PT, NOTE_PT, LETTER_PT = 8.0, 7.0, 9.0   # as in the main figures (figs/fig_style.py)

RC = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
      "mathtext.fontset": "custom", "mathtext.rm": "Arial",
      "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
      "mathtext.sf": "Arial", "font.size": TEXT_PT, "axes.linewidth": 0.6,
      "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
      "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none",
      "savefig.dpi": 600,   # images inside PDF at 600 dpi
      "mathtext.default": "it", "axes.titlesize": TEXT_PT, "legend.frameon": False,
      "xtick.minor.size": 1.2, "ytick.minor.size": 1.2, "lines.markersize": 4.0}

SHRINK = 0.86            # size of sub- and superscripts relative to their base


@contextlib.contextmanager
def use(rc=RC, shrink=SHRINK):
    """Draw inside this context: rcParams and mathtext script size of the Supplementary Figures."""
    old = mathtext_layout.SHRINK_FACTOR
    mathtext_layout.SHRINK_FACTOR = shrink
    MathTextParser._parse_cached.cache_clear()
    try:
        with matplotlib.rc_context():
            matplotlib.rcdefaults()
            matplotlib.rcParams.update(rc)
            yield
    finally:
        mathtext_layout.SHRINK_FACTOR = old
        MathTextParser._parse_cached.cache_clear()


def letter(fig, x, y, s):
    """Bold panel letter at figure coordinates (x, y), bottom-left aligned."""
    fig.text(x, y, s, fontsize=LETTER_PT, fontweight="bold", ha="left", va="bottom")


def legend(ax, handles, **kw):
    """Legend with TEXT_PT labels."""
    leg = ax.legend(handles=handles, fontsize=TEXT_PT, **kw)
    for t in leg.get_texts():
        t.set_fontsize(TEXT_PT)
    return leg
