"""Supplementary Fig. 1a, decay of the Ti->Sn response in the 80-atom CaTiO3 cell: shell average of |u| against distance
from Sn for the relaxed and the predicted (H^-1 f) response. figs/si_figs.py (s1) calls panel_decay and draws panel b,
the bond-preserving weight in four wavevector sectors, itself from RESULT and SECTORS. Reads data/field_sectors
(dispersion/real_field.npz through SUBSTITUTION in substitution_layer.py, dispersion/dispersion_result.json)."""
import numpy as np
from matplotlib.lines import Line2D

import si_style
import substitution_layer
from common import _D
from si_style import NAVY, NAVY_T

RESULT = _D / "field_sectors" / "dispersion" / "dispersion_result.json"
SECTORS = [("Gamma20", r"$\mathrm{\Gamma}$"), ("X20(1/2,0,0)", "X"), ("Z20(0,0,1/2)", "Z"), ("U20(1/2,0,1/2)", "U")]
PRED = NAVY_T                                      # prediction, drawn under the relaxed field


def panel_decay(ax):
    """Draw the shell-averaged |u| (Angstrom) of the relaxed and the predicted H^-1 f response against distance from Sn
    with exponential fits (decay lengths in the legend); labels give the species of each 1-Angstrom shell."""
    # shell averages of |u|, relaxed (act) and predicted H^-1 f (pred), with exponential fits
    z = np.load(substitution_layer.SUBSTITUTION)
    act, pred = z["shells_act"], z["shells_pred"]
    d = np.linspace(0.8, 8.8, 100)
    (aa, xa), (ap, xp) = z["fit_act"], z["fit_pred"]
    ax.plot(d, ap * np.exp(-d / xp), color=PRED, lw=1.6, alpha=0.6, zorder=1, solid_capstyle="round")
    ax.plot(d, aa * np.exp(-d / xa), color=NAVY, lw=0.8, zorder=2)
    ax.plot(pred[:, 0], pred[:, 1], "o", ms=5.0, color=PRED, zorder=3)
    ax.plot(act[:, 0], act[:, 1], "o", ms=3.2, mfc="white", mec=NAVY, mew=0.8, zorder=4)
    d_atom, sp, sn = z["dist"], z["species"], int(z["sn"])
    shell = np.floor(d_atom / 1.0).astype(int)    # the 1 Angstrom shells of the average
    for k in range(len(act)):
        members = [sp[i] for i in range(len(sp)) if shell[i] == int(act[k, 0]) and i != sn]
        kinds = [e for e in ("Ca", "Ti", "O") if e in members]
        kinds.sort(key=lambda e: -members.count(e))
        ax.annotate(" ".join(kinds), (act[k, 0], max(act[k, 1], pred[k, 1])), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=5, color=NAVY)
    ax.set_yscale("log")
    ax.set_xlim(0, 9.2)
    ax.set_ylim(4e-3, 0.25)
    ax.set_yticks([0.01, 0.1])
    ax.set_yticklabels(["0.01", "0.1"])
    ax.minorticks_off()
    ax.set_xlabel("Distance from Sn (Å)")
    ax.set_ylabel(r"Mean $|u|$ (Å)")
    h = [Line2D([], [], marker="o", ms=3.2, mfc="white", mec=NAVY, color=NAVY, lw=0.8,
                label=f"relaxed, decay {xa:.2f} Å"),
         Line2D([], [], marker="o", ms=5.0, color=PRED, mec=PRED, lw=1.6, alpha=0.9,
                label=rf"$H^{{\mathrm{{-1}}}}f$, decay {xp:.2f} Å")]
    si_style.legend(ax, h, loc="upper right", handletextpad=0.5, labelspacing=0.3, borderaxespad=0.1, handlelength=1.8)
