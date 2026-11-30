"""Panels of Supplementary Fig. 4 for the descriptor study; figs/si_figs.py (s4) draws them: panel_neutralisation (loss
of balanced accuracy when local or network descriptors are neutralised; 4a), panel_removal (median loss on removing
each shared primitive; 4b) and panel_path (valence and conduction coordinates m = tau - Pi along Sc->Sb; 4c). The
double-perovskite states in the plane of the out-of-fold coordinates are drawn in figs/fig5_compose.py (Fig. 5c)."""
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from common import DATA
from si_style import GREY, LIGHT_GREY, NAVY, SKY, SLATE

LOCAL, NET = GREY, NAVY

# role of each structural primitive: local preference q0,K / accommodation q* / network L / electronic coupling W_e
ROLE = {"BXB_angle_min": "L", "D_XBX_angle_disorder_norm": "q*", "elem_A_period": "q0", "B_d_filling_mean": "q0",
        "onsite_alignment_inverse": "W", "D_BX6_bond_cv": "q*", "XX_d1_std": "L", "XX_distance_anisotropy": "L",
        "BB_graph_shortest_path_mean": "L", "BX6_distortion_cv": "q*", "BXB_path_length_std": "L",
        "BX_distance_skew": "q*"}
ROLE_COLOR = {"q0": "#A9B2BE", "q*": SLATE, "L": NET, "W": SKY}
SHORT = {"BXB_angle_min": r"$\theta_{BXB}^{\min}$", "D_XBX_angle_disorder_norm": r"$D_{XBX}$",
         "elem_A_period": r"$P_A$", "B_d_filling_mean": r"$n_{Bd}$",
         "onsite_alignment_inverse": r"$\mathrm{\Delta}\varepsilon_{\mathrm{on}}$", "D_BX6_bond_cv": r"$D_{BX6}$",
         "XX_d1_std": r"$\sigma_{d,XX}$", "XX_distance_anisotropy": r"$A_{d,XX}$",
         "BB_graph_shortest_path_mean": r"$\ell_{BB}$", "BX6_distortion_cv": r"$c_{BX6}$",
         "BXB_path_length_std": r"$\sigma_{\ell,BXB}$", "BX_distance_skew": r"$\gamma_{d,BX}$"}


def panel_neutralisation(ax):
    """Loss of balanced accuracy when the local or the network primitives of a relation are neutralised."""
    g = pd.read_csv(DATA["group_neutralisation"]).set_index("ablation")
    relations = [(r"$\mathrm{\Pi}_{\mathrm{col}}$", "sp"), (r"$\mathrm{\Pi}_{\mathrm{V}}$", "V"),
                 (r"$\mathrm{\Pi}_{\mathrm{C}}$", "C")]
    yy = np.arange(3)[::-1]
    for i, (_, k) in enumerate(relations):
        local_loss, network_loss = -g.loc["GROUP_local", f"{k}_d_dev"], -g.loc["GROUP_network", f"{k}_d_dev"]
        ax.plot([network_loss, local_loss], [yy[i]] * 2, "-", color=LIGHT_GREY, lw=1.6, zorder=0)
        ax.plot(local_loss, yy[i], "o", color=LOCAL, ms=4.5)
        ax.plot(network_loss, yy[i], "o", color=NET, ms=4.5)
    ax.set_yticks(yy)
    ax.set_yticklabels([r for r, _ in relations])
    ax.set_ylim(-0.6, 2.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.35)
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel("Loss of balanced accuracy")
    ax.legend(handles=[Line2D([], [], ls="", marker="o", color=LOCAL, label="local"),
                       Line2D([], [], ls="", marker="o", color=NET, label="network")],
              loc="upper left", bbox_to_anchor=(0.98, 1.0), ncol=1, handletextpad=0.1, borderaxespad=0,
              labelspacing=0.3, handlelength=1.0)


def panel_removal(ax):
    """Median loss on removing each primitive shared by all 30 near-optimal relations (top eight)."""
    a = pd.read_csv(DATA["feature_ablation"])
    top = a[a.parents == 30].sort_values("median_delta_BACC").head(8)
    yc = np.arange(len(top))
    loss = -top.median_delta_BACC.to_numpy()
    col = [ROLE_COLOR[ROLE[f]] for f in top.feature]
    ax.hlines(yc, 0, loss, color=col, lw=1.0)
    ax.scatter(loss, yc, s=14, c=col, zorder=3, lw=0)
    ax.set_yticks(yc)
    ax.set_yticklabels([SHORT[f] for f in top.feature])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.5)
    ax.set_xticks([0, 0.2, 0.4])
    ax.set_xlabel("Median loss on removal")
    ax.text(loss[0] + 0.025, 0, f"{loss[0]:.3f}", ha="left", va="center")
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.5, color=ROLE_COLOR[r], label=lab) for r, lab in
                       (("q0", r"$q^0,K$"), ("q*", r"$q^*$"), ("L", r"$L$"), ("W", r"$W_e$"))],
              loc="lower right", ncol=2, handletextpad=0.05, columnspacing=0.6, borderaxespad=0.1, title="role",
              title_fontsize=7.0)


def panel_path(axes):
    """Valence and conduction coordinates m = tau - Pi along the Sc->Sb sequence; open marks: m <= 0."""
    p = pd.read_csv(DATA["path_terms"])
    k = np.arange(1, len(p) + 1)
    coordinates = (("Pi_V", "tau_V", r"$m_{\mathrm{V}}$", 5.5, "valence"),
                   ("Pi_C", "tau_C", r"$m_{\mathrm{C}}$", 11.5, "conduction"))
    for j, (ax, (pi, tau, lab, switch, name)) in enumerate(zip(axes, coordinates)):
        m = -(p[pi] - p[tau])
        ax.axvline(switch, color=GREY, lw=0.6, ls=(0, (2, 2)), zorder=0)
        ax.axhline(0, color=LIGHT_GREY, lw=0.6, zorder=0)
        pos = m > 0
        ax.plot(k, m, "-", color="black", lw=0.8, zorder=1)
        ax.scatter(k[pos], m[pos], s=13, c="black", zorder=2, lw=0)
        ax.scatter(k[~pos], m[~pos], s=13, facecolors="white", edgecolors="black", lw=0.7, zorder=2)
        ax.set_ylabel(lab)
        ax.set_xlim(0.5, 14.5)
        ax.set_xticks(k)
        ax.text(switch - 0.3 if j else switch + 0.3, 0.03, f"{name}\nreordering", transform=ax.get_xaxis_transform(),
                va="bottom", ha="right" if j else "left", linespacing=1.0)
    axes[0].set_xticklabels([])
    axes[0].set_ylim(-0.45, 1.3)
    axes[0].set_yticks([0, 0.5, 1.0])
    axes[1].set_xticklabels([str(i) if i % 2 else "" for i in k])
    axes[1].set_ylim(-0.42, 0.25)
    axes[1].set_yticks([-0.4, -0.2, 0, 0.2])
    axes[1].set_xlabel(r"Structure $S_k$ along Sc$\rightarrow$Sb")
