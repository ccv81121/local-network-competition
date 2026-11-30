"""Fig. 5: the start structure names the carrier across frameworks and levers.
a, phase diagram of the carrier: share phi = l/(1+l) of the property change carried by bond-preserving motion over
   the geometric factor |u_b|/|u_r| and the signed property factor g_b/g_r, with every structure and lever overlaid.
b, collapse: four-state share against the leverage l evaluated on the start structure, all structures, levers and
   frameworks on the one curve phi = l/(1+l).
c, explicit local-network relations for 663 calculated spinel and perovskite states, one partition per family
   (spinels, single and double perovskites; tables in data/spinel_relations, data/number_sources,
   data/perovskite_relations).
Source of a and b: field_sectors/energy_bound.json (phase: geometric, property, phi; phi_pred = l/(1+l)).
Panels a-c are drawn inline below, each under its banner comment. Writes fig5 (pdf, png)."""
import json

import matplotlib.colors as mcol
import matplotlib.patheffects as pe
import numpy as np

from fig_style import BOND, BRIDGE, INK, LETTER_PT, MM, PRESSURE, ROOT, SUBST, plt, save
from common import DATA

NAVY = "#14507E"
H = 110
plt.rcParams["axes.facecolor"] = "none"
fig = plt.figure(figsize=(180 * MM, H * MM))
ax_ = lambda x, y, w, h: fig.add_axes([x / 180, y / H, w / 180, h / H])
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]
phase = json.loads(DATA["energy_bound"].read_text(encoding="utf-8"))["phase"]
NAME = {"k12_t45": "$x$ = 0.75", "k12_05": "$x$ = 0.75, 0–5 GPa", "k08": "$x$ = 0.5",
        "layered_na_sc_ino2": r"Na(Sc,In)O$_2$", "ca_tio3": r"CaTiO$_3$", "ca_sno3": r"CaSnO$_3$",
        "ca2_sn_tio6_rs": r"Ca$_2$SnTiO$_6$", "ca8_sn6_ti2o24": r"Ca$_8$Sn$_6$Ti$_2$O$_{24}$",
        "i0506": r"$S_5\to S_6$", "i1112": r"$S_{11}\to S_{12}$"}


def style(r):
    """Return (marker, color) of a phase record: diamond for substitution, else circle (edge sharing) or
    square (corner sharing)."""
    sub = r["control"] == "substitution"
    return ("D" if sub else ("o" if r["connectivity"] == "edge" else "s")), (SUBST if sub else PRESSURE)


def letter(x, y, s):
    """Place the bold panel letter s with its top-left corner at (x, y) mm from the lower left of the figure."""
    fig.text(x / 180, y / H, s, fontsize=LETTER_PT, fontweight="bold", ha="left", va="top")


cm = mcol.LinearSegmentedColormap.from_list("phi", [(0.0, "#8C3B2A"), (0.25, "#E3A08F"), (0.333, "#FBF7F3"),
                                                    (0.5, "#DCE8F4"), (0.667, "#4F84C4"), (1.0, "#0B2E4F")])
norm = mcol.Normalize(-1.0, 2.0)

# ================= a: phase diagram =================
GX = (10 ** -1.8, 10 ** 0.2); PY = (1e-3, 60)
g = np.logspace(np.log10(GX[0]), np.log10(GX[1]), 400)
p = np.logspace(np.log10(PY[0]), np.log10(PY[1]), 400)
Gm, Pm = np.meshgrid(g, p)
Ya, Yb, HA = 76.0, 47.0, 27.0
for y0, sgn in ((Ya, 1), (Yb, -1)):
    a = ax_(18, y0, 64, HA)
    ell = sgn * Gm * Pm
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.clip(ell / (1 + ell), -1.0, 2.0)
    phi = np.where(np.isfinite(phi), phi, 2.0)
    a.pcolormesh(Gm, Pm, phi, cmap=cm, norm=norm, shading="auto", rasterized=True, zorder=0)
    a.plot(g, 1.0 / g, color=INK, lw=1.0, zorder=2)
    for k, r in phase.items():
        if np.sign(r["property"]) != sgn:
            continue
        mk, col = style(r)
        a.plot(r["geometric"], abs(r["property"]), mk, ms=5.4, mfc=col, mec="white", mew=0.7, zorder=4)
    a.set_xscale("log"); a.set_yscale("log"); a.set(xlim=GX, ylim=PY); a.minorticks_off()
    a.set_yticks([1e-2, 1], ["0.01", "1"])
    for s_ in a.spines.values():
        s_.set_visible(True); s_.set_linewidth(0.5)
    if sgn > 0:
        a.set_xticks([])
        a.text(0.2, 25, "bending carries", fontsize=7.5, color="white", fontweight="bold", va="center")
        a.text(0.02, 0.003, "complement carries", fontsize=7.5, color=INK, va="center")
        a.text(1.4, 0.55, r"$\ell=1$", fontsize=7, ha="right", va="top", color=INK)
        a.text(0.98, 0.06, "same signs", transform=a.transAxes, fontsize=7, ha="right", va="bottom", color=INK)
    else:
        a.invert_yaxis()
        a.set_xticks([0.1, 1], ["0.1", "1"])
        a.set_xlabel(r"geometric factor $|u_b|/|u_r|$", labelpad=2)
        a.text(0.06, 15, r"overshoot, $\varphi>1$", fontsize=7.5, color="white", fontweight="bold", ha="center",
               va="center")
        a.text(0.02, 0.003, r"reversal, $\varphi<0$", fontsize=7.5, color=INK, va="center")
        a.text(0.97, 0.07, r"$\ell=-1$", transform=a.transAxes, fontsize=7, ha="right", va="bottom", color=INK)
        a.text(0.98, 0.94, "opposite signs", transform=a.transAxes, fontsize=7, ha="right", va="top", color=INK)

fig.text(6 / 180, (Yb + HA + 1) / H, r"property factor $|g_b/g_r|$", rotation=90, fontsize=8, ha="center",
         va="center")
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), cax=ax_(84.5, Yb, 1.8, 2 * HA + 2))
cb.set_ticks([-1, 0, 0.5, 1, 2], labels=["−100", "0", "50", "100", "200"]); cb.outline.set_linewidth(0.4)
cb.ax.tick_params(labelsize=7, length=1.5, width=0.4, pad=1)
cb.ax.set_title(r"$\varphi$ (%)", fontsize=7.5, pad=7, loc="left")

# ================= b: collapse on the master curve =================
axb = ax_(108, Yb, 70, 2 * HA + 2)
x = np.concatenate([-np.logspace(1.5, np.log10(1.03), 300), [np.nan], -np.logspace(np.log10(0.97), -4, 300),
                    np.logspace(-4, 1.5, 300)])
axb.axhspan(0.5, 1.0, color="#EAF1F8", lw=0, zorder=0)
axb.axhline(0, color="#C9CED6", lw=0.5); axb.axhline(1, color="#C9CED6", lw=0.5, ls=(0, (2, 2)))
axb.axvline(-1, ymax=(0.97 + 1.7) / 3.4, color=INK, lw=0.6, ls=(0, (3, 2)))
axb.plot(x, x / (1 + x), color=NAVY, lw=1.6, zorder=2)
for k, r in phase.items():
    mk, col = style(r)
    axb.plot(r["geometric"] * r["property"], r["phi"], mk, ms=6, mfc=col, mec="white", mew=0.7, zorder=4)
lab = {"k12_t45": (-9, 0, "right"),
       "ca8_sn6_ti2o24": (6, 0, "left"), "i0506": (7, -9, "left"), "i1112": (6, -4, "left"),
       "layered_na_sc_ino2": (6, -8, "left")}
for k, (dx, dy, ha) in lab.items():
    r = phase[k]
    axb.annotate(NAME[k], (r["geometric"] * r["property"], r["phi"]), xytext=(dx, dy), textcoords="offset points",
                 fontsize=6.5, ha=ha, va="center", path_effects=HALO, zorder=5)
r_ = phase["ca2_sn_tio6_rs"]
axb.annotate(NAME["ca2_sn_tio6_rs"], (r_["geometric"] * r_["property"], r_["phi"]), xytext=(7, 0), textcoords="offset points",
             fontsize=6.5, ha="left", va="center", path_effects=HALO, zorder=5)
axb.text(-0.01, 0.1, r"CaTiO$_3$, CaSnO$_3$, $x$ = 0.5", fontsize=6.5, ha="center", va="bottom", path_effects=HALO, zorder=5)
axb.set_xscale("symlog", linthresh=0.01, linscale=0.6); axb.set(xlim=(-30, 30), ylim=(-1.7, 1.7))
axb.set_xticks([-10, -1, -0.1, 0, 0.1, 1, 10], ["−10", "−1", "−0.1", "0", "0.1", "1", "10"]); axb.minorticks_off()
axb.set_yticks([-1, -0.5, 0, 0.5, 1, 1.5], ["−100", "−50", "0", "50", "100", "150"])
axb.set_xlabel(r"leverage $\ell$ on the start structure", labelpad=2)
axb.set_ylabel(r"four-state share $\varphi$ (%)", labelpad=1)
axb.text(0.015, 1.35, r"$\varphi=\ell/(1+\ell)$", fontsize=8, color=NAVY, ha="left", va="center")
kb = ax_(138, Yb + 2, 38, 14); kb.set(xlim=(0, 1), ylim=(0, 1)); kb.axis("off")
for i, (mk, col, t) in enumerate((("o", PRESSURE, "compression, edge sharing"),
                                  ("s", PRESSURE, "compression, corner sharing"), ("D", SUBST, "substitution"))):
    yy = 0.85 - 0.32 * i
    kb.plot(0.04, yy, mk, ms=5, mfc=col, mec="white", mew=0.6); kb.text(0.11, yy, t, fontsize=7, va="center")


# ================= c: 663 calculated states, one partition per family =================
import pandas as pd
DD = ROOT / "data"
r = pd.read_csv(DD / "spinel_relations" / "colocation_relation" / "relation_scores_681.csv")
smp = pd.read_csv(DD / "descriptor_tables" / "spinel" / "samples.csv")
sp_ = r.merge(smp[["sample_id", "y"]], on="sample_id")
fam = [("spinels", -(sp_["Pi_S_raw"].values + 114.17), sp_["y"].values),          # threshold, relation_terms.md
       ("single perovskites", None, None), ("double perovskites", None, None)]
s1 = pd.read_csv(DD / "number_sources" / "sp" / "sp_rank3_out_of_fold_scores.csv")
fam[1] = ("single perovskites", s1["oof_margin"].values, s1["truth"].values)
d1 = pd.read_csv(DD / "perovskite_relations" / "dp_dual_oof_4state.csv")
fam[2] = ("double perovskites", d1["margin_V"].values, d1["A_V"].values)
axc = ax_(36, 9, 142, 25)
rng = np.random.default_rng(4)
for i, (nm, m, y) in enumerate(fam):
    scale = np.median(np.abs(m))
    z = np.arcsinh(m / scale)
    yy = i + rng.uniform(-0.28, 0.28, len(z))
    for cls, col in ((0, BOND), (1, BRIDGE)):
        k = y == cls
        axc.scatter(z[k], yy[k], s=5, color=col, alpha=0.75, lw=0, zorder=3)
    agree = ((m > 0) == (y == 1)).mean()
    axc.text(-0.02, i, f"{nm}\n{len(z)} states" + (", valence edge" if i == 2 else ""), transform=axc.get_yaxis_transform(), fontsize=7, ha="right",
             va="center", linespacing=1.0)
    axc.text(1.0, i, f"{100 * agree:.0f}%", transform=axc.get_yaxis_transform(), fontsize=7.5, ha="right",
             va="center", fontweight="bold", color=INK)
    if i < 2:
        axc.axhline(i + 0.5, color="#E3E6EA", lw=0.5)
axc.axvline(0, color=INK, lw=0.8)
axc.set(ylim=(2.55, -0.55), xlim=(-4.6, 5.2)); axc.set_yticks([])
axc.spines["left"].set_visible(False)
axc.set_xticks([-4, -2, 0, 2, 4], ["", "", "0", "", ""])
axc.set_xlabel("local–network relation, distance from its threshold (scaled)", labelpad=2)
axc.text(-4.4, -0.5, "edges separated", fontsize=7, color=BOND, ha="left", va="bottom")
axc.text(4.4, -0.5, "edges co-located", fontsize=7, color=BRIDGE, ha="right", va="bottom")
axc.text(5.15, -0.5, "accuracy", fontsize=7, ha="right", va="bottom", color=INK)

letter(1, H - 1, "a"); letter(96, H - 1, "b"); letter(1, 40, "c")
save(fig, "fig5")
