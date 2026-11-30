"""Fig. 1c and 1d: enrichment ceiling across frameworks and levers (c); property share against the four-state energy
share of the bond-preserving motion (d). Reads data/four_state_leverage and data/alloy_leverage; the point lists of
panel c (EDGE_PRESSURE, CORNER_PRESSURE, SUBSTITUTION) are typed below. fig1_compose.py imports draw_c, draw_d and
mm_axes."""
import json

import numpy as np
from matplotlib.patches import Polygon
from matplotlib.colors import to_rgb

from fig_style import BOND, BRIDGE, ENERGY, INK, MM, NOTE_PT, PRESSURE, ROOT, SUBST

# One tuple (s_f, s_u) per structure: force fraction and relaxed displacement fraction of the bond-preserving motion,
# in %, as in Supplementary Table 1 (columns force share and actual displacement share; the same columns are
# drive_share and actual_share of data/bending_enrichment/enrichment_all_systems.csv, times 100).
# EDGE_PRESSURE: x = 0.75 spinel (first tuple: 100 * 0.00544, 100 * 0.329), x = 0.5 spinel, Cd(Ga,In)2O4, Na(Sc,In)O2.
# CORNER_PRESSURE: CaTiO3, CaSnO3, Ca2SnTiO6, Ca8Sn6Ti2O24. SUBSTITUTION: (s_f, enrichment * s_f) for the steps
# S5 -> S6 and S11 -> S12 of the spinel path (S_k = structure with x = k/16), then Ti -> Sn in CaTiO3 (0.09, 24.8).
EDGE_PRESSURE = [(0.54, 32.9), (0.29, 4.9), (0.47, 4.05), (0.0029, 0.052)]
CORNER_PRESSURE = [(10.1, 10.8), (11.6, 25.6), (7.9, 14.5), (11.2, 30.5)]
SUBSTITUTION = [(2.04, 2.04 * 13.1, "edge"), (0.64, 0.64 * 17.2, "edge"), (0.09, 24.8, "corner")]


def gradient_polygon(ax, xy, c0, c1, vertical=True, zorder=0, alpha=1.0):
    """Fill polygon xy (data coords) with a linear gradient from c0 to c1 (bottom-left to top-right)."""
    poly = Polygon(xy, closed=True, fc="none", ec="none", transform=ax.transData)
    ax.add_patch(poly)
    n = 256
    g = np.linspace(0, 1, n)
    img = (1 - g)[:, None, None] * np.array(to_rgb(c0)) + g[:, None, None] * np.array(to_rgb(c1))
    img = np.repeat(img, 2, axis=1) if vertical else np.repeat(img.transpose(1, 0, 2), 2, axis=0)
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    im = ax.imshow(img, extent=(0, 1, 0, 1), transform=ax.transAxes, origin="lower", aspect="auto",
                   zorder=zorder, alpha=alpha, interpolation="bicubic")
    im.set_clip_path(poly)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    return im


D = ROOT / "data"


def order_averaged_share(E, k10="10", k01="01", k11="11", k00="00"):
    """Energy share of the bond-preserving motion, four-state, averaged over both orders."""
    return 0.5 * ((E[k10] - E[k00]) + (E[k11] - E[k01])) / (E[k11] - E[k00])


def share_points():
    """Return the points of panel d as dicts: x four-state energy share, y property share phi, frame (edge or corner),
    lever (P pressure, S substitution) and key; includes the polarization point of the x = 0.75 cell."""
    # compression points: four-state energy share and signed property share
    ev = json.loads((D / "four_state_leverage" / "evaluation.json").read_text())["rows"]
    frame = {"k12_t45": "edge", "k12_05": "edge", "k08": "edge", "Layered_NaScInO2": "edge",
             "CaTiO3": "corner", "CaSnO3": "corner", "Ca2SnTiO6_rs": "corner", "Ca8Sn6Ti2O24": "corner"}
    pts = []
    for k, f in frame.items():
        E = {s[-2:]: v for s, v in ev[k]["E_fourstate_meV"].items()}
        pts.append(dict(key=k, x=order_averaged_share(E), y=ev[k]["phi_actual_signed"], frame=f, lever="P"))
    # alloyed perovskites, substitution lever
    al = json.loads((D / "alloy_leverage" / "al_result.json").read_text())
    for k, r in al.items():
        E = {s: r["margins"][s]["TOTEN"] for s in r["margins"]}
        pts.append(dict(key=k, x=order_averaged_share(E), y=r[r["edge"]]["phi_meas"], frame="edge", lever="S"))
    # polarization of the x = 0.75 cell, same four states: phi = 0.6806 of
    # data/polarization/berry_phase/polarization_result.json
    x075 = [p for p in pts if p["key"] == "k12_t45"][0]
    pts.append(dict(key="polarization", x=x075["x"], y=0.68, frame="edge", lever="P", open=True))
    return pts


def marker(frame, lever, open_=False, ms=5.0):
    """Return plot keywords (marker, size, colors) for a framework and a lever; open_ gives an open marker."""
    c = PRESSURE if lever == "P" else SUBST
    return dict(marker="o" if frame == "edge" else "s", ms=ms if frame == "edge" else ms * 0.9,
                mfc="white" if open_ else c, mec=c if open_ else "white", mew=1.0 if open_ else 0.6, ls="")


RENDERS = ROOT / "figures" / "renders"


UNIT_MM = 3.3          # mm per octahedron length unit, identical for every motif


def motif_same_scale(fig, ax, name, xc, yb, ortho):
    """Rendered motif cropped to its pixels and drawn at a common physical scale, centred at data x = xc,
    bottom at data y = yb, so edge- and corner-sharing pairs show octahedra of equal size."""
    from PIL import Image
    a = np.asarray(Image.open(RENDERS / f"{name}.png")); ys_, xs_ = np.nonzero(a[:, :, 3] > 8)
    c = a[ys_.min():ys_.max() + 1, xs_.min():xs_.max() + 1]
    ppu = a.shape[1] / ortho
    w_mm, h_mm = c.shape[1] / ppu * UNIT_MM, c.shape[0] / ppu * UNIT_MM
    fig.canvas.draw()
    X, Y = fig.transFigure.inverted().transform(ax.transData.transform((xc, yb)))
    W, H = fig.get_size_inches() / MM
    ia = fig.add_axes([X - w_mm / W / 2, Y, w_mm / W, h_mm / H])
    ia.imshow(c, interpolation="lanczos"); ia.axis("off")


def mm_axes(fig, x, y, w, h):
    """Return a figure axes with lower-left corner (x, y) and size w x h, all in mm."""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([x / W, y / H, w / W, h / H])


def draw_c(fig, axc):
    """Ceiling across frameworks and levers; marker key in the empty upper left."""
    import matplotlib.patheffects as pe
    sf = np.logspace(-3.5, 2.2, 60)
    axc.set(xscale="log", yscale="log", xlim=(2e-3, 100), ylim=(0.38, 4e3))
    poly = [(x, 100 / x) for x in np.logspace(np.log10(0.025), 2, 40)] + [(100, 4e3), (0.025, 4e3)]
    gradient_polygon(axc, poly, "#F4F4F4", "#D3D8DE", zorder=0)
    axc.plot(sf, 100 / sf, color=INK, lw=1.2, zorder=2, solid_capstyle="butt")
    for pts, fr in ((EDGE_PRESSURE, "edge"), (CORNER_PRESSURE, "corner")):
        for s_, u in pts:
            axc.plot(s_, u / s_, zorder=4, **marker(fr, "P", ms=5.4))
    for s_, u, fr in SUBSTITUTION:
        axc.plot(s_, u / s_, zorder=4, **marker(fr, "S", ms=5.4))
    axc.set_xticks([1e-2, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    axc.set_yticks([1, 10, 100, 1e3], ["1", "10", "100", "1000"])
    axc.minorticks_off()
    axc.set_xlabel("force fraction of bond-preserving motion, $s_f$ (%)")
    axc.set_ylabel(r"enrichment, $\epsilon$")
    axc.text(6, 900, "unreachable", fontsize=NOTE_PT, color="#5E6670", ha="center")
    axc.text(1.6, 100 / 1.6 * 1.25, "ceiling", fontsize=NOTE_PT, rotation=-33.5,
             rotation_mode="anchor", ha="left", va="bottom", path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    axc.annotate("Ti→Sn, 278×", (0.09, 24.8 / 0.09), xytext=(0, -6), textcoords="offset points",
                 fontsize=NOTE_PT, color=SUBST, va="top", ha="center", fontweight="bold")
    axc.annotate("$x$ = 0.75", (0.54, 32.9 / 0.54), xytext=(-6, 0), textcoords="offset points",
                 fontsize=NOTE_PT, color=PRESSURE, va="center", ha="right", fontweight="bold")
    # marker key
    kx, ky = 0.0032, [1700, 980, 560, 320]
    keys = [(dict(marker="o", ms=4.6, mfc=PRESSURE, mec="white", mew=0.5), "compression", PRESSURE),
            (dict(marker="o", ms=4.6, mfc=SUBST, mec="white", mew=0.5), "substitution", SUBST),
            (dict(marker="o", ms=4.6, mfc="#8A8A8A", mec="white", mew=0.5), "edge sharing", INK),
            (dict(marker="s", ms=4.2, mfc="#8A8A8A", mec="white", mew=0.5), "corner sharing", INK)]
    for (mk, txt, col), yy in zip(keys, ky):
        axc.plot(kx, yy, ls="", zorder=5, **mk)
        axc.text(kx * 1.5, yy, txt, fontsize=7, color=col, va="center", ha="left")
    # rendered motifs beside their clusters, with their name below
    motif_same_scale(fig, axc, "edge_pair", 0.023, 0.78, 4.0)
    axc.text(0.023, 0.58, "edge sharing", fontsize=NOTE_PT, ha="center", va="center", color=INK)
    motif_same_scale(fig, axc, "corner_pair_plain", 1.8, 0.78, 4.6)
    axc.text(1.8, 0.58, "corner sharing", fontsize=NOTE_PT, ha="center", va="center", color=INK)


def draw_d(fig, axd):
    """Property share against four-state energy share; stalks show the departure from the soft-mode limit."""
    pts = share_points()
    axd.axhline(0, color="#BDBDBD", lw=0.4, zorder=1)
    axd.plot([0, 0.25], [0, 0.25], color=ENERGY, lw=0.9, ls=(0, (3, 1.5)), zorder=2)
    axd.text(0.205, 0.235, "soft-mode limit", fontsize=NOTE_PT, color=ENERGY, ha="center", va="bottom", rotation=3.5)
    for p in pts:
        axd.plot([p["x"], p["x"]], [p["x"], p["y"]], color=BRIDGE if p["y"] > p["x"] else BOND, lw=1.0,
                 alpha=0.45, zorder=3, solid_capstyle="butt")
    for p in pts:
        axd.plot(p["x"], p["y"], zorder=4, **marker(p["frame"], p["lever"], p.get("open", False), ms=5.4))
    lab = {"k12_t45": ("$x$ = 0.75, band edge", (5, 2), "left"), "k12_05": ("0–5 GPa", (-5, 0), "right"),
           "polarization": ("polarization", (5, 0), "left"),
           "Ca2SnTiO6_rs": (r"Ca$_2$SnTiO$_6$", (5, 0), "left"),
           "Ca8Sn6Ti2O24": (r"Ca$_8$Sn$_6$Ti$_2$O$_{24}$", (-5, 0), "right")}
    for p in pts:
        if p["key"] in lab:
            t, off, ha = lab[p["key"]]
            axd.annotate(t, (p["x"], p["y"]), xytext=off, textcoords="offset points", fontsize=NOTE_PT, ha=ha,
                         va="center")
    axd.set(xlim=(-0.005, 0.25), ylim=(-0.9, 1.35))
    axd.set_xticks([0, 0.05, 0.1, 0.15, 0.2, 0.25], ["0", "5", "10", "15", "20", "25"])
    axd.set_yticks([-0.5, 0, 0.5, 1.0], ["−50", "0", "50", "100"])
    axd.set_xlabel("energy share of bond-preserving motion (%)")
    axd.set_ylabel(r"property share, $\phi$ (%)")
    return pts
