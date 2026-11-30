"""Supplementary Figs. S1-S5 in the main-figure style (navy + cool grey, 8/7/9 pt, lower-case axis titles).
Data and panel logic come from the panel modules in code/ (panels_*.py); colours (si_style.py), type sizes, axis titles
and layout are set here. The double-perovskite plane of the relations figure is not drawn here because Fig. 5c shows
those 85 states.

S1 decay (panels_decay)   S2 band edges (panels_band_edges)   S3 substitution path (panels_substitution_path)
S4 relations (panels_relations)   S5 absorption (panels_absorption)
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from fig_style import OUT, RC as NC_RC   # importing fig_style also puts code/ on sys.path
import si_style
import panels_absorption, panels_band_edges, panels_decay, panels_relations, panels_substitution_path   # noqa: E401
from si_style import DARK, GREY, NAVY, NAVY_T, NOTE_PT, SLATE, TEXT_PT

SI = OUT / "si"

RC = {**si_style.RC, **{k: v for k, v in NC_RC.items() if k not in ("font.size",)}, "font.size": TEXT_PT,
      "axes.titlesize": TEXT_PT, "legend.fontsize": NOTE_PT}

LOWER = {"Distance from Sn (Å)": "distance from Sn (Å)", r"Mean $|u|$ (Å)": r"mean $|u|$ (Å)",
         "Bond-preserving weight (%)": "bond-preserving weight (%)", "Pressure (GPa)": "pressure (GPa)",
         "Margin (meV)": "margin (meV)", "Loss of balanced accuracy": "loss of balanced accuracy",
         "Median loss on removal": "median loss on removal",
         r"Absorption (10$^{\mathrm{4}}$ cm$^{-\mathrm{1}}$)": r"absorption (10$^{\mathrm{4}}$ cm$^{-\mathrm{1}}$)",
         r"Structure $S_k$ along Sc$\rightarrow$Sb": r"structure $S_k$ along Sc$\rightarrow$Sb"}


def tidy(fig):
    """Lower-case axis titles and recolour pure-black data lines to navy-black ink."""
    for ax in fig.axes:
        for get, set_ in ((ax.get_xlabel, ax.set_xlabel), (ax.get_ylabel, ax.set_ylabel)):
            s = get()
            if s in LOWER:
                set_(LOWER[s])


def save(fig, name):
    """Write fig as name.pdf and name.png (600 dpi) in the si/ folder of the figure output and close it."""
    SI.mkdir(parents=True, exist_ok=True)
    kw = dict(bbox_inches="tight", pad_inches=0.03)
    fig.savefig(SI / f"{name}.pdf", metadata={"CreationDate": None}, **kw)
    fig.savefig(SI / f"{name}.png", dpi=600, **kw)
    plt.close(fig)


# ---- S1: decay and wavevector weights ----
def s1():
    """Build Supplementary Fig. 1: decay of |u| from Sn (a) and bond-preserving weight by wavevector sector (b)."""
    fig = plt.figure(figsize=(7.0, 2.35))
    box = lambda x, y, w, h: fig.add_axes([x / 7.0, y / 2.35, w / 7.0, h / 2.35])
    axa, axb = box(0.62, 0.42, 2.65, 1.75), box(4.2, 0.42, 2.7, 1.75)
    panels_decay.panel_decay(axa)
    t4 = json.loads(panels_decay.RESULT.read_text(encoding="utf-8"))["wavevector_sectors"]
    x = np.arange(4); w = 0.25
    for k, (key, col, lab) in enumerate((("f", DARK, "force $f$"), ("u_pred", NAVY_T, r"$H^{-1}f$"),
                                         ("u_actual", NAVY, "relaxed"))):
        d = t4[key]
        share = {s["q"]: 100 * s["bp_weight"] / d["s_total"] for s in d["q_sectors"]}
        axb.bar(x + (k - 1) * (w + 0.02), [share[q] for q, _ in panels_decay.SECTORS], w, color=col, lw=0, label=lab)
    axb.set_xticks(x, [lab for _, lab in panels_decay.SECTORS]); axb.tick_params(axis="x", length=0, pad=2)
    axb.set(xlim=(-0.55, 3.55), ylim=(0, 60)); axb.set_yticks([0, 20, 40, 60])
    axb.set_ylabel("bond-preserving weight (%)")
    axb.legend(loc="upper right", handlelength=0.9, handletextpad=0.4, borderaxespad=0.0, labelspacing=0.3)
    for t in axa.texts:
        t.set_fontsize(NOTE_PT); t.set_color(SLATE)
    tidy(fig)
    si_style.letter(fig, 0.0, 2.22 / 2.35, "a"); si_style.letter(fig, 3.6 / 7.0, 2.22 / 2.35, "b")
    return fig


# ---- S2: band edges along compression ----
def s2():
    """Build Supplementary Fig. 2 from panels_band_edges.draw(), recolored: bands at 4 and 5 GPa (a), margins with
    and without SOC (b)."""
    fig = panels_band_edges.draw()
    for ax in fig.axes[-1:]:
        for ln in ax.lines:
            if ln.get_color() == "black":
                ln.set_color(DARK)
        coll = ax.collections
        # valence (circles) slate, conduction (diamonds) navy, SOC open squares keep the edge colour of their edge
        for c, col in zip(coll, (SLATE, SLATE, NAVY, NAVY)):
            fc = c.get_facecolor()
            if len(fc) and fc[0][0] > 0.9:            # open SOC squares
                c.set_edgecolor(col)
            else:
                c.set_facecolor(col)
        for ln, col in zip(ax.lines[1:], (SLATE, SLATE, NAVY, NAVY)):
            ln.set_color(col)
    leg = fig.legends[0]
    x0, y0 = leg.get_bbox_to_anchor().transformed(fig.transFigure.inverted()).p0
    leg.set_bbox_to_anchor((x0 + 0.02, y0 + 0.05), transform=fig.transFigure)
    for t in fig.texts:
        if t.get_text() in ("a", "b"):
            t.set_y(t.get_position()[1] + 0.05)
    tidy(fig)
    return fig


# ---- S3: substitution path ----
def s3():
    """Build Supplementary Fig. 3 from panels_substitution_path.draw(), recolored: margins along Sc->Sb (a), margins at
    initial, swapped and relaxed structures (b)."""
    fig = panels_substitution_path.draw()
    axa = fig.axes[0]
    # line order in panel_path: zero line, two switch lines, Lambda_V line, Lambda_C line
    lv, lc = axa.lines[3], axa.lines[4]
    lv.set_color(SLATE); lc.set_color(NAVY)
    axa.collections[0].set_facecolor(SLATE); axa.collections[1].set_facecolor(NAVY)
    for ln in axa.lines[1:3]:
        ln.set_color(GREY)
    for ax, col in zip(fig.axes[1:4], (SLATE, NAVY, NAVY)):
        ax.lines[1].set_color(col); ax.collections[0].set_facecolor(col)
        ax.tick_params(axis="x", labelsize=NOTE_PT, pad=1.5)
    sec = axa.child_axes[0]                            # S1 ... S14 on the top axis, 7 pt
    sec.set_xticklabels([rf"$S_{{{t.get_text()[1:]}}}$" for t in sec.get_xticklabels()], rotation=90, fontsize=NOTE_PT)
    fig.axes[3].set_title(r"4$\rightarrow$5 GPa", pad=3)          # arrow as in the other two titles
    for t in axa.texts:
        if "Lambda}_{\\mathrm{V" in t.get_text():
            t.set_color(SLATE)
        elif "Lambda}_{\\mathrm{C" in t.get_text():
            t.set_color(NAVY)
    tidy(fig)
    return fig


# ---- S4: relations (double-perovskite plane dropped; it is Fig. 5c) ----
def s4():
    """Build Supplementary Fig. 4 from the panels_relations panels: neutralisation (a), removal (b) and path coordinates (c)."""
    fig = plt.figure(figsize=(7.0, 2.6))
    axb = fig.add_axes([0.075, 0.17, 0.21, 0.74])
    axc = fig.add_axes([0.43, 0.17, 0.21, 0.74])
    axd = [fig.add_axes([0.775, 0.57, 0.21, 0.34]), fig.add_axes([0.775, 0.17, 0.21, 0.36])]
    panels_relations.panel_neutralisation(axb)
    panels_relations.panel_removal(axc)
    panels_relations.panel_path(axd)
    for ax, col in zip(axd, (SLATE, NAVY)):          # valence slate, conduction navy, as in S2 and S3
        for ln in ax.lines:
            if ln.get_color() == "black":
                ln.set_color(col)
        for c in ax.collections:
            fc = c.get_facecolor()
            if len(fc) and fc[0][0] < 0.5:
                c.set_facecolor(col)
            else:
                c.set_edgecolor(col)
        ax.yaxis.label.set_color(col)
    axd[0].lines[0].set_color(GREY); axd[1].lines[0].set_color(GREY)
    tidy(fig)
    axb.legend(handles=[Line2D([], [], ls="", marker="o", color=GREY, label="local"),
                        Line2D([], [], ls="", marker="o", color=NAVY, label="network")],
               loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, handletextpad=0.1, borderaxespad=0.2,
               columnspacing=0.8, handlelength=1.0)
    for ax, s, x, y in ((axb, "a", -0.3, 1.03), (axc, "b", -0.3, 1.03), (axd[0], "c", -0.36, 1.06)):
        si_style.letter(fig, *fig.transFigure.inverted().transform(ax.transAxes.transform((x, y))), s)
    return fig


# ---- S5: absorption ----
def s5():
    """Build Supplementary Fig. 5 from panels_absorption.draw(), recolored: near-edge absorption at 2 and 5 GPa."""
    fig = panels_absorption.draw()
    ax = fig.axes[0]
    ax.lines[0].set_color(SLATE); ax.lines[1].set_color(NAVY)
    for t in ax.texts:
        if t.get_text() == "5 GPa":
            t.set_color(NAVY)
        elif t.get_text() == "2 GPa":
            t.set_color(SLATE)
    tidy(fig)
    return fig


if __name__ == "__main__":
    for name, f in (("fig_S1_decay", s1), ("fig_S2_bands", s2), ("fig_S3_substitution", s3),
                    ("fig_S4_relations", s4), ("fig_S5_absorption", s5)):
        with si_style.use(rc=RC):
            save(f(), name)
        print(name)
