"""Fig. 1a: a large rendered corner-sharing network; two magnified views of the same shared ligand show the
competition on the lattice (stretch vs bend, with their forces) and in the electrons (on-site d levels vs d-p-d
hopping through the ligand p orbital). Levers with names on the left; energy and property read-outs beside the zooms.
Reads renders/framework.png and renders/zoom_pair.png (made by scenes.py). fig1_compose.py calls draw()."""
import json

import matplotlib.patheffects as pe
import numpy as np
from matplotlib.patches import Circle, ConnectionPatch, FancyArrow, FancyArrowPatch, FancyBboxPatch, Polygon
from PIL import Image

from fig1_assets import pressure_icon, strain_icon, subst_icon
from fig_style import BOND, BRIDGE, FORCE, INK, MM, OUT, PRESSURE, STRAIN, SUBST, plt

R = OUT / "renders"
PH_POS, PH_NEG = "#F2CF3A", "#56B9D8"          # orbital phases (VESTA convention: yellow / cyan)


def arr(ax, p0, p1, c, lw=1.2, hl=3.0, hw=2.0, cs="arc3,rad=0", z=6, style="-|>"):
    """Add an arrow from p0 to p1 (data coordinates); hl and hw are head length and width, cs the connection style."""
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=f"{style},head_length={hl},head_width={hw}", mutation_scale=1,
                                 color=c, lw=lw, connectionstyle=cs, zorder=z, shrinkA=0, shrinkB=0))


def lobe(ax, c, ang, size, fc, z=4):
    """Draw one pinched p-type lobe (r = size cos^2 theta) at c, rotated by ang (rad) and filled with fc."""
    th = np.linspace(-np.pi / 2, np.pi / 2, 100); r = size * np.cos(th) ** 2
    ca, sa = np.cos(ang), np.sin(ang)
    x = r * np.cos(th); y = r * np.sin(th)
    xy = np.c_[c[0] + ca * x - sa * y, c[1] + sa * x + ca * y]
    ax.add_patch(Polygon(xy, closed=True, fc=fc, ec="#5E5A55", lw=0.5, alpha=0.92, zorder=z))


def p_orb(ax, c, size, z=4):
    """Draw a p orbital at c: a positive (yellow) and a negative (cyan) lobe."""
    lobe(ax, c, 0.0, size, PH_POS, z); lobe(ax, c, np.pi, size, PH_NEG, z)


def d_orb(ax, c, size, z=4):
    """e_g-like d orbital in the bond plane: four lobes, phases alternating."""
    for k in range(4):
        lobe(ax, c, k * np.pi / 2 + np.pi / 4 * 0, size, PH_POS if k % 2 == 0 else PH_NEG, z)


def gauge(ax, frac, label, value):
    """Draw a horizontal gauge in ax (mm units): the fraction frac of the bar in the bending color, the rest in the bond
    color, with the label on the left and the value text on the right."""
    bb = ax.get_position(); f = ax.figure
    W = bb.width * f.get_size_inches()[0] * 25.4; H = bb.height * f.get_size_inches()[1] * 25.4
    th = 2.6; y0 = 0.6
    track = FancyBboxPatch((0, y0), W, th, boxstyle=f"round,pad=0,rounding_size={th / 2}", fc="#EEEAE4", ec="none")
    ax.add_patch(track)
    for x0, w, c in ((0, frac * W, BRIDGE), (frac * W, (1 - frac) * W, BOND)):
        r = plt.Rectangle((x0, y0), w, th, fc=c, ec="none", zorder=2); ax.add_patch(r); r.set_clip_path(track)
    ax.add_patch(FancyBboxPatch((0, y0), W, th, boxstyle=f"round,pad=0,rounding_size={th / 2}", fc="none",
                                ec="#8F887E", lw=0.5, zorder=3))
    ax.text(0, y0 + th + 1.0, label, ha="left", va="bottom", fontsize=8, color=INK)
    ax.text(W, y0 + th + 1.0, value, ha="right", va="bottom", fontsize=8, color=BRIDGE, fontweight="bold")
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")


def zoom_lattice(ax):
    """Rendered pair of corner-sharing octahedra: faint start outline, solid after antiphase rotation."""
    circ = Circle((0, 0), 1.15, fc="white", ec="#6E6E6E", lw=0.8, zorder=0)
    ax.add_patch(circ)
    img = Image.open(R / "zoom_pair.png"); q = json.loads((R / "zoom_pair.json").read_text())
    a0 = np.asarray(img); ys_, xs_ = np.nonzero(a0[:, :, 3] > 8)
    l, r, t, b = xs_.min() - 6, xs_.max() + 6, ys_.min() - 6, ys_.max() + 6
    a_ = a0[t:b, l:r]; asp = (r - l) / (b - t)
    wv = 1.85; hv = wv / asp; yc = 0.18
    im = ax.imshow(a_, extent=(-wv / 2, wv / 2, yc - hv / 2, yc + hv / 2), zorder=1, interpolation="lanczos")
    im.set_clip_path(circ)
    T = lambda k: np.array([-wv / 2 + (q[k][0] * img.width - l) / (r - l) * wv,
                            yc - hv / 2 + (q[k][1] * img.height - (img.height - b)) / (b - t) * hv])
    sh, s0 = T("shared"), T("shared0")
    arr(ax, s0 + [0.0, 0.02], sh + [0, 0.06], BRIDGE, lw=0, hl=0.1, hw=0.1)
    arr(ax, sh + [-0.06, 0.1], sh + [-0.06, 0.38], BRIDGE, lw=2.0, hl=3.2, hw=2.4)
    arr(ax, sh + [0.09, 0.1], sh + [0.09, 0.22], FORCE, lw=0.5, hl=1.6, hw=1.1)
    ax.text(sh[0] - 0.06, sh[1] + 0.44, "bend", fontsize=7.5, color=BRIDGE, ha="center", va="bottom",
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    arr(ax, (-0.3, -0.56), (0.3, -0.56), BOND, lw=2.0, hl=3.0, hw=2.2, style="<|-|>")
    ax.text(0.0, -0.44, "stretch", fontsize=7.5, color=BOND, ha="center", va="bottom")
    arr(ax, (-0.3, -0.8), (0.34, -0.8), FORCE, lw=2.6, hl=3.4, hw=2.6)
    ax.text(0.4, -0.8, "$f$", fontsize=8.5, color=FORCE, ha="left", va="center")
    ax.set_xlim(-1.18, 1.18); ax.set_ylim(-1.18, 1.18); ax.set_aspect("equal"); ax.axis("off")


def zoom_electron(ax):
    """Draw the zoom on the electrons: two d orbitals coupled by hopping through the ligand p orbital,
    on-site levels below."""
    ax.add_patch(Circle((0, 0), 1.15, fc="white", ec="#6E6E6E", lw=0.8, zorder=0))
    y = 0.12
    for xx in (-0.66, 0.66):
        d_orb(ax, (xx, y), 0.3)
        ax.add_patch(Circle((xx, y), 0.06, fc="#7F7F7F", ec="none", zorder=6))
    p_orb(ax, (0, y), 0.3)
    ax.add_patch(Circle((0, y), 0.05, fc="#9C6F08", ec="none", zorder=6))
    arr(ax, (-0.62, y + 0.36), (0.62, y + 0.36), BRIDGE, lw=1.6, hl=2.4, hw=1.7, style="<|-|>", z=7,
        cs="arc3,rad=-0.35")
    ax.text(0, y + 0.66, "hopping", fontsize=7.5, color=BRIDGE, ha="center", va="bottom")
    for xx, yy in ((-0.66, -0.62), (0.66, -0.52)):
        ax.plot([xx - 0.2, xx + 0.2], [yy, yy], color=BOND, lw=2.4, solid_capstyle="round", zorder=5)
    ax.text(0, -0.62, "on-site", fontsize=7.5, color=BOND, ha="center", va="center")
    ax.text(0, y - 0.2, "$p$", fontsize=8, color="#6B4C05", ha="center", va="top")
    ax.text(-0.66, y - 0.34, "$d$", fontsize=8, color="#555", ha="center", va="top")
    ax.text(0.66, y - 0.34, "$d$", fontsize=8, color="#555", ha="center", va="top")
    ax.set_xlim(-1.18, 1.18); ax.set_ylim(-1.18, 1.18); ax.set_aspect("equal"); ax.axis("off")


def draw(fig, x0, y0, w, h):
    """Draw panel a in the box (x0, y0, w, h) mm: levers, rendered network, the two zoom circles joined to the shared
    ligand, and the gauges of the energy share (14%) and the property share (90%); return the network axes."""
    W, H = fig.get_size_inches() / MM
    box = lambda a, b, c, d: fig.add_axes([a / W, b / H, c / W, d / H])
    img = Image.open(R / "framework.png"); pts = json.loads((R / "framework.json").read_text())
    al = np.asarray(img)[:, :, 3]; ys_, xs_ = np.nonzero(al > 8); pad = 8
    l, r = max(xs_.min() - pad, 0), min(xs_.max() + pad, img.width)
    t, b_ = max(ys_.min() - pad, 0), min(ys_.max() + pad, img.height)
    crop = np.asarray(img)[t:b_, l:r]; ch, cw = crop.shape[:2]; asp = cw / ch
    P = {k: np.array([(v[0] * img.width - l) / ch, (v[1] * img.height - (img.height - b_)) / ch]) for k, v in pts.items()}

    lev_w, gap, cz, g_w = 16.0, 2.0, 27.0, 18.0
    zx = x0 + w - g_w - gap - cz
    nx0 = x0 + lev_w + 7.0
    nw = min(zx + 0.5 * cz - nx0, h * asp); nh = nw / asp
    ny0 = y0 + (h - nh) / 2
    axn = box(nx0, ny0, nw, nh)
    axn.imshow(crop, extent=(0, asp, 0, 1), interpolation="lanczos"); axn.set_xlim(0, asp); axn.set_ylim(0, 1)
    axn.axis("off")
    s = P["shared"]
    axn.add_patch(Circle(s, 0.06, fc="none", ec="#4A4A4A", lw=0.9, zorder=6))

    z1 = box(zx, y0 + h - cz, cz, cz); zoom_lattice(z1)
    z2 = box(zx, y0, cz, cz); zoom_electron(z2)
    for zax, tgt in ((z1, (-0.81, -0.81)), (z2, (-0.81, 0.81))):
        fig.add_artist(ConnectionPatch((s[0] + 0.04, s[1] + (0.04 if zax is z1 else -0.04)), tgt, "data", "data",
                                       axesA=axn, axesB=zax, color="#4A4A4A", lw=0.6, zorder=8))
    gx = x0 + w - g_w
    gauge(box(gx, y0 + h - cz / 2 - 3.5, g_w, 7), 0.143, r"$\Delta E$", "14%")
    gauge(box(gx, y0 + cz / 2 - 3.5, g_w, 7), 0.90, r"$\Delta P$", "90%")

    # levers with names
    lev = box(x0, y0, lev_w, h); lev.set_xlim(0, lev_w); lev.set_ylim(0, h); lev.axis("off")
    lev.add_patch(FancyBboxPatch((0.3, 0.3), lev_w - 0.6, h - 0.6, boxstyle="round,pad=0,rounding_size=2.5",
                                 fc="#F4F1EC", ec="none", zorder=0))
    for f, fy, name, col in ((pressure_icon, 0.83, "pressure", PRESSURE), (strain_icon, 0.51, "strain", STRAIN),
                             (subst_icon, 0.19, "substitution", SUBST)):
        f(box(x0 + 1.5, y0 + fy * h - 0.09 * h, lev_w - 3.0, 0.2 * h))
        lev.text(lev_w / 2, fy * h - 0.13 * h, name, fontsize=7.5, color=col, ha="center", va="center",
                 fontweight="bold")
    ga = box(x0 + lev_w + 0.3, y0 + h / 2 - 4, nx0 - x0 - lev_w + 1.0, 8)
    ga.set_xlim(0, 1); ga.set_ylim(0, 1); ga.axis("off")
    ga.add_patch(FancyArrow(0.05, 0.5, 0.9, 0, width=0.34, head_width=0.8, head_length=0.32,
                            length_includes_head=True, fc=FORCE, ec="none", alpha=0.22))
    ga.text(0.4, 0.5, "$f$", fontsize=8.5, color=FORCE, ha="center", va="center")
    return axn
