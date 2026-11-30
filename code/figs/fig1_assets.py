"""Vector assets for Fig. 1a: lever icons (pressure, strain, substitution).
Shaded with gradients and soft shadows; colours from fig_style."""
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, Polygon

from fig_style import INK, PRESSURE, STRAIN, SUBST, plt


def shade(c, t):
    """Mix colour c with white (t>0) or black (t<0)."""
    a = np.array(to_rgb(c))
    return tuple(a + (1 - a) * t) if t >= 0 else tuple(a * (1 + t))


def grad_poly(ax, xy, c0, c1, z=2, n=40, axis=1):
    """Polygon with a linear gradient along y (axis=1) or x (axis=0), clipped to its outline."""
    xy = np.asarray(xy)
    poly = Polygon(xy, closed=True, fc="none", ec="none", zorder=z); ax.add_patch(poly)
    lo, hi = xy.min(0), xy.max(0)
    g = np.linspace(0, 1, n)
    img = np.array([[np.array(to_rgb(c0)) * (1 - t) + np.array(to_rgb(c1)) * t] for t in g])
    if axis == 0:
        img = img.transpose(1, 0, 2)
    im = ax.imshow(img, extent=(lo[0], hi[0], lo[1], hi[1]), origin="lower", aspect="auto", zorder=z,
                   interpolation="bicubic")
    im.set_clip_path(poly)
    return poly


def shadow(ax, cx, cy, w, h, z=1):
    """Draw a soft shadow of width w and height h centered at (cx, cy) from three stacked translucent ellipses."""
    for k, a in enumerate((0.05, 0.05, 0.06)):
        s = 1 - 0.18 * k
        ax.add_patch(plt.matplotlib.patches.Ellipse((cx, cy), w * s, h * s, fc="black", ec="none", alpha=a, zorder=z))


def cube(ax, x, y, s, top, side, front, ec=INK, lw=0.5, z=3):
    """Draw a shaded cube with front-face corner (x, y) and edge s; top, side and front are the face colors."""
    d = 0.42 * s
    F = [(x, y), (x + s, y), (x + s, y + s), (x, y + s)]
    T = [(x, y + s), (x + s, y + s), (x + s + d, y + s + d * 0.7), (x + d, y + s + d * 0.7)]
    S = [(x + s, y), (x + s + d, y + d * 0.7), (x + s + d, y + s + d * 0.7), (x + s, y + s)]
    grad_poly(ax, F, shade(front, -0.05), shade(front, 0.25), z)
    grad_poly(ax, T, shade(top, 0.1), shade(top, 0.45), z)
    grad_poly(ax, S, shade(side, -0.2), shade(side, 0.05), z, axis=0)
    for P in (F, T, S):
        ax.add_patch(Polygon(P, closed=True, fc="none", ec=ec, lw=lw, zorder=z + 0.1))


def arrow(ax, p0, p1, c, lw=1.4, hl=3.2, hw=2.2, z=5):
    """Draw an arrow from p0 to p1 in color c; lw is the line width, hl and hw the head length and width."""
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=f"-|>,head_length={hl},head_width={hw}", color=c, lw=lw,
                                 zorder=z, shrinkA=0, shrinkB=0))


def pressure_icon(ax):
    """Crystal squeezed between two diamond anvils."""
    shadow(ax, 0.52, 0.1, 0.6, 0.06)
    cube(ax, 0.3, 0.32, 0.34, "#E8E2D9", "#CFC6BA", "#DDD5CA")
    for y0, sgn in ((0.805, 1), (0.32, -1)):        # anvils: truncated cones seen side-on
        base = 0.2 * sgn
        P = [(0.28, y0 + base), (0.76, y0 + base), (0.62, y0), (0.42, y0)] if sgn > 0 else \
            [(0.42, y0), (0.62, y0), (0.76, y0 + base), (0.28, y0 + base)]
        grad_poly(ax, P, shade(PRESSURE, 0.35), shade(PRESSURE, 0.7), 4, axis=0)
        ax.add_patch(Polygon(P, closed=True, fc="none", ec=shade(PRESSURE, -0.35), lw=0.6, zorder=4.1))
    arrow(ax, (0.52, 1.17), (0.52, 1.03), PRESSURE)
    arrow(ax, (0.52, -0.03), (0.52, 0.10), PRESSURE)
    ax.set_xlim(0, 1.05); ax.set_ylim(-0.05, 1.2); ax.set_aspect("equal"); ax.axis("off")


def strain_icon(ax):
    """Thin film on a substrate, compressed in plane."""
    shadow(ax, 0.5, 0.12, 0.9, 0.08)
    cube_like = [(0.08, 0.18), (0.86, 0.18), (0.98, 0.32), (0.2, 0.32)]
    grad_poly(ax, [(0.08, 0.05), (0.86, 0.05), (0.86, 0.18), (0.08, 0.18)], "#C9C2B7", "#E2DCD2", 3)
    grad_poly(ax, [(0.86, 0.05), (0.98, 0.19), (0.98, 0.32), (0.86, 0.18)], "#B5ADA1", "#CBC4B9", 3, axis=0)
    grad_poly(ax, cube_like, "#E6E0D7", "#F2EEE8", 3)
    film = [(0.11, 0.185), (0.87, 0.185), (0.87, 0.245), (0.11, 0.245)]
    grad_poly(ax, film, shade(STRAIN, 0.1), shade(STRAIN, 0.4), 4)
    grad_poly(ax, [(0.11, 0.245), (0.87, 0.245), (0.97, 0.365), (0.21, 0.365)], shade(STRAIN, 0.45), shade(STRAIN, 0.75), 4)
    grad_poly(ax, [(0.87, 0.185), (0.97, 0.305), (0.97, 0.365), (0.87, 0.245)], shade(STRAIN, -0.1), shade(STRAIN, 0.2), 4, axis=0)
    for P in ([(0.08, 0.05), (0.86, 0.05), (0.86, 0.18), (0.08, 0.18)], film):
        ax.add_patch(Polygon(P, closed=True, fc="none", ec=INK, lw=0.45, zorder=4.2))
    arrow(ax, (-0.14, 0.27), (0.08, 0.27), STRAIN)
    arrow(ax, (1.22, 0.30), (1.0, 0.30), STRAIN)
    ax.set_xlim(-0.16, 1.24); ax.set_ylim(-0.02, 0.55); ax.set_aspect("equal"); ax.axis("off")


def subst_icon(ax):
    """Octahedron whose centre is replaced by a larger cation."""
    shadow(ax, 0.5, 0.0, 0.6, 0.08)
    c = np.array([0.5, 0.5]); r = 0.42
    D = [c + [0, r], c + [r * 0.95, 0.05], c + [0.12, -r], c + [-r * 0.95, -0.05]]
    grad_poly(ax, [D[0], D[1], D[2]], "#D8D0C5", "#EEE9E2", 2, axis=0)
    grad_poly(ax, [D[0], D[2], D[3]], "#E6E0D7", "#F5F2ED", 2, axis=0)
    ax.add_patch(Polygon(D, closed=True, fc="none", ec=INK, lw=0.5, zorder=2.2))
    ax.plot([D[0][0], D[2][0]], [D[0][1], D[2][1]], color=INK, lw=0.4, zorder=2.2)
    for p in D:
        ax.add_patch(Circle(p, 0.055, fc="#E6E6E6", ec=INK, lw=0.4, zorder=3))
    ax.add_patch(Circle(c + [0.02, 0], 0.15, fc=SUBST, ec=shade(SUBST, -0.4), lw=0.5, zorder=4))
    ax.add_patch(Circle(c + [-0.03, 0.05], 0.05, fc=shade(SUBST, 0.6), ec="none", zorder=4.1))
    ax.add_patch(Circle(c + [0.02, 0], 0.09, fc="none", ec="#8C8C8C", lw=0.6, ls=(0, (1.5, 1)), zorder=4.2))
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.08, 1.0); ax.set_aspect("equal"); ax.axis("off")
