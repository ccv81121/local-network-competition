"""Fig. 1b: older pictures recovered as limits of the field (six cells, flat line icons).
Limits verified in Supplementary Notes 1-3. fig1_compose.py calls draw_vertical (one column of six rows)."""
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon

from fig_style import BOND, BRIDGE, ENERGY, FORCE, INK, LIGAND, MM, NOTE_PT

LINE = "#5A5550"
CELLS = [("crystal chemistry", "polyhedral preference", r"$L = 0$"),
         ("lattice statics", "Kanzaki", "no filter, no probe"),
         ("framework mechanics", "Maxwell, rigid-unit modes", "rigid bonds, free bends"),
         ("soft mode", "Cochran", r"$g \parallel f$"),
         ("compressibility rule", "Angel", "longitudinal bridge"),
         ("tolerance factor", "Goldschmidt", "equal stiffness")]


def octa2d(ax, c, s, rot=0.0, fc="#EFEAE3", ec=LINE, lw=0.7, z=2):
    """Draw a square (octahedron in 2D) with half-diagonal s centered at c and rotated by rot degrees;
    return its vertices."""
    t = np.radians(rot)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    sq = (np.array([[1, 0], [0, 1], [-1, 0], [0, -1]]) * s) @ R.T + c
    ax.add_patch(Polygon(sq, closed=True, fc=fc, ec=ec, lw=lw, zorder=z))
    return sq


def icon(ax, i):
    """Draw the line icon of cell i of CELLS (0 crystal chemistry ... 5 tolerance factor) in ax."""
    if i == 0:      # one polyhedron, its preferred bond lengths
        sq = octa2d(ax, (0, 0), 0.8)
        for p in sq:
            ax.plot([0, p[0]], [0, p[1]], color=BOND, lw=1.0, zorder=3)
        ax.add_patch(Circle((0, 0), 0.16, fc="#8C8C8C", ec=INK, lw=0.4, zorder=4))
    elif i == 1:    # a point force spreading through springs
        ang = np.linspace(0, 2 * np.pi, 7)[:-1] + 0.3
        for a in ang:
            x = np.linspace(0.18, 0.85, 40); y = 0.07 * np.sin(np.linspace(0, 6 * np.pi, 40))
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            xy = np.c_[x, y] @ R.T
            ax.plot(xy[:, 0], xy[:, 1], color=LINE, lw=0.6)
            ax.add_patch(Circle(xy[-1], 0.07, fc="#E6E6E6", ec=LINE, lw=0.4))
        ax.add_patch(Circle((0, 0), 0.15, fc="#8C8C8C", ec=INK, lw=0.4, zorder=4))
        ax.add_patch(FancyArrowPatch((-1.05, 0.95), (-0.17, 0.17), arrowstyle="-|>,head_length=2.4,head_width=1.5",
                                     color=FORCE, lw=0.9, zorder=5))
    elif i == 2:    # hinged triangles: rigid bonds, free bends
        A = np.array([[-0.95, -0.45], [-0.1, -0.45], [-0.52, 0.35]])
        B = np.array([[-0.1, -0.45], [0.75, -0.2], [0.45, 0.6]])
        for T in (A, B):
            ax.add_patch(Polygon(T, closed=True, fc="#EFEAE3", ec=LINE, lw=0.8))
        ax.add_patch(Circle((-0.1, -0.45), 0.11, fc=LIGAND, ec=INK, lw=0.4, zorder=4))
        ax.add_patch(Arc((-0.1, -0.45), 0.7, 0.7, theta1=20, theta2=110, color=BRIDGE, lw=1.0, zorder=4))
        ax.plot([0.28, 0.95], [-0.82, -0.82], color=INK, lw=1.3)          # = the ceiling line of panel c
    elif i == 3:    # soft mode: lowest curvature, force along it
        x = np.linspace(-0.85, 0.85, 50)
        ax.plot(x, 0.9 * x ** 2 - 0.35, color=LINE, lw=0.9)
        ax.add_patch(Circle((0, -0.35), 0.09, fc="#8C8C8C", ec=INK, lw=0.4, zorder=4))
        ax.add_patch(FancyArrowPatch((-0.05, 0.45), (0.6, 0.45), arrowstyle="-|>,head_length=2.4,head_width=1.5",
                                     color=FORCE, lw=0.9))
        ax.add_patch(FancyArrowPatch((-0.05, 0.7), (0.6, 0.7), arrowstyle="-|>,head_length=2.4,head_width=1.5",
                                     color=BRIDGE, lw=0.9))
        ax.plot([0.28, 0.95], [-0.82, -0.82], color=ENERGY, lw=0.9, ls=(0, (3, 1.5)))   # = diagonal of panel d
    elif i == 4:    # tilted chain, longitudinal bridge
        for k, c in enumerate([(-0.55, 0.05), (0.55, 0.05)]):
            octa2d(ax, c, 0.5, rot=12 if k == 0 else -12)
        ax.add_patch(Circle((0, 0.05), 0.1, fc=LIGAND, ec=INK, lw=0.4, zorder=4))
        ax.add_patch(FancyArrowPatch((-1.0, -0.6), (-0.3, -0.6), arrowstyle="-|>,head_length=2.2,head_width=1.4",
                                     color=FORCE, lw=0.8))
        ax.add_patch(FancyArrowPatch((1.0, -0.6), (0.3, -0.6), arrowstyle="-|>,head_length=2.2,head_width=1.4",
                                     color=FORCE, lw=0.8))
    else:           # A cation in its cage; equal stiffness
        for c in [(-0.5, 0.5), (0.5, 0.5), (-0.5, -0.5), (0.5, -0.5)]:
            octa2d(ax, c, 0.36, rot=8)
        ax.add_patch(Circle((0, 0), 0.2, fc="#B9B2A8", ec=INK, lw=0.4, zorder=4))
        ax.plot([0.28, 0.95], [-1.02, -1.02], color=ENERGY, lw=0.9, ls=(0, (3, 1.5)))  # = equal-stiffness line
    ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.0); ax.set_aspect("equal"); ax.axis("off")


def draw_vertical(fig, x0, y0, w, h):
    """Six rows (mm box): icon on the left, name and limit condition on the right."""
    W, H = fig.get_size_inches() / MM
    bg = fig.add_axes([x0 / W, y0 / H, w / W, h / H]); bg.axis("off"); bg.set_xlim(0, w); bg.set_ylim(0, h)
    bg.add_patch(FancyBboxPatch((0.3, 0.3), w - 0.6, h - 0.6, boxstyle="round,pad=0,rounding_size=2.5",
                                fc="#F4F1EC", ec="none"))
    n = len(CELLS); rh = (h - 2.0) / n
    for i, (name, who, cond) in enumerate(CELLS):
        yc = y0 + h - 1.0 - (i + 0.5) * rh
        ia = fig.add_axes([(x0 + 1.5) / W, (yc - 0.43 * rh) / H, 13.0 / W, 0.86 * rh / H]); icon(ia, i)
        fig.text((x0 + 16.5) / W, (yc + 0.17 * rh) / H, name, fontsize=NOTE_PT, fontweight="bold", va="center",
                 color=INK)
        fig.text((x0 + 16.5) / W, (yc - 0.2 * rh) / H, cond, fontsize=NOTE_PT, va="center", color=BRIDGE,
                 style="italic")
        if i:
            yy = h - 1.0 - i * rh
            bg.plot([3, w - 3], [yy, yy], color="#DDD7CD", lw=0.5)
