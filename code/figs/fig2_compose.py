"""Fig. 2: one framework, two sources.
a, measured and calculated tilt of CaTiO3 and CaSnO3, 0-10 GPa, with the equal-stiffness (tolerance-factor) line.
b, symmetry sectors of CaTiO3: force of compression, force of a one-site source, bond-preserving response.
c-e, Ti->Sn in CaTiO3, the layer through Sn: force, predicted bond-preserving response (H^-1 f), relaxed one,
with the TiO6 octahedra outlined.
Panels a, b and c-e are drawn inline below, each under its banner comment.
Numbers: data/tilt_pressure/tilt_vs_p.txt (calculated tilts), EXP_* below (measured CaSnO3, Zhao 2004),
data/field_sectors (dispersion/real_field.npz for c-e, closed_loop.json for b).
Imports layer_atoms from code/substitution_layer.py and writes fig2 (pdf, png)."""
import json
import re

import matplotlib.colors as mcol
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import FancyArrowPatch, Polygon

from fig_style import FORCE, INK, LETTER_PT, MM, ROOT, SUBST, plt, save
from substitution_layer import layer_atoms

# CaSnO3 single crystal, Zhao, Ross & Angel, Phys. Chem. Miner. 31, 299 (2004), Table 3; mean = (O1 + 2 O2)/3
EXP_P_GPA = np.array([0, 0.738, 1.50, 2.61, 3.94, 5.18, 5.98, 6.73])
EXP_ANGLE_O1 = np.array([147.04, 146.61, 146.49, 146.59, 146.50, 146.66, 146.58, 146.23])
EXP_ANGLE_O2 = np.array([147.87, 147.92, 147.67, 147.61, 147.43, 146.95, 147.06, 147.28])
EXP_SIGMA_O1 = np.array([.23, .22, .24, .21, .22, .19, .20, .18])
EXP_SIGMA_O2 = np.array([.13, .12, .13, .12, .12, .11, .10, .11])

CTO, CSO = "#14507E", "#8A96A8"            # CaTiO3 deep blue, CaSnO3 cool grey
CTO_T = "#DCEBF2"
H = 125
plt.rcParams["axes.facecolor"] = "none"
fig = plt.figure(figsize=(180 * MM, H * MM))
ax_ = lambda x, y, w, h: fig.add_axes([x / 180, y / H, w / 180, h / H])
sub = lambda s: s.replace("3", "$_3$")


def letter(x, y, s):
    """Place the bold panel letter s with its top-left corner at (x, y) mm from the lower left of the figure."""
    fig.text(x / 180, y / H, s, fontsize=LETTER_PT, fontweight="bold", ha="left", va="top")


SQ = 54.0                      # field squares
Y2 = 10.0                      # bottom row
Y1, H1 = 79.0, 42.0            # top row

# ============ a: tilt under pressure ============
txt = (ROOT / "data" / "tilt_pressure" / "tilt_vs_p.txt").read_text()
calc, cur = {}, None
for line in txt.splitlines():
    if line.strip() in ("CaTiO3", "CaSnO3"):
        cur = line.strip(); calc[cur] = []
    m = re.search(r"P=\s*(\d+) GPa.*mean ([\d.]+)", line)
    if m:
        calc[cur].append((float(m.group(1)), float(m.group(2))))
axa = ax_(16, Y1, 92, H1)
P = np.linspace(0, 10, 50)
axa.fill_between(P, -0.13 * P, -0.16 * P, color=CTO_T, lw=0, zorder=1)
r_eq = 0.108 * 0.191 / 0.201              # CaTiO3 with the tilt stiffness of CaSnO3 (equal-stiffness limit)
axa.plot(P, -r_eq * P, color=CTO, lw=1.0, ls=(0, (1.2, 1.5)), zorder=2)
ends = {}
for n, col in (("CaTiO3", CTO), ("CaSnO3", CSO)):
    p, a = np.array(calc[n]).T; k = p <= 10
    axa.plot(p[k], a[k] - a[0], color=col, lw=1.5, zorder=3)
    axa.plot(p[k], a[k] - a[0], "D", ms=4.6, mfc=col, mec="white", mew=0.6, zorder=4)
    ends[n] = (a[k] - a[0])[-1]
mean = (EXP_ANGLE_O1 + 2 * EXP_ANGLE_O2) / 3
sig = np.sqrt(EXP_SIGMA_O1 ** 2 + 4 * EXP_SIGMA_O2 ** 2) / 3
axa.errorbar(EXP_P_GPA, mean - mean[0], yerr=sig, fmt="o", ms=4.6, mfc="white", mec=CSO, mew=1.1, ecolor=CSO,
             elinewidth=0.7, capsize=1.5, zorder=5)
axa.text(10.25, ends["CaSnO3"] + 0.03, sub("CaSnO3"), fontsize=8, color="#5B6778", ha="left", va="bottom", fontweight="bold")
axa.text(10.25, ends["CaTiO3"], sub("CaTiO3"), fontsize=8, color=CTO, ha="left", va="center", fontweight="bold")
ky = [-1.13, -1.30, -1.47]; kx0, kx1, kt = 0.15, 1.05, 1.3
axa.plot((kx0 + kx1) / 2, ky[0], "o", ms=4.0, mfc="white", mec=INK, mew=1.0)
axa.add_patch(plt.Rectangle((kx0, ky[0] - 0.05), kx1 - kx0, 0.10, fc=CTO_T, ec="none", zorder=0))
axa.plot([kx0, kx1], [ky[1]] * 2, color=INK, lw=1.5)
axa.plot((kx0 + kx1) / 2, ky[1], "D", ms=3.8, mfc=INK, mec="white", mew=0.5)
axa.plot([kx0, kx1], [ky[2]] * 2, color=CTO, lw=1.0, ls=(0, (1.2, 1.5)))
for y, t in zip(ky, ("measured (points, range)", "calculated", r"CaTiO$_3$ at the stiffness of CaSnO$_3$")):
    axa.text(kt, y, t, fontsize=7.5, va="center", color=INK)
axa.set(xlim=(-0.5, 11.9), ylim=(-1.62, 0.2))
axa.set_xticks([0, 2, 4, 6, 8, 10]); axa.spines["bottom"].set_bounds(-0.3, 10)
axa.set_yticks([-1.5, -1.0, -0.5, 0])
axa.set_xlabel("pressure (GPa)", labelpad=2)
axa.set_ylabel(r"$\Delta$ mean $B$–O–$B$ angle (°)")

# ============ b: symmetry sectors ============
d = json.loads((ROOT / "data" / "field_sectors" / "closed_loop.json").read_text(encoding="utf-8"))["ca_tio3"]
bs = d["breathing_sectors"]; irr = ["Ag", "B1g", "B2g", "B3g"]
comp = np.array([d["compression_f2_by_irrep"][k] for k in irr]); comp = 100 * comp / comp.sum()
src = np.array([100 * bs[k]["f2_frac"] for k in irr])
resp = np.array([bs[k]["u2_net_frac"] * bs[k]["s_u"] for k in irr]); resp = 100 * resp / resp.sum()
axb = ax_(131, Y1, 47, H1)
x = np.arange(4); w = 0.25
axb.axvspan(0.5, 1.5, color="#E8F1F6", lw=0, zorder=0)
ser = [(comp, "#B9C1CC", "compressive force"), (src, "#36404D", "one-site force"), (resp, "#14507E", "response")]
for i, (v, col, _) in enumerate(ser):
    axb.bar(x + (i - 1) * (w + 0.02), v, width=w, color=col, ec="none", zorder=2)
axb.text(1 + w + 0.02, resp[1] + 1.5, f"{resp[1]:.0f}%", fontsize=8, color="#14507E", ha="center", va="bottom",
         fontweight="bold")
for i, (_, col, lab) in enumerate(ser):
    yy = 86 - 9 * i
    axb.add_patch(plt.Rectangle((1.6, yy - 2.6), 0.17, 5.2, fc=col, ec="none", zorder=3))
    axb.text(1.84, yy, lab, fontsize=7, color=INK, va="center", zorder=3)
axb.set_xticks(x, [r"A$_\mathrm{g}$", "B$_\\mathrm{1g}$\nrotation", r"B$_\mathrm{2g}$", r"B$_\mathrm{3g}$"])
axb.get_xticklabels()[1].set_color("#14507E")
axb.tick_params(axis="x", length=0)
axb.set(xlim=(-0.55, 3.55), ylim=(0, 105)); axb.set_yticks([0, 50, 100])
axb.set_ylabel("share (%)", labelpad=1)

# ============ c-e: the layer through Sn ============
Z = np.load(ROOT / "data" / "field_sectors" / "dispersion" / "real_field.npz")
WIN = 7.4
atoms, bonds = layer_atoms(WIN + 2.0)
pts = np.array([(r[0], r[2]) for _, _, r in atoms])
idx = np.array([j for j, _, _ in atoms]); kind = np.array([k for _, k, _ in atoms])
Opts = np.flatnonzero(kind == "O")
octs = []                                         # (centre index, ligand indices sorted by angle)
for i_, (p, k) in enumerate(zip(pts, kind)):
    if k == "O" or abs(p[0]) > WIN + 1.2 or abs(p[1]) > WIN + 1.2:
        continue
    dd = np.linalg.norm(pts[Opts] - p, axis=1); lig = Opts[(dd < 2.4) & (dd > 0.5)]
    if len(lig) < 3:
        continue
    lig = lig[np.argsort(np.arctan2(pts[lig, 1] - p[1], pts[lig, 0] - p[0]))]
    octs.append((i_, lig))


def frame(ax):
    """Set ax to the plotting window (+-WIN Angstrom) with equal aspect, no ticks and a thin frame."""
    ax.set(xlim=(-WIN, WIN), ylim=(-WIN, WIN)); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_visible(True); sp_.set_linewidth(0.5); sp_.set_color("#B8B2AA")


def atoms_on(ax):
    """Draw the layer atoms inside the window: Sn large in the substitution color, Ti and O as grey dots."""
    inside = (np.abs(pts[:, 0]) <= WIN - 0.1) & (np.abs(pts[:, 1]) <= WIN - 0.1)
    for p, k in zip(pts[inside], kind[inside]):
        if k == "Sn":
            ax.plot(*p, "o", ms=5.0, mfc=SUBST, mec="white", mew=0.8, zorder=7)
        elif k == "Ti":
            ax.plot(*p, "o", ms=2.6, mfc="#5B6169", mec="white", mew=0.4, zorder=6)
        else:
            ax.plot(*p, "o", ms=1.9, mfc="#5B6169", mec="white", mew=0.3, zorder=6)


def quiver(ax, key, col, scale, frac=0.08, only=None):
    """Draw the in-plane (x, z) vectors of field key as arrows of length scale*|v| (Angstrom per field unit); atoms with
    |v| below frac of the maximum are skipped, only restricts the arrows to a boolean mask."""
    v = Z[key][idx][:, [0, 2]]; mag = np.hypot(*v.T)
    keep = (mag > frac * mag.max()) & (np.abs(pts[:, 0]) <= WIN - 0.2) & (np.abs(pts[:, 1]) <= WIN - 0.2)
    if only is not None:
        keep &= only
    ax.quiver(pts[keep, 0], pts[keep, 1], v[keep, 0], v[keep, 1], angles="xy", scale_units="xy", scale=1.0 / scale,
              width=0.010, headwidth=3.6, headlength=3.8, headaxislength=3.4, color=col, zorder=8, pivot="tail",
              edgecolor="white", linewidth=0.4)


def lic(U, V, L=22, seed=3):
    """Line-integral convolution of white noise along the unit field (U, V) on a square grid (pixels)."""
    n = U.shape[0]; rng = np.random.default_rng(seed); noise = rng.random((n, n))
    sp = np.hypot(U, V) + 1e-12; u, v = U / sp, V / sp
    iy, ix = np.mgrid[0:n, 0:n].astype(float); acc = noise.copy(); cnt = np.ones_like(noise)
    for sgn in (1, -1):
        x, y = ix.copy(), iy.copy()
        for k in range(L):
            i, j = np.clip(np.rint(y).astype(int), 0, n - 1), np.clip(np.rint(x).astype(int), 0, n - 1)
            x += sgn * 0.7 * u[i, j]; y += sgn * 0.7 * v[i, j]
            ok = (x >= 0) & (x <= n - 1) & (y >= 0) & (y <= n - 1)
            i, j = np.clip(np.rint(y).astype(int), 0, n - 1), np.clip(np.rint(x).astype(int), 0, n - 1)
            w = np.where(ok, 1.0 - k / L, 0.0)                     # tapered kernel
            acc += w * noise[i, j]; cnt += w
    t = acc / cnt
    return (t - t.mean()) / (t.std() + 1e-12)


def cfield(ax, key, cmap, vmax, line_col=None, sigma=0.8, npix=420, gamma=0.8, tex=0.09, density=None):
    """Continuous field: kernel-averaged in-plane vector field; colour = magnitude (perceptual map),
    texture = line-integral convolution along the field (field direction), fading where the field is weak."""
    v = Z[key][idx][:, [0, 2]]; mag = np.hypot(*v.T)
    g = np.linspace(-WIN, WIN, npix); X, Y = np.meshgrid(g, g)
    w = np.exp(-((X[..., None] - pts[:, 0]) ** 2 + (Y[..., None] - pts[:, 1]) ** 2) / (2 * sigma ** 2))
    ws = w.sum(-1) + 1e-12
    M = (w * mag).sum(-1) / ws
    U, V = (w * v[:, 0]).sum(-1) / ws, (w * v[:, 1]).sum(-1) / ws
    norm = mcol.PowerNorm(gamma, 0, vmax)
    rgb = cmap(norm(M))[..., :3]
    s = np.clip(M / vmax, 0, 1) ** 0.6
    rgb = np.clip(rgb * (1.0 + tex * s * lic(U, V))[..., None], 0, 1)
    ax.imshow(rgb, extent=(-WIN, WIN, -WIN, WIN), origin="lower", interpolation="bilinear", zorder=0,
              rasterized=True)
    return plt.cm.ScalarMappable(norm=norm, cmap=cmap)


def outlines(ax):
    """Draw the octahedron outlines, the Sn octahedron in the substitution color."""
    for c, lig in octs:
        sn = kind[c] == "Sn"
        ax.add_patch(Polygon(pts[lig], closed=True, fc="none", ec=SUBST if sn else to_rgba("#3E4650", 0.55),
                             lw=1.1 if sn else 0.5, zorder=3, joinstyle="round"))


cm_f = LinearSegmentedColormap.from_list("f", ["#FFFFFF", "#EEF0F3", "#C9CED6", "#97A0AD", "#5F6A79", "#36404D"])
cm_u = LinearSegmentedColormap.from_list("u", ["#FFFFFF", "#E3F0F5", "#B3D7E5", "#6FAFCB", "#2F7FAA", "#14507E", "#0B2E4F"])
fmax = float(np.hypot(*Z["f"][idx][:, [0, 2]].T).max())
umax = float(max(np.hypot(*Z[k][idx][:, [0, 2]].T).max() for k in ("u_pred_b", "u_act_b")))

xs = [3.0, 63.0, 123.0]
axc, axd, axe = (ax_(x0, Y2, SQ, SQ) for x0 in xs)
# c: force field, arrows only on the Sn-octahedron oxygens
im_f = cfield(axc, "f", cm_f, fmax, sigma=0.7)
outlines(axc)
sn_lig = np.zeros(len(pts), bool)
for c, lig in octs:
    if kind[c] == "Sn":
        sn_lig[lig] = True
quiver(axc, "f", FORCE, 0.8, only=sn_lig)
atoms_on(axc); frame(axc)
# d, e: response field
for ax, key in ((axd, "u_pred_b"), (axe, "u_act_b")):
    im_u = cfield(ax, key, cm_u, umax)
    outlines(ax)
    quiver(ax, key, "#0B1F33", 48.0, frac=0.25, only=(kind == "O"))
    atoms_on(ax); frame(ax)
Dk = "u_diff"
Zd = dict(Z); Zd[Dk] = Z["u_act_b"] - Z["u_pred_b"]
vd = Zd[Dk][idx][:, [0, 2]]; md = np.hypot(*vd.T)
kd = (kind == "O") & (md > 0.35 * md.max()) & (np.abs(pts[:, 0]) <= WIN - 0.3) & (np.abs(pts[:, 1]) <= WIN - 0.3)
axe.quiver(pts[kd, 0], pts[kd, 1], vd[kd, 0], vd[kd, 1], angles="xy", scale_units="xy", scale=1.0 / 90.0,
           width=0.011, headwidth=3.6, headlength=3.8, headaxislength=3.4, color="#E0812F", zorder=9, pivot="tail",
           edgecolor="white", linewidth=0.4)
for ax, s in ((axc, "force"), (axd, "response predicted from the force"), (axe, "response after relaxation")):
    ax.text(0.04, 1.015, s, transform=ax.transAxes, fontsize=8, color=INK, ha="left", va="bottom")
axc.text(1, 1.015, r"Ti $\rightarrow$ Sn", transform=axc.transAxes, fontsize=8, color=SUBST, ha="right",
         va="bottom", fontweight="bold")
# arrow c -> d
ga = ax_(xs[0] + SQ + 0.6, Y2 + SQ / 2 - 2, xs[1] - xs[0] - SQ - 1.2, 4); ga.axis("off"); ga.set(xlim=(0, 1), ylim=(0, 1))
ga.add_patch(FancyArrowPatch((0.05, 0.5), (0.95, 0.5), arrowstyle="-|>,head_length=3,head_width=2.2",
                             mutation_scale=1, color="#8A8178", lw=1.2))


def key_arrow(x, y, length_mm, col, label):
    """Draw a key arrow of length length_mm at (x, y) mm with the text label to its right."""
    k = ax_(x, y, length_mm + 1, 2.4); k.axis("off"); k.set(xlim=(0, length_mm + 1), ylim=(0, 1))
    k.add_patch(FancyArrowPatch((0, 0.5), (length_mm, 0.5), arrowstyle="-|>,head_length=2.4,head_width=1.7",
                                mutation_scale=1, color=col, lw=1.2))
    fig.text((x + length_mm + 2) / 180, (y + 1.2) / H, label, fontsize=7.5, color=INK, va="center")


def cbar(im, x, y, w, label, ticks, fmt):
    """Add a horizontal colorbar of im at (x, y) mm of width w mm, with label on its left and ticks formatted by fmt."""
    cb = fig.colorbar(im, cax=ax_(x, y, w, 1.5), orientation="horizontal")
    cb.set_ticks(ticks); cb.set_ticklabels([fmt(t) for t in ticks]); cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=7, length=1.5, width=0.4, pad=1)
    fig.text((x - 1.5) / 180, (y + 0.75) / H, label, fontsize=7.5, ha="right", va="center")


mm_per_A = SQ / (2 * WIN)
key_arrow(xs[2] + 14, Y2 - 5.6, 0.01 * 90.0 * mm_per_A, "#E0812F", "change on relaxation (0.01 Å)")
cbar(im_f, xs[0] + 14, Y2 - 5.0, 24, r"|$f$| (eV Å$^{-1}$)", [0, 1, 2], lambda t: f"{t:.0f}")
key_arrow(xs[0] + 42, Y2 - 5.6, 1.0 * 0.8 * mm_per_A, FORCE, r"1 eV Å$^{-1}$")
cbar(im_u, xs[1] + 16, Y2 - 5.0, 50, r"|$u_b$| (Å)", [0, 0.01, 0.02, 0.03], lambda t: f"{t:.2f}")

letter(1, H - 1, "a"); letter(121, H - 1, "b")
for x0, s in zip(xs, "cde"):
    letter(x0 - 2, Y2 + SQ + 5.2, s)
save(fig, "fig2")
