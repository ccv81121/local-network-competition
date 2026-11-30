"""Fig. 3: La3Ni2O7, one shared O1 bridge, two levers, two properties.
a, measured and calculated Ni-O1-Ni angle under pressure (Gainza 2026 Table S10; PBE 0/4/8 GPa) with the transitions.
b, bilayers at 0 GPa, 8 GPa and in the film with the interlayer d_z2 pair densities (gamma state left, partner right).
c, drive plane: E_gamma over in-plane compression and c-axis strain, t_perp contours, pressure and film paths.
d, affine and relaxation parts of the E_gamma and t_perp changes.  e, relaxation straightening against relaxation t_perp.
Panels a-e are drawn inline below, each under its banner comment; code/la3ni2o7_grid.py supplies only constants,
bilayer() and interpolate().
Numbers: constants of code/la3ni2o7_grid.py (comments there name the files of data/la3ni2o7); measured angles typed
above (Gainza 2026, Table S10). Writes fig3 (pdf, png)."""
import matplotlib.colors as mcol
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Arc, Polygon
from scipy.spatial import ConvexHull

from fig_style import BOND, BRIDGE, INK, LETTER_PT, LIGAND, MM, OUT, PRESSURE, STRAIN, plt, save
import la3ni2o7_grid as F
from common import DATA

NAVY = "#14507E"
COL = {"0 GPa": "#7C8796", "Pressure": PRESSURE, "Film": STRAIN}
TINT = {"0 GPa": "#DCE0E6", "Pressure": "#BFE0D8", "Film": "#DDD3EA"}
H = 132
plt.rcParams["axes.facecolor"] = "none"
fig = plt.figure(figsize=(180 * MM, H * MM))
ax_ = lambda x, y, w, h: fig.add_axes([x / 180, y / H, w / 180, h / H])
minus = lambda v: f"{v:g}".replace("-", "−")
MINUS = plt.FuncFormatter(lambda v, _: minus(v))
HALO = [pe.withStroke(linewidth=2.4, foreground="white")]


def letter(x, y, s):
    """Place the bold panel letter s with its top-left corner at (x, y) mm from the lower left of the figure."""
    fig.text(x / 180, y / H, s, fontsize=LETTER_PT, fontweight="bold", ha="left", va="top")


Y1, H1 = 74.0, 52.0
Y2, H2 = 11.0, 44.0

# ================= a: measured anchor =================
axa = ax_(15, Y1, 50, H1)
pc, ac = np.array([0, 4, 8.0]), np.array([165.0, 167.3, 170.4])           # PBE, relaxation_vs_experiment.md
pe = np.array([0.08, 1.63, 2.52, 3.46, 4.54, 5.12, 6.10, 6.56])     # Gainza 2026, Table S10 (Amam)
ae = np.array([167.6, 170.6, 175.0, 177.2, 175.6, 175.3, 178.1, 175.0])
se = np.array([1.0, 1.0, 1.0, 0.9, 1.0, 1.0, 1.1, 1.2])   # Gainza 2026, Table S10
axa.axhline(180, color=INK, lw=0.6, ls=(0, (1.5, 2)), zorder=0)
axa.text(0.2, 180.3, "straight", fontsize=7, color=INK, va="bottom")
axa.axvline(7.21, color=INK, lw=0.7, ls=(0, (3, 2)), zorder=1)
axa.text(7.45, 151.0, "measured transition", fontsize=7, ha="left", va="bottom", color=INK, rotation=90)
axa.axvline(9.8, color=NAVY, lw=0.7, ls=(0, (3, 2)), zorder=1)
axa.text(9.6, 151.0, "calculated transition", fontsize=7, ha="right", va="bottom", color=NAVY, rotation=90)
# measured trend: weighted fit theta = 180 - (180 - theta0) exp(-P/P0) to Table S10 (theta0 167.6(9), P0 3.8(5) GPa)
from scipy.optimize import curve_fit
trend = lambda p, t0, p0: 180 - (180 - t0) * np.exp(-p / p0)
popt, pcov = curve_fit(trend, pe, ae, p0=[167, 2], sigma=se, absolute_sigma=True)
pp = np.linspace(0, 7.21, 120)
draws = np.random.default_rng(1).multivariate_normal(popt, pcov, 400)
band = np.array([trend(pp, *d) for d in draws])
axa.fill_between(pp, np.percentile(band, 16, 0), np.percentile(band, 84, 0), color="#DADDE2", lw=0, zorder=1)
axa.plot(pp, trend(pp, *popt), color=INK, lw=1.0, zorder=2)
# calculated, aligned with the measured angle at 0 GPa (offset 2.6 deg, Methods)
OFF = 167.6 - 165.0
axa.plot(pc, ac + OFF, color=NAVY, lw=1.5, zorder=3)
axa.plot(pc, ac + OFF, "D", ms=4.6, mfc=NAVY, mec="white", mew=0.6, zorder=4)
axa.errorbar(pe, ae, yerr=se, fmt="o", ms=5, mfc="white", mec=INK, mew=1.1, ecolor=INK, elinewidth=0.7, capsize=1.6,
             zorder=5)
axa.plot(7.21, 180.0, "o", ms=5, mfc=INK, mec="white", mew=0.6, zorder=6)
# key, bottom middle
kx0, kx1, kt = 1.75, 2.55, 2.8
axa.errorbar((kx0 + kx1) / 2, 157.6, yerr=0.7, fmt="o", ms=4.2, mfc="white", mec=INK, mew=1.0, ecolor=INK,
             elinewidth=0.6, capsize=1.2)
axa.add_patch(plt.Rectangle((kx0, 154.3), kx1 - kx0, 1.2, fc="#DADDE2", ec="none"))
axa.plot([kx0, kx1], [154.9, 154.9], color=INK, lw=1.0)
axa.plot([kx0, kx1], [152.2, 152.2], color=NAVY, lw=1.5); axa.plot((kx0 + kx1) / 2, 152.2, "D", ms=3.8, mfc=NAVY,
                                                                  mec="white", mew=0.5)
for y, t in ((157.6, "measured"), (154.9, "measured trend"), (152.2, "calculated (+2.6°)")):
    axa.text(kt, y, t, fontsize=7, va="center", color=INK)
# structure: two corner-sharing NiO6 along c sharing O1
from PIL import Image
_img = np.asarray(Image.open(OUT / "renders" / "corner_pair_plain.png").rotate(90, expand=True))
_ys, _xs = np.nonzero(_img[:, :, 3] > 8); _img = _img[_ys.min():_ys.max() + 1, _xs.min():_xs.max() + 1]
_ia = ax_(16.6, Y1 + 1.0, 13.0 * _img.shape[1] / _img.shape[0], 13.0); _ia.imshow(_img); _ia.axis("off")
axa.set(xlim=(-0.4, 10.4), ylim=(150, 182))
axa.set_xticks([0, 2, 4, 6, 8, 10]); axa.set_yticks([150, 160, 170, 180])
axa.set_xlabel("pressure (GPa)", labelpad=2)
axa.set_ylabel("Ni–O1–Ni angle (°)")

# ================= b: bilayers =================
axb = ax_(70, Y1 - 4, 88, H1 + 8)
axb.set_aspect("equal"); axb.axis("off")
orb = np.load(DATA["la327_orbital"]); uo, vo = orb["u"], orb["v"]
vmax = max(float(orb[k].max()) for k in orb.files if k.startswith("rho"))
left, right = (uo <= 0) & (uo >= -2.2), (uo >= 0) & (uo <= 2.2)
vin = np.abs(vo) <= 4.5
floor = 0.03 * vmax
cm_o = LinearSegmentedColormap.from_list("o", ["#FFFFFF", "#D7DCE3", "#97A0AD", "#4C5664"])
names = {"0 GPa": "0 GPa", "Pressure": "8 GPa", "Film": "film"}
for k, (name, key) in enumerate(F.STRUCTURES.items()):
    octs, angle = F.bilayer(DATA[key]); dx = 4.3 * k
    for half, part in ((left, "gamma"), (right, "partner")):
        rho = np.ma.masked_less(orb[f"rho_{F.ORBITAL_KEY[name]}_{part}"][np.ix_(half, vin)].T, floor)
        axb.imshow(rho, extent=(uo[half][0] + dx, uo[half][-1] + dx, vo[vin][0], vo[vin][-1]), origin="lower",
                   cmap=cm_o, norm=mcol.PowerNorm(0.45, floor, 0.7 * vmax), interpolation="bilinear", zorder=0,
                   rasterized=True)
    for o in octs:
        pts = np.array([o["O1"], o["O2"]] + o["Op"]) + [dx, 0]
        axb.add_patch(Polygon(pts[ConvexHull(pts).vertices], closed=True, fc="none", ec=COL[name], lw=0.9, zorder=1))
        ni, o2 = o["Ni"] + [dx, 0], o["O2"] + [dx, 0]
        axb.plot(*zip(ni, o2), color=BOND, lw=1.8, solid_capstyle="round", zorder=3)
        axb.plot(*zip(ni, o["O1"] + [dx, 0]), color=BRIDGE, lw=1.6, solid_capstyle="round", zorder=3)
        for p in o["Op"]:
            axb.plot(*(p + [dx, 0]), "o", ms=3.0, mfc="white", mec="#4C5664", mew=0.5, zorder=4)
        axb.plot(*o2, "o", ms=4.2, mfc="white", mec="#4C5664", mew=0.6, zorder=4)
        axb.plot(*ni, "o", ms=5.5, mfc=COL[name], mec="white", mew=0.6, zorder=5)
        if o["O2"][1] > 0:
            axb.text(o2[0] + 0.35, (ni[1] + o2[1]) / 2, f"{o['d_ni_o2']:.2f} Å", fontsize=7, color=BOND, ha="left", path_effects=HALO, zorder=7,
                     va="center")
    o1 = octs[0]["O1"] + [dx, 0]
    axb.plot(*o1, "o", ms=5.2, mfc=LIGAND, mec="white", mew=0.6, zorder=6)
    v = octs[1]["Ni"] - octs[0]["O1"]; th = np.degrees(np.arctan2(v[1], v[0]))
    axb.add_patch(Arc(o1, 1.3, 1.3, theta1=th, theta2=th + angle, color=BRIDGE, lw=0.8, zorder=4))
    axb.text(o1[0] - 0.8, o1[1], f"{angle:.0f}°", fontsize=7.5, color=BRIDGE, va="center", ha="right")
    axb.text(dx, -4.75, names[name], fontsize=8, ha="center", va="top", color=COL[name], fontweight="bold")
axb.text(-2.6, 4.35, r"$\gamma$ state", fontsize=7, ha="left", va="bottom", color=INK)
axb.text(2.6, 4.35, "partner", fontsize=7, ha="right", va="bottom", color=INK)
axb.set_xlim(-3.0, 11.5); axb.set_ylim(-5.4, 4.9)


# key for b, in the column right of the bilayers
kb = ax_(158, Y1 + 8, 21, 34); kb.set(xlim=(0, 1), ylim=(0, 1)); kb.axis("off")
items = [("dot", LIGAND, "O1, shared"), ("line", BRIDGE, "Ni–O1–Ni"), ("line", BOND, "Ni–O2"),
         ("blob", "#5F6A79", "$d_{z^2}$ pair")]
for i, (kind_, col_, lab) in enumerate(items):
    y = 0.9 - 0.25 * i
    if kind_ == "dot":
        kb.plot(0.1, y, "o", ms=5.2, mfc=col_, mec="white", mew=0.6)
    elif kind_ == "line":
        kb.plot([0.0, 0.2], [y, y], color=col_, lw=1.8, solid_capstyle="round")
    else:
        kb.add_patch(plt.matplotlib.patches.Ellipse((0.1, y), 0.18, 0.09, fc=col_, ec="none", alpha=0.8))
    kb.text(0.28, y, lab, fontsize=7, va="center", color=INK)

# ================= c: drive plane =================
axc = ax_(13, Y2, 45, H2); cax = ax_(59.5, Y2, 1.6, H2)
a0, c0 = F.A_P[0], F.C_AXIS[1]
comp = lambda a: 100 * (1 - a / a0); cstr = lambda c: 100 * (c / c0 - 1)
x = np.linspace(0, 2.55, 300); z = np.linspace(-2.3, 2.6, 300); xx, zz = np.meshgrid(x, z, indexing="ij")
aa, cc = a0 * (1 - xx / 100), c0 * (1 + zz / 100)
r_map = F.interpolate(F.R_U4_MEV, aa, cc); t_map = 100 * (F.interpolate(F.T_PERP, aa, cc) / F.T_PERP_0 - 1)
cm_e = LinearSegmentedColormap.from_list("e", [(0, "#2F6E9C"), (0.42, "#A9CDE2"), (0.727, "#FFFFFF"),
                                               (1, "#C9BFB2")])
im = axc.imshow(r_map.T, origin="lower", extent=(x[0], x[-1], z[0], z[-1]), aspect="auto", cmap=cm_e,
                norm=mcol.Normalize(-400, 150), interpolation="bilinear")
axc.contour(xx, zz, r_map, levels=[-300, -200, -100], colors="white", linewidths=0.4, alpha=0.6, linestyles="solid")
r0 = axc.contour(xx, zz, r_map, levels=[0], colors=INK, linewidths=0.9)
ct = axc.contour(xx, zz, t_map, levels=[5, 10], colors=INK, linewidths=0.8, linestyles="--")
axc.clabel(ct, fmt=lambda v: f"$t_\\perp$ +{v:g}%", fontsize=6.5, inline_spacing=3, manual=[(1.45, 0.45), (2.05, -0.5)])
for name, state in (("Pressure", "P2"), ("Film", "film")):
    a_, c_ = F.END_LATTICE[state]
    axc.annotate("", xy=(comp(a_), cstr(c_)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.28", color=COL[name], lw=2.0,
                                 shrinkA=0, shrinkB=0))
axc.plot(0, 0, "o", ms=4.5, mfc="white", mec=INK, mew=0.8, zorder=5)
axc.text(1.4, -1.18, "pressure", fontsize=7.5, color=COL["Pressure"], rotation=-33, ha="center", va="bottom",
         fontweight="bold")
axc.text(0.82, 0.86, "film", fontsize=7.5, color=COL["Film"], rotation=17, ha="center", va="bottom", fontweight="bold")
seg = max(r0.allsegs[0], key=len); i = int(np.argmin(abs(seg[:, 0] - 2.05)))
axc.text(seg[i, 0], seg[i, 1] + 0.1, r"$E_\gamma$ = 0", fontsize=7, ha="center", va="bottom", rotation=-22)
axc.text(0.06, 2.35, r"$\gamma$ below $E_\mathrm{F}$", fontsize=7, va="center", color=INK)
axc.text(0.6, -2.12, r"$\gamma$ above $E_\mathrm{F}$", fontsize=7, va="center", color=INK)
axc.set(xlim=(x[0], x[-1]), ylim=(z[0], z[-1])); axc.set_xticks([0, 1, 2]); axc.set_yticks([-2, -1, 0, 1, 2])
axc.yaxis.set_major_formatter(MINUS)
axc.set_xlabel("in-plane compression (%)", labelpad=2); axc.set_ylabel("$c$-axis strain (%)", labelpad=1)
for s_ in ("top", "right"):
    axc.spines[s_].set_visible(True)
cb = fig.colorbar(im, cax=cax, ticks=[-400, -200, 0, 100], format=MINUS); cb.outline.set_linewidth(0.4)
cax.tick_params(length=1.5, labelsize=7, pad=1); cax.set_title(r"$E_\gamma$ (meV)", fontsize=7, pad=3)


# ================= d: affine and relaxation =================
def waterfall(ax, data, ylim, yticks, fmt, title):
    """Draw for pressure and film the affine step (dark), the stacked relaxation (light) and the dashed total, with the
    total as text formatted by fmt and the panel title."""
    ax.set_ylim(*ylim); span = ylim[1] - ylim[0]
    for i, (name, d) in enumerate(data.items()):
        x0 = i * 1.25; a, n = d["affine"], d["relaxation"]
        ax.bar(x0, a, 0.42, color=COL[name], lw=0)
        ax.bar(x0 + 0.5, n, 0.42, bottom=a, color=TINT[name], lw=0)
        ax.plot([x0 + 0.21, x0 + 0.29], [a, a], color=INK, lw=0.5)
        tot = a + n; up = tot > 0
        ax.plot([x0 - 0.21, x0 + 0.71], [tot] * 2, color=INK, lw=0.8, ls=(0, (2, 1)))
        ax.text(x0 + 0.25, tot + (0.035 if up else -0.035) * span, fmt(tot), ha="center", va="bottom" if up else "top",
                fontsize=7)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks([0.25, 1.5], ["pressure", "film"]); ax.tick_params(axis="x", length=0)
    for t_, n_ in zip(ax.get_xticklabels(), data):
        t_.set_color(COL[n_])
    ax.set_xlim(-0.35, 2.05); ax.set_yticks(yticks); ax.yaxis.set_major_formatter(MINUS)
    ax.set_title(title, fontsize=7.5, pad=3)


axd1, axd2 = ax_(84, Y2, 25, H2), ax_(121, Y2, 23, H2)
waterfall(axd1, F.GAMMA_SHIFT_MEV, (-385, 85), [-300, -150, 0], lambda v: ("+" if v > 0 else "") + minus(round(v)) + " meV",
          "Ni–O2 → $E_\\gamma$")
axd1.set_ylabel(r"$\Delta E_\gamma$ (meV)", labelpad=1)
waterfall(axd2, F.T_PERP_CHANGE_PCT, (-6, 14), [-5, 0, 5, 10], lambda v: f"+{v:.1f}%".replace("+11.0%", "+11%"),
          "Ni–O1–Ni → $t_\\perp$")
axd2.set_ylabel(r"$\Delta t_\perp$ (%)", labelpad=1)
axd2.bar(0, 0, color="#7C8796", label="affine"); axd2.bar(0, 0, color="#DCE0E6", label="relaxation")
axd2.plot([], [], color=INK, lw=0.8, ls=(0, (2, 1)), label="total")
axd2.legend(loc="lower left", frameon=False, fontsize=7, handlelength=1.1, handletextpad=0.4, borderaxespad=0.1,
            labelspacing=0.25)

# ================= e: relaxation straightening =================
axe = ax_(156, Y2, 22, H2)
xs_ = np.array([v[0] for v in F.STRAIGHTENING.values()]); ys_ = np.array([v[1] for v in F.STRAIGHTENING.values()])
sl, ic = np.polyfit(xs_, ys_, 1); r = np.corrcoef(xs_, ys_)[0, 1]
xl = np.linspace(-1, 8.6, 50); axe.plot(xl, sl * xl + ic, color=NAVY, lw=1.1, zorder=2)
for name, (x_, y_) in F.STRAIGHTENING.items():
    if name == "film":
        axe.plot(x_, y_, "o", ms=8, mfc="none", mec=COL["Film"], mew=1.4, zorder=5)
    else:
        axe.plot(x_, y_, "o", ms=4, mfc="white", mec="#5B6778", mew=0.8, zorder=4)
axe.plot(*F.STRAIGHTENING_PRESSURE, "o", ms=5.5, mfc=COL["Pressure"], mec="white", mew=0.5, zorder=6)
axe.axhline(0, color="#B8BEC6", lw=0.5, ls=(0, (1, 1.5)))
axe.text(-0.6, 12.8, f"$r$ = {r:.2f}", fontsize=7.5, color=NAVY, va="center")
axe.set(xlim=(-1, 8.6), ylim=(-4, 14)); axe.set_yticks([0, 5, 10]); axe.set_xticks([0, 4, 8])
axe.yaxis.set_major_formatter(MINUS); axe.xaxis.set_major_formatter(MINUS)
axe.set_xlabel("straightening (°)", labelpad=2); axe.set_ylabel(r"relaxation $\Delta t_\perp$ (%)", labelpad=1)

letter(1, H - 1, "a"); letter(68, H - 1, "b"); letter(1, Y2 + H2 + 8, "c"); letter(71, Y2 + H2 + 8, "d")
letter(147, Y2 + H2 + 8, "e")
save(fig, "fig3")
