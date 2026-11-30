"""Fig. 4: band edges carried by force-starved bending, and the leverage across structures.
a, response of the two margins to +-25% scaling of X-X hopping and X on-site terms (Wannier Hamiltonians).
b, local and network parts of the 5-GPa conduction margin of x = 0.75 in two Wannier bases (near cancellation),
   with the two competing conduction valleys (images from data/rendered).
c, four-state construction with the H^-1 f prediction.
d, geometric against property factor for all structures and levers; constant-leverage lines.
Panels a-d are drawn inline below, each under its banner comment.
Numbers (common.DATA keys): wannier_channel_response, spinel_wannier_soc, spinel_pressure_path, four_state_leverage,
field_sectors/energy_bound.json (key phase). Writes fig4 (pdf, png)."""
import json

import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch
from PIL import Image

from fig_style import BOND, BRIDGE, INK, LETTER_PT, MM, PRESSURE, SUBST, plt, save
from common import DATA, read_json

GREY = "#8A93A0"
H = 122
plt.rcParams["axes.facecolor"] = "none"
fig = plt.figure(figsize=(180 * MM, H * MM))
ax_ = lambda x, y, w, h: fig.add_axes([x / 180, y / H, w / 180, h / H])
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]


def four_state_property_factors():
    """Ratio of the four-state to the finite-difference property factor, for the two x = 0.75 steps."""
    prepare = read_json("leverage_prepare")
    three_channel = {**read_json("three_channel"), **read_json("three_channel_all")}
    out = {}
    for k in ("k12_t45", "k12_05"):
        r = three_channel[k]
        u_b, u_r = prepare[k]["ub_norm_A"], prepare[k]["uc_network_norm_A"]
        out[k] = ((r["meas_meV"]["b"] / u_b) / (r["meas_meV"]["n"] / u_r)) / ((r["pred_meV"]["b"] / u_b) /
                                                                            (r["pred_meV"]["n"] / u_r))
    return out


def letter(x, y, s):
    """Place the bold panel letter s with its top-left corner at (x, y) mm from the lower left of the figure."""
    fig.text(x / 180, y / H, s, fontsize=LETTER_PT, fontweight="bold", ha="left", va="top")


Y1, H1 = 69.0, 48.0
Y2, H2 = 11.0, 42.0

# ================= a: channels =================
axa = ax_(15, Y1, 50, H1)
w = pd.read_csv(DATA["wannier_endpoint_audit"])
w["V"], w["C"] = w.chi_V_gamma_favored * 1e3, w.chi_C_gamma_favored * 1e3
hop, ons = w[w.channel == "XX_network"], w[w.channel == "X_onsite"]
n_h, n_o = int(hop.opposite_sign.sum()), int(ons.opposite_sign.sum())
axa.axhline(0, color=INK, lw=0.5, zorder=1); axa.axvline(0, color=INK, lw=0.5, zorder=1)
axa.fill_between([-300, 0], 0, 300, color="#EEF3F8", lw=0, zorder=0)
axa.fill_between([0, 300], -300, 0, color="#EEF3F8", lw=0, zorder=0)
sp = lambda d: d.family.isin(["spinel", "pressure"])
for sel, mk, ms in ((sp, "o", 5.2), (lambda d: ~sp(d), "s", 4.8)):
    o, h = ons[sel(ons)], hop[sel(hop)]
    axa.plot(o.V, o.C, mk, ms=ms, mfc="white", mec=BOND, mew=1.2, ls="", zorder=5)
    axa.plot(h.V, h.C, mk, ms=ms, mfc=BRIDGE, mec="white", mew=0.5, ls="", zorder=4)
for setter in ("x", "y"):
    getattr(axa, f"set_{setter}scale")("symlog", linthresh=1)
    getattr(axa, f"set_{setter}lim")(-300, 300)
axa.set_xticks([-100, -10, 0, 10, 100], ["−100", "", "0", "", "100"])
axa.set_yticks([-100, -10, 0, 10, 100], ["−100", "−10", "0", "10", "100"])
axa.minorticks_off()
axa.set_xlabel(r"$\delta\Lambda_\mathrm{V}$ (meV)", labelpad=2); axa.set_ylabel(r"$\delta\Lambda_\mathrm{C}$ (meV)", labelpad=1)
axa.text(-250, 220, "opposite", fontsize=7, ha="left", va="top", color=INK)
axa.text(250, -220, "opposite", fontsize=7, ha="right", va="bottom", color=INK)
ka = ax_(68, Y1, 22, H1); ka.set(xlim=(0, 1), ylim=(0, 1)); ka.axis("off")
for i, (mk, fc, ec, lab) in enumerate((("o", BRIDGE, "white", "$X$–$X$ hopping"), ("o", "white", BOND, "$X$ on-site"),
                                       ("o", GREY, "white", "spinel"), ("s", GREY, "white", "perovskite"))):
    y = [0.93, 0.80, 0.60, 0.47][i]
    ka.plot(0.07, y, mk, ms=5, mfc=fc, mec=ec, mew=1.1 if fc == "white" else 0.5)
    ka.text(0.18, y, lab, fontsize=7, va="center", color=INK)
ka.text(0.0, 0.05, "opposite signs\n" + f"hopping {n_h}/{len(hop)}\n" + f"on-site {n_o}/{len(ons)}", fontsize=7,
        va="bottom", color=INK, linespacing=1.15)

# ================= b: the two valleys and the near cancellation =================
for k, (key, title, xx) in enumerate((("CB_Gamma", r"$\Gamma$ valley, Sc $d$", 92.0),
                                      ("CB_R", r"R valley, Sb $p$–Se $s$", 140.0))):
    a0 = np.asarray(Image.open(DATA["wavefunction_gamma" if key == "CB_Gamma" else "wavefunction_r"]).convert("RGBA")); ys_, xs_ = np.nonzero(a0[:, :, 3] > 8)
    a0 = a0[ys_.min():ys_.max() + 1, xs_.min():xs_.max() + 1]
    hh = 27.0; ww = hh * a0.shape[1] / a0.shape[0]
    ia = ax_(xx + (40 - ww) / 2, Y1 + 18.5, ww, hh); ia.imshow(a0, interpolation="lanczos"); ia.axis("off")
    fig.text((xx + 20) / 180, (Y1 + 18.5 + hh + 0.3) / H, title, fontsize=7, ha="center", va="bottom", color=INK)
ga = ax_(127, Y1 + 30, 18, 6); ga.set(xlim=(0, 1), ylim=(0, 1)); ga.axis("off")
ga.add_patch(FancyArrowPatch((0.05, 0.3), (0.95, 0.3), arrowstyle="<|-|>,head_length=2.4,head_width=1.7",
                             mutation_scale=1, color=INK, lw=0.9))
ga.text(0.5, 0.55, r"$\Lambda_\mathrm{C}$", fontsize=8, ha="center", va="bottom", color=INK)
axb = ax_(112, Y1 + 1, 46, 17)
for k, key, name in ((0, "wpart_projected", "projected"), (1, "wpart_mlwf", "max. localized")):
    v = read_json(key)["Lambda_C"]
    L, N, A, lam = v["local_L"] / 1e3, v["network_N"] / 1e3, v["A_link"] / 1e3, v["Lambda_meV"]
    y = 1.0 * k
    axb.barh(y, L, 0.55, color=BOND, lw=0); axb.barh(y, N, 0.55, color=BRIDGE, lw=0)
    axb.barh(y, A, 0.55, left=N, color="#C9CED6" if A >= 0 else "white", ec="#7C8796" if A < 0 else "none",
             hatch="////" if A < 0 else None, lw=0.0)
    axb.text(1.14, y, f"{lam:.1f} meV", fontsize=7.5, va="center", ha="left", color=INK, fontweight="bold")
    axb.text(-1.14, y, name, fontsize=7, va="center", ha="right", color=INK)
axb.axvline(0, color=INK, lw=0.6)
axb.text(-0.55, -0.62, "local", fontsize=7.5, color=BOND, ha="center", va="center")
axb.text(0.55, -0.62, "network", fontsize=7.5, color=BRIDGE, ha="center", va="center")
axb.set(xlim=(-1.15, 1.15), ylim=(1.45, -0.95)); axb.set_xticks([-1, 0, 1], ["−1", "0", "1"])
axb.set_yticks([]); axb.spines["left"].set_visible(False)
axb.set_xlabel(r"part of $\Lambda_\mathrm{C}$ at 5 GPa (eV)", labelpad=2)

# ================= c: four states =================
axc = ax_(15, Y2, 70, H2)
s = read_json("tight_summary"); four, stars = s["four_state_k6"], s["force_balance_stars_k6"]
names = ["state00", "state10", "state01", "state11"]
E = np.array([four["E_minus_E00_meV_per_cell"][n] for n in names]); Lc = np.array([four["Lambda_C_meV"][n] for n in names])
axc.axhline(0, color="#C9CED6", lw=0.6, zorder=0)
for a_, b_ in ((0, 1), (2, 3)):
    axc.annotate("", xy=(E[b_], Lc[b_]), xytext=(E[a_], Lc[a_]),
                 arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color=BRIDGE, lw=1.8,
                                 shrinkA=4, shrinkB=4 if b_ == 1 else 9))
for a_, b_ in ((0, 2), (1, 3)):
    axc.annotate("", xy=(E[b_], Lc[b_]), xytext=(E[a_], Lc[a_]),
                 arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.2", color=BOND, lw=1.1,
                                 shrinkA=4, shrinkB=4 if b_ == 2 else 9))
off = {"00": (6, -6, "left"), "10": (6, 4, "left"), "01": (-2, -9, "center"), "11": (-4, -11, "right")}
for i, n in enumerate(names):
    lab = n[-2:]
    axc.plot(E[i], Lc[i], "o", ms=5.5, mfc=BRIDGE if lab[0] == "1" else "#5B6778", mec="white", mew=0.6, zorder=5)
    dx, dy, ha = off[lab]
    axc.annotate(lab, (E[i], Lc[i]), xytext=(dx, dy), textcoords="offset points", fontsize=7, ha=ha, va="center",
                 color=INK)
ev = read_json("leverage_evaluation")["rows"]["k12_t45"]
xa, ya = stars["r_aff"]["E_minus_E00_meV"], ev["Lambda_raff_meV"]
xp, yp = stars["prediction_r_aff_plus_Hpf"]["E_minus_E00_meV"], ev["Lambda_raff_meV"] + ev["dLambda_total_pred_meV"]
axc.annotate("", xy=(xp, yp), xytext=(xa, ya), arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.2",
                                                               color=INK, lw=0.8, ls=(0, (2, 1.6)), shrinkA=4, shrinkB=7))
axc.plot(xa, ya, "*", ms=7, mfc="white", mec=INK, mew=0.7, zorder=4)
axc.plot(xp, yp, "*", ms=11, mfc="none", mec=INK, mew=0.9, zorder=6)
axc.text(xp, yp + 1.1, "predicted", fontsize=7, ha="center", va="bottom", color=INK)
axc.text(xa + 0.3, ya, "start", fontsize=7, ha="left", va="center", color=INK)
axc.text(-1.45, 3.4, "bending", fontsize=7.5, color=BRIDGE, ha="right", va="center", fontweight="bold")
axc.text(-3.6, 7.2, "complement", fontsize=7.5, color=BOND, ha="center", va="bottom")
axc.set(xlim=(-8.8, 1.3), ylim=(-3.0, 9.6)); axc.set_xticks([-8, -4, 0], ["−8", "−4", "0"]); axc.set_yticks([0, 4, 8])
axc.set_xlabel(r"$E-E_{00}$ (meV per cell)", labelpad=2); axc.set_ylabel(r"$\Lambda_\mathrm{C}$ (meV)", labelpad=1)

# ================= d: leverage plane =================
axd = ax_(108, Y2, 62, H2)
phase = {k: dict(r) for k, r in json.loads(DATA["energy_bound"].read_text(encoding="utf-8"))["phase"].items()}
# geometric and property factors as in the leverage relation (energy_bound.json), same values as Fig. 5
gx = np.logspace(-1.8, 0.2, 50)
axd.fill_between(gx, 1 / gx, 1e3, color="#EEF3F8", lw=0, zorder=0)
for odds in (0.1, 1.0, 10.0):
    axd.plot(gx, odds / gx, color="#7C8796", lw=0.8 if odds != 1 else 1.0, ls=(0, (3, 1.6)) if odds != 1 else "-",
             zorder=1)
for k, r in phase.items():
    col = SUBST if r["control"] == "substitution" else PRESSURE
    mk = "D" if r["control"] == "substitution" else ("o" if r["connectivity"] == "edge" else "s")
    same = r["property"] > 0
    axd.plot(r["geometric"], abs(r["property"]), mk, ms=5, mfc=col if same else "white", mec=col, mew=1.1, zorder=3)
for k, ratio in four_state_property_factors().items():
    axd.plot(phase[k]["geometric"], abs(phase[k]["property"] * ratio), "x", ms=4.5, color=INK, mew=0.8, zorder=4)
lab = {"k12_t45": ("$x$ = 0.75", 6, 8), "k08": ("$x$ = 0.5", 6, 0), "layered_na_sc_ino2": (r"Na(Sc,In)O$_2$", 6, 0),
       "ca2_sn_tio6_rs": (r"Ca$_2$SnTiO$_6$", -6, 0), "ca_sno3": (r"CaSnO$_3$", -6, 0), "ca_tio3": (r"CaTiO$_3$", -6, 0)}
for k, (t, dx, dy) in lab.items():
    axd.annotate(t, (phase[k]["geometric"], abs(phase[k]["property"])), xytext=(dx, dy), textcoords="offset points",
                 fontsize=7, ha="left" if dx > 0 else "right", va="center", color=INK, path_effects=HALO, zorder=6)
axd.set_xscale("log"); axd.set_yscale("log"); axd.set(xlim=(10 ** -1.8, 10 ** 0.2), ylim=(1e-3, 60))
axd.set_xticks([0.1, 1], ["0.1", "1"]); axd.set_yticks([1e-3, 1e-2, 1e-1, 1, 10], ["0.001", "0.01", "0.1", "1", "10"])
axd.minorticks_off()
axd.set_xlabel(r"geometric factor $|u_b|/|u_r|$", labelpad=2); axd.set_ylabel(r"property factor $|g_b/g_r|$", labelpad=1)

fig.canvas.draw()
xe = 10 ** 0.2
for odds in (10.0, 1.0, 0.1):
    axd.text(xe * 1.06, odds / xe, (r"$|\ell|$ = " if odds == 10 else "") + f"{odds:g}", fontsize=7, color="#5B6778",
             ha="left", va="center", clip_on=False)
kd = [("o", PRESSURE, PRESSURE, "compression, edge"), ("s", PRESSURE, PRESSURE, "compression, corner"),
      ("D", SUBST, SUBST, "substitution"), ("o", "white", "#5B6778", "opposite signs"), ("x", INK, INK, "four-state")]
for i, (mk, fc, ec, t) in enumerate(kd):
    yy = 0.045 / (2.15 ** i)
    if mk == "x":
        axd.plot(0.021, yy, mk, ms=4.5, color=INK, mew=0.8)
    else:
        axd.plot(0.021, yy, mk, ms=4.6, mfc=fc, mec=ec, mew=1.0)
    axd.text(0.026, yy, t, fontsize=7, va="center", color=INK)

letter(1, H - 1, "a"); letter(88, H - 1, "b"); letter(1, Y2 + H2 + 5.5, "c"); letter(94, Y2 + H2 + 5.5, "d")
save(fig, "fig4")
