"""Fig. 1: a, framework with the three levers and the two zoomed competitions (fig1_framework); b, known descriptions as
limits of the theory (fig1_strip); c, enrichment ceiling and d, property share against energy share (fig1_data).
180 mm wide; writes fig1 (pdf, png) to the figure folder.
The structure renders it reads come from
renders/ (see scenes.py). Run with make_figures.py Fig1 or as a script."""
import fig1_framework
import fig1_strip
from fig1_data import draw_c, draw_d, mm_axes
from fig_style import LETTER_PT, MM, plt, save

H = 128
fig = plt.figure(figsize=(180 * MM, H * MM))


def letter(x, y, s):
    """Place the bold panel letter s with its top-left corner at (x, y) mm from the lower left of the figure."""
    fig.text(x / 180, y / H, s, fontsize=LETTER_PT, fontweight="bold", ha="left", va="top")


fig1_framework.draw(fig, 3, 66, 119, 61)
fig1_strip.draw_vertical(fig, 126, 66, 53, 61)
draw_c(fig, mm_axes(fig, 15, 9, 70, 47))
draw_d(fig, mm_axes(fig, 106, 9, 70, 47))
letter(0.5, H - 0.5, "a"); letter(123, H - 0.5, "b"); letter(0.5, 61, "c"); letter(92, 61, "d")
save(fig, "fig1")
