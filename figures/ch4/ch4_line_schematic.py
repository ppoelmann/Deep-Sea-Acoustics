"""Figure 4.6 (fig:ch4-line-schematic): schematic of the instrumentation line with storeys 2, 3 and 6, storey 6 enlarged.

A schematic, not a data figure: it shows where the six distance classes of the coherence (Figure 4.7) lie.
Left: the line IL07 with its three acoustic storeys 2, 3 and 6 and the distances between them. Right: storey 6
(the example storey of the thesis) enlarged, with one pair of each within-storey class. Colours of the distance
classes as in Figure 4.7. Unlike the data figures it carries text labels with the distances.

Not to scale. Left panel: the heights along the line are schematic (break marks between the sea floor and
storey 2 and between storeys 3 and 6); the storey glyphs are not to scale. The non-acoustic storeys 1, 4 and 5
of the line are not drawn. Right panel: measured hydrophone positions of storey 6, orthographic view from the
direction of the storey figure of Chapter 3 (Figure 3.13, elevation 22 deg, azimuth -75 deg); lengths are
foreshortened, the labels give the true 3-D distances.

Geometry
  storey heights above the sea floor: 180, 195 and 305 m for storeys 2, 3 and 6 (Aguilar et al. 2011, NIM A626,
      128, Sec. 2.1), the same as the default storey positions of the AMADEUS software (aTools ``DefaultStoreyPos``:
      z = -2300, -2285, -2175 m). The literature is not consistent (nominal storey spacing 14.5 m in Aguilar 2011
      and Graf 2008; 80 m between the upper two clusters in Kiessling 2013); the drawing follows the 15 / 110 /
      125 m of the coherence classes (:data:`acoustics.directionality.PAIR_CLASSES`). The actual storey heights of
      a run (positioning system) are not used.
  between storeys: 15 m = storey 2 to 3, 110 m = storey 3 to 6, 125 m = storey 2 to 6.
  within a storey: :data:`acoustics.data.HYDROPHONE_POSITIONS` (measured positions, printed for storeys 2, 3, 6).
      Vertical = the two hydrophones of one arm; horizontal = two upper hydrophones on different arms; diagonal =
      upper hydrophone of one arm to the lower one of another arm. The labels 0.86, 0.9 and 1.2 m are the class
      names of Figure 4.7.

Input: none (positions in :mod:`acoustics.data`).

Usage: python figures/ch4/ch4_line_schematic.py
Output: <ACOUSTICS_FIGURES>/ch4/ch4_line_schematic.{png,pdf}
"""
import io

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, Rectangle

from acoustics import data, style

COLOUR = {"vert": "#08306b", "hor": "#2171b5", "diag": "#6baed6", "15": "#c2410c", "110": "#f0b98d", "125": "#e08a4f"}
HEIGHT_M = {2: 180.0, 3: 195.0, 6: 305.0}          # storey heights above the sea floor, Aguilar et al. 2011
Y = {"floor": 0.0, 2: 2.0, 3: 3.0, 6: 6.0, "buoy": 6.8}   # schematic heights in the drawing, not to scale
XL = (-3.0, 2.2)                                    # x range of the left panel
ELEV, AZIM = np.radians(22), np.radians(-75)        # view of Figure 3.13
VIEW = np.array([np.cos(ELEV) * np.cos(AZIM), np.cos(ELEV) * np.sin(AZIM), np.sin(ELEV)])   # towards the viewer


def print_geometry():
    print("between storeys (Aguilar 2011 heights):",
          {f"{a}-{b}": HEIGHT_M[b] - HEIGHT_M[a] for a, b in ((2, 3), (3, 6), (2, 6))})
    for lcm in (1593, 1254, 1288):
        h = np.array(data.HYDROPHONE_POSITIONS[lcm])
        v = [np.linalg.norm(h[i + 1] - h[i]) for i in (0, 2, 4)]
        hu = [np.linalg.norm(h[a] - h[b]) for a, b in ((1, 3), (3, 5), (1, 5))]
        dg = [np.linalg.norm(h[a] - h[b]) for a, b in ((1, 2), (1, 4), (3, 0), (3, 4), (5, 0), (5, 2))]
        print(f"storey {data.STOREYS[lcm]}: vertical {np.round(v, 3)}, horizontal (upper) {np.round(hu, 3)}, "
              f"diagonal {np.round(dg, 3)}, z lower {np.round(h[[0, 2, 4], 2], 3)}, z upper {np.round(h[[1, 3, 5], 2], 3)}")


def break_mark(ax, x, y, w=0.22, gap=0.09):
    """White gap with two slanted strokes."""
    ax.add_patch(Rectangle((x - w, y - gap / 2), 2 * w, gap, facecolor="white", edgecolor="none", zorder=4))
    for dy in (-gap / 2, gap / 2):
        ax.plot([x - w, x + w], [y + dy - 0.05, y + dy + 0.05], color=style.GREY, lw=0.8, zorder=5)


def storey_glyph(ax, y):
    """Small storey: frame on the line, arms at two heights, a hydrophone at each arm end (not to scale)."""
    ax.plot([0, 0], [y - 0.17, y + 0.17], color=style.GREY, lw=3.0, solid_capstyle="butt", zorder=3)
    for dy in (-0.12, 0.12):
        ax.plot([-0.32, 0.32], [y + dy, y + dy], color=style.GREY, lw=0.8, zorder=2)
        ax.plot([-0.32, 0.32], [y + dy, y + dy], ls="", marker="o", ms=3.2, color=style.DATA, zorder=4)


def dimension_line(ax, x, y0, y1, colour, text, lw=1.6, side="right"):
    """Vertical dimension line with end ticks and a label beside it."""
    ax.plot([x, x], [y0, y1], color=colour, lw=lw, solid_capstyle="butt", zorder=2)
    for y in (y0, y1):
        ax.plot([x - 0.1, x + 0.1], [y, y], color=colour, lw=lw, solid_capstyle="butt", zorder=2)
    dx = 0.14 if side == "right" else -0.14
    ax.text(x + dx, (y0 + y1) / 2, text, ha="left" if side == "right" else "right", va="center", fontsize=9)


def draw_line(al):
    """Left panel: the line with storeys 2, 3 and 6 and the distances between them."""
    al.add_patch(Rectangle((XL[0], -0.45), XL[1] - XL[0], 0.45, facecolor="0.92", edgecolor="none", zorder=0))
    al.plot(XL, [0, 0], color=style.GREY, lw=0.8)
    al.text(XL[1] - 0.05, -0.24, "sea floor", ha="right", va="center", fontsize=8)
    al.add_patch(Rectangle((-0.16, 0), 0.32, 0.16, facecolor=style.GREY, edgecolor="none", zorder=3))   # anchor
    al.plot([0, 0], [0.16, Y["buoy"] - 0.15], color=style.GREY, lw=1.2, zorder=1)
    al.add_patch(plt.Circle((0, Y["buoy"]), 0.15, facecolor="white", edgecolor=style.GREY, lw=1.0, zorder=3))
    al.text(0.3, Y["buoy"], "buoy", ha="left", va="center", fontsize=8)
    break_mark(al, 0, 1.0)      # between the sea floor and storey 2
    break_mark(al, 0, 4.5)      # between storeys 3 and 6
    for s in (2, 3, 6):
        storey_glyph(al, Y[s])
        al.text(0.5, Y[s], f"storey {s}", ha="left", va="center", fontsize=9, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))   # the zoom line passes behind the label
    for s, x0 in ((2, -2.15), (3, -1.65), (6, -2.15)):      # faint leaders from the storeys to the dimension lines
        al.plot([x0, -0.4], [Y[s], Y[s]], color="0.8", lw=0.5, ls=":", zorder=0)
    dimension_line(al, -1.6, Y[2], Y[3], COLOUR["15"], "15 m")
    dimension_line(al, -1.6, Y[3], Y[6], COLOUR["110"], "110 m")
    dimension_line(al, -2.1, Y[2], Y[6], COLOUR["125"], "125 m", side="left")
    dimension_line(al, -1.6, Y["floor"], Y[2] - 0.2, "0.6", "180 m", lw=0.8)
    al.set_xlim(*XL)
    al.set_ylim(-0.45, 7.1)
    al.axis("off")


def project(p):
    """Screen coordinates (u to the right, v up) of a point in the storey frame, orthographic."""
    u = -p[0] * np.sin(AZIM) + p[1] * np.cos(AZIM)
    v = -p[0] * np.cos(AZIM) * np.sin(ELEV) - p[1] * np.sin(AZIM) * np.sin(ELEV) + p[2] * np.cos(ELEV)
    return np.array([u, v])


def depth(p):
    """Horizontal distance towards the viewer; > 0: in front of the line axis."""
    return float(np.dot(p[:2], VIEW[:2]))


def draw_storey(ar):
    """Right panel: storey 6 in perspective with one pair of each within-storey class."""
    # order of the positions: A lower, D upper, B lower, E upper, C lower, F upper (D, E, F above A, B, C)
    A, D, B, E, C, F = np.array(data.HYDROPHONE_POSITIONS[1288])
    print(f"drawn pairs, storey 6: vertical A-D {np.linalg.norm(D - A):.3f} m, horizontal D-E "
          f"{np.linalg.norm(E - D):.3f} m, diagonal A-E {np.linalg.norm(E - A):.3f} m")
    pos = {"A": A, "B": B, "C": C, "D": D, "E": E, "F": F}
    uv = {k: project(p) for k, p in pos.items()}
    behind = tuple(k for k, p in pos.items() if depth(p) < 0)   # behind the central frame in this view (C, F)
    print("behind the frame in this view:", behind)
    for k, p in pos.items():
        ar.plot(*zip(project([0, 0, p[2]]), uv[k]), color=style.GREY, lw=1.0, zorder=1 if k in behind else 4)
    ar.plot(*zip(project([0, 0, 0.35]), project([0, 0, 1.85])), color=style.GREY, lw=4, solid_capstyle="round", zorder=3)
    ar.plot(*zip(uv["B"], uv["E"]), color="0.75", lw=0.8, ls=":", zorder=4)   # the two other vertical pairs
    ar.plot(*zip(uv["C"], uv["F"]), color="0.75", lw=0.8, ls=":", zorder=0)
    for a, b, c in (("A", "D", COLOUR["vert"]), ("D", "E", COLOUR["hor"]), ("A", "E", COLOUR["diag"])):
        ar.plot(*zip(uv[a], uv[b]), color=c, lw=2.0, zorder=5)
    for k in pos:
        ar.scatter(*uv[k], s=40, color=style.DATA, zorder=0.5 if k in behind else 6, edgecolor="white", linewidth=0.6)

    def along(a, b, t, offset, text):
        """Label along the segment a-b at fraction t, shifted perpendicular to it (positive = left of a->b)."""
        d = uv[b] - uv[a]
        n = np.array([-d[1], d[0]]) / np.hypot(*d)
        p = uv[a] + t * d + offset * n
        angle = np.degrees(np.arctan2(d[1], d[0]))
        if angle > 90:
            angle -= 180
        if angle < -90:
            angle += 180
        ar.text(*p, text, ha="center", va="center", fontsize=9, rotation=angle, rotation_mode="anchor")

    ar.text(uv["A"][0] + 0.1, (uv["A"][1] + uv["D"][1]) / 2, "0.86 m", ha="left", va="center", fontsize=9)
    along("D", "E", 0.3, 0.08, "0.9 m")    # below the line, inside the triangle
    along("A", "E", 0.3, -0.08, "1.2 m")
    ar.set_aspect("equal")
    ar.set_xlim(-0.6, 1.15)
    ar.set_ylim(0.2, 1.85)
    ar.axis("off")


def main():
    print_geometry()
    style.setup()
    fig = plt.figure(figsize=style.figsize("full", 0.62))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25])
    al = fig.add_subplot(gs[0])
    ar = fig.add_subplot(gs[1])
    draw_line(al)
    draw_storey(ar)
    # dashed frames around storey 6 on the line and around the enlarged storey, joined by zoom lines
    frame_left = (-0.45, Y[6] - 0.3, 0.45, Y[6] + 0.3)    # x0, y0, x1, y1 in data units of the left panel
    frame_right = (-0.58, 0.22, 1.13, 1.83)               # the same in data units of the right panel
    for ax, (x0, y0, x1, y1) in ((al, frame_left), (ar, frame_right)):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="0.55", lw=0.7, ls="--", zorder=1,
                               clip_on=False))
    for ya, yb in ((frame_left[3], frame_right[3]), (frame_left[1], frame_right[1])):
        fig.add_artist(ConnectionPatch((frame_left[2], ya), (frame_right[0], yb), coordsA="data", coordsB="data",
                                       axesA=al, axesB=ar, color="0.55", lw=0.6, ls="--", zorder=-1))
    # The constrained layout of this figure comes out slightly different when the first draw is the 300 dpi PNG;
    # the thesis PDF was drawn first. Lay out once for a PDF and freeze the positions before saving.
    fig.savefig(io.BytesIO(), format="pdf")
    fig.set_layout_engine("none")
    print("->", style.save(fig, "ch4/ch4_line_schematic"))


if __name__ == "__main__":
    main()
