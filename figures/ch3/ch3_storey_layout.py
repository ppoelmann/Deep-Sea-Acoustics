"""Figure 3.13 (fig:ch3-storey): layout of one acoustic storey, top view and perspective view.

Measured hydrophone positions of storey 6 of IL07 (LCM 1288, :data:`acoustics.data.HYDROPHONE_POSITIONS`);
x, y horizontal and z vertical in m relative to the storey. Left: top view with the three arms and the
upper hydrophones. Right: perspective view of the line, the arms and the three vertical pairs.

Input: none (positions in :mod:`acoustics.data`).

Usage: python figures/ch3/ch3_storey_layout.py
"""
import matplotlib.pyplot as plt
import numpy as np

from acoustics import data, style

LCM = 1288


def main():
    for lcm in (1593, 1254, 1288, 1320, 1598):
        h = np.array(data.HYDROPHONE_POSITIONS[lcm])
        dz = [h[i + 1, 2] - h[i, 2] for i in (0, 2, 4)]
        d3 = [np.linalg.norm(h[i + 1] - h[i]) for i in (0, 2, 4)]
        angle = np.degrees(np.arctan2(h[[1, 3, 5], 1], h[[1, 3, 5], 0]))
        radius = np.hypot(h[[1, 3, 5], 0], h[[1, 3, 5], 1])
        print(f"storey {data.STOREYS[lcm]}: vertical spacing {np.round(dz, 3)} m, 3D {np.round(d3, 3)} m, "
              f"arm angles {np.round(angle, 1)} deg, radius {np.round(radius, 3)} m")

    h = np.array(data.HYDROPHONE_POSITIONS[LCM])
    style.setup()
    fig = plt.figure(figsize=style.figsize("full", 0.56))
    fig.get_layout_engine().set(h_pad=0.12)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.6])
    a1 = fig.add_subplot(gs[0])
    a2 = fig.add_subplot(gs[1], projection="3d")
    # top view
    a1.grid(True, color="0.88", lw=0.4)
    a1.set_axisbelow(True)
    for i in (0, 2, 4):
        a1.plot([0, h[i + 1, 0]], [0, h[i + 1, 1]], color=style.GREY, lw=1.0)
    a1.plot(h[[1, 3, 5], 0], h[[1, 3, 5], 1], ls="", marker="o", ms=6, color=style.DATA)
    a1.plot(0, 0, marker="o", ms=9, color=style.GREY)
    a1.set_aspect("equal")
    a1.set_xlim(-0.75, 0.75)
    a1.set_ylim(-0.75, 0.75)
    a1.set_xticks([-0.5, 0, 0.5])
    a1.set_yticks([-0.5, 0, 0.5])
    a1.set_xlabel("x [m]")
    a1.set_ylabel("y [m]")
    # perspective view: the line, the three arms and the three vertical pairs
    a2.plot([0, 0], [0, 0], [0.35, 1.8], color=style.GREY, lw=2.5)
    for i in (0, 2, 4):
        lo, hi = h[i], h[i + 1]
        for p in (lo, hi):
            a2.plot([0, p[0]], [0, p[1]], [p[2], p[2]], color=style.GREY, lw=1.0)
        a2.plot([lo[0], hi[0]], [lo[1], hi[1]], [lo[2], hi[2]], color=style.DATA, lw=0.8, ls=":")
        a2.plot([lo[0], hi[0]], [lo[1], hi[1]], [lo[2], hi[2]], ls="", marker="o", ms=6, color=style.DATA)
    a2.set_xlim(-0.6, 0.6)
    a2.set_ylim(-0.6, 0.6)
    a2.set_zlim(0.35, 1.8)
    a2.set_box_aspect((1.2, 1.2, 1.45), zoom=0.88)
    a2.view_init(elev=22, azim=-75)
    a2.set_xticks([-0.5, 0, 0.5])
    a2.set_yticks([-0.5, 0, 0.5])
    a2.set_zticks([0.5, 1.0, 1.5])
    a2.set_xlabel("x [m]", labelpad=-4)
    a2.set_ylabel("y [m]", labelpad=-4)
    a2.set_zlabel("z [m]", labelpad=4)
    a2.tick_params(pad=-3)
    a2.tick_params(axis="z", pad=3)
    a2.tick_params(axis="y", pad=1)
    for axis in (a2.xaxis, a2.yaxis, a2.zaxis):
        axis.pane.set_visible(False)
        axis._axinfo["grid"].update(color=(0.88, 0.88, 0.88, 1), linewidth=0.4)
    print("->", style.save(fig, "ch3/ch3_storey_layout"))


if __name__ == "__main__":
    main()
