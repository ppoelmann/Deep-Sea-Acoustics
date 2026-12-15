"""Figure 5.2 (fig:ch5-unet): schematic of the U-Net of DeepExtractor.

Encoder column on the left (four blocks of two 3x3 convolutions, each followed by 2x2 max
pooling), the bottleneck at the bottom, decoder column on the right (transposed convolution up,
concatenation with the skip connection, two convolutions), skip connections dashed. Structure of
``UNET2D(in_channels=2, out_channels=2, features=[64, 128, 256, 512])`` in DeepExtractor
(deepextractor.models.architectures); drawing after Dooney et al. (2025), Fig. 2. No data.

Usage
    python figures/ch5/ch5_unet.py
Output: <ACOUSTICS_FIGURES>/ch5/ch5_unet.{png,pdf}
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from acoustics import style

ENCODER, DECODER, BOTTLENECK = "#156082", "#E97132", "0.6"
W, H = 1.9, 0.42                    # box size
XL, XR, XB = 1.0, 5.0, 3.0          # encoder, decoder, bottleneck column
Y = [4.0, 3.1, 2.2, 1.3]            # the four levels
YB = 0.4                            # bottleneck


def main():
    style.setup()
    fig, ax = plt.subplots(figsize=style.figsize("two_thirds", 0.92))

    def box(x, y, colour, text, white):
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.01,rounding_size=0.05",
                                    facecolor=colour, edgecolor="none"))
        ax.text(x, y, text, ha="center", va="center", fontsize=8, color="white" if white else "black")

    def arrow(p, q, ls="-", colour="0.2"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.9, ls=ls, color=colour,
                                     shrinkA=0, shrinkB=0))

    for y in Y:
        box(XL, y, ENCODER, "two convolutions", True)
        box(XR, y, DECODER, "two convolutions", False)
        arrow((XL + W / 2 + 0.05, y), (XR - W / 2 - 0.05, y), ls=(0, (3, 2)), colour="0.5")
    box(XB, YB, BOTTLENECK, "two convolutions", True)
    for a, b in zip(Y[:-1], Y[1:]):
        arrow((XL, a - H / 2), (XL, b + H / 2))
        arrow((XR, b + H / 2), (XR, a - H / 2))
        ax.text(XL - 0.12, (a + b) / 2, "÷2", ha="right", va="center", fontsize=8)
        ax.text(XR + 0.12, (a + b) / 2, "×2", ha="left", va="center", fontsize=8)
    ax.text(XL - 0.12, (Y[-1] - H / 2 + YB) / 2, "÷2", ha="right", va="center", fontsize=8)
    ax.text(XR + 0.12, (Y[-1] - H / 2 + YB) / 2, "×2", ha="left", va="center", fontsize=8)
    ax.plot([XL, XL], [Y[-1] - H / 2, YB], color="0.2", lw=0.9)
    arrow((XL, YB), (XB - W / 2, YB))
    ax.plot([XB + W / 2, XR], [YB, YB], color="0.2", lw=0.9)
    arrow((XR, YB), (XR, Y[-1] - H / 2))

    ax.text(XL, 4.95, "input\nmagnitude and phase\nof the recording", ha="center", va="center", fontsize=8,
            linespacing=1.2)
    arrow((XL, 4.55), (XL, Y[0] + H / 2))
    ax.text(XR, 4.95, "output\nmagnitude and phase\nof the noise", ha="center", va="center", fontsize=8,
            linespacing=1.2)
    arrow((XR, Y[0] + H / 2), (XR, 4.55))
    ax.set_xlim(-0.1, 6.1)
    ax.set_ylim(-0.75, 5.45)
    ax.axis("off")

    handles = [Patch(facecolor=ENCODER), Patch(facecolor=BOTTLENECK), Patch(facecolor=DECODER),
               Line2D([], [], color="0.2", ls="none", marker="$÷2$", markersize=10),
               Line2D([], [], color="0.2", ls="none", marker="$×2$", markersize=10),
               Line2D([], [], color="0.5", lw=0.9, ls=(0, (3, 2)))]
    ax.legend(handles, ["encoder", "bottleneck", "decoder", "halve the resolution", "double the resolution",
                        "skip connection"], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
              fontsize=7.5, handlelength=1.8, columnspacing=1.2)
    print("->", style.save(fig, "ch5/ch5_unet"))


if __name__ == "__main__":
    main()
