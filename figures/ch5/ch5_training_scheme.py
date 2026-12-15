"""Figure 5.3 (fig:ch5-training): the steps that make one training example of DeepExtractor.

Noise (phase 1: simulated Gaussian noise; phase 2: recorded noise of all sea states) is whitened,
cut into pieces of 64 ms and receives simulated transients; the short-time Fourier transform of
the piece goes through the U-Net, whose noise estimate is compared with the transform of the same
piece without the transients (squared difference), and the optimiser adjusts the filters. Steps
as in ``acoustics/training.py`` and ``pipeline/train.py``. No data.

Usage
    python figures/ch5/ch5_training_scheme.py
Output: <ACOUSTICS_FIGURES>/ch5/ch5_training_scheme.{png,pdf}
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from acoustics import style

DATA_TINT, NETWORK, ACTION = "#e8eef6", "#156082", "white"
BOX_W, H = 1.6, 0.62                # default box size
W = 1.75                            # box width assumed by the arrows
YA, YB = 2.6, 0.75                  # upper and lower row
X = [1.05, 3.4, 5.65, 7.9, 10.15]   # columns


def main():
    style.setup()
    fig, ax = plt.subplots(figsize=style.figsize("full", 0.40))

    def box(x, y, text, colour=ACTION, white=False, w=BOX_W, h=H):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.08",
                                    facecolor=colour, edgecolor="0.35", lw=0.6))
        ax.text(x, y, text, ha="center", va="center", fontsize=7.2, color="white" if white else "black",
                linespacing=1.2)

    def arrow(p, q, ls="-", colour="0.2"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.9, ls=ls, color=colour,
                                     shrinkA=0, shrinkB=0, connectionstyle="arc3,rad=0.0"))

    def line(xs, ys, ls="-", colour="0.2"):
        ax.plot(xs, ys, color=colour, lw=0.9, ls=ls)

    # upper row: noise -> whitening -> segmentation -> transients
    box(X[0], YA + 0.47, "phase 1\nsimulated\nGaussian noise", DATA_TINT, h=0.8, w=2.0)
    box(X[0], YA - 0.47, "phase 2\nrecorded noise\nall sea states", DATA_TINT, h=0.8, w=2.0)
    box(X[1], YA, "whitening")
    box(X[2], YA, "segmentation")
    box(X[3], YA, "add simulated\ntransients")
    for dy in (0.47, -0.47):
        arrow((X[0] + 2.0 / 2, YA + dy), (X[1] - W / 2, YA + dy * 0.35))
    arrow((X[1] + W / 2, YA), (X[2] - W / 2, YA))
    arrow((X[2] + W / 2, YA), (X[3] - W / 2, YA))

    # lower row: transform, spectrogram, network, estimate, comparison
    box(X[0], YB, "short-time\nFourier transform", w=2.0)
    box(X[1], YB, "spectrogram\nmagnitude\nand phase", DATA_TINT, h=0.8)
    box(X[2], YB, "U-Net", NETWORK, white=True)
    box(X[3], YB, "noise estimate", DATA_TINT)
    box(X[4], YB, "squared\ndifference")
    ym = 1.55
    line([X[3], X[3], X[0]], [YA - H / 2, ym, ym])
    arrow((X[0], ym), (X[0], YB + H / 2))
    arrow((X[0] + 2.0 / 2, YB), (X[1] - W / 2, YB))
    arrow((X[1] + W / 2, YB), (X[2] - W / 2, YB))
    arrow((X[2] + W / 2, YB), (X[3] - W / 2, YB))
    arrow((X[3] + W / 2, YB), (X[4] - W / 2, YB))

    # target: the noise of the same piece without the transients
    box(X[4], YA, "target noise", DATA_TINT)
    yt, xs = YA + 0.75, (X[2] + X[3]) / 2
    dashed, grey = (0, (3, 2)), "0.45"
    line([xs, xs], [YA, yt], ls=dashed, colour=grey)
    line([xs, X[4]], [yt, yt], ls=dashed, colour=grey)
    arrow((X[4], yt), (X[4], YA + H / 2), ls=dashed, colour=grey)
    arrow((X[4], YA - H / 2), (X[4], YB + H / 2), ls=dashed, colour=grey)

    # feedback: the optimiser adjusts the filters
    line([X[4], X[4], X[2]], [YB - H / 2, YB - 0.6, YB - 0.6])
    arrow((X[2], YB - 0.6), (X[2], YB - H / 2))
    ax.text((X[2] + X[4]) / 2, YB - 0.7, "adjust the filters", ha="center", va="top", fontsize=7.5, style="italic")

    # legend: action against data
    for x0, text, colour in ((0.1, "action", ACTION), (1.4, "data", DATA_TINT)):
        ax.add_patch(FancyBboxPatch((x0, -0.2), 0.32, 0.22, boxstyle="round,pad=0.01,rounding_size=0.06",
                                    facecolor=colour, edgecolor="0.35", lw=0.6))
        ax.text(x0 + 0.45, -0.09, text, ha="left", va="center", fontsize=7.5)
    ax.set_xlim(-0.05, 11.2)
    ax.set_ylim(-0.35, 3.5)
    ax.axis("off")
    print("->", style.save(fig, "ch5/ch5_training_scheme"))


if __name__ == "__main__":
    main()
