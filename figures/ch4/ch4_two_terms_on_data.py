"""Figure 4.14 (fig:ch4-fit-data): the two-term model on the measured coherence of one data block at calm and one at rough sea.

Top the real part, bottom the imaginary part of the mean complex coherence of the three vertical pairs of
storey 6 in one data block (points every 122 Hz) with the model a_s * surface noise + a_h * plane wave and
its two terms (lines between 1.5 and 9 kHz; dotted: 1.5 kHz). The block shown is typical of its class (calm:
sea states 0 to 2, rough: 4 to 6): the block whose fitted numbers lie closest to the medians of the class,
each difference scaled by the interquartile range. At rough sea the four numbers a_s, a_h, theta_0 and the
part not described; at calm sea a_s, a_h and theta_0, among the quarter of the blocks that the model
describes best.

Input: ``pipeline/two_terms.py blocks`` and ``pipeline/coherence.py blocks`` (st6/).

Usage
    python figures/ch4/ch4_two_terms_on_data.py [--fit output/two_terms_blocks.npz] [--blocks output/coherence_blocks]
Output: <ACOUSTICS_FIGURES>/ch4/ch4_two_terms_on_data.{png,pdf}
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from acoustics import directionality as dr, style

COLOUR_MODEL = "0.15"


def typical(R, m, best=False):
    """Index of the block of class m closest to the class medians (scaled by the interquartile range)."""
    X0 = np.stack([R[k][m] for k in ("a_s", "a_h", "theta0", "not_described")], 1)
    med = np.median(X0, 0)
    iqr = np.percentile(X0, 75, 0) - np.percentile(X0, 25, 0)
    idx = np.flatnonzero(m)
    X = X0
    if best:
        g = R["not_described"][m] <= np.percentile(R["not_described"][m], 25)
        idx, X, med, iqr = idx[g], X0[g][:, :3], med[:3], iqr[:3]
    return idx[np.argmin((((X - med) / iqr) ** 2).sum(1))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", default="output/two_terms_blocks.npz", help="output of pipeline/two_terms.py blocks")
    ap.add_argument("--blocks", default="output/coherence_blocks", help="output directory of pipeline/coherence.py blocks")
    a = ap.parse_args()
    R = np.load(a.fit)
    blk = dr.read_blocks(os.path.join(a.blocks, "st6"))
    if not (np.array_equal(blk["run"], R["run"]) and np.array_equal(blk["rec"], R["rec"])):
        raise ValueError(f"{a.fit} was not made from the blocks in {a.blocks}")
    f = blk["f"]
    bt = (f >= 100) & (f <= 10000)
    bb = (f >= 1500) & (f <= 9000)

    style.setup()
    fig, axs = plt.subplots(2, 2, figsize=style.figsize("full", 0.62), sharex=True, sharey=True)
    for col, (label, m) in enumerate((("calm", R["ss"] <= 2), ("rough", R["ss"] >= 4))):
        i = typical(R, m, best=(label == "calm"))
        g = blk["G"][i]
        ms, mh = dr.two_terms(f, R["a_s"][i], R["a_h"][i], R["theta0"][i])
        print(f"{label}: run {int(R['run'][i])}, recording {int(R['rec'][i])} (sea state {int(R['ss'][i])}, {R['kn'][i]:.1f} kn): "
              f"a_s {R['a_s'][i]:.3f}, a_h {R['a_h'][i]:.3f}, theta_0 {R['theta0'][i]:+.1f} deg, not described {R['not_described'][i]:.0f} %")
        for row, part in enumerate((np.real, np.imag)):
            ax = axs[row, col]
            ax.axvline(1.5, color="0.45", lw=0.7, ls=":", zorder=1)
            h0, = ax.plot(f[bt] / 1e3, part(g[bt]), "o", ms=2.2, color=style.DATA, zorder=3)
            h1, = ax.plot(f[bb] / 1e3, part(ms[bb]), color=style.MODEL_COLOUR["surface"], lw=1.0)
            h2, = ax.plot(f[bb] / 1e3, part(mh[bb]), color=style.PLANE_WAVE_COLOUR, lw=1.0)
            h3, = ax.plot(f[bb] / 1e3, part((ms + mh)[bb]), color=COLOUR_MODEL, lw=1.3, zorder=4)
            ax.set_xlim(0, 10)
    axs[0, 0].set_ylabel(r"Re $\gamma$")
    axs[1, 0].set_ylabel(r"Im $\gamma$")
    for ax in axs[1]:
        ax.set_xlabel(style.FREQ_LABEL)
    fig.legend([h0, h3, h1, h2], ["measured", "model", "surface noise", "plane wave"], loc="outside upper center", ncol=4, fontsize=7)
    print("->", style.save(fig, "ch4/ch4_two_terms_on_data"))


if __name__ == "__main__":
    main()
