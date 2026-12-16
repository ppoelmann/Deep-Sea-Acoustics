"""Figure 4.19 (fig:ch4-inverted-line12): coherence of the inverted storey 22 against the upright storeys 23 and 6.

Median over the data blocks of the real (top) and imaginary (bottom) part of the mean complex coherence of
the vertical pairs (upper hydrophone first) of storey 22 (Line 12, hydrophones pointing down), storey 23
(Line 12, pointing up) and storey 6 (instrumentation line, pointing up), in the same blocks: the blocks of
the storey fit that storey 23 also has, at calm sea (sea states 0 to 2, left) and rough sea (4 to 6, right).
Dotted: 1.5 kHz.

Input: ``pipeline/two_terms.py storeys`` (the blocks) and ``pipeline/coherence.py blocks`` (st6/, st22/, st23/).

Usage
    python figures/ch4/ch4_inverted_line12.py [--fit output/two_terms_storeys.npz] [--blocks output/coherence_blocks]
Output: <ACOUSTICS_FIGURES>/ch4/ch4_inverted_line12.{png,pdf}
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from acoustics import style

CURVES = ((23, "0.55", "storey 23, upright, Line 12"), (6, "#6baed6", "storey 6, upright, instrumentation line"),
          (22, style.DATA, "storey 22, inverted, Line 12"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", default="output/two_terms_storeys.npz", help="output of pipeline/two_terms.py storeys")
    ap.add_argument("--blocks", default="output/coherence_blocks", help="output directory of pipeline/coherence.py blocks")
    a = ap.parse_args()
    z = np.load(a.fit)
    run, rec, ss = z["run"], z["rec"], z["ss"]
    ok = np.isfinite(z["a_s_23"])
    classes = (("calm", ss <= 2), ("rough", ss >= 4))
    G = {}
    for st, _, _ in CURVES:
        block = {}
        for rn in np.unique(run[ok]):
            with np.load(os.path.join(a.blocks, f"st{st}", f"Antares_{int(rn):06d}.npz")) as q:
                f = q["f"].astype(float) / 1e3
                for k in rec[ok & (run == rn)]:
                    block[(int(rn), int(k))] = q["G"][int(k)]
        for name, m in classes:
            Y = np.array([block[(int(r), int(k))] for r, k in zip(run[m & ok], rec[m & ok])])
            G[(st, name)] = np.median(Y.real, 0) + 1j * np.median(Y.imag, 0)
            print(f"storey {st}, {name}: {len(Y)} blocks in {len(np.unique(run[m & ok]))} runs")
    b = f <= 10.0

    style.setup()
    fig, axs = plt.subplots(2, 2, figsize=style.figsize("full", 0.45), sharex=True, sharey="row")
    for j, (name, _) in enumerate(classes):
        for i, part in enumerate((np.real, np.imag)):
            ax = axs[i, j]
            for st, colour, label in CURVES:
                ax.plot(f[b], part(G[(st, name)])[b], color=colour, lw=1.1, label=label)
            ax.axvline(1.5, color="0.4", lw=0.6, ls=":")
        axs[1, j].set_xlabel(style.FREQ_LABEL)
    axs[0, 0].set_ylabel(r"Re $\gamma$")
    axs[1, 0].set_ylabel(r"Im $\gamma$")
    axs[0, 0].set_xlim(0, 10)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend([h[2], h[0], h[1]], [l[2], l[0], l[1]], loc="outside upper center", ncol=3, fontsize=7)
    print("->", style.save(fig, "ch4/ch4_inverted_line12"))


if __name__ == "__main__":
    main()
