"""Figure 4.11 (fig:ch4-interstorey-example): cross-correlation of three vertical baselines against elevation, one data block.

Run Antares_035457, data block 1 (sea state 0). Whitened cross-correlation (coherence transformed to the lag
domain, 1.5 to 9 kHz, Hann segments of 2^16 samples; :func:`acoustics.interstorey.xcorr`) of three baselines on
the instrumentation line: within storey 6 (12880/12881, 0.857 m), storey 2 to storey 3 (15931/12541, 15 m) and
storey 2 to storey 6 (15931/12881, 125 m). The lag within the travel time over the baseline is converted to
elevation, sin(theta) = -lag / (d / c), positive for sound from above.

Input: the extracted run (``acoustics.data.load_run``, ACOUSTICS_EXTRACTED).

Usage
    python figures/ch4/ch4_interstorey_example.py [--run Antares_035457] [--block 1]
Output: <ACOUSTICS_FIGURES>/ch4/ch4_interstorey_example.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from acoustics import data, interstorey, style

N = 2 ** 16
BASELINES = [("0.86 m", 12880, 12881, 0.857, style.DATA), ("15 m", 15931, 12541, 15.0, "#c2410c"),
             ("125 m", 15931, 12881, 125.0, "#e08a4f")]       # colours per distance as in Figure 4.7


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="Antares_035457")
    ap.add_argument("--block", type=int, default=1)
    a = ap.parse_args()
    run = data.load_run(a.run, mmap=True)

    style.setup()
    fig, axes = plt.subplots(3, 1, figsize=style.figsize("two_thirds", 0.95), sharex=True)
    for ax, (name, s1, s2, d, colour) in zip(axes, BASELINES):
        lags, c, _ = interstorey.xcorr(interstorey.block_signal(run, s1, a.block),
                                       interstorey.block_signal(run, s2, a.block), N, run.fs)
        td = d / interstorey.SOUND_SPEED
        m = np.abs(lags) <= td
        el = -np.degrees(np.arcsin(lags[m] / td))
        ax.plot(el, c[m], color=colour, lw=0.8)
        i = np.argmax(np.abs(c[m]))
        print(f"{name}: peak {c[m][i]:+.3f} at elevation {el[i]:+.2f} deg")
        ax.set_ylabel(name)
        ax.set_xlim(-30, 40)
        ax.axhline(0, color="0.7", lw=0.4)
    axes[-1].set_xlabel(style.ELEV_LABEL)
    fig.supylabel("cross-correlation", fontsize=8)
    print("->", style.save(fig, "ch4/ch4_interstorey_example"))


if __name__ == "__main__":
    main()
