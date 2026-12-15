"""Figure 3.1 (fig:ch3-absorptie): absorption of sound in sea water against frequency.

The formula of Ainslie and McColm as printed in Erbe et al. (2022), Eq. 6.9
(:func:`acoustics.spectra.absorption_terms`), split into its three terms (boric acid, magnesium
sulphate, pure water), for the deep Mediterranean Sea: 13.2 C, salinity 38, pH 8, depth 2 km.
Right axis: the distance over which the pressure amplitude falls by a factor 10 (20 dB), 20 / alpha.

Input: none (analytic).

Usage: python figures/ch3/ch3_absorption.py
"""
import matplotlib.pyplot as plt
import numpy as np

from acoustics import spectra, style

DEPTH_KM = 2.0
TERM_COLOURS = {"boric acid": "#1b7837", "magnesium sulphate": "#e08214", "pure water": "#6a3d9a"}


def main():
    f = np.logspace(0, 2, 400)
    terms = spectra.absorption_terms(f, z=DEPTH_KM)
    total = np.sum(terms, axis=0)

    style.setup()
    fig, ax = plt.subplots(figsize=style.figsize("two_thirds", 0.72))
    ax.plot(f, total, color=style.DATA, lw=1.6, label="total")
    for (label, colour), term in zip(TERM_COLOURS.items(), terms):
        ax.plot(f, term, color=colour, lw=0.9, ls="--", label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 100)
    ax.set_ylim(1e-3, 100)
    ticks = [1, 2, 5, 10, 20, 50, 100]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(x) for x in ticks])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel(style.FREQ_LABEL)
    ax.set_ylabel("absorption [dB/km]")
    ax.grid(True, which="major", color="0.9", lw=0.4)
    ax.set_axisbelow(True)
    right = ax.secondary_yaxis("right", functions=(lambda a: 20 / np.maximum(a, 1e-9),
                                                   lambda d: 20 / np.maximum(d, 1e-9)))
    right.set_ylabel("distance for a factor 10 in amplitude [km]")
    ax.legend(loc="upper left")
    for fk in (1, 3, 5, 10, 20, 30, 50):
        a = float(np.sum(spectra.absorption_terms(np.array(fk), z=DEPTH_KM)))
        print(f"{fk:3d} kHz: {a:6.3f} dB/km, factor 10 in amplitude over {20 / a:7.1f} km")
    print("->", style.save(fig, "ch3/ch3_absorption"))


if __name__ == "__main__":
    main()
