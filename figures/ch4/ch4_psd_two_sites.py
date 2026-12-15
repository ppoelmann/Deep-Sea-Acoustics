"""Figure 4.1 (fig:ch4-psd): median noise spectrum per sea state at ANTARES and at Pylos.

Left ANTARES (storey 6 of IL07), right Pylos, 3 to 25 kHz on the same axes. Solid: the median
spectrum of every sea state SS0 to SS6; dashed: the Knudsen spectrum of the same sea state
(Kiessling 2013, Eq. 3.3, :func:`acoustics.spectra.knudsen`).

Input: the two csv files of ``pipeline/psd_sea_state.py`` (``output/psd_sea_state_amadeus.csv``
and ``output/psd_sea_state_pylos.csv``).

Usage: python figures/ch4/ch4_psd_two_sites.py [--amadeus CSV] [--pylos CSV]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from acoustics import psd, spectra, style


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--amadeus", default="output/psd_sea_state_amadeus.csv")
    ap.add_argument("--pylos", default="output/psd_sea_state_pylos.csv")
    a = ap.parse_args()

    style.setup()
    fig, axs = plt.subplots(1, 2, figsize=style.figsize("full", 0.46), sharey=True)
    fk = np.logspace(np.log10(3), np.log10(25), 100)
    for ax, path in zip(axs, (a.amadeus, a.pylos)):
        f, med = psd.read_sea_state_csv(path)
        for s, level in med.items():
            ax.plot(fk, spectra.knudsen(fk, s), color=style.SEA_STATE_COLOUR[s], ls="--", lw=0.7)
            ax.plot(f, level, color=style.SEA_STATE_COLOUR[s], label=f"SS{s}")
            i5 = np.argmin(abs(f - 5))
            print(f"{path} SS{s}: 5 kHz {level[i5]:.1f} dB (Knudsen {spectra.knudsen(5.0, s):.1f})")
        style.psd_axes(ax, fmin=3, fmax=25, ymin=25, ymax=65, ylabel=(ax is axs[0]))
    # legend: SS0 to SS2 in the left column, SS3 to SS6 in the right one, clear of the curves
    h, lab = axs[0].get_legend_handles_labels()
    empty = plt.Line2D([], [], linestyle="none")
    entries = list(zip(h[:3], lab[:3])) + [(empty, "")] + list(zip(h[3:], lab[3:]))
    axs[1].legend(*zip(*entries), ncol=2, loc="upper right")
    fig.set_layout_engine("tight")
    print("->", style.save(fig, "ch4/ch4_psd_two_sites"))


if __name__ == "__main__":
    main()
