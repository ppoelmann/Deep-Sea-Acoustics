"""Figures 4.1 (fig:ch4-psd) and 4.2 (fig:ch4-absorption): median noise spectrum per sea state at ANTARES and at Pylos.

Left ANTARES (storey 6 of IL07), right Pylos, 3 to 25 kHz on the same axes. Solid: the median
spectrum of every sea state SS0 to SS6; dashed: the Knudsen spectrum of the same sea state
(Kiessling 2013, Eq. 3.3, :func:`acoustics.spectra.knudsen`).

With ``--absorption`` (Figure 4.2) the dashed lines are the Knudsen spectra minus the absorption that
noise from the whole surface suffers on its way down to the hydrophone
(:func:`acoustics.spectra.surface_absorption`: dipole sources on the surface, absorption taken at half
the depth; 2.2 km at ANTARES, 0.85 km at Pylos). No level is fitted and no instrument noise is drawn
(Figure 4.3 shows it).

Input: the two csv files of ``pipeline/psd_sea_state.py`` (``output/psd_sea_state_amadeus.csv``
and ``output/psd_sea_state_pylos.csv``).

Usage: python figures/ch4/ch4_psd_two_sites.py [--amadeus CSV] [--pylos CSV] [--absorption]
Output: <ACOUSTICS_FIGURES>/ch4/ch4_psd_two_sites{,_absorption}.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from acoustics import psd, spectra, style


def loss_db(f_khz, h_km):
    """Absorption of surface noise over the depth h in dB (positive)."""
    return -10 * np.log10(spectra.surface_absorption(f_khz, h_km))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--amadeus", default="output/psd_sea_state_amadeus.csv")
    ap.add_argument("--pylos", default="output/psd_sea_state_pylos.csv")
    ap.add_argument("--absorption", action="store_true",
                    help="Figure 4.2: Knudsen spectra minus the absorption over the depth of the site")
    a = ap.parse_args()

    style.setup()
    fig, axs = plt.subplots(1, 2, figsize=style.figsize("full", 0.46), sharey=True)
    fk = np.logspace(np.log10(3), np.log10(25), 100)
    for ax, path, h in zip(axs, (a.amadeus, a.pylos), (spectra.DEPTH_KM["amadeus"], spectra.DEPTH_KM["pylos"])):
        f, med = psd.read_sea_state_csv(path)
        loss = loss_db(fk, h) if a.absorption else 0.0
        for s, level in med.items():
            ax.plot(fk, spectra.knudsen(fk, s) - loss, color=style.SEA_STATE_COLOUR[s], ls="--", lw=0.7)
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
    print("->", style.save(fig, "ch4/ch4_psd_two_sites" + ("_absorption" if a.absorption else "")))


if __name__ == "__main__":
    main()
