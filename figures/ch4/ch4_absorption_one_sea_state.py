"""Figure 4.2 (fig:ch4-absorption): the bending of the spectrum by absorption, for one sea state.

Median spectrum at sea state 5 at ANTARES (storey 6, left) and at Pylos (right), with the Knudsen
spectrum of that sea state (dashed) and the same spectrum minus the absorption of surface noise over
the depth of the hydrophone (dotted; :func:`acoustics.spectra.surface_absorption`, 2.2 km at
ANTARES, 0.85 km at Pylos). No level is fitted.

Input: the two csv files of ``pipeline/psd_sea_state.py`` (``output/psd_sea_state_amadeus.csv``
and ``output/psd_sea_state_pylos.csv``).

Usage: python figures/ch4/ch4_absorption_one_sea_state.py [--amadeus CSV] [--pylos CSV] [--sea-state 5]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from acoustics import psd, spectra, style


def loss_db(f_khz, h_km):
    """Absorption of surface noise over depth h in dB (positive)."""
    return -10 * np.log10(spectra.surface_absorption(f_khz, h_km))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--amadeus", default="output/psd_sea_state_amadeus.csv")
    ap.add_argument("--pylos", default="output/psd_sea_state_pylos.csv")
    ap.add_argument("--sea-state", type=int, default=5)
    a = ap.parse_args()
    ss = a.sea_state

    style.setup()
    fig, axs = plt.subplots(1, 2, figsize=style.figsize("full", 0.46), sharey=True)
    fk = np.logspace(np.log10(3), np.log10(25), 120)
    for ax, path, site, h in zip(axs, (a.amadeus, a.pylos), ("ANTARES", "Pylos"),
                                 (spectra.DEPTH_KM["amadeus"], spectra.DEPTH_KM["pylos"])):
        f, med = psd.read_sea_state_csv(path)
        knudsen = spectra.knudsen(fk, ss)
        ax.plot(fk, knudsen, color=style.SEA_STATE_COLOUR[ss], ls="--", lw=0.8)
        ax.plot(fk, knudsen - loss_db(fk, h), color="0.15", ls=(0, (1, 1.4)), lw=1.3)
        ax.plot(f, med[ss], color=style.SEA_STATE_COLOUR[ss], lw=1.5, label=f"{site}, SS{ss}")
        m = (f >= 5) & (f <= 25)
        d0 = med[ss][m] - spectra.knudsen(f[m], ss)
        d1 = d0 + loss_db(f[m], h)
        print(f"{site} SS{ss}, 5 to 25 kHz: measured minus Knudsen mean {d0.mean():+.1f} dB; "
              f"with absorption mean {d1.mean():+.1f}, rms {np.sqrt(np.mean(d1 ** 2)):.1f} dB")
        style.psd_axes(ax, fmin=3, fmax=25, ymin=25, ymax=65, ylabel=(ax is axs[0]))
        ax.legend(loc="lower left")
    fig.set_layout_engine("tight")
    print("->", style.save(fig, "ch4/ch4_absorption_one_sea_state" + ("" if ss == 5 else f"_ss{ss}")))


if __name__ == "__main__":
    main()
