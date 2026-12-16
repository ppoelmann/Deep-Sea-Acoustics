"""Figure 4.5 (fig:ch4-pedestal-wind): wind speed at which the wind term equals the noise floor, against frequency.

From the fit of Figure 4.4 (:func:`acoustics.spectra.fit_noise_model`, the same fit, nothing new fitted):
for every frequency between 5 and 25 kHz the wind speed v0(f) at which the Knudsen term after absorption
equals the floor (:func:`acoustics.spectra.crossover_wind`), for ANTARES storey 6 and Pylos. Below the line
(shaded) the floor is the larger term, above it the wind noise. Right axis: the sea states, placed at the
middle of the wind range of each (SS6 at 34 kn).

Input: as Figure 4.4, ``output/psd_amadeus_per_run.npz`` (``pipeline/psd.py amadeus-merge``) with the run
conditions and ``output/pylos_spectra_per_segment.npz`` (``pipeline/psd.py pylos-merge``).

Usage: python figures/ch4/ch4_crossover_wind_floor.py [--amadeus NPZ] [--pylos NPZ]
Output: <ACOUSTICS_FIGURES>/ch4/ch4_crossover_wind_floor.{png,pdf,csv} (csv: v0 at 5, 10, 15, 20 and 25 kHz)
"""
import argparse
import warnings

import matplotlib.pyplot as plt
import numpy as np

from acoustics import psd, spectra, style

MIN_COUNT = {"ANTARES": 15, "Pylos": 500}     # runs or segments per wind bin, as Figure 4.4
COLOUR = {"ANTARES": "#1f77b4", "Pylos": "#ff7f0e"}   # matplotlib C0 and C1, as printed
CSV_NAME = {"ANTARES": "ANTARES storey 6", "Pylos": "Pylos"}
SEA_STATE_TICKS_KN = [1.5, 5, 8.5, 13.5, 19, 24.5, 34]   # SS0 to SS6


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--amadeus", default="output/psd_amadeus_per_run.npz")
    ap.add_argument("--pylos", default="output/pylos_spectra_per_segment.npz")
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN rows of runs without a clean timeslice

    f = np.linspace(5, 25, 201)
    rows = []
    style.setup()
    fig, ax = plt.subplots(figsize=style.figsize("full", 0.42))
    for site, (fk, L, v, _, h) in psd.knudsen_fit_sites(a.amadeus, a.pylos).items():
        V, M, _ = spectra.median_per_wind(L, v, MIN_COUNT[site])
        p = spectra.fit_noise_model(fk, V, M, h)[0]
        v0 = spectra.crossover_wind(p, f, h)
        ax.plot(f, v0, color=COLOUR[site], lw=1.4, label=site)
        ax.fill_between(f, 0, v0, color=COLOUR[site], alpha=0.12, lw=0)
        for ff in (5, 10, 15, 20, 25):
            rows.append(f"{CSV_NAME[site]},{ff},{np.interp(ff, f, v0):.1f}")
        print(f"{site}: crossover " + ", ".join(r.split(",", 1)[1].replace(",", " kHz ") + " kn"
                                                for r in rows if r.startswith(CSV_NAME[site])))
    ax.set_xlabel(style.FREQ_LABEL)
    ax.set_ylabel("wind speed [kn]")
    ax.set_xlim(5, 25)
    ax.set_xticks([5, 10, 15, 20, 25])
    ax.set_ylim(0, 40)
    ax2 = ax.twinx()
    ax2.set_ylim(0, 40)
    ax2.set_yticks(SEA_STATE_TICKS_KN)
    ax2.set_yticklabels([f"SS{i}" for i in range(7)])
    ax2.tick_params(length=0)
    ax.legend(loc="upper left")
    fig.set_layout_engine("tight")
    path = style.save(fig, "ch4/ch4_crossover_wind_floor")
    with open(path + ".csv", "w") as fh:
        fh.write("data set,frequency [kHz],crossover wind speed [kn]\n" + "\n".join(rows) + "\n")
    print("->", path)


if __name__ == "__main__":
    main()
