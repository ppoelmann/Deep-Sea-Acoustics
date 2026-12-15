"""Figure A.2 (fig:ch4-psd-storeys): median spectrum per sea state at three storeys of ANTARES.

Left storey 6 and middle storey 2 of IL07, right storey 22 of Line 12; per run the median over the
six hydrophones of the storey of the median PSD of the clean timeslices, then per sea state SS0 to
SS6 the median over the runs, 3 to 25 kHz. Storey 22 only for the runs of the main file.

Input: ``output/psd_amadeus_per_run.npz`` (``pipeline/psd.py amadeus-merge``, storeys 6 and 2),
``output/psd_amadeus_st22_per_run.npz`` (``pipeline/psd.py amadeus --sensors 13200-13205`` per run,
then ``amadeus-merge --parts output/psd_amadeus_st22 --out output/psd_amadeus_st22_per_run.npz``), and
the sea state of the run conditions (``ss_blocks``).

Usage: python figures/appendix/chA_psd_storeys.py [--amadeus NPZ] [--storey22 NPZ]
"""
import argparse
import warnings

import matplotlib.pyplot as plt
import numpy as np

from acoustics import psd, style

STOREYS = {6: 1288, 2: 1593, 22: 1320}     # storey -> LCM id


def storey_spectra(amadeus_path, storey22_path):
    """Frequencies in kHz (3 to 25), {storey: {sea state: median spectrum}} and {storey: runs per sea state}."""
    z = np.load(amadeus_path)
    f = z["freqs"] / 1e3
    sel = (f >= 3) & (f <= 25)
    _, ss = psd.run_wind_sea_state(z["run_num"])
    levels = {6: psd.storey_level(z["psd_clean_median"], z["sensors"], STOREYS[6])[:, sel],
              2: psd.storey_level(z["psd_clean_median"], z["sensors"], STOREYS[2])[:, sel],
              22: psd.storey_level_aligned(np.load(storey22_path), STOREYS[22], z["run_num"])[:, sel]}
    med, count = {}, {}
    for st, P in levels.items():
        ok = np.isfinite(P[:, 10])
        med[st] = {s: np.nanmedian(P[(ss == s) & ok], axis=0) for s in range(7)}
        count[st] = [int(((ss == s) & ok).sum()) for s in range(7)]
    return f[sel], med, count


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--amadeus", default="output/psd_amadeus_per_run.npz")
    ap.add_argument("--storey22", default="output/psd_amadeus_st22_per_run.npz")
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN rows of runs without a clean timeslice

    f, med, count = storey_spectra(a.amadeus, a.storey22)
    style.setup()
    fig, axs = plt.subplots(1, 3, figsize=style.figsize("full", 0.36), sharey=True)
    for ax, st in zip(axs, STOREYS):
        for s in range(7):
            ax.plot(f, med[st][s], color=style.SEA_STATE_COLOUR[s], label=f"SS{s}")
        style.psd_axes(ax, fmin=3, fmax=25, ymin=25, ymax=65, ylabel=ax is axs[0])
        print(f"storey {st}: runs per sea state {count[st]}")
    axs[2].legend(ncol=2, loc="upper right", fontsize=7)
    print("->", style.save(fig, "appendix/chA_psd_storeys"))


if __name__ == "__main__":
    main()
