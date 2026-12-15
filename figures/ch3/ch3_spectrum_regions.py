"""Figure 3.16 (fig:ch3-regios): what a measured AMADEUS spectrum shows, in four regions.

Median clean spectrum of storey 6 for a calm (SS0) and a rough (SS6) sea: per run the median over the
six hydrophones of the per-hydrophone median spectrum of the clean timeslices, then the median over
the runs of the sea state. Runs without a value at bin 100 (12.2 kHz) are left out. Shaded bands and
letters above the axes mark the regions of the caption: A below 3 kHz (analogue high-pass of the
read-out), B 3 to 25 kHz (noise of the sea), C 25 to 50 kHz (level independent of the sea state),
D above 50 kHz (outside the calibrated range).

Input: ``output/psd_amadeus_per_run.npz`` of ``pipeline/psd.py amadeus-merge`` (storeys 6 and 2) and
the sea state per run (column ``ss_blocks`` of :func:`acoustics.data.run_conditions`).

Usage: python figures/ch3/ch3_spectrum_regions.py [--psd output/psd_amadeus_per_run.npz]
"""
import argparse
import warnings

import matplotlib.pyplot as plt
import numpy as np

from acoustics import data, style

LCM = 1288                                  # storey 6
REGION_EDGES_KHZ = [1.0, 3.0, 25.0, 50.0, 100.0]
SEA_STATES = (0, 6)
CHECK_BIN = 100


def storey_spectra(path):
    """(frequencies in kHz, run numbers, median over the storey of the clean median spectra (runs x freq))."""
    z = np.load(path)
    st = [i for i, s in enumerate(z["sensors"]) if s // 10 == LCM]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # runs without storey 6 give NaN
        P = np.nanmedian(z["psd_clean_median"][:, st, :], axis=1)
    return z["freqs"] / 1e3, z["run_num"], P


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--psd", default="output/psd_amadeus_per_run.npz", help="output of psd.py amadeus-merge")
    a = ap.parse_args()
    f, runs, P = storey_spectra(a.psd)
    cond = data.run_conditions()["ss_blocks"]
    ss = np.array([int(cond[r]) if r in cond.index and np.isfinite(cond[r]) else -1 for r in runs])
    ok = np.isfinite(P[:, CHECK_BIN])

    style.setup()
    fig, ax = plt.subplots(figsize=style.figsize("two_thirds", 0.72))
    sel = f >= 1.0
    for s in SEA_STATES:
        m = (ss == s) & ok
        curve = np.nanmedian(P[m], axis=0)
        ax.plot(f[sel], curve[sel], color=style.SEA_STATE_COLOUR[s], label=f"SS{s}")
        print(f"SS{s}: {m.sum()} runs")
    style.psd_axes(ax)
    for i, (lo, hi) in enumerate(zip(REGION_EDGES_KHZ[:-1], REGION_EDGES_KHZ[1:])):
        if i % 2 == 0:
            ax.axvspan(lo, hi, color="0.90", lw=0, zorder=0)
        ax.annotate("ABCD"[i], xy=(np.sqrt(lo * hi), 1.0), xycoords=("data", "axes fraction"), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom")
    ax.legend(loc="upper right")
    print("->", style.save(fig, "ch3/ch3_spectrum_regions"))


if __name__ == "__main__":
    main()
