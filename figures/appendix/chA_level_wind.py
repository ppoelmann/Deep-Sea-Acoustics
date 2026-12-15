"""Figure A.1 (fig:ch4-niveau-wind): noise level against wind speed at 5, 8, 12 and 20 kHz, ANTARES storey 6.

Per run the median over the six hydrophones of storey 6 of the median PSD of the clean timeslices,
averaged in dB over +-5 % around the frequency. Line: median over the runs in wind bins of 2 kn
(bins with at least 15 runs); band: quartiles.

Input: ``output/psd_amadeus_per_run.npz`` (``pipeline/psd.py amadeus-merge``) with the ERA5 wind speed
of the run conditions (``kn_blocks``).

Usage: python figures/appendix/chA_level_wind.py [--amadeus NPZ]
"""
import argparse
import warnings

import matplotlib.pyplot as plt
import numpy as np

from acoustics import psd, style

STOREY6 = 1288
FREQ_KHZ = [5, 8, 12, 20]
COLOURS = ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]     # one hue, light (low f) to dark (high f)
EDGES_KN = np.arange(0, 36, 2)
MIN_RUNS = 15


def level_per_wind(amadeus_path):
    """Bin centres in kn and per frequency the (25th, 50th, 75th) percentile per wind bin, shape (3, bins)."""
    z = np.load(amadeus_path)
    f = z["freqs"] / 1e3
    P = psd.storey_level(z["psd_clean_median"], z["sensors"], STOREY6)
    kn, _ = psd.run_wind_sea_state(z["run_num"])
    ok = np.isfinite(P[:, 100]) & np.isfinite(kn)
    print("runs with spectrum and wind:", ok.sum())
    mid = 0.5 * (EDGES_KN[:-1] + EDGES_KN[1:])
    out = {}
    for f0 in FREQ_KHZ:
        L = np.nanmean(P[:, (f > 0.95 * f0) & (f < 1.05 * f0)], axis=1)
        q = np.full((3, len(mid)), np.nan)
        for i in range(len(mid)):
            m = ok & (kn >= EDGES_KN[i]) & (kn < EDGES_KN[i + 1])
            if m.sum() >= MIN_RUNS:
                q[:, i] = np.nanpercentile(L[m], [25, 50, 75])
        out[f0] = q
    return mid, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--amadeus", default="output/psd_amadeus_per_run.npz")
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN rows of runs without a clean timeslice

    mid, q = level_per_wind(a.amadeus)
    style.setup()
    fig, ax = plt.subplots(figsize=style.figsize("two_thirds", 0.72))
    for f0, c in zip(FREQ_KHZ, COLOURS):
        ax.fill_between(mid, q[f0][0], q[f0][2], color=c, alpha=0.25, lw=0)
        ax.plot(mid, q[f0][1], color=c, marker="o", ms=3, label=f"{f0} kHz")
        g = np.isfinite(q[f0][1])
        print(f"{f0:2d} kHz: {q[f0][1][g][0]:.1f} dB at {mid[g][0]:.0f} kn, {q[f0][1][g][-1]:.1f} dB at {mid[g][-1]:.0f} kn")
    ax.set_xlabel("wind speed [kn]")
    ax.set_ylabel(style.PSD_LABEL)
    ax.set_xlim(0, 34)
    ax.set_ylim(24, 61)
    ax.legend(loc="lower center", ncol=4, columnspacing=1.2)
    print("->", style.save(fig, "appendix/chA_level_wind"))


if __name__ == "__main__":
    main()
