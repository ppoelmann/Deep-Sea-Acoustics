"""Figure fig:blind: where the detection chain is blind.

The share of injected noise bursts that the chain finds, per cell of the plane of Q and the number of
cycles of the INJECTED burst (11 x 11 cells in log10 Q from -0.3 to 2.4 and log10 cycles from -1.2 to
3.0; cells with fewer than 12 injections stay empty), for injections at a peak SNR of 5 to 15 (left)
and above 15 (right). Black contours: the density of the catalogue in the same plane (130 x 150 bins,
Gaussian smoothing of 2.2 bins, levels at the 55th, 80th and 94th percentile of the filled bins).

This is a figure of the start of the project and it is kept as printed: a title, panel titles and
text inside the plot, and the number of cycles from the 95 % energy duration (``cyc_e95``; the thesis
uses the -10 dB duration elsewhere). It was made on the catalogue scan and the burst injections of
13 October 2026, both with the network of the thesis:

* ``--scan``: the per-run csv files of a scan of hydrophone 12880 in the format of
  ``pipeline/scan_catalogue.py``. The catalogue of this figure is every event of a window with a window
  score d >= 2.75, without the merge rules of the later catalogue and without a cut on the DE SNR.
* ``--bursts``: ``<efficiency>/amadeus_bursts`` in the format of ``pipeline/efficiency.py`` (16 shards,
  10,240 injections).

Usage
    python figures/appendix/chA_blind.py --scan output/catalogue/h12880 [--bursts output/efficiency/amadeus_bursts]
Output: <ACOUSTICS_FIGURES>/appendix/chA_blind.png
"""
import argparse
import glob
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from acoustics import catalogue, style

RANGE = [(-0.3, 2.4), (-1.2, 3.0)]      # log10 Q, log10 cycles
N_CELLS = 11
MIN_INJECTIONS = 12
MIN_SCORE = 2.75                        # window score of the catalogue of 13 October
CYCLES = "cyc_e95"


def read_catalogue(scan):
    out = []
    for p in catalogue.scan_files(scan):
        t = catalogue.read_scan_file(p, columns=["d", "q", CYCLES])
        if t is not None:
            out.append(t[t.d >= MIN_SCORE])
    d = pd.concat(out, ignore_index=True).dropna(subset=["q", CYCLES])
    return d[(d.q > 0) & (d[CYCLES] > 0)]


def efficiency_map(d):
    x, y = np.log10(d.q_inj), np.log10(d.cyc_inj)
    xe, ye = np.linspace(*RANGE[0], N_CELLS + 1), np.linspace(*RANGE[1], N_CELLS + 1)
    n = np.histogram2d(x, y, bins=[xe, ye])[0]
    k = np.histogram2d(x, y, bins=[xe, ye], weights=d.found.astype(float))[0]
    return np.where(n >= MIN_INJECTIONS, k / np.maximum(n, 1), np.nan), xe, ye


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scan", required=True, help="folder with the per-run csv files of the catalogue scan")
    ap.add_argument("--bursts", default="output/efficiency/amadeus_bursts", help="burst injections of pipeline/efficiency.py")
    a = ap.parse_args()
    inj = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(a.bursts, "*.csv")))], ignore_index=True)
    inj = inj.replace([np.inf, -np.inf], np.nan).dropna(subset=["q_inj", "cyc_inj", "found"])
    cat = read_catalogue(a.scan)
    print(f"{len(cat):,} catalogue events, {len(inj):,} injections")
    H, hx, hy = np.histogram2d(np.log10(cat.q), np.log10(cat[CYCLES]), bins=(130, 150), range=RANGE)
    H = gaussian_filter(H, 2.2)

    mpl.rcdefaults()                    # the figure has its own style, not that of the thesis
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
                         "savefig.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.4))
    panels = [((5, 15), "near threshold:  SNR 5 – 15"), ((15, 1e9), "well above threshold:  SNR > 15")]
    for ax, ((lo, hi), title) in zip(axes, panels):
        d = inj[(inj.snr_inj >= lo) & (inj.snr_inj < hi)]
        e, xe, ye = efficiency_map(d)
        im = ax.pcolormesh(xe, ye, e.T, cmap="RdYlGn", vmin=0, vmax=1, shading="auto")
        ax.contour(.5 * (hx[1:] + hx[:-1]), .5 * (hy[1:] + hy[:-1]), H.T, levels=np.percentile(H[H > 0], [55, 80, 94]),
                   colors="k", linewidths=(.8, 1.1, 1.5), alpha=.55)
        ax.set_xlim(*RANGE[0])
        ax.set_ylim(*RANGE[1])
        for axis, lim in (("x", RANGE[0]), ("y", RANGE[1])):
            t = np.arange(np.ceil(lim[0]), np.floor(lim[1]) + 1)
            (ax.set_xticks if axis == "x" else ax.set_yticks)(t)
            (ax.set_xticklabels if axis == "x" else ax.set_yticklabels)([f"{10 ** v:g}" for v in t], fontsize=11)
        ax.set_xlabel("Q  =  peak frequency / $-$3 dB bandwidth", fontsize=12.5)
        ax.set_title(title, fontsize=13.5, weight="bold", loc="left", pad=9)
        ax.text(.985, .015, f"{len(d):,} injections\nmean efficiency {100 * d.found.mean():.0f}%", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=11,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=.93, edgecolor="0.8"))
        print(f"{title}: n = {len(d):,}, mean efficiency {100 * d.found.mean():.1f} %, over the plane "
              f"{100 * np.nanmin(e):.0f} to {100 * np.nanmax(e):.0f} %")
    axes[0].set_ylabel("cycles in the event", fontsize=12.5)
    cb = fig.colorbar(im, ax=axes, pad=.012, fraction=.035)
    cb.set_label("detection efficiency  $\\epsilon$", fontsize=12.5)
    fig.suptitle("Where the chain is blind — efficiency across the plane, with the catalogue density in black",
                 fontsize=15, weight="bold", x=.006, ha="left", y=.985)
    fig.text(.006, .005, f"{len(inj):,} injected band-limited noise bursts, binned on their TRUE (Q, cycles); "
             f"grey cells have fewer than {MIN_INJECTIONS} injections.", fontsize=10, color="0.45")
    path = os.path.join(style.OUTPUT_DIR, "appendix", "chA_blind.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    print("->", path)


if __name__ == "__main__":
    main()
