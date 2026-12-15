"""Figure fig:ch5-vlak: the events above a DE SNR of 5 in the plane of the quality factor Q and the
number of cycles, AMADEUS (hydrophone 12880) left and Pylos right.

Number of cycles = -10 dB duration times centroid frequency. Colour: events per hour per bin on a
common logarithmic scale over four decades; empty bins are white. Bins: 190 logarithmic in Q from
0.3 to 200, 220 logarithmic in cycles from 0.2 to 2000.

Input: amadeus_12880.pkl, amadeus_runs.csv, pylos.pkl, pylos_shards.csv of ``pipeline/catalogue.py``.

Usage
    python figures/ch5/ch5_shape_plane.py [--events output/events]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_shape_plane.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter

from acoustics import catalogue, style

SNR = 5.0
Q_EDGES = np.logspace(np.log10(0.3), np.log10(200), 190)
CYC_EDGES = np.logspace(np.log10(0.2), np.log10(2000), 220)
NAME = {"amadeus": "AMADEUS", "pylos": "Pylos"}


def planes(events):
    """{site: events per hour per bin (Q x cycles)}."""
    H = {}
    for s in NAME:
        c, T = catalogue.load(events, s, columns=["snr_peak", "q", "dur_10db", "f_centroid"])
        c = c[c.snr_peak >= SNR]
        cyc = (c.dur_10db * c.f_centroid).to_numpy()
        q = c.q.to_numpy()
        H[s] = np.histogram2d(q, cyc, (Q_EDGES, CYC_EDGES))[0] / (T / 3600)
        print(f"{NAME[s]}: {len(c)} events in {T / 3600:.2f} h; median Q {np.nanmedian(q):.2f}, cycles {np.nanmedian(cyc):.2f}; "
              f"under 2 cycles {100 * (cyc < 2).mean():.1f} %, at least 20 cycles {100 * (cyc >= 20).mean():.2f} %")
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", default="output/events", help="output folder of pipeline/catalogue.py")
    a = ap.parse_args()
    H = planes(a.events)
    style.setup()
    g = FuncFormatter(lambda v, _: f"{v:g}")
    fig, axs = plt.subplots(1, 2, sharex=True, sharey=True, figsize=style.figsize("full", 0.45))
    vmax = max(h.max() for h in H.values())
    norm = LogNorm(vmin=vmax * 1e-4, vmax=vmax)
    for ax, s in zip(axs, NAME):
        h = np.where(H[s] > 0, H[s], np.nan)
        im = ax.pcolormesh(Q_EDGES, CYC_EDGES, h.T, norm=norm, cmap="viridis", rasterized=True)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(g)
        ax.yaxis.set_major_formatter(g)
        ax.set_xlabel(rf"$Q$, {NAME[s]}")
    axs[0].set_ylabel("cycles")
    fig.colorbar(im, ax=list(axs), label="events per hour per bin", shrink=0.9)
    print("->", style.save(fig, "ch5/ch5_shape_plane"))


if __name__ == "__main__":
    main()
