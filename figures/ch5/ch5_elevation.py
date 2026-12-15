"""Figure fig:ch5-elevatie: elevation of the AMADEUS events above a DE SNR of 5 that have a direction,
in events per hour per 5 degrees (left axis), with the arrival elevation of simulated neutrino pulses
as a share per 5 degrees (dashed, right axis).

Elevation: from the vertical pairs of storey 6 (acoustics.catalogue.vertical_elevation); events at
exactly +-90 degrees (a delay beyond the geometry, clipped) are left out and counted. Neutrino model:
acoustics.neutrino.arrival_elevations (own geometric estimate, seed 2).

Input: amadeus_directions.pkl and amadeus_runs.csv of ``pipeline/catalogue.py``.

Usage
    python figures/ch5/ch5_elevation.py [--events output/events]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_elevation.{png,pdf}
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustics import catalogue, neutrino, style

SNR = 5.0
EDGES = np.arange(-90, 91, 5)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", default="output/events", help="output folder of pipeline/catalogue.py")
    a = ap.parse_args()
    d = pd.read_pickle(os.path.join(a.events, "amadeus_directions.pkl"))
    d = d[d.snr_peak >= SNR]
    T = pd.read_csv(os.path.join(a.events, "amadeus_runs.csv")).live_time_s.sum() / 3600
    e0 = catalogue.vertical_elevation(d)
    has = np.isfinite(e0)
    e = e0[has]
    clipped = np.abs(e) >= 89.99
    e = e[~clipped]
    print(f"{len(d)} events with DE SNR >= 5 in {T:.2f} h; with a direction {has.sum()} ({100 * has.mean():.1f} %); "
          f"clipped at +-90 left out {clipped.sum()}; drawn {len(e)}")
    nu = neutrino.arrival_elevations()
    for name, x in (("transients", e), ("neutrino model", nu)):
        print(f"{name}: from above (> 0) {100 * (x > 0).mean():.1f} %, from above (> 10 deg) {100 * (x > 10).mean():.1f} %, "
              f"within 10 deg of horizontal {100 * (np.abs(x) <= 10).mean():.1f} %, within 30 deg {100 * (np.abs(x) <= 30).mean():.1f} %, "
              f"from below (< -10 deg) {100 * (x < -10).mean():.1f} %, median {np.median(x):.1f} deg")
    h = np.histogram(e, EDGES)[0] / T
    hn = np.histogram(nu, EDGES)[0] / len(nu)

    style.setup()
    k = style.SITE_COLOUR["amadeus"]
    fig, ax = plt.subplots(figsize=style.figsize("full", 0.42))
    ax.stairs(h, EDGES, color=k, lw=1.2, label="transients")
    ax.set_xlim(-90, 90)
    ax.set_xticks(range(-90, 91, 30))
    ax.set_ylim(0, 1.12 * h.max())
    ax.set_xlabel(style.ELEV_LABEL)
    ax.set_ylabel(r"transients per 5$^\circ$ [h$^{-1}$]")
    ax2 = ax.twinx()
    ax2.stairs(100 * hn, EDGES, color=style.GREY, lw=1.2, ls="--", label="neutrino pulses (model)")
    ax2.set_ylim(0, 1.12 * 100 * hn.max())
    ax2.set_ylabel(r"neutrino pulses per 5$^\circ$ [%]")
    ax2.spines["right"].set_visible(True)
    l1, n1 = ax.get_legend_handles_labels()
    l2, n2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, n1 + n2, loc="upper left")
    fig.tight_layout()
    print("->", style.save(fig, "ch5/ch5_elevation"))


if __name__ == "__main__":
    main()
