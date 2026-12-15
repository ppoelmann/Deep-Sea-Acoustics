"""Figure fig:ch5-kliktreinen: every click train one point, the median interval between its clicks against
the median centroid frequency of its clicks. Left AMADEUS: trains found on direction and rhythm with the
six hydrophones of storey 6 (acoustics.groups.six_hydrophone_trains), coloured by the elevation of the
train, marker size by the number of clicks. Right Pylos (one hydrophone, no direction): trains of the rhythm
finder (acoustics.groups.rhythm_trains) over the full deployment, kept when the cv of the intervals is
below CV_MAX.

Input: amadeus_trains.csv and pylos.pkl of ``pipeline/catalogue.py``. The Pylos catalogue holds about
47 million rows (6.6 GB in memory): run on a worker node.

Usage
    python figures/ch5/ch5_click_trains.py [--events output/events]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_click_trains.{png,pdf}
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustics import groups, style

CV_MAX = 0.10


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", default="output/events", help="output folder of pipeline/catalogue.py")
    a = ap.parse_args()
    am = pd.read_csv(os.path.join(a.events, "amadeus_trains.csv"))
    c = pd.read_pickle(os.path.join(a.events, "pylos.pkl"))
    p = groups.rhythm_trains(c)
    del c
    n0 = len(p)
    p = p[p.ici_cv < CV_MAX]
    print(f"AMADEUS: {len(am)} trains (direction and rhythm); Pylos: {len(p)} of {n0} trains with cv < {CV_MAX}")

    style.setup()
    fig, axs = plt.subplots(1, 2, figsize=style.figsize("full", 0.45), sharey=True, sharex=True)
    sc = axs[0].scatter(1e3 * am.ici, am.f_centroid / 1e3, c=am.elev, s=4 + 0.25 * am.n, cmap="viridis", vmin=0, vmax=90,
                        alpha=0.75, linewidths=0, rasterized=True)
    axs[1].scatter(1e3 * p.ici, p.f_centroid / 1e3, s=4 + 0.25 * p.n, color=style.SITE_COLOUR["pylos"], alpha=0.6,
                   linewidths=0, rasterized=True)
    for ax, name in zip(axs, ("AMADEUS", "Pylos")):
        ax.set_xscale("log")
        ax.set_xlabel(f"interval between clicks, {name} [ms]")
    axs[0].set_ylabel("centroid frequency [kHz]")
    axs[0].set_xlim(15, 1600)
    axs[0].set_ylim(0, 60)
    cb = fig.colorbar(sc, ax=axs[0], location="top", shrink=0.7, pad=0.02)
    cb.set_label("elevation of the train [deg]")
    for name, d in (("AMADEUS", am), ("Pylos", p)):
        slow = d.ici > 0.3
        print(f" {name}: interval 10/50/90 % {np.percentile(1e3 * d.ici, [10, 50, 90]).round(0).tolist()} ms; "
              f"centroid 10/50/90 % {np.percentile(d.f_centroid.dropna() / 1e3, [10, 50, 90]).round(1).tolist()} kHz; "
              f"slow (> 300 ms): {int(slow.sum())}, of which below 15 kHz {int((slow & (d.f_centroid < 15e3)).sum())}, "
              f"25-45 kHz {int((slow & (d.f_centroid > 25e3) & (d.f_centroid < 45e3)).sum())}")
    print("->", style.save(fig, "ch5/ch5_click_trains"))


if __name__ == "__main__":
    main()
