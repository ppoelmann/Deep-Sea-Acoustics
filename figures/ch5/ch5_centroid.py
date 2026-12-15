"""Figure fig:ch5-frequentie: centroid frequency of the events above a DE SNR of 5 at both sites.

Events per hour per kHz in bins of 1 kHz from 0 to 72 kHz, AMADEUS (hydrophone 12880) left and
Pylos right, each panel with its own axis: a DE SNR of 5 is not the same pulse at both sites, so
only the shape of the distributions is compared.

Input: amadeus_12880.pkl, amadeus_runs.csv, pylos.pkl, pylos_shards.csv of ``pipeline/catalogue.py``.

Usage
    python figures/ch5/ch5_centroid.py [--events output/events]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_centroid.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from acoustics import catalogue, style

SNR = 5.0
EDGES = np.arange(0, 73, 1.0)
NAME = {"amadeus": "AMADEUS", "pylos": "Pylos"}


def histograms(events):
    """{site: (counts per bin, live time in h, number of events)}."""
    out = {}
    for s in NAME:
        c, T = catalogue.load(events, s, columns=["snr_peak", "f_centroid"])
        c = c[c.snr_peak >= SNR]
        out[s] = (np.histogram(c.f_centroid.to_numpy() / 1e3, EDGES)[0], T / 3600, len(c))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", default="output/events", help="output folder of pipeline/catalogue.py")
    a = ap.parse_args()
    H = histograms(a.events)
    style.setup()
    fig, axs = plt.subplots(1, 2, figsize=style.figsize("full", 0.42), sharex=True)
    for ax, (s, (h, T, n)) in zip(axs, H.items()):
        y = h / T
        ax.step(EDGES, np.r_[y, y[-1]], where="post", color=style.SITE_COLOUR[s])
        ax.set_xlim(0, 72)
        ax.set_ylim(0)
        ax.set_xlabel(f"centroid frequency, {NAME[s]} [kHz]")
    axs[0].set_ylabel(r"events [h$^{-1}$ kHz$^{-1}$]")
    print("->", style.save(fig, "ch5/ch5_centroid", dpi=200))
    for s, (h, T, n) in H.items():
        print(f"{NAME[s]}: {n} events, {n / T:.0f} per hour; share below 15 kHz {100 * h[:15].sum() / n:.1f} %, "
              f"20-40 kHz {100 * h[20:40].sum() / n:.1f} %, above 40 kHz {100 * h[40:].sum() / n:.1f} %; "
              f"maxima: below 15 kHz in the bin {EDGES[h[:15].argmax()]:.0f}-{EDGES[h[:15].argmax()] + 1:.0f} kHz, "
              f"from 15 kHz in the bin {EDGES[15 + h[15:].argmax()]:.0f}-{EDGES[15 + h[15:].argmax()] + 1:.0f} kHz")


if __name__ == "__main__":
    main()
