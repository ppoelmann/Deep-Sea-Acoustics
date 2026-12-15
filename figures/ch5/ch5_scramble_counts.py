"""Figure fig:ch5-scramble-counts: events per hour above a DE SNR, in the recordings and in the same
noise with random Fourier phases, AMADEUS left and Pylos right.

AMADEUS: one thin line per hydrophone of storey 6 (12880 with the live time of its scan; 12881 to
12885 from their tables, restricted to the runs of the catalogue of 12880, each with the live time
of the blocks of the runs in which it has events) and their median as the dark line. Pylos: the
catalogue of the full deployment. Dotted: the random-phase reference of the site; dashed grey
vertical line: its highest DE SNR, the detection threshold.

Input: the tables of ``pipeline/catalogue.py`` (amadeus_1288?.pkl, amadeus_runs.csv,
amadeus_blocks.pkl, pylos.pkl, pylos_shards.csv) and the folders of the random-phase calibration
runs of both sites (part_*.csv, seg_*.csv; that run is not a step of this repository, see
acoustics.catalogue.random_phase_reference).

Usage
    python figures/ch5/ch5_scramble_counts.py --reference-amadeus DIR --reference-pylos DIR [--events output/events]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_scramble_counts.{png,pdf}
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustics import catalogue, style

X = np.logspace(-1, 2.8, 300)
NAME = {"amadeus": "AMADEUS", "pylos": "Pylos"}


def above(v, x=X):
    v = np.sort(v)
    return len(v) - np.searchsorted(v, x)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", default="output/events", help="output folder of pipeline/catalogue.py")
    ap.add_argument("--reference-amadeus", required=True, help="random-phase calibration run of AMADEUS")
    ap.add_argument("--reference-pylos", required=True, help="random-phase calibration run of Pylos")
    a = ap.parse_args()
    ref = {"amadeus": catalogue.random_phase_reference(a.reference_amadeus),
           "pylos": catalogue.random_phase_reference(a.reference_pylos)}
    B = pd.read_pickle(os.path.join(a.events, "amadeus_blocks.pkl")).groupby("run").T_s.sum()

    style.setup()
    fig, axs = plt.subplots(1, 2, figsize=style.figsize("full", 0.42), sharey=True, sharex=True)
    for ax, s in zip(axs, NAME):
        k = style.SITE_COLOUR[s]
        c, T = catalogue.load(a.events, s, columns=["run", "snr_peak"])
        T /= 3600
        v = c.snr_peak.to_numpy()
        n = above(v)
        if s == "amadeus":
            runs = set(c.run.unique())
            curves = [n / T]
            ax.plot(X[n > 0], n[n > 0] / T, color=k, lw=0.6, alpha=0.45)
            for h in catalogue.OTHER_SENSORS:
                b, _ = catalogue.load(a.events, s, sensor=h, columns=["run", "snr_peak"])
                b = b[b.run.isin(runs)]
                Th = B[B.index.isin(set(b.run.unique()))].sum() / 3600
                vh = b.snr_peak.to_numpy()
                nh = above(vh)
                ax.plot(X[nh > 0], nh[nh > 0] / Th, color=k, lw=0.6, alpha=0.45)
                curves.append(nh / Th)
                print(f"{h}: {len(vh)} events in {Th:.2f} h; per hour above 1 / 5 / 50: "
                      + " / ".join(f"{(vh >= t).sum() / Th:.0f}" for t in (1, 5, 50)))
            med = np.median(np.array(curves), axis=0)
            ax.plot(X[med > 0], med[med > 0], color=k, label="recorded")
        r, Tr = ref[s]
        nr = above(r)
        m = nr > 0
        if s == "pylos":
            ax.plot(X[n > 0], n[n > 0] / T, color=k, label="recorded")
        ax.plot(X[m], nr[m] / (Tr / 3600), color=k, ls=":", label="random phases")
        ax.axvline(r.max(), color="0.5", ls="--", lw=0.8, zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"DE SNR, {NAME[s]}")
        leg = ax.legend(loc="upper right", markerfirst=False)
        leg._legend_handle_box.get_children()[0].align = "right"
        print(f"{NAME[s]}: recorded {len(v)} events in {T:.2f} h; random phases {len(r)} events in {Tr / 3600:.2f} h, "
              f"highest DE SNR {r.max():.3f}; per hour above 0.5 / 1 / 2 / 5: recorded "
              + " / ".join(f"{(v >= t).sum() / T:.0f}" for t in (0.5, 1, 2, 5)) + "; random phases "
              + " / ".join(f"{(r >= t).sum() / (Tr / 3600):.0f}" for t in (0.5, 1, 2, 5)))
    axs[0].set_ylabel(r"events above DE SNR [h$^{-1}$]")
    axs[0].set_xlim(0.1, 600)
    print("->", style.save(fig, "ch5/ch5_scramble_counts"))


if __name__ == "__main__":
    main()
