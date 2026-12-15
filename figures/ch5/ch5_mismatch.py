"""Figure fig:ch5-mismatch: mismatch between the residual and the injected waveform against the peak SNR.

Left neutrino pulses, right noise bursts, injected in recorded AMADEUS noise; every point is one
injection. Grey: without extraction (the recording itself against the injected waveform); orange:
the network after phase 1 of the training; green: the network of the thesis (both phases). The
mismatch axis is logarithmic. Right of each panel: the distribution over all injections (Gaussian
kernel density of log10 mismatch, scaled to its maximum).

Input: the table of ``pipeline/mismatch.py table`` (columns kind, snr_inj, mm_raw, mm_p1, mm_de in %;
noise-weighted mismatch in 5 ms around the injected peak, injections on training noise left out).

Usage
    python figures/ch5/ch5_mismatch.py [--table output/mismatch/mismatch_5ms.csv]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_mismatch.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from acoustics import style

SERIES = [("mm_raw", "no extraction", "#9aa3aa"), ("mm_p1", "phase 1 only", "#E97132"), ("mm_de", "DeepExtractor", "#13705d")]
LOW, HIGH = 0.01, 100.0     # limits of the mismatch axis [%]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", default="output/mismatch/mismatch_5ms.csv", help="csv of pipeline/mismatch.py table")
    a = ap.parse_args()
    table = pd.read_csv(a.table)

    style.setup()
    fig = plt.figure(figsize=style.figsize("full", 0.42))
    gs = fig.add_gridspec(1, 4, width_ratios=[4, 0.8, 4, 0.8])
    for k, (name, kind) in enumerate([("neutrino pulses", "neutrino"), ("noise bursts", "burst")]):
        d = table[table.kind == kind]
        ax = fig.add_subplot(gs[0, 2 * k])
        axm = fig.add_subplot(gs[0, 2 * k + 1], sharey=ax)
        ly = np.linspace(np.log10(LOW), np.log10(HIGH), 400)
        for col, label, colour in SERIES:
            assert (d[col] > LOW).all(), (col, d[col].min())
            ax.plot(d.snr_inj, d[col], "o", ms=1.8, alpha=0.55, color=colour, mew=0, label=label, rasterized=True)
            kde = gaussian_kde(np.log10(d[col].to_numpy()))(ly)
            axm.fill_betweenx(10 ** ly, 0, kde / kde.max(), color=colour, alpha=0.3, lw=0)
            axm.plot(kde / kde.max(), 10 ** ly, color=colour, lw=0.8)
        print(name, len(d), "medians [%]:", {label: round(float(d[col].median()), 2) for col, label, _ in SERIES})
        ax.set_yscale("log")
        ax.set_xlim(0, 45)
        ax.set_ylim(LOW, HIGH * 1.3)
        ax.set_yticks([0.01, 0.1, 1, 10, 100])
        ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
        ax.set_xlabel(f"peak SNR, {name}")
        axm.set_xticks([])
        axm.tick_params(labelleft=False, left=False, which="both")
        for s in ("bottom", "left"):
            axm.spines[s].set_visible(False)
        if k == 0:
            ax.set_ylabel("mismatch [%]")
        else:
            ax.tick_params(labelleft=False)
            ax.legend(loc="upper right", markerscale=3)
    print("->", style.save(fig, "ch5/ch5_mismatch"))


if __name__ == "__main__":
    main()
