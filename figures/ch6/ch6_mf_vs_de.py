"""Figure 6.3 (fig:ch5-mfde): matched filter against DeepExtractor at the same false-alarm rate, at both sites.

Share of the simulated far-field neutrino pulses (less than 2 degrees out of the plane of the
pancake) that each search finds, against rho_opt. Rows AMADEUS and Pylos; columns Gaussian noise
(the recorded noise with random Fourier phases) and recorded noise. Searches: the matched filter
with the 11 ACoRNE templates, DeepExtractor, DeepExtractor with the neutrino cluster, and the
matched filter with the neutrino cluster (open squares). Thresholds at 100 mHz of false hits.

Input: <mf_vs_de>/{amadeus,pylos}_found.csv of ``pipeline/mf_vs_de.py analyse``.

Usage
    python figures/ch6/ch6_mf_vs_de.py [--mf-vs-de output/mf_vs_de]
Output: <ACOUSTICS_FIGURES>/ch6/ch6_mf_vs_de.{png,pdf}
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

from acoustics import style

SITES = (("amadeus", "AMADEUS"), ("pylos", "Pylos"))
NOISES = (("gaussian", "Gaussian noise"), ("recorded", "recorded noise"))
SEARCHES = [("mf", "matched filter", "#d95f02", "s", True), ("de", "DeepExtractor", "#1b9e77", "o", True),
            ("de+cluster", "DeepExtractor, neutrino cluster", "#7570b3", "^", True),
            ("mf+cluster", "matched filter, neutrino cluster", "#7570b3", "s", False)]
RHO_TICKS = [2, 5, 10, 20, 50, 100, 150]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mf-vs-de", default="output/mf_vs_de", help="output folder of pipeline/mf_vs_de.py")
    a = ap.parse_args()

    style.setup()
    fig, axs = plt.subplots(2, 2, figsize=style.figsize("full", 0.6), sharex=True, sharey=True)
    for row, (site, site_name) in enumerate(SITES):
        t = pd.read_csv(os.path.join(a.mf_vs_de, f"{site}_found.csv"))
        for col, (noise, noise_name) in enumerate(NOISES):
            ax = axs[row, col]
            for search, label, colour, marker, filled in SEARCHES:
                r = t[(t.noise == noise) & (t.search == search)].sort_values("rho_opt")
                ax.plot(r.rho_opt, r.found * 100, marker=marker, ms=3.0 if filled else 4.0, color=colour,
                        lw=1.0 if filled else 0.0, mfc=colour if filled else "none", mew=0.9, label=label,
                        zorder=3 if filled else 4)
                print(f"{site_name:8s} {noise:9s} {label:34s} threshold {r.threshold.iloc[0]:6.2f}")
            ax.set_xscale("log")
            ax.set_xticks(RHO_TICKS)
            ax.set_xticklabels([str(x) for x in RHO_TICKS])
            ax.set_xlim(1.8, 165)
            ax.set_ylim(-2, 102)
            if row == 1:
                ax.set_xlabel(r"$\rho_\mathrm{opt}$")
            if col == 0:
                ax.set_ylabel(f"{site_name}\npulses found [%]")
            if row == 0:
                ax.set_title(noise_name, fontsize="medium")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False, fontsize="small")
    print("->", style.save(fig, "ch6/ch6_mf_vs_de"))


if __name__ == "__main__":
    main()
