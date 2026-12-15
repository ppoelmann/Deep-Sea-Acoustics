"""Figure fig:ch5-omgeving: events per hour above a DE SNR of 5 against the sea state (left) and the
hour of the day (right), one line per site.

AMADEUS (hydrophone 12880): every event gets the sea state and the UTC hour of its scanned block of
8 s; rate = events of the blocks of a bin / their live time; error bar 16 to 84 % over 1000
resamples of the runs with blocks in the bin (seed 1). Pylos: per shard of 30 min the events and the
live time, with the sea state and the hour of the middle of the shard (file-name time read as UTC);
error bar 16 to 84 % over 1000 resamples of the WAV files with shards in the bin (seed 1). The hour
axis is shifted by half an hour to the middle of the bin.

Input: amadeus_12880.pkl, amadeus_blocks.pkl, pylos_shards.csv of ``pipeline/catalogue.py``.

Usage
    python figures/ch5/ch5_rate_environment.py [--events output/events]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_rate_environment.{png,pdf}, ch5_rate_environment.csv
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd

from acoustics import catalogue, style

SNR = 5.0
NAME = {"amadeus": "AMADEUS", "pylos": "Pylos"}


def table(events):
    c = pd.read_pickle(os.path.join(events, "amadeus_12880.pkl"))[["run", "t_event_s", "snr_peak"]]
    B = pd.read_pickle(os.path.join(events, "amadeus_blocks.pkl"))
    A = catalogue.rate_table(c, B, snr_min=SNR).assign(site="amadeus")
    S = catalogue.read_shards(os.path.join(events, "pylos_shards.csv"))
    P = catalogue.shard_rate_table(S, n_col="n5").assign(site="pylos")
    mean = {"amadeus": A[A.axis == "ss"].events.sum() / A[A.axis == "ss"].hours.sum(),
            "pylos": S.n5.sum() / S.T_s.sum() * 3600}
    return pd.concat([A, P], ignore_index=True), mean


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", default="output/events", help="output folder of pipeline/catalogue.py")
    a = ap.parse_args()
    D, mean = table(a.events)
    style.setup()
    fig, axs = plt.subplots(1, 2, figsize=style.figsize("full", 0.42), sharey=True, gridspec_kw={"width_ratios": (1, 1.45)})
    for ax, axis, dx in ((axs[0], "ss", 0.0), (axs[1], "hour_utc", 0.5)):
        for s, mk in (("amadeus", "o-"), ("pylos", "s-")):
            d = D[(D.site == s) & (D.axis == axis)].sort_values("bin")
            ax.errorbar(d.bin + dx, d.per_hour, yerr=(d.per_hour - d.p16, d.p84 - d.per_hour), fmt=mk, ms=3, lw=0.9,
                        color=style.SITE_COLOUR[s], capsize=1.5, label=NAME[s])
    axs[0].set_yscale("log")
    axs[0].set_ylabel(r"events [h$^{-1}$]")
    axs[0].set_ylim(50, 30000)
    axs[0].set_xticks(range(7))
    axs[0].set_xticklabels([f"SS{s}" for s in range(7)])
    axs[0].set_xlim(-0.4, 6.4)
    axs[0].set_xlabel("sea state")
    axs[1].set_xlim(0, 24)
    axs[1].set_xticks(range(0, 25, 6))
    axs[1].set_xlabel("hour of the day (UTC)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2)
    p = style.save(fig, "ch5/ch5_rate_environment", dpi=200)
    D.to_csv(p + ".csv", index=False)
    print("->", p)
    print("mean rate per hour:", {k: round(v) for k, v in mean.items()})
    for s in NAME:
        for axis in ("ss", "hour_utc"):
            d = D[(D.site == s) & (D.axis == axis)].sort_values("bin")
            print(f"{NAME[s]}, {axis}: " + " / ".join(f"{v:.0f}" for v in d.per_hour)
                  + f"   hours per bin {d.hours.min():.1f} to {d.hours.max():.1f}")


if __name__ == "__main__":
    main()
