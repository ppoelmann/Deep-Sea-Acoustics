"""Figure fig:ch5-dagnacht: AMADEUS click trains per hour of sound in each hour of the day (UTC); left the
fast trains (interval < 0.3 s), right the slow trains (interval >= 0.3 s, centroid < 15 kHz). The hour is that
of the scanned block of 8 s in which the train starts (acoustics.catalogue.at_event); live time per hour is
the summed length of the blocks in that UTC hour. Error bars sqrt(n)/T (Poisson).

Input: amadeus_trains.csv and amadeus_blocks.pkl of ``pipeline/catalogue.py``.

Usage
    python figures/ch5/ch5_click_trains_per_hour.py [--events output/events]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_click_trains_per_hour.{png,pdf}
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustics import catalogue, groups, style

COLOUR = {"fast": "#0f766e", "slow": "#be185d"}
NIGHT = list(range(18, 24)) + list(range(0, 6))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", default="output/events", help="output folder of pipeline/catalogue.py")
    a = ap.parse_args()
    B = pd.read_pickle(os.path.join(a.events, "amadeus_blocks.pkl"))
    tr = pd.read_csv(os.path.join(a.events, "amadeus_trains.csv"))
    kind = np.where(tr.ici < groups.FAST_ICI_S, "fast", np.where(tr.f_centroid < groups.SLOW_MAX_HZ, "slow", "x"))
    hour = catalogue.at_event(tr.rename(columns={"t0": "t_event_s"}), B).hour_utc.to_numpy()
    T = B.groupby("hour_utc").T_s.sum().reindex(range(24), fill_value=0) / 3600
    has = hour >= 0
    print(f"{len(tr)} trains (fast {(kind == 'fast').sum()}, slow {(kind == 'slow').sum()}, other {(kind == 'x').sum()}); "
          f"{int(has.sum())} in a scanned block of a run with a start time; {len(B)} blocks, {B.T_s.sum() / 3600:.2f} h, "
          f"{B.run.nunique()} runs; hours of sound per UTC hour {T.min():.2f} to {T.max():.2f}")

    style.setup()
    fig, axs = plt.subplots(1, 2, figsize=style.figsize("full", 0.4))
    for ax, s in zip(axs, ("fast", "slow")):
        n = pd.Series(hour[(kind == s) & has].astype(int)).value_counts().reindex(range(24), fill_value=0)
        r = n / T
        ax.bar(np.arange(24) + 0.5, r, width=0.85, color=COLOUR[s], yerr=np.sqrt(n) / T,
               error_kw=dict(lw=0.6, capsize=1, ecolor="0.3"))
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 6))
        ax.set_xlabel("hour of the day (UTC)")
        print(f"{s} click trains: {int(n.sum())} trains with an hour; per UTC hour [trains per hour of sound]: "
              + " ".join(f"{v:.1f}" for v in r)
              + f"; highest {r.max():.1f} at {int(r.idxmax())} h, lowest {r.min():.2f} at {int(r.idxmin())} h; 18 to 05 h: "
              f"{100 * n[NIGHT].sum() / n.sum():.0f} % of the trains in {100 * T[NIGHT].sum() / T.sum():.0f} % of the time")
    axs[0].set_ylabel(r"trains per hour of sound [h$^{-1}$]")
    fig.tight_layout()
    print("->", style.save(fig, "ch5/ch5_click_trains_per_hour"))


if __name__ == "__main__":
    main()
