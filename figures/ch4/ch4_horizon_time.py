"""Figure 4.12 (fig:ch4-horizon-time): level of the plane wave and of all noise against the hour of the day and the month.

All data blocks at calm sea (sea states 0 to 2) with a cross-correlation peak
between storeys 2 and 3 (15 m), December 2007 left out (loud transient sound in its blocks). Level of all
noise L = 20 log10(rms of the band-passed pressure); level of the plane wave L + 10 log10(h), h = height of
the peak at 15 m (at least 1e-4). Median per 3 h (UTC, left) and per month (right), bins with at least 30
blocks, relative to the median over all blocks. Error bars: 16th to 84th percentile of the median over 1000
bootstrap samples of the runs in the bin. Grey, right axis: wind speed of the same blocks (median, same error bars).

Input: ``pipeline/interstorey.py table`` (columns run, t_s, utc, rms, ss, kn, st2_st3_h).

Usage
    python figures/ch4/ch4_horizon_time.py [--table output/interstorey_blocks.csv]
Output: <ACOUSTICS_FIGURES>/ch4/ch4_horizon_time.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustics import style

MIN_BLOCKS = 30
N_BOOT = 1000


def calm_blocks(df):
    """The blocks of the figure with their levels, hour bin and month."""
    g = df[df.st2_st3_h.notna() & (df.rms > 0) & (df.ss <= 2) & (df.ss >= 0)].copy()
    t = pd.to_datetime(g.utc)
    g = g[~((t.dt.year == 2007) & (t.dt.month == 12))].copy()
    g["L"] = 20 * np.log10(g.rms)
    g["Lh"] = g.L + 10 * np.log10(g.st2_st3_h.clip(lower=1e-4))
    t = pd.to_datetime(g.utc) + pd.to_timedelta(g.t_s, unit="s")
    g["hour"] = t.dt.hour // 3 * 3 + 1.5
    g["month"] = t.dt.month
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", default="output/interstorey_blocks.csv", help="output of pipeline/interstorey.py table")
    a = ap.parse_args()
    g = calm_blocks(pd.read_csv(a.table))
    L0, H0 = g.L.median(), g.Lh.median()
    print(f"{len(g)} calm-sea blocks")

    def boot(v):
        """16th and 84th percentile of the median over bootstrap samples of the runs (seed = number of blocks)."""
        rr = g.loc[v.index, "run"].to_numpy()
        w = v.to_numpy()
        runs = np.unique(rr)
        per = [w[rr == r] for r in runs]
        rng = np.random.default_rng(len(w))
        bs = [np.median(np.concatenate([per[i] for i in rng.integers(0, len(runs), len(runs))])) for _ in range(N_BOOT)]
        return np.percentile(bs, 16), np.percentile(bs, 84)

    style.setup()
    w_in = 0.75 * style.TEXT_WIDTH_IN
    fig, axs = plt.subplots(1, 2, figsize=(w_in, w_in * 0.52), sharey=True)
    eb = dict(ms=3, capsize=2, elinewidth=0.8)
    for ax, col, xlabel in [(axs[0], "hour", "hour of the day [UTC]"), (axs[1], "month", "month")]:
        q = g.groupby(col).agg(n=("L", "size"), L=("L", "median"), Lh=("Lh", "median"),
                               L16=("L", lambda v: boot(v)[0]), L84=("L", lambda v: boot(v)[1]),
                               h16=("Lh", lambda v: boot(v)[0]), h84=("Lh", lambda v: boot(v)[1]))
        q = q[q.n >= MIN_BLOCKS]
        if col == "month":
            q = q.reindex(range(1, 13))          # months without data stay empty: the line is broken there
        ax.errorbar(q.index, q.L - L0, yerr=[q.L - q.L16, q.L84 - q.L], fmt="-o", color=style.DATA, label="all noise", **eb)
        ax.errorbar(q.index, q.Lh - H0, yerr=[q.Lh - q.h16, q.h84 - q.Lh], fmt="-o", color=style.PLANE_WAVE_COLOUR,
                    label="plane wave", **eb)
        qw = g.groupby(col).agg(w=("kn", "median"), w16=("kn", lambda v: boot(v)[0]),
                                w84=("kn", lambda v: boot(v)[1])).reindex(q.index)
        ax2 = ax.twinx()
        ax2.errorbar(q.index, qw.w, yerr=[qw.w - qw.w16, qw.w84 - qw.w], fmt="--s", color="0.5", ms=2.5, lw=0.9,
                     capsize=2, elinewidth=0.7, label="wind speed")
        ax2.set_ylim(0, 12)
        ax2.spines["right"].set_visible(True)
        if col == "month":
            ax2.set_ylabel("wind speed [kn]")
        else:
            ax2.set_yticklabels([])
            wind_axis = ax2
        ax.set_xlabel(xlabel)
        print(col, "| n | plane wave | all noise [dB]:",
              "  ".join(f"{i:g}: {int(r.n)} | {r.Lh - H0:+.1f} | {r.L - L0:+.1f}" for i, r in q.dropna().iterrows()))
    axs[0].set_xticks(range(0, 25, 6))
    axs[1].set_xticks(range(2, 13, 2))
    axs[0].set_ylabel("level relative to the median [dB]")
    hA, lA = axs[0].get_legend_handles_labels()
    hB, lB = wind_axis.get_legend_handles_labels()
    axs[0].legend(hA + hB, lA + lB, fontsize=8, loc="upper center")
    print("->", style.save(fig, "ch4/ch4_horizon_time"))


if __name__ == "__main__":
    main()
