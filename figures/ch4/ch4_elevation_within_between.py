"""Figure 4.10 (fig:ch4-needles): elevation of the horizontal lobe at three distances, per data block.

Blocks at calm sea (sea states 0 to 2) whose highest cross-correlation peak exceeds 0.05 on all three
baselines. Per block the elevation of the highest peak (1.5 to 9 kHz): top within storey 2 (0.86 m), middle
storeys 2 and 3 (15 m), bottom storeys 2 and 6 (125 m). Bars are percentages of all these blocks, also of
those outside the axis (-20 to +50 deg).

Input: ``pipeline/interstorey.py table`` (columns ss, st2_h, st2_el, st2_st3_h, st2_st3_el, st2_st6_h, st2_st6_el).

Usage
    python figures/ch4/ch4_elevation_within_between.py [--table output/interstorey_blocks.csv]
Output: <ACOUSTICS_FIGURES>/ch4/ch4_elevation_within_between.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustics import style

LO, HI = -20, 50
MIN_PEAK = 0.05
SERIES = (("st2", "within a storey, 0.86 m", style.DATA, 2.0), ("st2_st3", "between storeys, 15 m", "#c2410c", 1.0),
          ("st2_st6", "between storeys, 125 m", "#e08a4f", 1.0))     # (baseline, label, colour, bin width in deg)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", default="output/interstorey_blocks.csv", help="output of pipeline/interstorey.py table")
    a = ap.parse_args()
    df = pd.read_csv(a.table)
    sel = df[(df.ss <= 2) & (df.st2_h > MIN_PEAK) & (df.st2_st3_h > MIN_PEAK) & (df.st2_st6_h > MIN_PEAK)]
    print(f"{len(sel)} blocks at calm sea with a highest peak above {MIN_PEAK} on all three baselines ({sel.run.nunique()} runs)")

    style.setup()
    fig, axs = plt.subplots(3, 1, figsize=style.figsize("two_thirds", 1.05), sharex=True)
    for ax, (k, label, colour, width) in zip(axs, SERIES):
        v = sel[k + "_el"].values
        ok = np.isfinite(v)
        print(f"   {label}: median {np.nanmedian(v):+.1f} deg, quartiles {np.nanpercentile(v, 25):+.1f} / {np.nanpercentile(v, 75):+.1f}")
        ax.hist(v[ok], bins=np.arange(LO, HI + 0.1, width), weights=np.full(ok.sum(), 100 / len(v)), color=colour, label=label)
        ax.set_ylabel("blocks [%]")
        ax.legend(loc="upper right", fontsize=7)
        ax.set_xlim(LO, HI)
    axs[-1].set_xlabel(style.ELEV_LABEL)
    print("->", style.save(fig, "ch4/ch4_elevation_within_between"))


if __name__ == "__main__":
    main()
