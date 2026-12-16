"""Figure 4.7 (fig:ch4-coh-seastate, fig:ch4-coh-between): coherence |gamma| against frequency per distance, calm and rough sea.

|gamma| of the six classes of pairs (within a storey: vertical, horizontal, diagonal; between storeys:
15, 110 and 125 m), per frequency the median over the runs at calm sea (sea states 0 to 2, left) and rough
sea (4 to 6, right). Per run and class the debiased |gamma|^2 (within a storey the 8.2 ms window,
|gamma|^2 - 1/L; between storeys the 131 ms window), negative values set to 0, square root per run; then
the median over the runs (the median commutes with the root), smoothed over 4 bins (0.5 kHz) within a
storey and over 8 bins of 122 Hz (1 kHz) between storeys. Dotted: 1.5 kHz, the lower edge of the band of
Chapter 3. Printed: per run the root of the band mean of the debiased |gamma|^2 in 1.5-9, 10-25 and
70-100 kHz (the floor), median over the runs.

Input: ``pipeline/coherence.py reduce`` (keys GW, GB, f2, f32, ss, classes).

Usage
    python figures/ch4/ch4_coh_vs_frequency_seastate.py [--coherence output/coherence_per_run.npz]
Output: <ACOUSTICS_FIGURES>/ch4/ch4_coh_abs_vs_frequency_seastate_median.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from acoustics import style

COLOURS = ["#08306b", "#2171b5", "#6baed6", "#c2410c", "#f0b98d", "#e08a4f"]   # 15 m and 125 m as in Figs. 4.11, 4.12
GROUPS = {"calm": (0, 1, 2), "rough": (4, 5, 6)}


def smooth(y, n):
    return np.convolve(y, np.ones(n) / n, mode="same")


def band_abs(G2, f, lo, hi):
    """Per run and class the root of the band mean of the debiased |gamma|^2 between lo and hi kHz."""
    m = (f >= lo) & (f <= hi)
    return np.sqrt(np.clip(np.nanmean(G2[:, :, m], axis=2), 0, None))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--coherence", default="output/coherence_per_run.npz", help="output of pipeline/coherence.py reduce")
    a = ap.parse_args()
    z = np.load(a.coherence)
    classes = [str(k) for k in z["classes"]]
    ss, GW2, GB2 = z["ss"], z["GW"], z["GB"]
    f2, f32 = z["f2"] / 1e3, z["f32"] / 1e3
    GW, GB = np.sqrt(np.clip(GW2, 0, None)), np.sqrt(np.clip(GB2, 0, None))

    print("per run root of the band mean of debiased |gamma|^2, median over runs: "
          "1.5-9 kHz | 10-25 kHz | 70-100 kHz (floor)")
    for G2, f, off in ((GW2, f2, 0), (GB2, f32, 3)):
        b1, b2, b3 = band_abs(G2, f, 1.5, 9), band_abs(G2, f, 10, 25), band_abs(G2, f, 70, 100)
        for g in ("calm", "rough"):
            m = np.isin(ss, GROUPS[g])
            for k in range(3):
                print(f"  {g:5s} {classes[k + off]:18s}: {np.nanmedian(b1[m, k]):.4f} | "
                      f"{np.nanmedian(b2[m, k]):.4f} | {np.nanmedian(b3[m, k]):.4f}")

    style.setup()
    fig, axs = plt.subplots(1, 2, figsize=style.figsize("full", 0.42), sharey=True)
    for ax, g in zip(axs, GROUPS):
        m = np.isin(ss, GROUPS[g])
        for k in range(3):
            y = smooth(np.nanmedian(GW[m, k], axis=0), 4)
            sel = (f2 <= 25) & (y > 0)
            ax.plot(f2[sel], y[sel], color=COLOURS[k], label=classes[k])
        for k in range(3):
            y = smooth(np.nanmedian(GB[m, k], axis=0), 8)
            sel = (f32 <= 25) & (f32 > 0.4)
            y = np.where(y > 0, y, np.nan)
            ax.plot(f32[sel], y[sel], color=COLOURS[k + 3], label=classes[k + 3])
        ax.axvline(1.5, color="0.45", lw=0.7, ls=":", zorder=1)
        ax.set_yscale("log")
        ax.set_xlim(0, 25)
        ax.set_ylim(1e-2, 1)
        ax.set_xlabel(style.FREQ_LABEL)
    axs[0].set_ylabel(r"$|\gamma|$")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside right center", fontsize=7)
    print("->", style.save(fig, "ch4/ch4_coh_abs_vs_frequency_seastate_median"))


if __name__ == "__main__":
    main()
