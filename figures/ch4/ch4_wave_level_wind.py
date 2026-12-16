"""Figure 4.12 (fig:ch4-horizon-wind): level of the plane wave of the horizontal lobe against wind speed at 3, 5, 7 and 9 kHz.

Per run and frequency (band of 1 kHz): the share of the noise power that storeys 15 m apart have in common,
|gamma| = sqrt(|gamma|^2) of the per-run coherence between storeys (class 15 m, the curves of Figure 4.6,
at least 1e-8); the level of all noise, the spectrum of storey 6 (median over its six hydrophones of the
median over the clean timeslices) averaged in power over the band; the level of the plane wave = level of
all noise + 10 log10(share). Points: median over the runs per 3 kn of wind (kn_blocks, bins with at least 30
runs); solid with error bars the plane wave, dashed all noise. Error bars: 16th to 84th percentile of the
median over 1000 bootstrap samples of the runs (one generator, seed 1, drawn in the order of the curves).

Input: ``pipeline/coherence.py reduce`` (GB, f32, run), ``pipeline/psd.py amadeus-merge`` (psd_clean_median),
wind speed per run from ``acoustics.data.run_conditions``.

Usage
    python figures/ch4/ch4_wave_level_wind.py [--coherence output/coherence_per_run.npz] [--psd output/psd_amadeus_per_run.npz]
Output: <ACOUSTICS_FIGURES>/ch4/ch4_wave_level_wind_frequencies_one_panel.{png,pdf}
"""
import argparse
import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from acoustics import data, style

FREQUENCIES_KHZ = (3, 5, 7, 9)
COLOURS = [plt.cm.plasma(x) for x in (0.0, 0.33, 0.6, 0.82)]
MIN_RUNS = 30
N_BOOT = 1000
STOREY6_LCM = 1288


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--coherence", default="output/coherence_per_run.npz", help="output of pipeline/coherence.py reduce")
    ap.add_argument("--psd", default="output/psd_amadeus_per_run.npz", help="output of pipeline/psd.py amadeus-merge")
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)       # empty bands and runs give NaN
    C = np.load(a.coherence)
    runs = [int(r) for r in C["run"]]
    g15 = C["GB"][:, 0, :]
    fc = C["f32"] / 1e3
    z = np.load(a.psd)
    fp = z["freqs"] / 1e3
    st6 = [i for i, s in enumerate(z["sensors"]) if s // 10 == STOREY6_LCM]
    P6 = np.nanmedian(z["psd_clean_median"][:, st6, :], axis=1)
    row = {int(r): i for i, r in enumerate(z["run_num"])}
    kn = data.run_conditions()["kn_blocks"].reindex(runs).to_numpy(float)
    ok = np.array([r in row for r in runs]) & np.isfinite(kn)
    idx = np.array([row.get(r, 0) for r in runs])
    rng = np.random.default_rng(1)

    def median_err(x):
        bs = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(N_BOOT)]
        return np.median(x), np.percentile(bs, 16), np.percentile(bs, 84)

    style.setup()
    fig, ax = plt.subplots(figsize=style.figsize("two_thirds", 0.68))
    eb = dict(ms=3, capsize=2, elinewidth=0.7)
    h_wave = []
    for F, colour in zip(FREQUENCIES_KHZ, COLOURS):
        bc = (fc >= F - 0.5) & (fc <= F + 0.5)
        bp = (fp >= F - 0.5) & (fp <= F + 0.5)
        share = np.sqrt(np.clip(np.nanmean(g15[:, bc], 1), 1e-8, None))
        L = 10 * np.log10(np.nanmean(10 ** (P6[idx][:, bp] / 10), 1))
        W = L + 10 * np.log10(share)
        rows = []
        for lo in np.arange(0, 36, 3.0):
            m = ok & (kn >= lo) & (kn < lo + 3) & np.isfinite(L) & np.isfinite(W)
            if m.sum() >= MIN_RUNS:
                rows.append((lo + 1.5, *median_err(L[m]), *median_err(W[m])))
        R = np.array(rows)
        ax.plot(R[:, 0], R[:, 1], "--s", color=colour, lw=1.1, ms=2.5, label=f"all noise, {F} kHz")
        h_wave.append(ax.errorbar(R[:, 0], R[:, 4], yerr=[R[:, 4] - R[:, 5], R[:, 6] - R[:, 4]], fmt="-o", color=colour,
                                  label=f"plane wave, {F} kHz", **eb))
        print(f"{F} kHz: " + "  ".join(f"{r[0]:g} kn: all {r[1]:.1f}, wave {r[4]:.1f}" for r in R))
    ax.set_xlabel("wind speed [kn]")
    ax.set_ylabel(r"level [dB re 1 $\mu$Pa$^2$/Hz]")
    ax.set_xlim(0, 28.5)
    kinds = [Line2D([], [], color="0.3", ls="-", marker="o", ms=3), Line2D([], [], color="0.3", ls="--", marker="s", ms=2.5)]
    ax.legend(h_wave + kinds, [f"{F} kHz" for F in FREQUENCIES_KHZ] + ["plane wave", "all noise"], ncol=3, fontsize=8,
              loc="upper left")
    print("->", style.save(fig, "ch4/ch4_wave_level_wind_frequencies_one_panel"))


if __name__ == "__main__":
    main()
