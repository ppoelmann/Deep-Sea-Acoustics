"""Figure fig:ch5-band-level: level of recovered neutrino pulses per third-octave band (Section 5.2.4).

10 log10(E_ev / E_cev) per band: energy of the residual over the span of the event against that of the
noise-free band-limited injected pulse, median over the found pulses, at AMADEUS (left) and Pylos
(right), at peak SNR 5, 10 and 30. A pulse counts in a band only when the band holds at least 1 % of
its energy over the 18 bands; a point is drawn when at least 20 pulses count.

Input: the per-job csv files (amadeus_*.csv, pylos_*.csv) of the injection run
onzekerheid_catalogus_2026-12-11.py of the research repository; that run is not a step of this
repository, this script only plots its output.

Usage
    python figures/ch5/ch5_band_level.py --parts DIR
Output: <ACOUSTICS_FIGURES>/ch5/ch5_band_level.{png,pdf,csv}
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustics import style

BANDS = [1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000, 25000, 31500, 40000, 50000, 63000]
SNR = [5.0, 10.0, 30.0]
COLOURS = ["#9ecae1", "#4292c6", "#08306b"]
MIN_SHARE, MIN_PULSES = 0.01, 20


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--parts", required=True, help="folder of the injection run (amadeus_*.csv, pylos_*.csv)")
    a = ap.parse_args()
    files = [f for f in sorted(glob.glob(os.path.join(a.parts, "*.csv"))) if "test" not in os.path.basename(f)]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[d.found & (d.klasse == "puls")].copy()
    rows = []
    style.setup()
    fig, ax = plt.subplots(1, 2, figsize=style.figsize("full", 0.36), sharey=True)
    for axis, site in zip(ax, ["amadeus", "pylos"]):
        G = d[d.site == site]
        for s, k in zip(SNR, COLOURS):
            g = G[G.snr_inj == s]
            tot = g[[f"E_cev_{b}" for b in BANDS]].sum(axis=1)
            med = []
            for b in BANDS:
                m = g[f"E_cev_{b}"] >= MIN_SHARE * tot
                x = 10 * np.log10(g.loc[m, f"E_ev_{b}"] / g.loc[m, f"E_cev_{b}"])
                x = x[np.isfinite(x)]
                med.append(np.median(x) if len(x) >= MIN_PULSES else np.nan)
                rows.append(dict(site=site, snr_p=s, band_hz=b, n=len(x), median_db=np.median(x) if len(x) else np.nan,
                                 q16_db=np.quantile(x, .16) if len(x) else np.nan, q84_db=np.quantile(x, .84) if len(x) else np.nan))
            axis.semilogx(np.array(BANDS) / 1e3, med, "o-", ms=2.5, color=k, lw=1.2, label=fr"$\mathrm{{SNR_p}} = {s:g}$")
        axis.axhline(0, color=style.GREY, lw=0.6)
        axis.set_xlabel(style.FREQ_LABEL)
        axis.set_xticks([2, 5, 10, 20])
        axis.set_xticklabels(["2", "5", "10", "20"])
        axis.minorticks_off()
        axis.set_xlim(2, 30)
    ax[0].set_ylabel("recovered / injected [dB]")
    ax[0].set_ylim(-6, 1.5)
    ax[0].legend(loc="lower right")
    r = pd.DataFrame(rows)
    print(r[r.n >= MIN_PULSES].pivot_table(index=["site", "snr_p"], columns="band_hz", values="median_db").round(1).to_string())
    p = style.save(fig, "ch5/ch5_band_level")
    r.to_csv(p + ".csv", index=False)
    print("->", p)


if __name__ == "__main__":
    main()
