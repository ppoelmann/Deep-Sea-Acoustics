"""Figure 5.15 (fig:ch5-trein-voorbeeld): one click train at AMADEUS, recorded pressure (top,
1-70 kHz) and its spectrogram (bottom; Hann 1024, 75 % overlap, colour range the 1st to 99.9th
percentile of the levels between 1 and 70 kHz), from 0.25 s before the first to 0.25 s after the
last click.

The thesis shows train 307 of the six-hydrophone click-train table: Antares_031531, hydrophone
12880, 30 clicks from t = 7200.5328 s to 7203.3404 s (first and last click). The choice of the
train from that table is not part of this repository; the train is given by its run and times.

Input: the extracted run (``ACOUSTICS_EXTRACTED``).

Usage
    python figures/ch5/ch5_click_train_example.py [RUN T_FIRST_S T_LAST_S]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_click_train_example.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram

from acoustics import catalogue, deepextractor as de, style

FS = de.FS
MARGIN_S = 0.25
NFFT = 1024


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", nargs="?", default="Antares_031531")
    ap.add_argument("t_first", nargs="?", type=float, default=7200.532756444444)
    ap.add_argument("t_last", nargs="?", type=float, default=7203.340367555556)
    a = ap.parse_args()

    t_mid = 0.5 * (a.t_first + a.t_last)
    n = int(round((a.t_last - a.t_first + 2 * MARGIN_S) * FS))
    clip, i_mid = catalogue.event_window(a.run, t_mid, window_s=n / FS)
    t_begin = t_mid - i_mid / FS
    x = de.band_limit(clip, FS)
    tt = t_begin + np.arange(len(x)) / FS - a.t_first
    f, tsp, S = spectrogram(x, fs=FS, window="hann", nperseg=NFFT, noverlap=3 * NFFT // 4, scaling="density", mode="psd")
    fk, tsp, level = f / 1e3, tsp + tt[0], 10 * np.log10(S / 1e-12 + 1e-30)
    lo, hi = np.percentile(level[(fk >= 1) & (fk <= 70)], [1, 99.9])
    m = 1.1e3 * np.abs(x).max()
    print(f"{a.run}: window from {t_begin:.4f} s, {n / FS:.3f} s; colour range {lo:.1f} to {hi:.1f} dB re 1 uPa^2/Hz")

    style.setup()
    fig = plt.figure(figsize=style.figsize("full", 0.38))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.025], height_ratios=[1, 1.3])
    ax = fig.add_subplot(gs[0, 0])
    asp = fig.add_subplot(gs[1, 0], sharex=ax)
    cax = fig.add_subplot(gs[1, 1])
    ax.plot(tt, 1e3 * x, color=style.DATA, lw=0.5)
    ax.set_ylim(-m, m)
    ax.set_ylabel("$p$ [mPa]")
    ax.tick_params(labelbottom=False)
    im = asp.pcolormesh(tsp, fk, level, shading="auto", cmap="viridis", vmin=lo, vmax=hi, rasterized=True)
    asp.set_ylim(0, 70)
    asp.set_xlim(tt[0], tt[-1])
    asp.set_ylabel("$f$ [kHz]")
    asp.set_xlabel("time from the first click [s]")
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"PSD [dB re 1 $\mu$Pa$^2$/Hz]")
    fig.align_ylabels([ax, asp])
    print("->", style.save(fig, "ch5/ch5_click_train_example"))


if __name__ == "__main__":
    main()
