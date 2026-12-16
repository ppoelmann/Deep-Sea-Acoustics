"""Figure 5.8 (fig:ch5-scramble): one recorded AMADEUS noise segment and the same segment with
random Fourier phases (the same amplitude spectrum, no transients).

Per column the waveform in units of the rms of the recorded segment (band 1-70 kHz); the thesis
figure has the waveform row only since 13 Dec 2026 (the spectrogram row was removed). The segment is, of
the first 300 odd-numbered held-out rows, the one with the fifth-highest kurtosis; the phases are
those of the matched-filter comparison (``acoustics.neutrino.scramble`` with the row as seed).

Input: the AMADEUS injection noise (``pipeline/noise_segments.py subset``, read through
``acoustics.data.noise_segments``; set ``ACOUSTICS_NOISE_AMADEUS``).

Usage
    python figures/ch5/ch5_scramble_example.py
Output: <ACOUSTICS_FIGURES>/ch5/ch5_scramble_example.{png,pdf}
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from scipy.signal import butter, sosfiltfilt
from scipy.stats import kurtosis

from acoustics import data, neutrino, style

FS = neutrino.FS
COLUMNS = ("recorded", "random phases")


def main():
    segs, rows = data.noise_segments("amadeus", held_out=True)
    sos = butter(4, [1000, 70000], "band", fs=FS, output="sos")
    ranked = sorted((kurtosis(sosfiltfilt(sos, np.asarray(segs[j], float))), j) for j in rows[1::2][:300])
    j = ranked[-5][1]
    raw = np.asarray(segs[j], float)
    x = sosfiltfilt(sos, raw)
    y = sosfiltfilt(sos, neutrino.scramble(raw, int(j)))
    s = np.std(x)
    x, y = x / s, y / s
    lim = 1.05 * np.abs(x).max()
    print(f"row {j}: kurtosis recorded {kurtosis(x, fisher=False):.1f}, random phases {kurtosis(y, fisher=False):.2f}")

    style.setup()
    fig, axs = plt.subplots(1, 2, figsize=style.figsize("full", 0.24), sharex=True, sharey=True)
    fmt = FuncFormatter(lambda v, _: f"{v:g}")   # no trailing zeros: the labels of the two columns do not touch
    for c, (name, v) in enumerate(zip(COLUMNS, (x, y))):
        axs[c].plot(np.arange(len(v)) / FS, v, lw=0.4, color=style.DATA, rasterized=True)
        axs[c].set_ylim(-lim, lim)
        axs[c].set_xlim(0, len(v) / FS)
        axs[c].set_xlabel(f"time, {name} [s]")
        axs[c].xaxis.set_major_formatter(fmt)
    axs[0].set_ylabel(r"$p$ [rms]")
    print("->", style.save(fig, "ch5/ch5_scramble_example"))


if __name__ == "__main__":
    main()
