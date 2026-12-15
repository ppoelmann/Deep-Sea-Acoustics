"""Figure B.1 (fig:appB-classes): one example of each of the five classes of simulated transients
used in the training of DeepExtractor (chirp, sine, sine-Gaussian, Gaussian pulse, ringdown).

Drawn with the generators of the training (``acoustics.training``: the DeepExtractor library
functions and ``ringdown_band``) at 144 kHz, 1 ms long, with frequencies between 2 and 15 kHz for
readability (the training draws 1 to 60 kHz and 0.03 to 30 ms). Amplitude normalised to its
maximum; fixed seed, so these are examples, not the training set. Layout after Dooney et al.
(2025), Fig. 3. No data.

Usage
    python figures/appendix/chB_injection_classes.py
Output: <ACOUSTICS_FIGURES>/appendix/chB_injection_classes.{png,pdf}
"""
import matplotlib.pyplot as plt
import numpy as np
from deepextractor.generation.glitch_functions import (
    generate_chirp, generate_gaussian_pulse, generate_sine, generate_sine_gaussian,
)

from acoustics import style, training

FS = 144000
DURATION_S = 1.0e-3
BAND = (2000.0, 15000.0)
SEED = 20261129


def examples():
    """[(name, waveform)] of the five classes, drawn in this order from the global numpy state."""
    lo, hi = BAND
    np.random.seed(SEED)
    gen = [("chirp", lambda: generate_chirp(DURATION_S, sample_rate=FS, f0_min=lo, f0_max=hi, f1_min=lo, f1_max=hi)[1]),
           ("sine", lambda: generate_sine(DURATION_S, sample_rate=FS, freq_min=lo, freq_max=hi)[1]),
           ("sine-Gaussian", lambda: generate_sine_gaussian(DURATION_S, sample_rate=FS, freq_min=lo, freq_max=hi)[1]),
           ("Gaussian pulse", lambda: generate_gaussian_pulse(DURATION_S, sample_rate=FS, fc_min=lo, fc_max=hi)[1]),
           ("ringdown", lambda: training.ringdown_band(DURATION_S, fs=FS, f_min=lo, f_max=hi))]
    return [(name, np.asarray(f(), float)) for name, f in gen]


def main():
    style.setup()
    fig, axs = plt.subplots(1, 5, figsize=style.figsize("full", 0.24), sharey=True)
    for ax, (name, g) in zip(axs, examples()):
        t = np.arange(len(g)) / FS * 1e3
        ax.plot(t, g / np.max(np.abs(g)), color=style.DATA, lw=0.9)
        ax.set_xlabel("time [ms]")
        ax.text(0.5, 1.02, name, transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
    axs[0].set_ylabel("amplitude")
    axs[0].set_ylim(-1.1, 1.1)
    print("->", style.save(fig, "appendix/chB_injection_classes"))


if __name__ == "__main__":
    main()
