"""Figure B.3 (fig:appB-bursts): six of the noise bursts of the mismatch test of Section 5.2.1.

Band-limited Gaussian noise under a Gaussian envelope, drawn as in the mismatch test
(``acoustics.validation.mismatch_bursts``); the figure shows the first five of the twelve and
nb11, the burst of Figure 5.6. No data, no network.

Usage
    python figures/appendix/chB_noise_bursts.py
Output: <ACOUSTICS_FIGURES>/appendix/chB_noise_bursts.{png,pdf}
"""
import matplotlib.pyplot as plt
import numpy as np

from acoustics import style, validation

FS = validation.FS
SHOWN = ["nb00", "nb01", "nb02", "nb03", "nb04", "nb11"]


def main():
    bursts = validation.mismatch_bursts()
    style.setup()
    fig, axs = plt.subplots(2, 3, figsize=style.figsize("full", 0.5), sharey=True)
    for ax, k in zip(axs.flat, SHOWN):
        b = bursts[k]
        g = b["g"]
        t = (np.arange(len(g)) - np.argmax(np.abs(g))) / FS * 1e3
        ax.plot(t, g, color="#156082", lw=0.8)
        half = max(1.2, 4 * b["T"] * 1e3)
        ax.set_xlim(-half, half)
        print(f"{k}: f0 {b['f0'] / 1e3:.1f} kHz, envelope sigma {b['T'] * 1e3:.3f} ms, "
              f"bandwidth {b['B'] / 1e3:.1f} kHz, Q {b['q']:.1f}, cycles {b['cyc']:.1f}")
    for ax in axs[1]:
        ax.set_xlabel("time [ms]")
    for ax in axs[:, 0]:
        ax.set_ylabel("amplitude")
    fig.tight_layout()
    print("->", style.save(fig, "appendix/chB_noise_bursts"))


if __name__ == "__main__":
    main()
