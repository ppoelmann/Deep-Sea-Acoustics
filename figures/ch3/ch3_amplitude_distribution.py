"""Figure 3.11 (fig:ch3-amplitude): distribution of the pressure for a clean recording and for one
with transients, against a Gaussian.

Run 34684 (9 June 2008, sea state 1), hydrophone 12880 of storey 6: data block 3 (clean) and data
block 0 (with transients). The pressure (flat 145 dB re 1 uPa/V) is band-passed from 3 to 50 kHz
(fourth-order Butterworth, forward and backward) and divided by a robust standard deviation,
1.4826 times the median absolute deviation. A data block starts after a gap of more than 0.12 s.

Input: the extracted run (``ACOUSTICS_EXTRACTED``, :func:`acoustics.data.load_run`).

Usage: python figures/ch3/ch3_amplitude_distribution.py [--run Antares_034684]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.special import erfc

from acoustics import data, style

SENSOR = 12880
BLOCK_GAP_S = 0.12
BAND_HZ = (3e3, 50e3)
BLOCKS = ((3, "clean data", style.DATA), (0, "data with transients", "#c0392b"))


def block_pressure(run, wf, i):
    """Band-passed pressure in Pa of data block i of one hydrophone."""
    t0 = run.blocks[:, 0]
    gap = np.where(np.diff(t0) > BLOCK_GAP_S)[0]
    start = np.concatenate([[0], gap + 1])
    end = np.concatenate([gap, [len(t0) - 1]])
    x = data.volt_to_pa(wf[start[i]:end[i] + 1].reshape(-1).astype(float) * run.vscale)
    sos = signal.butter(4, BAND_HZ, btype="band", fs=run.fs, output="sos")
    return signal.sosfiltfilt(sos, x - x.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="Antares_034684", help="run name or directory")
    a = ap.parse_args()
    run = data.load_run(a.run, mmap=True)
    wf = run.waveforms[run.index(SENSOR)]

    style.setup()
    fig, ax = plt.subplots(figsize=style.figsize("two_thirds", 0.62))
    bins = np.linspace(-12, 12, 241)
    centres = 0.5 * (bins[1:] + bins[:-1])
    for i, label, colour in BLOCKS:
        x = block_pressure(run, wf, i)
        s = 1.4826 * np.median(np.abs(x - np.median(x)))
        h, _ = np.histogram(x / s, bins=bins, density=True)
        ax.step(centres, h, where="mid", color=colour, lw=1.0, label=label)
        for k in (4, 6, 8):
            print(f"{label}: fraction beyond {k} sigma {np.mean(np.abs(x / s) > k):.2e} "
                  f"(Gaussian {erfc(k / np.sqrt(2)):.1e})")
    g = np.linspace(-12, 12, 400)
    ax.plot(g, np.exp(-g ** 2 / 2) / np.sqrt(2 * np.pi), color=style.GREY, ls="--", lw=0.9, label="Gaussian")
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 1)
    ax.set_xlim(-12, 12)
    ax.set_xlabel(r"pressure / $\sigma$")
    ax.set_ylabel("probability density")
    ax.grid(True, color="0.93", lw=0.4)
    ax.set_axisbelow(True)
    fig.legend(loc="outside lower center", ncol=3)
    print("->", style.save(fig, "ch3/ch3_amplitude_distribution"))


if __name__ == "__main__":
    main()
