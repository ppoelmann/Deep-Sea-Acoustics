"""Figure 2.6 (fig:ch2-pulsvormen): the neutrino pulse at three positions around the shower.

Three pulses of the JASPER bank for a hadronic shower of 1e11 GeV, at grid points with amplitudes
within a factor 3: in the plane of the pancake (r = 2000 m, z = 6.6 m), beyond it (2500 m, 22.4 m)
and before it (2000 m, -18.4 m). Left: pressure against time, centred between compression and
rarefaction, interpolated ten times between the 144 kHz samples for a smooth line. Right: power
spectrum normalised to unit area.

Input: the JASPER tables (``ACOUSTICS_JASPER``, :data:`acoustics.data.JASPER_DIR`).

Usage: python figures/ch2/ch2_pulse_shapes.py [--jasper DIR]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import resample_poly

from acoustics import data, neutrino, style

ENERGY = "1e11GeV"
POSITIONS = [(2000.0, 6.6), (2500.0, 22.4), (2000.0, -18.4)]   # (r, z) in m, nearest grid points are used
COLOURS = ["#08306b", "#4292c6", "#d94801"]
UPSAMPLE = 10              # drawing only: band-limited interpolation between the 144 kHz samples
HALF_WINDOW_S = 0.4e-3
_trapz = getattr(np, "trapezoid", None) or np.trapz


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jasper", default=data.JASPER_DIR, help="directory with the JASPER tables")
    a = ap.parse_args()

    fs = neutrino.FS
    W, r, z = neutrino.load_jasper(neutrino.jasper_files(a.jasper)[ENERGY])
    n = int(HALF_WINDOW_S * fs)

    style.setup()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for (r0, z0), colour in zip(POSITIONS, COLOURS):
        i = int(np.argmin(np.abs(r - r0)))
        j = int(np.argmin(np.abs(z - z0)))
        w = np.asarray(W[i, j], float)
        label = f"$r$ = {r[i]:.0f} m, $z$ = ${z[j]:.0f}$ m"
        k = (int(np.argmax(w)) + int(np.argmin(w))) // 2       # between compression and rarefaction
        seg = resample_poly(w[k - n:k + n], UPSAMPLE, 1) * 1e3  # mPa
        t_us = (np.arange(len(seg)) / UPSAMPLE - n) / fs * 1e6
        a1.plot(t_us, seg, color=colour, lw=1.4)
        S = np.abs(np.fft.rfft(w)) ** 2
        f_khz = np.fft.rfftfreq(len(w), 1 / fs) / 1e3
        S /= _trapz(S, f_khz)
        a2.plot(f_khz, S, color=colour, lw=1.4, label=label)
        print(f"{label}: max {w.max() * 1e3:.2f} / min {w.min() * 1e3:.2f} mPa, compression to rarefaction "
              f"{1e6 * (np.argmin(w) - np.argmax(w)) / fs:.1f} us, spectrum peak {f_khz[np.argmax(S)]:.1f} kHz")
    a1.axhline(0, color="0.8", lw=0.6, zorder=0)
    a1.set_xlim(-200, 200)
    a1.set_xticks([-200, -100, 0, 100, 200])
    a1.set_xlabel(r"time [$\mu$s]")
    a1.set_ylabel("pressure [mPa]")
    a2.set_xlim(0, 50)
    a2.set_ylim(0, None)
    a2.set_xlabel(style.FREQ_LABEL)
    a2.set_ylabel(r"power fraction [kHz$^{-1}$]")
    a2.legend(loc="upper right")
    print("->", style.save(fig, "ch2/ch2_pulse_shapes"))


if __name__ == "__main__":
    main()
