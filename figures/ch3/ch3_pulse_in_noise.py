"""Figure 3.6 (fig:ch3-puls-ruis): the far-field neutrino pulse at 1 km in simulated Knudsen noise.

Top: the JASPER pulse of 1e11 GeV at 1 km in the plane of maximum emission. Below: the same pulse in
stationary Gaussian noise with the Knudsen PSD (Kiessling 2013, Eq. 3.3, flat below 1 kHz, absolute
level) for sea states 0, 2 and 4. The same noise realisation (seed 20261121) is used for every sea
state, so only the level changes; the pulse sits 19,622 samples before the middle of the realisation.

Input: the JASPER tables (``ACOUSTICS_JASPER``). The noise is generated in the script.

Usage: python figures/ch3/ch3_pulse_in_noise.py [--jasper DIR]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from acoustics import data, spectra, style, theory

SEA_STATES = (0, 2, 4)
SEED = 20261121
SHIFT = -19622              # samples from the middle of the realisation to the pulse
HALF_WINDOW_S = 3e-3
FLAT_BELOW_HZ = 1000.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jasper", default=data.JASPER_DIR, help="directory with the JASPER tables")
    a = ap.parse_args()

    fs, n = theory.FS, theory.N_NOISE
    h, n0, r, z = theory.illustration_pulse(a.jasper)
    h_t0 = theory.template_at_zero(h, n0)
    f_khz = np.maximum(np.fft.rfftfreq(n, 1.0 / fs), FLAT_BELOW_HZ) / 1e3
    k0 = n // 2 + SHIFT
    nv = int(HALF_WINDOW_S * fs)
    t = np.arange(-nv, nv + 1) / fs * 1e3

    print(f"pulse peak {1e3 * np.abs(h).max():.0f} mPa at r = {r:.0f} m, z = {z:+.2f} m")
    style.setup()
    fig, axes = plt.subplots(len(SEA_STATES) + 1, 1, figsize=style.figsize("full", 0.48), sharex=True, sharey=True)
    pulse = np.zeros(2 * nv + 1)
    pulse[nv - n0:nv + n0 + 1] = h
    axes[0].plot(t, pulse * 1e3, color=style.GREY, lw=0.9)
    axes[0].set_ylabel("pulse\n[mPa]")
    for ax, ss in zip(axes[1:], SEA_STATES):
        S = 10 ** (spectra.knudsen(f_khz, ss) / 10) * 1e-12          # Pa^2/Hz, one-sided
        x = theory.gaussian_noise(S, np.random.default_rng(SEED))
        x[k0 - n0:k0 + n0 + 1] += h
        _, rho_opt = theory.matched_filter(h_t0, h_t0, S)
        S0 = 10 ** ((44.5 + 30 * np.log10(1 + ss)) / 10) * 1e-12 * 1e3  # Pa^2 per kHz at 1 kHz
        rms = np.sqrt(S0 * (1 - 50 ** -0.7) / 0.7)                     # analytic rms in 1-50 kHz
        print(f"SS{ss}: noise rms 1-50 kHz {1e3 * rms:5.1f} mPa; peak/rms {np.abs(h).max() / rms:5.1f}; "
              f"rho_opt {rho_opt:6.1f}")
        ax.plot(t, x[k0 - nv:k0 + nv + 1] * 1e3, color=style.SEA_STATE_COLOUR[ss], lw=0.5)
        ax.set_ylabel(f"SS{ss}\n[mPa]")
    axes[-1].set_xlabel("time [ms]")
    axes[-1].set_xlim(t[0], t[-1])
    axes[0].set_ylim(-250, 250)
    print("->", style.save(fig, "ch3/ch3_pulse_in_noise"))


if __name__ == "__main__":
    main()
