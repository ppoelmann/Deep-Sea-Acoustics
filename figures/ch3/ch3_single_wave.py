"""Figure 3.8 (fig:ch3-enkele-golf): one plane wave from an elevation of 30 deg on a vertical pair.

Left: the coherence gamma = exp(2 pi i f tau_d mu), real (solid) and imaginary (dashed) part, against
the frequency in units of 1/tau_d (tau_d = d/c). Right: the cross-correlation against tau/tau_d, the
Fourier transform of the coherence over the band 0 to 10/tau_d with a Hann taper that falls from 1
at f = 0 to 0 at the top of the band, normalised to its maximum; one peak at tau/tau_d = sin(30 deg).
Both axes are dimensionless.

Input: none (analytic).

Usage: python figures/ch3/ch3_single_wave.py
"""
import matplotlib.pyplot as plt
import numpy as np

from acoustics import style

ELEVATION_DEG = 30.0
F_MAX = 10.0                # top of the band, in units of 1/tau_d


def main():
    mu = np.sin(np.radians(ELEVATION_DEG))
    x = np.linspace(0.0, F_MAX, 4001)                    # f * tau_d
    g = np.exp(2j * np.pi * x * mu)
    taper = np.hanning(2 * len(x) - 1)[len(x) - 1:]      # falling half of a Hann window
    t = np.linspace(-1.0, 1.0, 2001)                     # tau / tau_d
    psi = np.real((g * taper)[None, :] * np.exp(-2j * np.pi * x[None, :] * t[:, None])).sum(1)
    psi /= psi.max()
    print(f"mu = {mu:.3f}; peak of the cross-correlation at tau/tau_d = {t[np.argmax(psi)]:+.3f}; "
          f"full width at half maximum {np.ptp(t[psi > 0.5]):.3f}")

    style.setup()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=style.figsize("full", 0.32))
    a1.plot(x, g.real, color=style.DATA, label="real")
    a1.plot(x, g.imag, color=style.DATA, ls="--", lw=0.9, label="imaginary")
    a1.set_xlim(0, F_MAX)
    a1.set_ylim(-1.15, 1.6)
    a1.set_yticks([-1, 0, 1])
    a1.set_xlabel(r"frequency [$1/\tau_d$]")
    a1.set_ylabel("coherence")
    a1.legend(loc="upper right", ncol=2)
    a2.plot(t, psi, color=style.DATA)
    a2.set_xlim(-1, 1)
    a2.set_xticks([-1, -0.5, 0, 0.5, 1])
    a2.set_ylim(-0.15, 1.1)
    a2.set_yticks([0, 1])
    a2.set_xlabel(r"delay $\tau/\tau_d$")
    a2.set_ylabel("cross-correlation")
    print("->", style.save(fig, "ch3/ch3_single_wave"))


if __name__ == "__main__":
    main()
