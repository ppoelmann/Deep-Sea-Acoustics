"""Figure 2.7 (fig:ch2-mf): the matched filter on a neutrino pulse in white noise.

Three panels on one time axis: the pulse added to white Gaussian noise (the data), the template
(the same pulse without noise, normalised to its peak: only its shape counts) and the filter output
rho(t) with the threshold of 7.5 as a dashed line. The pulse is the JASPER pulse of 1e11 GeV at 1 km
in the plane of maximum emission; it keeps its amplitude and the noise level is set so that its
optimal SNR rho_opt is 10.

Input: the JASPER tables (``ACOUSTICS_JASPER``). The noise is generated in the script (seed 20261111).

Usage: python figures/ch2/ch2_matched_filter.py [--jasper DIR]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from acoustics import data, style, theory

RHO_OPT = 10.0            # optimal matched-filter SNR of the pulse
THRESHOLD = 7.5           # threshold on rho
SEED = 20261111
HALF_WINDOW_MS = 3.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jasper", default=data.JASPER_DIR, help="directory with the JASPER tables")
    a = ap.parse_args()

    fs, n = theory.FS, theory.N_NOISE
    rng = np.random.default_rng(SEED)
    h, n0, r, z = theory.illustration_pulse(a.jasper)
    h_t0 = theory.template_at_zero(h, n0)

    S = np.ones(n // 2 + 1)                              # white; level set so that sqrt(h|h) = RHO_OPT
    _, sigma1 = theory.matched_filter(h_t0, h_t0, S)
    S = S * (sigma1 / RHO_OPT) ** 2
    rms = np.sqrt(np.sum(S[1:]) * fs / n)

    noise_only = theory.gaussian_noise(S, rng)            # check: unit variance on noise alone
    rho_noise, sigma = theory.matched_filter(noise_only, h_t0, S)

    k0 = n // 2                                           # the data: an independent draw plus the pulse
    s = theory.gaussian_noise(S, rng)
    s[k0 - n0:k0 + n0 + 1] += h
    rho, _ = theory.matched_filter(s, h_t0, S)

    nv = int(HALF_WINDOW_MS * 1e-3 * fs)
    sl = slice(k0 - nv, k0 + nv + 1)
    t = np.arange(-nv, nv + 1) / fs * 1e3
    template = np.zeros(2 * nv + 1)
    template[nv - n0:nv + n0 + 1] = h

    style.setup()
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(7.0, 4.5), sharex=True)
    a1.plot(t, s[sl] * 1e3, color=style.DATA, lw=0.7)
    a1.set_ylabel("data [mPa]")
    a2.plot(t, template / np.abs(h).max(), color=style.GREY, lw=1.2)
    a2.set_ylabel("template")
    a3.plot(t, rho[sl], color=style.DATA, lw=0.9)
    a3.axhline(THRESHOLD, color="0.35", lw=0.6, ls="--")
    a3.set_ylabel(r"filter output $\rho$")
    a3.set_xlabel("time [ms]")
    a3.set_xlim(-HALF_WINDOW_MS, HALF_WINDOW_MS)
    fig.align_ylabels([a1, a2, a3])

    kp = int(np.argmax(rho[sl]))
    print(f"pulse: r = {r:.0f} m, z = {z:+.2f} m, peak {np.abs(h).max() * 1e3:.1f} mPa; noise rms {rms * 1e3:.1f} mPa")
    print(f"rho_opt = {sigma:.3f}; std of rho on noise alone {rho_noise.std():.4f}; "
          f"peak of rho on the data {rho[sl][kp]:.2f} at {t[kp]:+.4f} ms")
    print("->", style.save(fig, "ch2/ch2_matched_filter"))


if __name__ == "__main__":
    main()
