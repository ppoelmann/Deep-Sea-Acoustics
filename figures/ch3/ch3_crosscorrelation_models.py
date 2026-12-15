"""Figure 3.10 (fig:ch3-kruiscorr): cross-correlation of a vertical pair for the five noise-field models.

For white noise and an unlimited band the cross-correlation is the directional density itself,
psi(tau) proportional to F(mu = tau/tau_d) (Buckingham 2011, Eq. 12a; grey area). In the band of the
measurements of Chapter 4 (a Hann window from 1.5 to 9 kHz) the sharp features are smeared and the
slow ones removed (coloured line): psi(tau) = Re sum gamma(f) W(f) exp(-2 pi i f tau) / sum W,
normalised to its largest absolute value. Positive tau/tau_d is sound from above.
d = 0.86 m, c = 1541 m/s; the fields of Fig. 3.9 (:mod:`acoustics.theory`).

Input: none (analytic).

Usage: python figures/ch3/ch3_crosscorrelation_models.py
"""
import matplotlib.pyplot as plt
import numpy as np

from acoustics import style, theory

BAND_HZ = (1.5e3, 9e3)


def main():
    tau_d = theory.PAIR_SEPARATION / theory.SOUND_SPEED
    mu = np.linspace(-1, 1, 8001)
    f = np.linspace(BAND_HZ[0], BAND_HZ[1], 2400)
    W = np.hanning(len(f))
    x = np.linspace(-1.3, 1.3, 2601)                    # tau / tau_d

    style.setup()
    fig, axes = plt.subplots(1, 5, figsize=style.figsize("full", 0.3), sharey=True)
    for ax, (name, F) in zip(axes, theory.field_densities(mu).items()):
        F = theory.normalise_density(F, mu)
        g = theory.field_coherence(F, mu, 2 * np.pi * f * tau_d)
        psi = np.real(np.sum((g * W)[None, :] * np.exp(-1j * 2 * np.pi * f[None, :] * tau_d * x[:, None]),
                             axis=1)) / W.sum()
        height = psi.max()
        psi /= np.abs(psi).max()
        ax.fill_between(mu, 0, F / F.max(), color="0.85", lw=0)
        ax.plot(x, psi, color=style.MODEL_COLOUR[name], lw=1.1)
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.1, 1.1)
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1.0, -0.5, 0, 0.5, 1.0])
        ax.grid(True, color="0.9", lw=0.4)
        ax.set_axisbelow(True)
        print(f"{name}: maximum at tau/tau_d = {x[np.argmax(psi)]:+.3f} (height before normalisation "
              f"{height:.3f}), minimum {psi.min():+.2f} at {x[np.argmin(psi)]:+.3f}")
    axes[0].set_ylabel("cross-correlation")
    axes[2].set_xlabel(r"delay $\tau/\tau_d$")
    print("->", style.save(fig, "ch3/ch3_crosscorrelation_models"))


if __name__ == "__main__":
    main()
