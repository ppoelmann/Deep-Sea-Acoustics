"""Figure 3.9 (fig:ch3-modellen): the five noise-field models and the coherence of a vertical pair.

Top: the directional density F against elevation as a half polar plot, -90 deg (from below) to
+90 deg (from above), radius F / max F. Bottom: real (solid) and imaginary (dashed) part of the
coherence of a vertical pair (d = 0.86 m, c = 1541 m/s), 0 to 20 kHz. Fields from left to right:
isotropic, surface noise, notch (45 deg), symmetric horizontal lobe (+-3 deg), asymmetric horizontal
lobe (0 to 5 deg above). The coherence is integrated numerically
(:func:`acoustics.theory.field_coherence`) and checked against the closed forms of Section 3.3.

Input: none (analytic).

Usage: python figures/ch3/ch3_noise_fields.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from acoustics import style, theory


def main():
    mu = np.linspace(-1, 1, 40001)
    th = np.arcsin(mu)                                  # elevation in rad
    f = np.linspace(50, 20000, 800)
    x = 2 * np.pi * f * theory.PAIR_SEPARATION / theory.SOUND_SPEED

    style.setup()
    fig = plt.figure(figsize=style.figsize("full", 0.47))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 1.0])
    lower = []
    for j, (name, F) in enumerate(theory.field_densities(mu).items()):
        colour = style.MODEL_COLOUR[name]
        F = theory.normalise_density(F, mu)
        g = theory.field_coherence(F, mu, x)
        if not np.allclose(theory.closed_form_coherence(name, x), g, atol=3e-3):
            raise AssertionError(f"closed form check {name}")
        ap = fig.add_subplot(gs[0, j], projection="polar")
        ap.fill_between(th, 0, F / F.max(), color=colour, alpha=0.55, lw=0)
        ap.plot(th, F / F.max(), color=colour, lw=0.8)
        ap.set_thetamin(-90)
        ap.set_thetamax(90)
        ap.set_ylim(0, 1.08)
        ap.set_thetagrids([-90, -45, 0, 45, 90], fontsize=7,
                          labels=[r"$-90^\circ$", r"$-45^\circ$", r"$0^\circ$", r"$+45^\circ$", r"$+90^\circ$"])
        ap.set_yticks([0.25, 0.5, 0.75, 1.0])
        ap.set_yticklabels([])
        ap.grid(True, color="0.88", lw=0.4)
        ap.set_axisbelow(True)
        ap.tick_params(pad=-2)
        for spine in ("polar", "start", "end"):
            ap.spines[spine].set_linewidth(0.5)
        ax = fig.add_subplot(gs[1, j], sharey=lower[0] if lower else None)
        ax.plot(f / 1e3, g.real, color=colour, lw=1.0)
        ax.plot(f / 1e3, g.imag, color=colour, lw=0.9, ls="--")
        ax.set_xlim(0, 20)
        ax.set_ylim(-1.05, 1.05)
        ax.set_xticks([0, 10, 20])
        ax.set_yticks([-1, 0, 1])
        ax.set_yticks([-0.5, 0.5], minor=True)
        ax.set_xticks([5, 15], minor=True)
        ax.grid(True, which="both", color="0.9", lw=0.4)
        ax.set_axisbelow(True)
        if lower:
            ax.tick_params(labelleft=False)
        lower.append(ax)
        print(f"{name}: |gamma| at 5 kHz {abs(g[np.argmin(abs(f - 5e3))]):.2f}, at 20 kHz {abs(g[-1]):.2f}")
    lower[0].set_ylabel("coherence")
    lower[2].set_xlabel(style.FREQ_LABEL)
    fig.legend(handles=[Line2D([], [], color="0.2", lw=1.0, label="real"),
                        Line2D([], [], color="0.2", lw=0.9, ls="--", label="imaginary")],
               loc="outside lower center", ncol=2)
    print("->", style.save(fig, "ch3/ch3_noise_fields"))


if __name__ == "__main__":
    main()
