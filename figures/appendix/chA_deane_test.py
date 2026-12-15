"""Figure fig:deane_toets: test of the directional inversion on noise fields with a known answer.

The inversion of Deane (1999), as used by Sanjana et al. (2024): with u = sin(elevation) the coherence
of a vertical pair is gamma(kd) = 1/2 int F(u) exp(i kd u) du, so at kd = pi j it is a Fourier
coefficient of the vertical directionality F(u), and

    F(u) = 1 + 2 sum_{j=1..J} [ Re gamma_j cos(pi j u) + Im gamma_j sin(pi j u) ].

The four panels apply the series with J = 4 (dashed) and J = 9 to the analytic coherence of surface
noise (Cron and Sherman; dotted: the exact answer 4 sin(elevation) from above), of an isotropic field
and of a plane wave from +20 and from -30 degrees. No data.

The figure in the thesis is the export of the exploration notebook of the start of the project
(18_coherence, cell of the Deane test): Dutch titles and axis labels, titles above the panels, a grid
and the notebook's own style instead of the thesis style. This script reproduces that figure as printed.

Usage
    python figures/appendix/chA_deane_test.py
Output: <ACOUSTICS_FIGURES>/appendix/chA_deane_test.{png,pdf}
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from acoustics import directionality as dr, style

J_MAX = 9        # terms of the series used in the analysis (the article uses 4)


def deane(gamma_j, u):
    """Vertical directionality F(u), u = sin(elevation), from gamma at kd = pi j, j = 1..J."""
    gamma_j = np.atleast_2d(gamma_j)
    j = np.arange(1, gamma_j.shape[1] + 1)
    arg = np.pi * j[None, :, None] * np.asarray(u)[None, None, :]
    return 1 + 2 * (gamma_j.real[..., None] * np.cos(arg) + gamma_j.imag[..., None] * np.sin(arg)).sum(1)


def main():
    mpl.rcdefaults()
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3})    # the style of the notebook
    elevation = np.linspace(-90, 90, 361)
    u = np.sin(np.radians(elevation))
    x = lambda n: np.pi * np.arange(1, n + 1)
    fields = {"Cron-Sherman (oppervlakte)": lambda n: dr.surface_field(x(n)),
              "isotroop": lambda n: np.sinc(x(n) / np.pi).astype(complex),
              "vlakke golf +20°": lambda n: np.exp(1j * x(n) * np.sin(np.radians(20))),
              "vlakke golf −30°": lambda n: np.exp(1j * x(n) * np.sin(np.radians(-30)))}
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
    for ax, (label, gamma) in zip(axes, fields.items()):
        for n, ls in ((4, "--"), (J_MAX, "-")):
            ax.plot(elevation, deane(gamma(n), u)[0], ls, label=f"J = {n}")
        if label.startswith("Cron"):
            ax.plot(elevation, np.where(u > 0, 4 * u, 0), "k:", label="exact: 4 sin(elev)")
        ax.axhline(1, color="grey", lw=.6)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("elevatie [°]  (+ = van boven)")
    axes[0].set_ylabel("F")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    print("->", style.save(fig, "appendix/chA_deane_test", dpi=110, bbox_inches="tight"))


if __name__ == "__main__":
    main()
