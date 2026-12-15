"""Figure 4.7 (fig:ch4-crosscorr-model, fig:ch4-skymap): cross-correlation of the vertical pairs per run, calm and rough sea.

The cross-correlation psi(tau) of the mean complex coherence of the eight vertical pairs (Eq. ch3-crosscorr,
Hann window from 1.5 to 9 kHz; positive delay = sound from above) against the delay in units of d/c, at calm
sea (sea states 0 to 2, left) and rough sea (4 to 6, right). Thin lines: the runs of Figure 4.6; dark line:
median over all runs of the column. Dotted: the largest possible delays, straight below (-1) and above (+1).

Input: ``pipeline/coherence.py reduce`` (keys G8, n8, ss, f2).

Usage
    python figures/ch4/ch4_crosscorr_per_run.py [--coherence output/coherence_per_run.npz]
Output: <ACOUSTICS_FIGURES>/ch4/ch4_crosscorr_per_run_calm_rough.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from acoustics import directionality as dr, style

DELAYS = np.linspace(-2, 2, 801)    # units of d/c
N_THIN = 150
LIGHT = "#6baed6"
GROUPS = {"calm": (0, 1, 2), "rough": (4, 5, 6)}


def groups(z):
    """Runs per column: at least three vertical pairs and the sea states of the column (as Figure 4.6)."""
    ok = z["n8"] >= 3
    return {g: ok & np.isin(z["ss"], s) for g, s in GROUPS.items()}


def thin_selection(n):
    """Indices of the single runs drawn (as Figure 4.6)."""
    return np.linspace(0, n - 1, min(N_THIN, n)).astype(int)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--coherence", default="output/coherence_per_run.npz", help="output of pipeline/coherence.py reduce")
    a = ap.parse_args()
    z = np.load(a.coherence)
    f = z["f2"].astype(float)
    G = z["G8"]

    style.setup()
    fig, axs = plt.subplots(1, 2, figsize=style.figsize("full", 0.42), sharey=True)
    for ax, (g, m) in zip(axs, groups(z).items()):
        P = dr.cross_correlation(f, G[m], DELAYS)
        med = np.median(P, 0)
        ax.plot(DELAYS, P[thin_selection(len(P))].T, color=LIGHT, lw=0.3, alpha=0.35)
        for x0 in (-1, 1):
            ax.axvline(x0, color="0.45", lw=0.7, ls=":", zorder=1)
        ax.plot(DELAYS, med, color=style.DATA, lw=1.4)
        ax.set_xlim(-2, 2)
        ax.set_xlabel(r"delay [$d/c$]")
        print(f"{g}: {len(P)} runs; median curve maximum {med.max():.3f} at {DELAYS[np.argmax(med)]:+.2f} d/c")
    axs[0].set_ylabel("cross-correlation")
    axs[1].legend([plt.Line2D([], [], color=LIGHT, lw=0.8), plt.Line2D([], [], color=style.DATA, lw=1.4)],
                  ["single runs", "median"], loc="upper right", fontsize=7)
    print("->", style.save(fig, "ch4/ch4_crosscorr_per_run_calm_rough"))


if __name__ == "__main__":
    main()
