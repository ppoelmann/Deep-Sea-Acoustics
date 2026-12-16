"""Figure 4.7 (fig:ch4-gamma-runs, fig:ch4-cohspectra): complex coherence of the vertical pairs per run, calm and rough sea.

Real (top) and imaginary (bottom) part of the mean complex coherence of the eight vertical pairs of storeys
2, 3 and 6 (upper hydrophone first), 0.1 to 10 kHz, at calm sea (sea states 0 to 2, left) and rough sea
(4 to 6, right). Runs with at least three vertical pairs. Thin lines: 150 runs evenly spread over the runs of
the column; dark line: median over all runs of the column. Dotted: 1.5 kHz, the lower edge of the band of
Chapter 3.

Input: ``pipeline/coherence.py reduce`` (keys G8, n8, ss, f2).

Usage
    python figures/ch4/ch4_gamma_per_run.py [--coherence output/coherence_per_run.npz]
Output: <ACOUSTICS_FIGURES>/ch4/ch4_gamma_per_run_calm_rough.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from acoustics import style

N_THIN = 150
LIGHT = "#6baed6"
GROUPS = {"calm": (0, 1, 2), "rough": (4, 5, 6)}


def groups(z):
    """Runs per column: at least three vertical pairs and the sea states of the column."""
    ok = z["n8"] >= 3
    return {g: ok & np.isin(z["ss"], s) for g, s in GROUPS.items()}


def thin_selection(n):
    """Indices of the single runs drawn: N_THIN evenly spread over the n runs of a column."""
    return np.linspace(0, n - 1, min(N_THIN, n)).astype(int)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--coherence", default="output/coherence_per_run.npz", help="output of pipeline/coherence.py reduce")
    a = ap.parse_args()
    z = np.load(a.coherence)
    f = z["f2"].astype(float)
    G = z["G8"]
    bt = (f >= 100) & (f <= 10000)
    ft = f[bt] / 1e3

    style.setup()
    fig, axs = plt.subplots(2, 2, figsize=style.figsize("full", 0.62), sharex=True, sharey=True)
    for j, (g, m) in enumerate(groups(z).items()):
        A = G[m]
        pick = thin_selection(len(A))
        for i, part in enumerate((np.real, np.imag)):
            ax = axs[i, j]
            ax.plot(ft, part(A[pick][:, bt]).T, color=LIGHT, lw=0.3, alpha=0.35)
            ax.plot(ft, np.median(part(A[:, bt]), axis=0), color=style.DATA, lw=1.4)
            ax.axvline(1.5, color="0.45", lw=0.7, ls=":", zorder=1)
        print(f"{g}: {len(A)} runs ({len(pick)} drawn)")
    axs[0, 0].set_ylabel(r"Re $\gamma$")
    axs[1, 0].set_ylabel(r"Im $\gamma$")
    axs[0, 0].set_xlim(0, 10)
    axs[0, 0].set_ylim(-1, 1)
    for ax in axs[1]:
        ax.set_xlabel(style.FREQ_LABEL)
    handles = [plt.Line2D([], [], color=LIGHT, lw=0.8), plt.Line2D([], [], color=style.DATA, lw=1.4)]
    axs[0, 1].legend(handles, ["single runs", "median"], loc="upper right", fontsize=7)
    print("->", style.save(fig, "ch4/ch4_gamma_per_run_calm_rough"))


if __name__ == "__main__":
    main()
