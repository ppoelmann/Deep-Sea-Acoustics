"""Figure 4.10 (fig:ch4-rough-models): the coherence at rough sea against the five model fields of Chapter 3.

Left: real (top) and imaginary (bottom) part of the mean complex coherence of the eight vertical pairs at
rough sea (sea states 4 to 6, runs with at least three vertical pairs): median over the runs, the band of the
10th to 90th percentile of the runs, and the five model fields at full strength (isotropic, surface noise,
notch, symmetric and asymmetric horizontal lobe; pair 0.855 m apart). Dotted: 1.5 kHz. Right: the
cross-correlation in the band 1.5 to 9 kHz (band of the runs, their median) with the surface-noise field
through the same transform (dashed, full strength).

Input: ``pipeline/coherence.py reduce`` (keys G8, n8, ss, f2).

Usage
    python figures/ch4/ch4_rough_surface_noise.py [--coherence output/coherence_per_run.npz]
Output: <ACOUSTICS_FIGURES>/ch4/ch4_rough_surface_noise.{png,pdf}
"""
import argparse

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from acoustics import directionality as dr, style, theory

ROUGH = (4, 5, 6)
LIGHT = "#6baed6"
DELAYS = np.linspace(-2, 2, 801)    # units of d/c
FIELDS = ("isotropic", "surface", "notch", "lobe", "lobe_above")


def fit_share(y, g, b):
    """Best amplitude of field g for the curve y in band b and the part of y it leaves undescribed (%)."""
    a = np.real(np.vdot(g[b], y[b])) / np.real(np.vdot(g[b], g[b]))
    return a, 100 * np.sum(np.abs(y[b] - a * g[b]) ** 2) / np.sum(np.abs(y[b]) ** 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--coherence", default="output/coherence_per_run.npz", help="output of pipeline/coherence.py reduce")
    a = ap.parse_args()
    z = np.load(a.coherence)
    f = z["f2"].astype(float)
    A = z["G8"][(z["n8"] >= 3) & np.isin(z["ss"], ROUGH)]
    x = dr.kd(np.maximum(f, 1.0))
    field = {n: theory.closed_form_coherence(n, x) for n in FIELDS}
    y = np.median(A.real, 0) + 1j * np.median(A.imag, 0)
    b = (f >= 1500) & (f <= 9000)
    bt = (f >= 100) & (f <= 10000)
    ft = f[bt] / 1e3
    print(f"rough sea, {len(A)} runs; per field the best amplitude and the part of the median curve not described (1.5-9 kHz):")
    for n in FIELDS:
        amp, left = fit_share(y, field[n], b)
        print(f"   {style.MODEL_LABEL[n]:28s} a = {amp:+.2f}   {left:5.1f} %")

    style.setup()
    fig = plt.figure(figsize=style.figsize("full", 0.60))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.6, 1], figure=fig)
    aR = fig.add_subplot(gs[0, 0])
    aI = fig.add_subplot(gs[1, 0], sharex=aR)
    aX = fig.add_subplot(gs[:, 1])
    handles = []
    for ax, part in ((aR, np.real), (aI, np.imag)):
        ax.axvline(1.5, color="0.45", lw=0.7, ls=":", zorder=1)
        ax.fill_between(ft, np.percentile(part(A[:, bt]), 10, 0), np.percentile(part(A[:, bt]), 90, 0),
                        color=LIGHT, alpha=0.35, lw=0)
        for n in FIELDS:
            h, = ax.plot(ft, part(field[n][bt]), color=style.MODEL_COLOUR[n], lw=1.3 if n == "surface" else 0.8,
                         alpha=1.0 if n == "surface" else 0.75)
            if ax is aR:
                handles.append(h)
        h_meas, = ax.plot(ft, part(y[bt]), color=style.DATA, lw=1.6)
        ax.set_ylim(-0.75, 1.05)
        ax.set_xlim(0, 10)
    aR.set_ylabel(r"Re $\gamma$")
    aI.set_ylabel(r"Im $\gamma$")
    aI.set_xlabel(style.FREQ_LABEL)
    plt.setp(aR.get_xticklabels(), visible=False)

    P = dr.cross_correlation(f, A, DELAYS)
    med = np.median(P, 0)
    p_surface = dr.cross_correlation(f, field["surface"], DELAYS)[0]
    print(f"cross-correlation, median curve: maximum {med.max():.3f} at {DELAYS[np.argmax(med)]:+.2f} d/c")
    aX.fill_between(DELAYS, np.percentile(P, 10, 0), np.percentile(P, 90, 0), color=LIGHT, alpha=0.35, lw=0)
    aX.plot(DELAYS, med, color=style.DATA, lw=1.6)
    aX.plot(DELAYS, p_surface, color=style.MODEL_COLOUR["surface"], lw=1.1, ls="--", zorder=5)
    aX.set_xlim(-1, 2)
    aX.set_ylim(-0.15, 0.2)
    aX.set_xlabel(r"delay [$d/c$]")
    aX.set_ylabel("cross-correlation")
    fig.legend([h_meas] + handles, ["measured (median)"] + [style.MODEL_LABEL[n] for n in FIELDS],
               loc="outside upper center", ncol=3, fontsize=7)
    print("->", style.save(fig, "ch4/ch4_rough_surface_noise"))


if __name__ == "__main__":
    main()
