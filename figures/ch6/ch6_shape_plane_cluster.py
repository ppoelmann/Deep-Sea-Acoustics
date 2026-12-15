"""Figure fig:ch5-klontje (Section 6.1): the neutrino cluster in the shape plane of both sites.

The plane of the quality factor Q and the number of cycles (-10 dB duration times centroid
frequency) of AMADEUS (hydrophone 12880, left) and Pylos (right), with

* the catalogue above a DE SNR of 5 as events per hour per bin (bins and colour scale as
  fig:ch5-vlak: 190 logarithmic bins in Q from 0.3 to 200, 220 in cycles from 0.2 to 2000, one
  logarithmic scale over four decades, empty bins white);
* red dots: the simulated neutrino pulses that the cluster is drawn on, the found far-field pulses
  of the injections in the recorded noise of the site (r >= 300 m, less than 2 degrees out of the
  plane of the pancake, peak frequency below 40 kHz, DE SNR >= 5);
* dashed white line: the neutrino cluster of the site, the highest-density region that holds 85 % of
  these pulses (:class:`acoustics.neutrino.NeutrinoCluster`).

Input: amadeus_12880.pkl, amadeus_runs.csv, pylos.pkl, pylos_shards.csv of ``pipeline/catalogue.py``;
``<efficiency>/{amadeus,pylos}_neutrino/eff_*.csv`` of ``pipeline/efficiency.py``. The Pylos
catalogue needs about 7 GB of memory.

Usage
    python figures/ch6/ch6_shape_plane_cluster.py [--events output/events] [--efficiency output/efficiency]
Output: <ACOUSTICS_FIGURES>/ch6/ch6_shape_plane_cluster.{png,pdf}
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter

from acoustics import catalogue, neutrino, style

SNR = 5.0
Q_EDGES = np.logspace(np.log10(0.3), np.log10(200), 190)
CYC_EDGES = np.logspace(np.log10(0.2), np.log10(2000), 220)
NAME = {"amadeus": "AMADEUS", "pylos": "Pylos"}
RED = "#d62728"


def plane(events, site):
    """Events per hour per bin (Q x cycles) of the catalogue of a site above the DE SNR cut."""
    c, T = catalogue.load(events, site, columns=["snr_peak", "q", "dur_10db", "f_centroid"])
    c = c[c.snr_peak >= SNR]
    q, cyc = c.q.to_numpy(), (c.dur_10db * c.f_centroid).to_numpy()
    ok = (q > 0) & (cyc > 0)
    print(f"{NAME[site]}: {int(ok.sum())} events in {T / 3600:.2f} h")
    return np.histogram2d(q[ok], cyc[ok], (Q_EDGES, CYC_EDGES))[0] / (T / 3600)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", default="output/events", help="output folder of pipeline/catalogue.py")
    ap.add_argument("--efficiency", default="output/efficiency", help="output folder of pipeline/efficiency.py")
    a = ap.parse_args()
    H = {s: plane(a.events, s) for s in NAME}
    vmax = max(h.max() for h in H.values())
    norm = LogNorm(vmin=vmax * 1e-4, vmax=vmax)
    print(f"colour scale {vmax * 1e-4:.3g} to {vmax:.3g}")
    lq, lc = np.log10(np.sqrt(Q_EDGES[:-1] * Q_EDGES[1:])), np.log10(np.sqrt(CYC_EDGES[:-1] * CYC_EDGES[1:]))
    GQ, GC = np.meshgrid(lq, lc, indexing="ij")

    style.setup()
    g = FuncFormatter(lambda v, _: f"{v:g}")
    fig, axs = plt.subplots(1, 2, sharex=True, sharey=True, figsize=style.figsize("full", 0.45), constrained_layout=True)
    for ax, s in zip(axs, NAME):
        im = ax.pcolormesh(Q_EDGES, CYC_EDGES, np.where(H[s] > 0, H[s], np.nan).T, norm=norm, cmap="viridis", rasterized=True)
        t = catalogue.neutrino_injections(os.path.join(a.efficiency, f"{s}_neutrino"))
        p = t[neutrino.NeutrinoCluster.pulses(t)]
        cluster = neutrino.NeutrinoCluster(p.q, p.cyc_10db)
        print(f"{s}: {len(p)} pulses, inside the cluster {100 * cluster.contains(p.q, p.cyc_10db).mean():.1f} %")
        ax.scatter(p.q, p.cyc_10db, s=0.8, c=RED, linewidths=0, alpha=0.6, rasterized=True)
        density = cluster.kde(np.c_[GQ.ravel(), GC.ravel()].T).reshape(GQ.shape)
        ax.contour(10 ** lq, 10 ** lc, density.T, levels=[cluster.level], colors="w", linewidths=1.0, linestyles=[(0, (3, 2))])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(g)
        ax.yaxis.set_major_formatter(g)
        ax.set_xlim(0.3, 200)
        ax.set_ylim(0.2, 2000)
        ax.set_xlabel(rf"$Q$, {NAME[s]}")
    axs[0].set_ylabel("cycles")
    fig.colorbar(im, ax=list(axs), label="events per hour per bin", shrink=0.9)
    print("->", style.save(fig, "ch6/ch6_shape_plane_cluster", dpi=200))


if __name__ == "__main__":
    main()
