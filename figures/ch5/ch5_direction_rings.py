"""Figure fig:ch5-ringen: for every group of the AMADEUS catalogue the elevation from which its events arrive
(angle; 0 deg horizontal, +90 from straight above, -90 from below) against their centroid frequency (radius),
as a heat map in cells of 7.5 deg by 2 kHz. Colour: events per cell over the fullest cell of the panel, so
every group has its own scale; in panel (a) each kind of instrument tone (positioning, tone near 12 kHz,
27 kHz pinger) is scaled to its own fullest cell. Events at exactly +-90 deg (a delay beyond the geometry,
clipped) are left out and counted. Open circles in (a): the elevation and frequency at which storey 6 sees
each emitter of the positioning system (data/amadeus_emitters_storey6.csv, see docs/PORTING_NOTES.md).

Input: amadeus_groups.pkl of ``pipeline/catalogue.py groups``.

Usage
    python figures/ch5/ch5_direction_rings.py [--events output/events]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_direction_rings.{png,pdf,csv}
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from acoustics import style

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
GROUPS = [("instrument", "instrument tones"), ("fast train", "fast click trains"), ("slow train", "slow click trains"),
          ("track >= 8", "series of at least eight"), ("track 2-7", "two to seven events"), ("alone", "alone in its direction")]
KINDS = ("positioning", "tone 12 kHz", "pinger 27 kHz")
TH_E = np.linspace(-90, 90, 25)
F_E = np.arange(0, 66, 2.0)


def draw(d, emit, rows, verbose):
    """A half-disc polar axes moves itself at every draw, so png and pdf are each drawn from a new figure."""
    fig = plt.figure(figsize=style.figsize("full", 0.8), layout="none")
    norm = Normalize(0, 1)
    cmap = plt.get_cmap("magma_r").copy()
    cmap.set_bad("white")
    for i, (g, lab) in enumerate(GROUPS):
        q = d[d.group == g]
        x0 = q.dropna(subset=["elev6"])
        x = x0[x0.elev6.abs() < 89.99]
        H = np.histogram2d(x.f_centroid / 1e3, x.elev6, (F_E, TH_E))[0]
        j = np.unravel_index(H.argmax(), H.shape)
        if g == "instrument":
            Hs = [np.histogram2d(x.f_centroid[x.kind == b] / 1e3, x.elev6[x.kind == b], (F_E, TH_E))[0] for b in KINDS]
            if verbose:
                print("    (a) per kind: " + ", ".join(f"{b} drawn {int(h.sum())}, shared cells with others {int(((h > 0) & (sum(Hs) - h > 0)).sum())}"
                                                for b, h in zip(KINDS, Hs)))
            Hn = np.max([h / h.max() for h in Hs], axis=0)
        else:
            Hn = H / H.max()
        if verbose:
            print(f"({'abcdef'[i]}) {lab:26s} {len(q):6d} events, with an elevation {len(x0)}, drawn {len(x)} ({len(x0) - len(x)} clipped at +-90 left out); "
                  f"median elevation {x.elev6.median():5.1f} deg [{x.elev6.quantile(.25):.0f}, {x.elev6.quantile(.75):.0f}], "
                  f"centroid {x.f_centroid.median() / 1e3:.1f} kHz [{x.f_centroid.quantile(.25) / 1e3:.1f}, {x.f_centroid.quantile(.75) / 1e3:.1f}]; "
                  f"from above (> 10 deg) {100 * (x.elev6 > 10).mean():.0f} %, within 10 deg of horizontal {100 * (x.elev6.abs() <= 10).mean():.0f} %, "
                  f"from below {100 * (x.elev6 < -10).mean():.0f} %; fullest cell {F_E[j[0]]:.0f}-{F_E[j[0] + 1]:.0f} kHz, "
                  f"{TH_E[j[1]]:.1f} to {TH_E[j[1] + 1]:.1f} deg ({int(H.max())} events); outside 0-64 kHz {100 * (x.f_centroid >= 64e3).mean():.1f} %")
            for a in range(H.shape[0]):
                for b in range(H.shape[1]):
                    if H[a, b]:
                        rows.append(dict(group=lab, f_lo_kHz=F_E[a], elev_lo_deg=TH_E[b], events=int(H[a, b])))
        ax = fig.add_subplot(2, 3, i + 1, projection="polar")
        ax.set_thetamin(-90)
        ax.set_thetamax(90)
        ax.set_theta_zero_location("E")
        pc = ax.pcolormesh(np.radians(TH_E), F_E, np.ma.masked_equal(Hn, 0), cmap=cmap, norm=norm, shading="flat", rasterized=True)
        ax.set_rlim(0, 64)
        ax.set_rticks([20, 40, 60])
        ax.set_yticklabels(["20", "40", "60"])
        ax.set_rlabel_position(-90)
        ax.set_thetagrids([-90, -45, 0, 45, 90], ["$-90^\\circ$", "", "$0^\\circ$", "", "$90^\\circ$"])
        ax.grid(alpha=.4, lw=.3)
        ax.tick_params(axis="y", labelsize=6, pad=1)
        ax.tick_params(axis="x", labelsize=7, pad=1)
        ax.set_xlabel(f"({'abcdef'[i]})", fontsize=8, labelpad=4)
        if g == "instrument":
            ax.scatter(np.radians(emit.elev_deg), emit.f_kHz, s=9, facecolors="none", edgecolors="tab:cyan", linewidths=0.7, zorder=5)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.21, wspace=0.0, hspace=0.36)
    cax = fig.add_axes([0.3, 0.1, 0.4, 0.018])
    fig.colorbar(pc, cax=cax, orientation="horizontal", label="events per cell, relative to the fullest cell of the group")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", default="output/events", help="output folder of pipeline/catalogue.py")
    ap.add_argument("--emitters", default=os.path.join(DATA, "amadeus_emitters_storey6.csv"))
    a = ap.parse_args()
    d = pd.read_pickle(os.path.join(a.events, "amadeus_groups.pkl")).reset_index(drop=True)
    emit = pd.read_csv(a.emitters)
    print(emit.round(1).to_string(index=False))
    print(f"{len(d)} events with DE SNR >= 5")
    style.setup()
    path = os.path.join(style.OUTPUT_DIR, "ch5", "ch5_direction_rings")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = []
    for k, ext in enumerate(("png", "pdf")):
        fig = draw(d, emit, rows, k == 0)
        fig.savefig(f"{path}.{ext}")
        plt.close(fig)
    pd.DataFrame(rows).to_csv(path + ".csv", index=False)
    print("->", path)


if __name__ == "__main__":
    main()
