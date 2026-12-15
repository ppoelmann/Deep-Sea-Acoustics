"""Figure 4.16 (fig:ch4-half-circles): the two-term model drawn as directions, one half circle per sea state.

Angle = elevation (0 horizontal, +90 straight above), radius = frequency in bands of 1.5 kHz from 1.5 to 9 kHz,
colour = share of the noise in that band per degree of elevation (one scale for the seven sea states). Per sea
state and band the mean over the data blocks (storey 6) of:
  surface noise  a_s(band) * sin(2 elevation) * pi/180 above the horizontal plane (the surface-noise field per
                 degree of elevation);
  plane wave     a_h(band) in the cell of 4 deg that holds the fitted elevation theta_0 of the block; waves at
                 an edge of the search range (-10 or +45 deg) are left out.
The shares per band are fitted with theta_0 of the block fixed and are not forced to be non-negative. The part
that is not shared has no direction in the model and is not drawn; cells without noise in the model stay empty.

Input: ``pipeline/two_terms.py bands``.

Usage
    python figures/ch4/ch4_half_circles_sea_state.py [--bands output/two_terms_bands.npz]
Output: <ACOUSTICS_FIGURES>/ch4/ch4_half_circles_sea_state.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from acoustics import style

CMAP = "turbo"
CELL_DEG = 4.0
VMAX = 2.0          # % per degree; only the outer ring of sea states 5 and 6 lies above it


def direction_maps(R):
    """{sea state: (n_bands, n_cells) share per degree of elevation in %} and the elevation cell edges."""
    edges_el = np.arange(-90, 90.01, CELL_DEG)
    centres = 0.5 * (edges_el[1:] + edges_el[:-1])
    surface = np.where(centres > 0, np.sin(2 * np.radians(centres)) * np.pi / 180, 0.0)
    nb = len(R["edges"]) - 1
    maps = {}
    for ss in range(7):
        m = R["ss"] == ss
        th = R["theta0"][m]
        inside = (th > -10) & (th < 45)
        M = np.zeros((nb, len(centres)))
        for i in range(nb):
            a_s, a_h = R["a_s"][m, i], R["a_h"][m, i]
            wave = np.histogram(th[inside], bins=edges_el, weights=a_h[inside])[0] / (m.sum() * CELL_DEG)
            M[i] = 100 * np.clip(a_s.mean() * surface + wave, 0, None)
        maps[ss] = M
    return maps, edges_el


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bands", default="output/two_terms_bands.npz", help="output of pipeline/two_terms.py bands")
    a = ap.parse_args()
    R = np.load(a.bands)
    radii = R["edges"] / 1e3
    maps, edges_el = direction_maps(R)
    print(f"highest value {max(np.nanmax(v) for v in maps.values()):.2f} % per degree; colour scale 0 to {VMAX} %")
    norm = Normalize(0.0, VMAX)

    style.setup()
    w, _ = style.figsize("full", 0.36)
    fig = plt.figure(figsize=(w, 0.40 * w))
    fig.set_layout_engine("none")
    TH = np.radians(edges_el)
    for ss in range(7):
        # the axes box holds the full circle, of which only the right half is drawn: the boxes overlap on their empty halves
        ax = fig.add_axes([0.097 + ss * 0.132 - 0.105, 0.24, 0.21, 0.66], projection="polar")
        ax.patch.set_alpha(0)
        ax.pcolormesh(TH, radii, np.where(maps[ss] > 0, maps[ss], np.nan), cmap=CMAP, norm=norm, shading="flat", rasterized=True)
        ax.set_thetamin(-90)
        ax.set_thetamax(90)
        ax.set_rlim(0, 9)
        ax.set_rorigin(0)
        ax.set_rticks([3, 6, 9])
        ax.set_rlabel_position(-90)
        ax.grid(True, lw=0.3, color="0.85")
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
        ax.set_thetagrids([-90, -60, -30, 0, 30, 60, 90], [f"${t}^\\circ$" for t in (-90, -60, -30, 0, 30, 60, 90)])
        ax.tick_params(labelsize=6, pad=0)
        if ss:
            ax.set_yticklabels([])
        fig.text(0.097 + ss * 0.132, 0.975, f"SS{ss}", fontsize=7, ha="center", va="top")
    fig.text(0.012, 0.40, "frequency [kHz]", rotation=90, fontsize=6, va="center", ha="center")
    cax = fig.add_axes([0.33, 0.15, 0.34, 0.032])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation="horizontal", extend="max")
    cb.set_label("share of the noise per degree of elevation [%]", fontsize=6)
    cb.ax.tick_params(labelsize=6)
    print("->", style.save(fig, "ch4/ch4_half_circles_sea_state"))


if __name__ == "__main__":
    main()
