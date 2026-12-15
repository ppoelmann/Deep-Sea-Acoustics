"""Figure 3.14 (fig:ch3-era5): the ERA5 grid around both sites and the cells whose wind is used.

Top: overview of Europe with the 0.25 deg grid of the ERA5 10 m wind over sea and the two sites.
Bottom: zoom on ANTARES and on Pylos with the grid points, the cell used in the analysis (ANTARES
42.75 N 6.25 E, Pylos 36.50 N 21.50 E, the cells of the Open-Meteo archive with ``models=era5``) and
the detector (ANTARES 42.80 N 6.17 E, Pylos 36.57 N 21.53 E).

No data files: the grid is computed and the used cells are fixed. Coastlines, land, sea and borders
are the Natural Earth shapes of cartopy (scales 50m and 10m; cartopy reads them from its data
directory and downloads them on first use). Needs ``cartopy`` and ``shapely``.

This map keeps its own layout (11 x 11 inch, large sans-serif labels, cropped to its content) instead
of the thesis style, as the figure in the thesis; it is written as png at 200 dpi only (a pdf with the
10m coastlines is 17 MB).

Usage: python figures/ch3/ch3_era5_map.py
"""
import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
from shapely import contains_xy
from shapely.ops import unary_union

from acoustics import style

GRID_RES = 0.25                     # deg, grid of the ERA5 10 m wind
EUROPE = [-12, 36, 30, 62]          # lon_min, lon_max, lat_min, lat_max of the overview
# pos: detector (lon, lat); zoom: extent of the zoom panel; used: ERA5 cells used; label: name placement
SITES = {
    "ANTARES": dict(pos=(6.17, 42.80), zoom=[4.5, 8.0, 41.4, 43.7], used=[(6.25, 42.75)], label="above"),
    "Pylos": dict(pos=(21.53, 36.57), zoom=[19.8, 23.3, 35.4, 37.7], used=[(21.50, 36.50)], label="left"),
}
PC = ccrs.PlateCarree()
TICK_SIZE, LEGEND_SIZE, SITE_LABEL_SIZE = 13, 14, 13
C_GRID, C_USED, C_DET, C_BOX = "#4a6fa5", "#e07b00", "#c0392b", "#222222"


def era5_grid(extent, land, res=GRID_RES):
    """ERA5 grid points (multiples of res) within extent that lie over sea."""
    lon0, lon1, lat0, lat1 = extent
    lons = np.arange(np.ceil(lon0 / res) * res, lon1 + 1e-9, res)
    lats = np.arange(np.ceil(lat0 / res) * res, lat1 + 1e-9, res)
    LON, LAT = np.meshgrid(lons, lats)
    LON, LAT = LON.ravel(), LAT.ravel()
    sea = ~contains_xy(land, LON, LAT)
    return LON[sea], LAT[sea]


def add_base(ax, extent, scale):
    ax.set_extent(extent, crs=PC)
    ax.add_feature(cfeature.LAND.with_scale(scale), facecolor="#e8e6e1", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale(scale), facecolor="#dbe8f3", zorder=0)
    ax.coastlines(resolution=scale, linewidth=0.6, color="#555555")
    ax.add_feature(cfeature.BORDERS.with_scale(scale), linewidth=0.3, color="#999999")


def main():
    land = unary_union(list(cfeature.NaturalEarthFeature("physical", "land", "50m").geometries()))
    fig = plt.figure(figsize=(11, 11))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.12, wspace=0.24)
    ax_eu = fig.add_subplot(gs[0, :], projection=PC)
    zoom_axes = [fig.add_subplot(gs[1, i], projection=PC) for i in range(2)]

    add_base(ax_eu, EUROPE, "50m")
    glon, glat = era5_grid(EUROPE, land)
    ax_eu.scatter(glon, glat, s=0.1, color=C_GRID, alpha=0.6, transform=PC, zorder=2)
    gl = ax_eu.gridlines(draw_labels=True, linewidth=0.3, color="grey", alpha=0.4)
    gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {"size": TICK_SIZE}

    for (name, s), ax in zip(SITES.items(), zoom_axes):
        lon0, lon1, lat0, lat1 = s["zoom"]
        # detector and zoom frame in the overview
        ax_eu.plot(*s["pos"], marker="*", ms=12, color=C_DET, mec="k", mew=0.5, transform=PC, zorder=5)
        ax_eu.add_patch(Rectangle((lon0, lat0), lon1 - lon0, lat1 - lat0, fill=False,
                                  ec=C_BOX, lw=1.2, transform=PC, zorder=4))
        if s["label"] == "left":
            ax_eu.text(lon0 - 0.5, (lat0 + lat1) / 2, name, fontsize=SITE_LABEL_SIZE, transform=PC,
                       ha="right", va="center")
        else:
            ax_eu.text((lon0 + lon1) / 2, lat1 + 0.4, name, fontsize=SITE_LABEL_SIZE, transform=PC,
                       ha="center", va="bottom")
        # zoom panel
        add_base(ax, s["zoom"], "10m")
        zlon, zlat = era5_grid(s["zoom"], land)
        ax.scatter(zlon, zlat, s=7, color=C_GRID, transform=PC, zorder=3)
        ux, uy = zip(*s["used"])
        ax.scatter(ux, uy, s=90, facecolor="none", edgecolor=C_USED, lw=2.2, transform=PC, zorder=4)
        ax.plot(*s["pos"], marker="*", ms=16, color=C_DET, mec="k", mew=0.6, transform=PC, zorder=5)
        g = ax.gridlines(draw_labels=True, linewidth=0.3, color="grey", alpha=0.4,
                         xlocs=np.arange(-180, 181, 1), ylocs=np.arange(-90, 91, 1))
        g.top_labels = g.right_labels = False
        g.xlabel_style = g.ylabel_style = {"size": TICK_SIZE}
        # lines from the frame in the overview to the zoom panel
        for xa, ya, xb, yb in [(lon0, lat0, 0, 1), (lon1, lat0, 1, 1)]:
            fig.add_artist(ConnectionPatch(xyA=(xa, ya), coordsA=ax_eu.transData, xyB=(xb, yb),
                                           coordsB=ax.transAxes, color=C_BOX, lw=0.7, alpha=0.6))

    handles = [
        Line2D([], [], ls="", marker="o", ms=7, color=C_GRID, label="ERA5 grid point"),
        Line2D([], [], ls="", marker="o", ms=11, mfc="none", mec=C_USED, mew=2, label="Used in analysis"),
        Line2D([], [], ls="", marker="*", ms=15, color=C_DET, mec="k", label="Detector location"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=LEGEND_SIZE,
               bbox_to_anchor=(0.5, 0.04))

    path = os.path.join(style.OUTPUT_DIR, "ch3", "ch3_era5_map")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(f"{path}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("->", path)


if __name__ == "__main__":
    main()
