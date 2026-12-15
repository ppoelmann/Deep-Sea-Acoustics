"""Figure fig:appA-floorplan and Table tab:appA-emitters: the emitters of the ANTARES positioning system.

Top view of the emitters relative to the instrumentation line IL07 that holds storey 6 of AMADEUS.
Squares: the emitters at the foot of the twelve detection lines; star: the emitter at the foot of
IL07; triangle: the transponder T1 on the sea floor. Colour: the frequency the emitter sends. The
table (csv) lists per emitter the position relative to IL07, the horizontal distance, the frequency
and the elevation at which storey 6 sees it along a straight ray; these elevations are the open
circles of panel (a) of fig:ch5-ringen.

Geometry: emitter positions of ``ANTARES-Emitters-V1.txt`` and IL07 = line 14 of
``ANTARES-LinePos-V1.txt`` (files of the AMADEUS analysis software of the collaboration, not in this
repository; V1 holds for the runs of the catalogue, 30505 to 43536, before run 44476); storey 6 at
z = -2175 m (default storey position of that software). Frequency: the one of the later of the two
emission cycles of the positioning system (one frequency per line; in the earlier cycle line 7
sent six frequencies and lines 11 and 12 are not in the map).

The table is shipped as ``data/amadeus_emitters_floorplan.csv``; with ``--geometry DIR`` it is
computed from the two geometry files instead.

Usage
    python figures/appendix/chA_floorplan_emitters.py [--geometry DIR]
Output: <ACOUSTICS_FIGURES>/appendix/chA_floorplan_emitters.{png,pdf,csv}
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from acoustics import data, style

STOREY6_Z = -2175.0     # m
IL07, T1 = 14, 18       # line numbers of the instrumentation line and of the transponder in the files
FREQUENCIES_HZ = [56889, 44522, 46545, 53895, 60235, 51200, 48762, 47000, 50000]
# index into FREQUENCIES_HZ per line, later emission cycle
CYCLE2 = {1: 8, 2: 4, 3: 2, 4: 4, 5: 7, 6: 4, 7: 3, 8: 7, 9: 3, 10: 4, 11: 7, 12: 4, 14: 7, 18: 0}
COLOUR = {46.545: "#0072B2", 47.0: "#56B4E9", 50.0: "#009E73", 53.895: "#E69F00", 56.889: "#D55E00",
          60.235: "#CC79A7"}


def read_emitters(path):
    """{line: (x, y, z)} from the emitter file: the second data row of every block."""
    out, line, n = {}, None, -1
    for row in open(path):
        if row.startswith("#") or not row.strip():
            continue
        if row.startswith("***"):
            line = T1 if "Transponder_1" in row else int(row.split("_L")[1].split("_")[0].split("v")[0])
            n = 0
            continue
        n += 1
        if n == 2:
            out[line] = tuple(float(v) for v in row.split())
    return out


def emitter_table(geometry):
    """The table of the emitters from the two geometry files in the folder `geometry`."""
    emitters = read_emitters(os.path.join(geometry, "ANTARES-Emitters-V1.txt"))
    il = [r for r in open(os.path.join(geometry, "ANTARES-LinePos-V1.txt")) if r.startswith(f"L{IL07} ")][0]
    x0, y0 = float(il.split("X = ")[1].split(";")[0]), float(il.split("Y = ")[1].split(";")[0])
    rows = []
    for line in sorted(CYCLE2):
        x, y, z = emitters[line]
        h = np.hypot(x - x0, y - y0)
        name = "T1" if line == T1 else ("IL07" if line == IL07 else f"L{line}")
        rows.append(dict(emitter=name, line=line, east_m=x - x0, north_m=y - y0, horiz_m=h,
                         f_kHz=FREQUENCIES_HZ[CYCLE2[line]] / 1e3, elev_deg=np.degrees(np.arctan2(z - STOREY6_Z, h))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", default=os.path.join(data.DATA_DIR, "amadeus_emitters_floorplan.csv"))
    ap.add_argument("--geometry", default=None, help="folder with ANTARES-Emitters-V1.txt and ANTARES-LinePos-V1.txt")
    a = ap.parse_args()
    t = emitter_table(a.geometry) if a.geometry else pd.read_csv(a.table, float_precision="round_trip")
    print(t.round(1).to_string(index=False))

    style.setup()
    fig, ax = plt.subplots(figsize=style.figsize("two_thirds", 0.85))
    for _, r in t.iterrows():
        marker, size = ("^", 7) if r.line == T1 else (("*", 11) if r.line == IL07 else ("s", 5))
        ax.plot(r.east_m, r.north_m, marker, ms=size, color=COLOUR[r.f_kHz], mec="0.2", mew=0.4, zorder=3)
    ax.set_aspect("equal")
    ax.set_xlabel("east [m]")
    ax.set_ylabel("north [m]")
    ax.set_xlim(-180, 90)
    ax.set_ylim(-245, 75)
    handles = [Line2D([], [], ls="none", marker="s", ms=5, color=c, mec="0.2", mew=0.4) for c in COLOUR.values()]
    ax.legend(handles, [f"{f:.1f} kHz" for f in COLOUR], loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False,
              fontsize=7.5, handletextpad=0.3)
    path = style.save(fig, "appendix/chA_floorplan_emitters", bbox_inches="tight")
    t.to_csv(path + ".csv", index=False)
    print("->", path)


if __name__ == "__main__":
    main()
