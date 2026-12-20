"""Cross-correlation per data block within and between storeys (Section 4.4, Figures 4.12, 4.14 and 4.16).

run     one run: per data block the whitened cross-correlation of the vertical baselines (0.86 m
        within a storey, 15 m and 125 m between storeys), the direction of the strongest source
        per storey, the correlation between storeys 6 and 22 and the positioning pings
        (:mod:`acoustics.ambient.interstorey`). Output <out>/<run>.json.
table   all runs into one csv, one row per block, with the wind speed and sea state of the run.

Usage
    python pipeline/interstorey.py run Antares_035457 --out output/interstorey
    python pipeline/interstorey.py table --parts output/interstorey --out output/interstorey_blocks.csv

A file that exists is not overwritten.
"""
import argparse
import glob
import json
import os
import time

import pandas as pd

from acoustics import data
from acoustics.ambient import interstorey


def cmd_run(a):
    for name in a.runs:
        name = os.path.basename(os.path.normpath(name))
        out = os.path.join(a.out, name + ".json")
        if os.path.exists(out):
            print(f"{name}: already done")
            continue
        t = time.time()
        run = data.load_run(name, mmap=True)
        blocks = interstorey.analyse_run(run)
        os.makedirs(a.out, exist_ok=True)
        with open(out + ".part", "w") as fh:
            json.dump(dict(run=int(run.meta["runNumber"]), fs=run.fs, sensors=[int(s) for s in run.sensors],
                           band=list(interstorey.BAND), c=interstorey.SOUND_SPEED, blocks=blocks), fh)
        os.replace(out + ".part", out)
        print(f"{name}: {len(blocks)} blocks -> {out} ({time.time() - t:.0f} s)", flush=True)


def cmd_table(a):
    if os.path.exists(a.out):
        print(f"{a.out} exists, nothing done")
        return
    cond = data.run_conditions()
    rows = []
    for p in sorted(glob.glob(os.path.join(a.parts, "Antares_*.json"))):
        with open(p) as fh:
            d = json.load(fh)
        r = int(d["run"])
        rows += interstorey.table_rows(r, d["blocks"], cond.loc[r] if r in cond.index else None)
    df = pd.DataFrame(rows)
    df.to_csv(a.out + ".part", index=False)
    os.replace(a.out + ".part", a.out)
    print(f"{df.run.nunique()} runs, {len(df)} blocks -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("runs", nargs="+", help="run names (Antares_035457)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("table")
    p.add_argument("--parts", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"run": cmd_run, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
