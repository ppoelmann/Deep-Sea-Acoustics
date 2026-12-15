"""Median noise spectrum per sea state at both sites (Section 4.1, Figures 4.1 and 4.2).

Runs on the login node in seconds, after ``pipeline/psd.py``:
    amadeus     storey 6 of IL07: per run the median over the six hydrophones of the median PSD of
                the clean timeslices, then per sea state (``ss_blocks`` of the run conditions) the
                median over the runs.
    pylos       per sea state (ERA5 at the site, nearest hour) the median over the 10 s segments
                that hold at least one clean slice, then the TNO correction of the recorder response.

Both write a csv with the frequency in kHz and one column per sea state, SS0 to SS6, from 3 to
25 kHz (the band of the sea noise).

Usage
    python pipeline/psd_sea_state.py amadeus --psd output/psd_amadeus_per_run.npz --out output/psd_sea_state_amadeus.csv
    python pipeline/psd_sea_state.py pylos --spectra output/pylos_spectra_per_segment.npz --out output/psd_sea_state_pylos.csv

A file that exists is not overwritten.
"""
import argparse
import os

import numpy as np

from acoustics import psd

STOREY6 = 1288
BAND_KHZ = (3.0, 25.0)


def cmd_amadeus(a):
    z = np.load(a.psd)
    f = z["freqs"] / 1e3
    level = psd.storey_level(z["psd_clean_median"], z["sensors"], STOREY6)
    _, ss = psd.run_wind_sea_state(z["run_num"])
    med = psd.median_per_sea_state(level, ss)
    sel = (f >= BAND_KHZ[0]) & (f <= BAND_KHZ[1])
    psd.write_sea_state_csv(a.out, f[sel], [med[s][0][sel] for s in range(7)])
    print("runs per sea state:", [med[s][1] for s in range(7)], "->", a.out)


def cmd_pylos(a):
    f, med, n = psd.pylos_median_per_sea_state(np.load(a.spectra))
    sel = (f >= BAND_KHZ[0] * 1e3) & (f <= BAND_KHZ[1] * 1e3)
    psd.write_sea_state_csv(a.out, f[sel] / 1e3, med[:, sel])
    print("segments per sea state:", n, "->", a.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("amadeus")
    p.add_argument("--psd", default="output/psd_amadeus_per_run.npz", help="output of psd.py amadeus-merge")
    p.add_argument("--out", default="output/psd_sea_state_amadeus.csv")
    p = sub.add_parser("pylos")
    p.add_argument("--spectra", default="output/pylos_spectra_per_segment.npz", help="output of psd.py pylos-merge")
    p.add_argument("--out", default="output/psd_sea_state_pylos.csv")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print(f"{a.out} exists, nothing done")
        return
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    {"amadeus": cmd_amadeus, "pylos": cmd_pylos}[a.cmd](a)


if __name__ == "__main__":
    main()
