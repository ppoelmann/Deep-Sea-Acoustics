"""Noise spectra of both sites (Section 4.1, Tables 3.2 and 4.1).

AMADEUS, one job per run (Condor), then a merge on the login node:
    amadeus         PSD per hydrophone of one run: median in dB over the clean timeslices and
                    the linear mean, also for the rejected timeslices per filter, with the counts
                    of the filters. Storeys 6 and 2 by default; storey 22 of Line 12 in a second
                    pass with --sensors 13200-13205 into its own directory.
    amadeus-merge   all runs into one file (runs x sensors x frequencies).

Pylos, two passes over the recordings with a local step between them:
    pylos-filters   per recording the inputs of the filters per slice of 104.9 ms (Condor)
    pylos-clean     limits of the filters over all slices of all recordings and the clean flag
                    of every slice (login node, about a minute)
    pylos-spectra   per recording the spectrum of every segment of 10 s (Condor)
    pylos-merge     all segments into one file, with time, ERA5 wind speed and sea state.

The sea state of an AMADEUS run is taken at analysis time from the run conditions
(:func:`acoustics.data.run_conditions`, column ``ss_blocks``), not stored here.

Usage
    python pipeline/psd.py amadeus Antares_035457 --out output/psd_amadeus
    python pipeline/psd.py amadeus Antares_035457 --sensors 13200-13205 --out output/psd_amadeus_st22
    python pipeline/psd.py amadeus-merge --parts output/psd_amadeus --out output/psd_amadeus_per_run.npz
    python pipeline/psd.py pylos-filters <file.wav> --out output/pylos_slices
    python pipeline/psd.py pylos-clean --parts output/pylos_slices --out output/pylos_clean.npz
    python pipeline/psd.py pylos-spectra <file.wav> --clean output/pylos_clean.npz --out output/pylos_spectra
    python pipeline/psd.py pylos-merge --parts output/pylos_spectra --out output/pylos_spectra_per_segment.npz

A file that exists is not overwritten.
"""
import argparse
import glob
import json
import os
import time

import numpy as np

from acoustics import data
from acoustics.ambient import psd


def save_npz(path, **arrays):
    """Write an npz file atomically (.part, then rename)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".part", "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(path + ".part", path)


def sensor_range(text):
    a, b = (int(x) for x in text.split("-"))
    return list(range(a, b + 1))


def wav_path(name):
    return name if os.path.isfile(name) else os.path.join(data.PYLOS_WAV_DIR, name)


def part_name(path):
    return os.path.basename(path)[:-4]       # recording name without .wav


# --- AMADEUS -------------------------------------------------------------------------------------

def cmd_amadeus(a):
    out = os.path.join(a.out, f"{os.path.basename(os.path.normpath(a.run))}.npz")
    if os.path.exists(out):
        print(f"{out} exists, nothing done")
        return
    t = time.time()
    run = data.load_run(a.run)
    sensors = sensor_range(a.sensors) if a.sensors else data.HTI_SENSORS
    res = psd.run_psd(run, sensors, log=print)
    if res is None:
        print(f"{run.name}: none of the sensors in the run, nothing written")
        return
    save_npz(out, **res)
    print(f"{run.name}: {len(res['sensors'])} sensors -> {out} ({time.time() - t:.0f} s)")


def cmd_amadeus_merge(a):
    if os.path.exists(a.out):
        print(f"{a.out} exists, nothing done")
        return
    parts = sorted(glob.glob(os.path.join(a.parts, "Antares_*.npz")))
    z0 = np.load(parts[0])
    freqs = z0["freqs"]
    sensors = sorted({int(s) for p in parts for s in np.load(p)["sensors"]})
    keys = [f"psd_{c}_{e}" for c in psd.CATEGORIES for e in ("median", "mean")]
    R, S, F = len(parts), len(sensors), len(freqs)
    arr = {k: np.full((R, S, F), np.nan, np.float32) for k in keys}
    cnt = {k: np.zeros((R, S), int) for k in psd.COUNTS}
    run_num = np.zeros(R, int)
    for i, p in enumerate(parts):
        z = np.load(p)
        run_num[i] = int(z["run_num"][0])
        for j, s in enumerate(z["sensors"]):
            k = sensors.index(int(s))
            for key in keys:
                arr[key][i, k] = z[key][j]
            for key in psd.COUNTS:
                cnt[key][i, k] = z[key][j]
    save_npz(a.out, freqs=freqs, sensors=np.array(sensors), run_num=run_num, **arr, **cnt)
    print(f"{R} runs, {S} sensors -> {a.out}")


# --- Pylos ---------------------------------------------------------------------------------------

def cmd_pylos_filters(a):
    path = wav_path(a.wav)
    out = os.path.join(a.out, part_name(path) + ".npz")
    if os.path.exists(out):
        print(f"{out} exists, nothing done")
        return
    d = psd.pylos_filter_inputs(path)
    save_npz(out, wav=part_name(path), n_slice=psd.PYLOS_SLICE, f_hp=psd.PYLOS_HIGHPASS_HZ, **d)
    print(f"{part_name(path)}: {d['segment'].max() + 1} segments, {len(d['sigma'])} slices -> {out}")


def cmd_pylos_clean(a):
    if os.path.exists(a.out):
        print(f"{a.out} exists, nothing done")
        return
    files = sorted(glob.glob(os.path.join(a.parts, "*.npz")))
    parts = [dict(np.load(f)) for f in files]
    thr = psd.pylos_thresholds(parts)
    print(json.dumps(thr))
    clean, fi, seg = [], [], []
    rej = dict(hf=0, gauss=0, roc=0, more=0)
    for j, d in enumerate(parts):
        hf_ok, gauss_ok, roc_ok = psd.pylos_flags(d, thr)
        c = hf_ok & gauss_ok & roc_ok
        nf = (~hf_ok).astype(int) + (~gauss_ok) + (~roc_ok)
        rej["hf"] += int((~hf_ok & (nf == 1)).sum())
        rej["gauss"] += int((~gauss_ok & (nf == 1)).sum())
        rej["roc"] += int((~roc_ok & (nf == 1)).sum())
        rej["more"] += int((nf > 1).sum())
        clean.append(c)
        fi.append(np.full(len(c), j, dtype=np.int32))
        seg.append(d["segment"])
    clean = np.concatenate(clean)
    save_npz(a.out, clean=clean, file_index=np.concatenate(fi), segment=np.concatenate(seg),
             files=np.array([os.path.basename(f)[:-4] for f in files]), thresholds=json.dumps(thr))
    print(f"clean {clean.sum()}/{len(clean)} = {100 * clean.mean():.1f} %; rejected by one filter only: {rej} -> {a.out}")


def cmd_pylos_spectra(a):
    path = wav_path(a.wav)
    name = part_name(path)
    out = os.path.join(a.out, name + ".npz")
    if os.path.exists(out):
        print(f"{out} exists, nothing done")
        return
    c = np.load(a.clean)
    j = list(c["files"]).index(name)
    m = c["file_index"] == j
    f, spectra, n_clean, t_mid = psd.pylos_segment_spectra(path, c["clean"][m], c["segment"][m])
    save_npz(out, freqs=f, psd_dB=spectra, n_clean=n_clean, time=t_mid, wav=name)
    print(f"{name}: {len(spectra)} segments -> {out}")


def cmd_pylos_merge(a):
    if os.path.exists(a.out):
        print(f"{a.out} exists, nothing done")
        return
    files = sorted(glob.glob(os.path.join(a.parts, "*.npz")))
    P, N, T, FI = [], [], [], []
    for j, p in enumerate(files):
        z = np.load(p)
        P.append(z["psd_dB"])
        N.append(z["n_clean"])
        T.append(z["time"])
        FI.append(np.full(len(z["time"]), j))
        freqs = z["freqs"]
    T = np.concatenate(T)
    save_npz(a.out, freqs=freqs, psd_dB=np.concatenate(P), n_clean=np.concatenate(N), time=T,
             file_index=np.concatenate(FI), files=np.array([os.path.basename(f)[:-4] for f in files]),
             sea_state=data.pylos_sea_state(T), wind_kn=data.pylos_wind_speed(T))
    print(f"{len(files)} recordings, {len(T)} segments -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("amadeus")
    p.add_argument("run", help="run name (Antares_035457) or directory")
    p.add_argument("--sensors", default=None, help="range of sensor ids, e.g. 13200-13205 (default: storeys 6 and 2)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("amadeus-merge")
    p.add_argument("--parts", required=True)
    p.add_argument("--out", required=True)
    for name in ("pylos-filters", "pylos-spectra"):
        p = sub.add_parser(name)
        p.add_argument("wav", help="WAV path, or file name in ACOUSTICS_PYLOS_WAV")
        p.add_argument("--out", required=True)
        if name == "pylos-spectra":
            p.add_argument("--clean", required=True, help="output of pylos-clean")
    for name in ("pylos-clean", "pylos-merge"):
        p = sub.add_parser(name)
        p.add_argument("--parts", required=True)
        p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"amadeus": cmd_amadeus, "amadeus-merge": cmd_amadeus_merge, "pylos-filters": cmd_pylos_filters,
     "pylos-clean": cmd_pylos_clean, "pylos-spectra": cmd_pylos_spectra, "pylos-merge": cmd_pylos_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
