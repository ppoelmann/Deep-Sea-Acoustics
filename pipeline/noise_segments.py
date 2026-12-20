"""Noise segments of 2 s at 144 kHz for the training of DeepExtractor and for the injections.

AMADEUS (see :mod:`acoustics.transients.backgrounds`)
    run     one run: the segments of hydrophone 12880 and the tonal check of the run (Condor,
            one job per run). Output <out>/<run>.npz and <run>.json.
    merge   all runs into the pool, in the order of the sorted run names: <out>.npy (n x 288000,
            float32, Pa; 33,119 rows for the thesis, 36 GB) and <out>_runs.npz (run of every row);
            <out>_contamination.json with the tonal share of every run.
    subset  the 2000 rows of the injections (seed 20261013), read in order from the pool:
            <out>.npy and <out>_index.npy (row in the pool). This is
            real_amadeus_backgrounds_subset2000.npy of the thesis.
Pylos
    pylos   1613 segments at random start times (seed 20261202) from the recordings in
            ACOUSTICS_PYLOS_WAV without those listed in data/pylos_left_out_recordings.txt:
            <out>.npy (float32, WAV units, mean removed) and <out>_index.csv (recording, start
            sample, rms). This is real_pylos_backgrounds_willekeurig1613.npy of the thesis.

Usage
    python pipeline/noise_segments.py run Antares_035457 --out output/backgrounds_parts
    python pipeline/noise_segments.py merge --parts output/backgrounds_parts --out output/amadeus_backgrounds
    python pipeline/noise_segments.py subset --pool output/amadeus_backgrounds.npy --out output/amadeus_backgrounds_subset2000
    python pipeline/noise_segments.py pylos --out output/pylos_backgrounds_random1613

The merge writes 36 GB; run it where there is room. A file that exists is not overwritten.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from acoustics.transients import backgrounds as bg
from acoustics import data


def cmd_run(a):
    name = os.path.basename(os.path.normpath(a.run))
    npz, js = os.path.join(a.out, name + ".npz"), os.path.join(a.out, name + ".json")
    if os.path.exists(npz) and os.path.exists(js):
        print(f"{name}: already done")
        return
    run = data.load_run(a.run)
    segments, summary = bg.amadeus_run_segments(run)
    if segments is None:
        print(f"{name}: sensor {bg.TRAINING_SENSOR} not in the run, nothing written")
        return
    os.makedirs(a.out, exist_ok=True)
    with open(npz + ".part", "wb") as fh:
        np.savez(fh, segments=segments)
    os.replace(npz + ".part", npz)
    with open(js + ".part", "w") as fh:
        json.dump(summary, fh)
    os.replace(js + ".part", js)
    print(f"{name}: {summary['n_clean']} clean timeslices, tonal share {summary['contamination_fraction']:.1%}, "
          f"{len(segments)} segments -> {npz}")


def cmd_merge(a):
    out = a.out + ".npy"
    if os.path.exists(out):
        print(f"{out} exists, nothing done")
        return
    parts = sorted(glob.glob(os.path.join(a.parts, "Antares_*.npz")))
    counts = []
    for p in parts:
        with np.load(p) as z:
            counts.append(z["segments"].shape[0])
    total = int(sum(counts))
    print(f"{total} segments from {sum(c > 0 for c in counts)} of {len(parts)} runs")
    pool = np.lib.format.open_memmap(out + ".part", mode="w+", dtype=np.float32, shape=(total, bg.SEGMENT_SAMPLES))
    runs = np.empty(total, dtype="<U20")
    pos = 0
    for p, n in zip(parts, counts):
        if n == 0:
            continue
        with np.load(p) as z:
            pool[pos:pos + n] = z["segments"]
        runs[pos:pos + n] = os.path.basename(p)[:-4]
        pos += n
    pool.flush()
    del pool
    np.savez(a.out + "_runs.npz", run_name=runs)
    records = []
    for p in sorted(glob.glob(os.path.join(a.parts, "Antares_*.json"))):
        with open(p) as fh:
            records.append(json.load(fh))
    with open(a.out + "_contamination.json", "w") as fh:
        json.dump(dict(limit=bg.CONTAMINATION_LIMIT, per_run=records), fh, indent=1)
    os.replace(out + ".part", out)
    print(f"-> {out}, {a.out}_runs.npz, {a.out}_contamination.json")


def cmd_subset(a):
    out = a.out + ".npy"
    if os.path.exists(out):
        print(f"{out} exists, nothing done")
        return
    pool = np.load(a.pool, mmap_mode="r")
    rows = bg.subset_rows(pool_size=len(pool))
    if a.max_rows:
        rows = rows[:a.max_rows]
    sub = np.lib.format.open_memmap(out + ".part", mode="w+", dtype=np.float32, shape=(len(rows), pool.shape[1]))
    for i, r in enumerate(rows):            # in increasing order: the pool is read sequentially
        sub[i] = pool[r]
    sub.flush()
    del sub
    np.save(a.out + "_index.npy", rows)
    os.replace(out + ".part", out)
    print(f"{len(rows)} rows of {len(pool)} -> {out}")


def cmd_pylos(a):
    out = a.out + ".npy"
    if os.path.exists(out):
        print(f"{out} exists, nothing done")
        return
    with open(os.path.join(data.DATA_DIR, "pylos_left_out_recordings.txt")) as fh:
        left_out = [ln.strip() for ln in fh if ln.strip()]
    n = a.max_rows or bg.PYLOS_N
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    arr = np.lib.format.open_memmap(out + ".part", mode="w+", dtype="<f4", shape=(n, bg.SEGMENT_SAMPLES))
    rows, redrawn, t = [], 0, time.time()
    for row, x in bg.pylos_random_segments(a.wav_dir, left_out):
        if row is None:
            redrawn += 1
            continue
        arr[len(rows)] = x
        rows.append(row)
        if len(rows) % 200 == 0:
            print(len(rows), f"{time.time() - t:.0f} s", flush=True)
        if len(rows) == n:
            break
    arr.flush()
    del arr
    pd.DataFrame(rows).to_csv(a.out + "_index.csv", index=False)
    os.replace(out + ".part", out)
    print(f"{n} segments ({redrawn} drawn again) from {len({r['recording'] for r in rows})} recordings -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("run")
    p.add_argument("--out", required=True)
    p = sub.add_parser("merge")
    p.add_argument("--parts", required=True)
    p.add_argument("--out", required=True, help="path without extension")
    p = sub.add_parser("subset")
    p.add_argument("--pool", required=True, help="the .npy of merge")
    p.add_argument("--out", required=True, help="path without extension")
    p.add_argument("--max-rows", type=int, default=None, help="only the first rows (tests)")
    p = sub.add_parser("pylos")
    p.add_argument("--wav-dir", default=data.PYLOS_WAV_DIR)
    p.add_argument("--out", required=True, help="path without extension")
    p.add_argument("--max-rows", type=int, default=None, help="only the first rows of the draw (tests)")
    a = ap.parse_args()
    {"run": cmd_run, "merge": cmd_merge, "subset": cmd_subset, "pylos": cmd_pylos}[a.cmd](a)


if __name__ == "__main__":
    main()
