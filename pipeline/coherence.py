"""Coherence between the AMADEUS hydrophones (Sections 4.2 to 4.5).

pairs    one run: the complex coherence gamma = S12 / sqrt(S11 S22) of every pair of the 17
         hydrophones of storeys 2, 3 and 6 (136 pairs, within and between storeys) at windows of
         8.2, 32.8, 131 and 524 ms, from the clean timeslices of both hydrophones. Welch segments
         (Hann, 50 % overlap) stay inside stretches of contiguous clean timeslices; the cross and
         auto spectra are summed over the run before the ratio is taken.
         Output <out>/<run>.json (geometry, number of segments L, band means) and <run>.npz.
blocks   one run: the same estimator for the vertical pairs of storeys 6, 2, 22 and 23, summed
         per data block (recording of about 9 s) instead of per run (Sections 4.2.3 and 4.5).
         Output <out>/st<N>/<run>.npz per storey that is in the run.
reduce   all runs of `pairs` into one file (login node): per run the mean complex coherence of
         the vertical pairs (G6: storey 6, G8: all eight) and |gamma|^2 per class of pairs (GW
         within a storey, GB between storeys), with the sea state of the run.

Usage
    python pipeline/coherence.py pairs Antares_035457 --out output/coherence_pairs
    python pipeline/coherence.py blocks Antares_035457 --out output/coherence_blocks
    python pipeline/coherence.py reduce --parts output/coherence_pairs --out output/coherence_per_run.npz

A file that exists is not overwritten.
"""
import argparse
import glob
import json
import os
import time

import numpy as np

from acoustics import data
from acoustics.ambient import directionality as dr


def save_npz(path, compressed=True, **arrays):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".part", "wb") as fh:
        (np.savez_compressed if compressed else np.savez)(fh, **arrays)
    os.replace(path + ".part", path)


def run_name(run):
    return os.path.basename(os.path.normpath(run))


def cmd_pairs(a):
    name = run_name(a.run)
    js, nz = os.path.join(a.out, name + ".json"), os.path.join(a.out, name + ".npz")
    if os.path.exists(js) and os.path.exists(nz):
        print(f"{name}: already done")
        return
    t = time.time()
    run = data.load_run(a.run)
    summary, spectra = dr.run_all_pairs(run)
    if summary is None:
        print(f"{name}: no usable pair, nothing written")
        return
    save_npz(nz, **spectra)
    with open(js + ".part", "w") as fh:
        json.dump(summary, fh)
    os.replace(js + ".part", js)       # the json marks a complete run
    print(f"{name}: {len(summary['sensors'])} sensors, {len(summary['cells'])} pairs -> {a.out} ({time.time() - t:.0f} s)")


def cmd_blocks(a):
    name = run_name(a.run)
    todo = {s: p for s, p in dr.BLOCK_PAIRS.items() if not os.path.exists(os.path.join(a.out, f"st{s}", name + ".npz"))}
    if not todo:
        print(f"{name}: already done")
        return
    run = data.load_run(a.run)
    run_sensors = [int(s) for s in run.sensors]
    needed = sorted({int(x) for p in todo.values() for k in p for x in k.split("_")} & set(run_sensors))
    mask = data.clean_mask(run, per_sensor=True, sensors=needed)
    for storey, pairs in todo.items():
        if not any(int(x) in run_sensors for k in pairs for x in k.split("_")):
            print(f"{name}: storey {storey} not in this run")
            continue
        res = dr.block_cross_spectra(run, pairs, mask)
        out = os.path.join(a.out, f"st{storey}", name + ".npz")
        save_npz(out, compressed=False, run=name, **res)
        print(f"{name} storey {storey}: {len(res['t0'])} recordings, pairs per recording {res['n_pairs'].tolist()} -> {out}")


class Lazy:
    """Read the arrays of an npz file only when they are used."""

    def __init__(self, z):
        self.z, self.keys = z, set(z.files)

    def __contains__(self, key):
        return key in self.keys

    def __getitem__(self, key):
        return self.z[key]


def cmd_reduce(a):
    if os.path.exists(a.out):
        print(f"{a.out} exists, nothing done")
        return
    cond = data.run_conditions()["ss_blocks"]
    files = sorted(glob.glob(os.path.join(a.parts, "Antares_*.json")))
    if a.max_runs:
        files = files[:a.max_runs]
    G6, G8, N6, N8, GW, GB, RUN, SS = [], [], [], [], [], [], [], []
    f2 = f32 = None
    t = time.time()
    for i, p in enumerate(files):
        rn = int(os.path.basename(p)[8:-5])
        s = cond.get(rn, np.nan)
        if not np.isfinite(s) or not 0 <= s <= 6:
            continue
        with open(p) as fh:
            summary = json.load(fh)
        with np.load(p[:-5] + ".npz") as z:
            spectra = Lazy(z)
            if f2 is None:
                f2 = z["freqs_2048"].astype(float)
                f32 = z["freqs_32768"].astype(float)[:16384].reshape(1024, 16).mean(1)
            g6, n6 = dr.vertical_mean(summary, spectra, pairs=[k for k in dr.CLASS_PAIRS[0] if k.startswith("1288")])
            g8, n8 = dr.vertical_mean(summary, spectra)
            gw, gb = dr.class_spectra(summary, spectra)
        G6.append(g6.astype(np.complex64))
        G8.append(g8.astype(np.complex64))
        N6.append(n6)
        N8.append(n8)
        GW.append(gw)
        GB.append(gb)
        RUN.append(rn)
        SS.append(int(s))
        if i % 400 == 0:
            print(f"{i} of {len(files)}, {time.time() - t:.0f} s", flush=True)
    save_npz(a.out, G6=np.array(G6), G8=np.array(G8), n6=np.array(N6), n8=np.array(N8), GW=np.array(GW),
             GB=np.array(GB), run=np.array(RUN), ss=np.array(SS), f2=f2, f32=f32, classes=np.array(dr.PAIR_CLASSES))
    print(f"{len(RUN)} runs -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pairs", "blocks"):
        p = sub.add_parser(name)
        p.add_argument("run", help="run name (Antares_035457) or directory")
        p.add_argument("--out", required=True)
    p = sub.add_parser("reduce")
    p.add_argument("--parts", required=True, help="output directory of `pairs`")
    p.add_argument("--out", required=True)
    p.add_argument("--max-runs", type=int, default=None, help="only the first runs (tests)")
    a = ap.parse_args()
    {"pairs": cmd_pairs, "blocks": cmd_blocks, "reduce": cmd_reduce}[a.cmd](a)


if __name__ == "__main__":
    main()
