"""Figure A.3 (fig:ch4-polar): direction of the noise per frequency, measured at calm and rough sea and for two simulated fields.

Half circles: angle = elevation (0 horizontal, +90 straight above), radius = centre of a sliding window of
12 kHz (steps of 0.5 kHz, centres from 8 to 19 kHz), colour = share of the directional signal per degree of
elevation. Per window the band-limited cross-correlation of the coherence of a vertical pair (Hann window)
is converted to elevation, the response of an isotropic field is subtracted (scaled to the measured
response within 3 deg of straight up and down), clipped at zero, set to zero beyond 82 deg, smoothed over
9 deg and normalised to unit area. Measured: the mean complex coherence (window 32.8 ms, upper hydrophone
first, at least 400 Welch segments) of the six vertical pairs of storeys 2 and 6, mean over the runs of
(a) calm sea (sea states 0 to 2) and (b) rough sea (4 to 6); from the measured coherence a constant 0.025
is subtracted above 8 kHz, as in the original analysis. Runs: those of the first wind table
(data/run_wind.csv, December 2007 to September 2009), the run set of the thesis figure. Simulated:
(c) surface noise alone, (d) surface noise plus a plane wave from +3 deg with amplitudes 0.153 and 0.081
(the calm-sea fit of the earlier cross-correlation model).

Input: ``pipeline/coherence.py pairs`` (per-run json and npz, key <a>_<b>__8192), sea state per run from
``acoustics.data.run_conditions``. Reads one array per pair and run; about a minute for all runs.

Usage
    python figures/appendix/chA_polar_direction.py [--pairs output/coherence_pairs]
Output: <ACOUSTICS_FIGURES>/appendix/chA_polar_direction.{png,pdf}
"""
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from acoustics import data, directionality as dr, style

PAIRS = [k for k in dr.CLASS_PAIRS[0] if not k.startswith("1254")]     # vertical pairs of storeys 2 and 6
CLASSES = {"calm": (0, 1, 2), "rough": (4, 5, 6)}
NPERSEG = 8192
MIN_SEGMENTS = 400
F_MAX = 25e3
BW, STEP, F_LO, F_HI = 12e3, 500.0, 2e3, 25e3      # sliding window and the range of its edges (Hz)
FLOOR, FLOOR_FROM = 0.025, 8e3                     # constant subtracted from the measured coherence above 8 kHz
EDGE_DEG, ISO_EDGE_DEG, SMOOTH_DEG = 82, 87, 9.0
WAVE_DEG, A_SURFACE, A_WAVE = 3.0, 0.153, 0.081    # simulated field (d)
ELEVATION = np.linspace(-90, 90, 721)


def class_means(parts, runs_by_class):
    """Mean complex coherence (upper hydrophone first) over the runs of each class, then over the PAIRS."""
    S = {c: np.zeros((len(PAIRS), 0), complex) for c in runs_by_class}
    n = {c: np.zeros(len(PAIRS)) for c in runs_by_class}
    f = None
    cls = {r: c for c, runs in runs_by_class.items() for r in runs}
    for p in sorted(glob.glob(os.path.join(parts, "Antares_*.json"))):
        c = cls.get(int(os.path.basename(p)[8:-5]))
        if c is None:
            continue
        with open(p) as fh:
            cells = json.load(fh)["cells"]
        with np.load(p[:-5] + ".npz") as z:
            if f is None:
                f = z[f"freqs_{NPERSEG}"].astype(float)
                m = f <= F_MAX
                f = f[m]
                S = {k: np.zeros((len(PAIRS), m.sum()), complex) for k in S}
            for k, key in enumerate(PAIRS):
                cell = cells.get(key)
                if cell is None or cell["windows"].get(str(NPERSEG), {}).get("L", 0) < MIN_SEGMENTS:
                    continue
                g = z[f"{key}__{NPERSEG}"][m].astype(complex)
                if np.isfinite(g).all():
                    S[c][k] += np.conj(g)
                    n[c][k] += 1
    for c in S:
        print(f"{c}: runs per pair {n[c].astype(int).tolist()}")
    return f, {c: (S[c] / np.maximum(n[c], 1)[:, None]).mean(0) for c in S}


def direction_map(f, g, d, subtract_floor):
    """(n_windows, n_elevations) share of the directional signal per degree of elevation."""
    centres = np.arange(F_LO + BW / 2, F_HI - BW / 2 + 1, STEP)
    tau = d / dr.SOUND_SPEED * np.sin(np.radians(ELEVATION))
    dth = ELEVATION[1] - ELEVATION[0]
    x = 2 * np.pi * f * d / dr.SOUND_SPEED
    x[0] = 1e-9
    iso = np.sin(x) / x

    def response(gamma, c0, sub):
        m = (f >= c0 - BW / 2) & (f < c0 + BW / 2)
        gg = gamma[m] - (FLOOR * (f[m] >= FLOOR_FROM) if sub else 0)
        w = np.hanning(m.sum() + 2)[1:-1]
        return np.abs((gg * w) @ np.exp(-2j * np.pi * f[m][:, None] * tau[None])) / w.sum()

    edge = np.abs(ELEVATION) > ISO_EDGE_DEG
    k = np.hanning(int(round(SMOOTH_DEG / dth)) + 2)[1:-1]
    k /= k.sum()
    out = []
    for c0 in centres:
        A, Ai = response(g, c0, subtract_floor), response(iso, c0, False)
        v = np.clip(A - Ai * A[edge].mean() / Ai[edge].mean(), 0, None)
        v[np.abs(ELEVATION) > EDGE_DEG] = 0
        v = np.convolve(v, k, mode="same")
        out.append(v / max(v.sum() * dth, 1e-30))
    return centres, np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", default="output/coherence_pairs", help="output directory of pipeline/coherence.py pairs")
    a = ap.parse_args()
    cond = data.run_conditions()
    cond = cond[(cond.source == "run_wind") & np.isfinite(cond.ss_blocks)]
    runs = {c: set(cond.index[cond.ss_blocks.isin(s)]) for c, s in CLASSES.items()}
    f, meas = class_means(a.pairs, runs)
    d = float(np.median([np.linalg.norm(dr.sensor_position(int(k[:5])) - dr.sensor_position(int(k[6:]))) for k in PAIRS]))
    x = 2 * np.pi * f * d / dr.SOUND_SPEED
    x[0] = 1e-9
    surface = dr.surface_field(x)
    wave = np.exp(1j * x * np.sin(np.radians(WAVE_DEG)))
    panels = [direction_map(f, meas["calm"], d, True), direction_map(f, meas["rough"], d, True),
              direction_map(f, surface, d, False), direction_map(f, A_SURFACE * surface + A_WAVE * wave, d, False)]

    style.setup()
    fig = plt.figure(figsize=style.figsize("full", 0.48), layout="none")
    norm = Normalize(0, 0.03)
    th_e = np.radians(np.linspace(-90, 90, len(ELEVATION) + 1))
    for i, (centres, M) in enumerate(panels):
        r_e = np.r_[centres[0] - STEP / 2, centres + STEP / 2] / 1e3
        ax = fig.add_subplot(1, 4, i + 1, projection="polar")
        ax.set_thetamin(-90)
        ax.set_thetamax(90)
        ax.set_theta_zero_location("E")
        pc = ax.pcolormesh(th_e, r_e, M, cmap="magma_r", norm=norm, shading="flat", rasterized=True)
        ax.set_rlim(0, 20)
        ax.set_rticks([5, 10, 15, 20])
        ax.set_yticklabels(["5", "10", "15", ""], fontsize=6)
        ax.tick_params(axis="y", labelsize=6)
        ax.set_rlabel_position(-90)
        ax.set_thetagrids([-90, -45, 0, 45, 90], ["$-90^\\circ$", "", "$0^\\circ$", "", "$90^\\circ$"], fontsize=7)
        ax.grid(alpha=.4, lw=.3)
        ax.set_xlabel(f"({'abcd'[i]})", fontsize=8, labelpad=2)
    fig.subplots_adjust(left=0.03, right=0.97, top=1.0, bottom=0.3, wspace=0.25)
    cax = fig.add_axes([0.3, 0.16, 0.4, 0.03])
    fig.colorbar(pc, cax=cax, orientation="horizontal", extend="max", label="share of the directional signal per degree of elevation")
    print("->", style.save(fig, "appendix/chA_polar_direction"))


if __name__ == "__main__":
    main()
