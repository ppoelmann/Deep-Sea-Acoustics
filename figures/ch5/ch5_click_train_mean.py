"""Figure fig:ch5-klikgemiddelde: the clicks of the fast and the slow click trains of AMADEUS, 20 aligned clicks
thin and the mean of all aligned clicks of the group bold.

Selection (as in the thesis): events of the group 'fast train' with a centroid of at least 16 kHz and of the group
'slow train' below 16 kHz (16 kHz: the minimum between the two peaks of the centroid distribution of all clicks),
fewer than 8 cycles (no tones), DE SNR of at least 20, run on disk; 4 N drawn (random_state 11), the first N
(300) that are not clipped (|ADC| >= 3200 within 3 ms) are used. Each click: raw recording of hydrophone 12880
in Pa at the recording rate, band-limited (acoustics.deepextractor.band_limit), cut +-1 ms around the envelope peak.
Alignment: three passes of a shift within +-0.2 ms and a sign flip that maximise the correlation with the
running mean; each click scaled to a peak of 1.

Input: amadeus_groups.pkl of ``pipeline/catalogue.py groups`` and the extracted runs (ACOUSTICS_EXTRACTED).

Usage
    python figures/ch5/ch5_click_train_mean.py [--events output/events]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_click_train_mean.{png,pdf,npz} (npz: the two mean clicks, the templates of
figures/ch5/ch5_catalogue_examples.py)
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import hilbert

from acoustics import data, style
from acoustics import deepextractor as de

SENSOR = 12880
N = 300
SNR_MIN = 20.0
F_SPLIT_HZ = 16e3
MAX_CYCLES = 8
CLIP_ADC = 3200      # the digitiser saturates near +-3280
HALF_S = 1e-3
DB_RE_PA = 145       # hydrophone sensitivity: Pa = V * 10^(145/20) * 1e-6
PANELS = [("fast train", True, "fast click trains", "#0f766e"), ("slow train", False, "slow click trains", "#be185d")]


def snippets(sel, fs_seen):
    """Up to N band-limited clicks (Pa) of the drawn events, cut around the envelope peak with a margin."""
    out, n_read, n_clip, cache = [], 0, 0, {}
    for ev in sel.itertuples():
        if ev.run not in cache:
            p = data.run_dir(ev.run)
            try:
                meta = json.load(open(os.path.join(p, "metadata.json")))
                cache[ev.run] = (np.load(os.path.join(p, "waveforms.npy"), mmap_mode="r"), np.load(os.path.join(p, "blocks.npy")),
                                 list(np.load(os.path.join(p, "sensors.npy"))), meta)
            except (FileNotFoundError, ValueError):
                continue
        W, bl, sl, meta = cache[ev.run]
        fs = meta["fs"]
        fs_seen.add(fs)
        si = sl.index(SENSOR)
        i = np.where((bl[:, 0] <= ev.t_event_s) & (ev.t_event_s < bl[:, 0] + bl[:, 1] / fs))[0]
        if len(i) != 1:
            continue
        i = i[0]
        j = int(round((ev.t_event_s - bl[i, 0]) * fs))
        n = int(10e-3 * fs)
        if j < n or j + n > int(bl[i, 1]) or len(out) >= N:
            continue
        raw = np.asarray(W[si, i, j - n:j + n], dtype=np.float64)
        n_read += 1
        if np.abs(raw[n - int(3e-3 * fs):n + int(3e-3 * fs)]).max() >= CLIP_ADC:
            n_clip += 1
            continue
        x = raw * meta["Vscale"] * 10 ** (DB_RE_PA / 20) * 1e-6
        x = de.band_limit(x - x.mean(), fs)
        env = np.abs(hilbert(x))
        h = int(0.3e-3 * fs)
        ip = int(np.argmax(env[n - h:n + h])) + n - h
        w = int(HALF_S * fs) + int(0.25e-3 * fs)
        if ip - w < 0 or ip + w > len(x):
            continue
        out.append(x[ip - w:ip + w])
    return out, n_read, n_clip


def align(X, w0, marg, smax):
    """Three passes: shift within +-smax and sign flip to maximise the correlation with the running mean.
    Returns the aligned clicks (n, 2 w0), each scaled to a peak of 1."""
    X = np.array([x / np.abs(x).max() for x in X])
    n = len(X)
    sh = np.zeros(n, int)
    sg = np.ones(n)

    def cut():
        return np.array([sg[k] * X[k, marg + sh[k]:marg + sh[k] + 2 * w0] for k in range(n)])
    for _ in range(3):
        mu = cut().mean(0)
        mu /= np.abs(mu).max()
        for k in range(n):
            best = (-np.inf, 0, 1)
            for s in range(-smax, smax + 1):
                seg = X[k, marg + s:marg + s + 2 * w0]
                c = np.dot(seg, mu) / (np.linalg.norm(seg) * np.linalg.norm(mu) + 1e-30)
                for sgn in (1, -1):
                    if sgn * c > best[0]:
                        best = (sgn * c, s, sgn)
            sh[k], sg[k] = best[1], best[2]
    A = cut()
    return np.array([a / np.abs(a).max() for a in A])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", default="output/events", help="output folder of pipeline/catalogue.py")
    a = ap.parse_args()
    d = pd.read_pickle(os.path.join(a.events, "amadeus_groups.pkl")).reset_index(drop=True)
    disk = d.run.isin(set(os.listdir(data.EXTRACTED_DIR))).to_numpy()
    click = (d.cyc10 < MAX_CYCLES).to_numpy()
    high = (d.f_centroid >= F_SPLIT_HZ).to_numpy()
    fs_seen, clicks = set(), {}
    for group, above, name, _ in PANELS:
        m = (d.group == group).to_numpy() & (high if above else ~high)
        k = d[m & click & disk & (d.snr_peak >= SNR_MIN).to_numpy()]
        sel = k.sample(n=min(4 * N, len(k)), random_state=11)
        clicks[name], n_read, n_clip = snippets(sel, fs_seen)
        print(f"{name}: {m.sum()} events in the group, tones (>= {MAX_CYCLES} cycles) left out {100 * (m & ~click).sum() / max(m.sum(), 1):.1f} %; "
              f"{len(k)} with DE SNR >= {SNR_MIN:g} on disk, {len(sel)} drawn, {n_read} read, {n_clip} clipped left out, {len(clicks[name])} used")
    assert len(fs_seen) == 1, fs_seen
    fs = fs_seen.pop()
    w0, marg, smax = int(HALF_S * fs), int(0.25e-3 * fs), int(0.2e-3 * fs)
    tt = (np.arange(2 * w0) - w0) / fs

    style.setup()
    fig, axs = plt.subplots(1, 2, figsize=style.figsize("full", 0.36), sharex=True, sharey=True)
    means = {}
    for ax, (_, _, name, colour) in zip(axs, PANELS):
        A = align(clicks[name], w0, marg, smax)
        mu = A.mean(0)
        mu = mu / np.abs(mu).max()
        means[name.split()[0]] = mu
        r = np.array([np.corrcoef(x, mu)[0, 1] for x in A])
        for x in A[:20]:
            ax.plot(tt * 1e3, x, color=colour, lw=0.5, alpha=0.3)
        ax.plot(tt * 1e3, mu, color=colour, lw=1.8)
        ax.set_xlabel(f"time [ms], {name}")
        print(f"{name}: {len(A)} aligned clicks in the mean, 20 drawn; correlation of a click with the mean: median {np.median(r):.2f}, "
              f"16-84 % {np.percentile(r, 16):.2f} to {np.percentile(r, 84):.2f}; share with r >= 0.8: {100 * (r >= 0.8).mean():.0f} %")
    axs[0].set_ylabel("normalised pressure")
    axs[0].set_xlim(-0.3, 0.3)
    axs[0].set_ylim(-1.15, 1.15)
    fig.tight_layout(pad=0.3)
    path = style.save(fig, "ch5/ch5_click_train_mean")
    np.savez(path + ".npz", t_s=tt, fs=fs, **means)
    print("->", path)


if __name__ == "__main__":
    main()
