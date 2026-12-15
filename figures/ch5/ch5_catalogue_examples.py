"""Figure fig:ch5-voorbeelden: three events of the AMADEUS catalogue, residual of the network (top, normalised)
and its spectrogram (bottom) within +-1.5 ms of the peak. Columns: a ping of the positioning system; an event
alone in its direction that resembles the mean fast click; one that resembles the mean slow click.

Similarity: largest normalised correlation over shifts of +-0.2 ms and both signs between the band-limited raw
click of hydrophone 12880 and the mean clicks of fig:ch5-klikgemiddelde (the npz of
figures/ch5/ch5_click_train_mean.py). Candidates: DE SNR 15 to 40, run on disk, not clipped; 'alone' events
that are not the 27 kHz pinger (centroid 26.5-27.5 kHz and elevation below -80 deg), at most 800 drawn
(random_state 11). Column 2: fast similarity >= 0.8 and above the slow one; column 3: slow similarity >= 0.9
and above the fast one. Per column the candidates are taken in order of distance to the column median in
(log Q, log cycles, centroid / 20 kHz); the first whose band-limited residual has no other peak above half of
its own peak outside +-0.3 ms within +-1.5 ms is drawn (the ping column takes the first).

Input: amadeus_groups.pkl of ``pipeline/catalogue.py groups``, the npz of ch5_click_train_mean.py, the
extracted runs (ACOUSTICS_EXTRACTED) and the network (ACOUSTICS_CHECKPOINT).

Usage
    python figures/ch5/ch5_catalogue_examples.py --templates <ACOUSTICS_FIGURES>/ch5/ch5_click_train_mean.npz [--events output/events]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_catalogue_examples.{png,pdf}
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import hilbert, spectrogram

from acoustics import catalogue, data, style
from acoustics import deepextractor as de

FS = de.FS
SENSOR = 12880
CLIP_ADC = 3200
HALF_MS = 3.0
ZOOM_MS = 1.5


class Templates:
    def __init__(self, path):
        z = np.load(path)
        self.fs = float(z["fs"])
        self.fast, self.slow = z["fast"], z["slow"]
        self.w0 = len(self.fast) // 2
        self.smax = int(0.2e-3 * self.fs)
        self.marg = int(0.25e-3 * self.fs)
        self.cache = {}

    def snippet(self, ev):
        """Band-limited raw click around its envelope peak (None: not readable, 'clip': clipped)."""
        if ev.run not in self.cache:
            p = data.run_dir(ev.run)
            try:
                self.cache[ev.run] = (np.load(os.path.join(p, "waveforms.npy"), mmap_mode="r"), np.load(os.path.join(p, "blocks.npy")),
                                      list(np.load(os.path.join(p, "sensors.npy"))), json.load(open(os.path.join(p, "metadata.json"))))
            except (FileNotFoundError, ValueError):
                return None
        W, bl, sl, meta = self.cache[ev.run]
        fs = meta["fs"]
        assert fs == self.fs, fs
        si = sl.index(SENSOR)
        i = np.where((bl[:, 0] <= ev.t_event_s) & (ev.t_event_s < bl[:, 0] + bl[:, 1] / fs))[0]
        if len(i) != 1:
            return None
        i = i[0]
        j = int(round((ev.t_event_s - bl[i, 0]) * fs))
        n = int(10e-3 * fs)
        if j < n or j + n > int(bl[i, 1]):
            return None
        raw = np.asarray(W[si, i, j - n:j + n], dtype=np.float64)
        if np.abs(raw[n - int(3e-3 * fs):n + int(3e-3 * fs)]).max() >= CLIP_ADC:
            return "clip"
        x = de.band_limit(raw - raw.mean(), fs)
        env = np.abs(hilbert(x))
        h = int(0.3e-3 * fs)
        ip = int(np.argmax(env[n - h:n + h])) + n - h
        w = self.w0 + self.marg
        return x[ip - w:ip + w] if ip - w >= 0 and ip + w <= len(x) else None

    def similarity(self, x, tpl):
        w0, m = self.w0, self.marg
        return max(abs(np.dot(x[m + k:m + k + 2 * w0], tpl)) / (np.linalg.norm(x[m + k:m + k + 2 * w0]) * np.linalg.norm(tpl) + 1e-30)
                   for k in range(-self.smax, self.smax + 1))


def by_distance_to_median(s, g):
    a = np.c_[np.log10(g.q), np.log10(g.cyc10), g.f_centroid / 20e3]
    return [s.loc[g.index[k]] for k in np.argsort(((a - np.median(a, 0)) ** 2).sum(1))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", default="output/events", help="output folder of pipeline/catalogue.py")
    ap.add_argument("--templates", required=True, help="npz of figures/ch5/ch5_click_train_mean.py")
    ap.add_argument("--checkpoint", default=de.DEFAULT_CHECKPOINT)
    a = ap.parse_args()
    s = pd.read_pickle(os.path.join(a.events, "amadeus_groups.pkl"))
    on_disk = s.run.map(lambda r: os.path.exists(os.path.join(data.run_dir(r), "waveforms.npy")))
    base = (s.snr_peak >= 15) & (s.snr_peak <= 40) & (s.q > 0) & (s.cyc10 > 0) & on_disk

    T = Templates(a.templates)
    pinger = s.f_centroid.between(26.5e3, 27.5e3) & (s.elev6 < -80)
    al = s[base & (s.group == "alone") & ~pinger]
    al = al.sample(n=min(800, len(al)), random_state=11)
    sim = {}
    for idx, ev in al.iterrows():
        x = T.snippet(ev)
        if x is None or isinstance(x, str):
            continue
        sim[idx] = (T.similarity(x, T.fast), T.similarity(x, T.slow))
    S = pd.DataFrame(sim, index=["fast", "slow"]).T
    S["best"] = S.max(1)
    print(f"alone candidates {len(al)}, tested {len(S)}; similarity >= 0.9: {(S.best >= 0.9).sum()}, < 0.5 with both: {(S.best < 0.5).sum()}, "
          f"median best {S.best.median():.2f}")
    columns = [("positioning\nsystem", "#b45309", s[base & (s.group == "instrument") & (s.kind == "positioning")]),
               ("alone, resembles\nthe fast click", "#8a9199", s.loc[S.index[(S.fast >= 0.8) & (S.fast > S.slow)]]),
               ("alone, resembles\nthe slow click", "#8a9199", s.loc[S.index[(S.slow >= 0.9) & (S.slow > S.fast)]])]

    model, scaler, cfg = de.load(a.checkpoint)
    chosen, res = [], []
    for name, colour, g in columns:
        for nr, ev in enumerate(by_distance_to_median(s, g)[:15]):
            clip, i_ev = catalogue.event_window(str(ev.run), float(ev.t_event_s))
            _, r, _ = de.separate(clip, model, scaler, cfg, fs=FS)
            rb = de.band_limit(r, FS)
            w = int(0.5e-3 * FS)
            ip = max(0, i_ev - w) + int(np.argmax(np.abs(rb[max(0, i_ev - w):i_ev + w])))
            h = int(HALF_MS * 1e-3 * FS)
            v = rb[max(0, ip - h):ip + h]
            tt = (np.arange(len(v)) - len(v) // 2) / FS * 1e3
            outside = (np.abs(tt) > 0.3) & (np.abs(tt) <= ZOOM_MS)
            clean = np.abs(v[outside]).max() < 0.5 * np.abs(v[np.abs(tt) <= 0.3]).max()
            if name.startswith("positioning") or clean:
                break
            print(f"  {name!r}: candidate {nr} {ev.run} t = {ev.t_event_s:.6f} skipped (other peak in the window)")
        chosen.append((name, colour, ev))
        res.append(v)
        extra = f", similarity fast {S.fast[ev.name]:.2f} slow {S.slow[ev.name]:.2f}" if ev.name in S.index else ""
        print(f" {name!r}: {len(g)} candidates; chosen no. {nr} {ev.run} t = {ev.t_event_s:.6f} s, DE SNR {ev.snr_peak:.1f}, Q {ev.q:.1f}, "
              f"cycles {ev.cyc10:.1f}, centroid {ev.f_centroid / 1e3:.1f} kHz, tau {1e6 * ev.dur_10db:.0f} us, elevation {ev.elev6:.0f} deg{extra}")

    style.setup()
    fig = plt.figure(figsize=style.figsize("full", 0.46))
    gs = fig.add_gridspec(2, len(chosen), height_ratios=[0.9, 1.1])
    for j, ((name, colour, ev), v) in enumerate(zip(chosen, res)):
        tt = (np.arange(len(v)) - len(v) // 2) / FS * 1e3
        zm = np.abs(tt) <= ZOOM_MS
        a1 = fig.add_subplot(gs[0, j])
        a1.plot(tt, v / np.abs(v[zm]).max(), color=colour, lw=0.7)
        a1.set_ylim(-1.1, 1.1)
        a1.set_yticks([])
        a1.tick_params(labelbottom=False)
        a1.set_xlim(-ZOOM_MS, ZOOM_MS)
        f, t_, Sx = spectrogram(v, fs=FS, nperseg=64, noverlap=56, nfft=256)
        a2 = fig.add_subplot(gs[1, j], sharex=a1)
        SdB = 10 * np.log10(Sx + 1e-30)
        tc = (t_ - len(v) / FS / 2) * 1e3
        tz = np.abs(tc) <= ZOOM_MS
        a2.pcolormesh(tc, f / 1e3, SdB, vmin=SdB[:, tz].max() - 45, vmax=SdB[:, tz].max(), cmap="magma", rasterized=True, shading="auto")
        a2.set_ylim(0, 70)
        a2.set_xticks([-1, 0, 1])
        a2.set_xlabel(f"time [ms]\n{name}")
        if j == 0:
            a1.set_ylabel("residual")
            a2.set_ylabel(style.FREQ_LABEL)
        else:
            a2.tick_params(labelleft=False)
    print("->", style.save(fig, "ch5/ch5_catalogue_examples"))


if __name__ == "__main__":
    main()
