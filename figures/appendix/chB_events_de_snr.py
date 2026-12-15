"""Figure B.6 (fig:appB-events): six AMADEUS catalogue events from low to high DE SNR (0.5, 1, 2,
5, 10 and 50), recorded data (left) and residual of DeepExtractor (right), +-3 ms around the peak,
one pressure scale per row (hydrophone 12880).

Per target one random event (seed 4) with a catalogue DE SNR within 5 % of the target. The two
scan windows that hold the event (centred on the whole seconds around it) are separated again and
the one whose DE SNR is closest to the catalogue value is used; the event is accepted when its
envelope peak is the largest within +-3 ms and the recomputed DE SNR lies within 15 % of the
catalogue value (up to 60 draws). Runs that are not extracted are skipped.

Input: the AMADEUS catalogue (``python -m acoustics.catalogue merge output/catalogue/h12880
output/catalogue_amadeus.pkl``), the extracted runs and the network.

Usage
    python figures/appendix/chB_events_de_snr.py [--catalogue output/catalogue_amadeus.pkl]
Output: <ACOUSTICS_FIGURES>/appendix/chB_events_de_snr.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustics import catalogue, data, deepextractor as de, style

FS = de.FS
HALF = int(3e-3 * FS)
TARGETS = [0.5, 1, 2, 5, 10, 50]
SEED = 4
MAX_DRAWS = 60


def separate_at(run, t_event, centre, model, scaler, cfg):
    """(DE SNR at the event, clip, envelope, residual, peak sample) in the window centred on `centre`, or None."""
    clip, _ = catalogue.event_window(run, float(centre))
    if clip is None:
        return None
    i_ev = int(round((t_event - centre) * FS)) + len(clip) // 2
    if i_ev - HALF - 1000 < 0 or i_ev + HALF + 1000 > len(clip):
        return None
    bg, res, _ = de.separate(clip, model, scaler, cfg, fs=FS)
    snr, env, _, r_band, _ = de.snr_trace(bg, res, fs=FS)
    w = slice(i_ev - int(2e-4 * FS), i_ev + int(2e-4 * FS))
    ip = w.start + int(np.argmax(env[w]))
    return snr[ip], clip, env, r_band, ip


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--catalogue", default="output/catalogue_amadeus.pkl", help="merged AMADEUS catalogue")
    ap.add_argument("--checkpoint", default=de.DEFAULT_CHECKPOINT)
    a = ap.parse_args()

    c = pd.read_pickle(a.catalogue)
    rng = np.random.default_rng(SEED)
    model, scaler, cfg = de.load(a.checkpoint)
    style.setup()
    fig, axs = plt.subplots(len(TARGETS), 2, figsize=style.figsize("full", 1.25), sharex=True)
    for k, s in enumerate(TARGETS):
        cand = c[(c.snr_peak > 0.95 * s) & (c.snr_peak < 1.05 * s)]
        for draw in range(MAX_DRAWS):
            e = cand.iloc[rng.integers(len(cand))]
            best = None
            for centre in (np.floor(e.t_event_s), np.floor(e.t_event_s) + 1.0):
                try:
                    run = data.load_run(str(e.run), mmap=True)
                except FileNotFoundError:
                    break
                r = separate_at(run, e.t_event_s, centre, model, scaler, cfg)
                if r is not None and (best is None or abs(r[0] - e.snr_peak) < abs(best[0] - e.snr_peak)):
                    best = r
            if best is None:
                continue
            snr_here, clip, env, r_band, ip = best
            s0, s1 = ip - HALF, ip + HALF
            outside = np.r_[env[s0:ip - int(3e-4 * FS)], env[ip + int(3e-4 * FS):s1]]
            if env[ip] >= outside.max() and abs(snr_here / e.snr_peak - 1) < 0.15:
                break
        tt = (np.arange(s0, s1) - ip) / FS * 1e3
        x = de.band_limit(clip, FS)
        print(f"target {s}: draw {draw}, {e.run} t = {e.t_event_s:.4f} s, catalogue DE SNR {e.snr_peak:.2f}, "
              f"here {snr_here:.2f}")
        m = 1.1 * max(np.abs(x[s0:s1]).max(), np.abs(r_band[s0:s1]).max()) * 1e3
        axs[k, 0].plot(tt, x[s0:s1] * 1e3, color=style.DATA, lw=0.6, label="recorded" if k == 0 else None)
        axs[k, 1].plot(tt, r_band[s0:s1] * 1e3, color="#13705d", lw=0.6, label="residual" if k == 0 else None)
        for ax in axs[k]:
            ax.set_ylim(-m, m)
        axs[k, 0].set_ylabel(r"$p$ [mPa]")
    for ax in axs[0]:
        ax.legend(loc="upper right", markerfirst=False)
    for ax in axs[-1]:
        ax.set_xlabel("time from the peak [ms]")
    fig.tight_layout()
    print("->", style.save(fig, "appendix/chB_events_de_snr"))


if __name__ == "__main__":
    main()
