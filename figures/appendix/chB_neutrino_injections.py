"""Figure B.5 (fig:appB-injections): one neutrino pulse injected into one recorded AMADEUS noise
segment at peak SNR 1, 2, 5, 10 and 20 (rows).

Left the recorded data (noise plus pulse), right the residual of DeepExtractor with the injected
pulse (dashed), all band-limited to 1-70 kHz. Pulse, segment and position are the same in every
row. The pulse is taken from the JASPER draw of efficiency shard 0
(``injections.sample_jasper(per_energy=10, energy_step=2, seed=0)``): of the pulses with a
band-limited centroid of 5 to 20 kHz, the one closest to one cycle (-10 dB duration x centroid).
The segment is drawn with seed 7 among the held-out rows of the injection noise. Printed per row:
DE SNR of the detected event and the noise-weighted mismatch in 5 ms (caption numbers).

Input: the AMADEUS injection noise (``pipeline/noise_segments.py subset``, through
``acoustics.data.noise_segments``), the JASPER tables (``ACOUSTICS_JASPER``) and the network.

Usage
    python figures/appendix/chB_neutrino_injections.py
Output: <ACOUSTICS_FIGURES>/appendix/chB_neutrino_injections.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

from acoustics import data, deepextractor as de, events, injections, style

FS = de.FS
PEAK_SNRS = [1, 2, 5, 10, 20]
HALF = int(1.5e-3 * FS)
WIN = int(5e-3 * FS / 2)
SEED = 7
TOLERANCE = 5e-3 * FS


def mismatch(a, b, f_psd, psd):
    """100 (1 - match); match is the maximum over time shift and phase of <a|b> / sqrt(<a|a><b|b>),
    the inner product weighted with 1/psd over 1 to 70 kHz."""
    n = len(a)
    f = np.fft.rfftfreq(n, 1 / FS)
    w = ((f >= 1e3) & (f <= 70e3)) / np.interp(f, f_psd, psd)
    A, B = np.fft.rfft(a), np.fft.rfft(b)
    X = np.zeros(n, complex)
    X[:len(A)] = A * np.conj(B) * w
    return 100 * (1 - n * np.abs(np.fft.ifft(X)).max() / np.sqrt((np.abs(A) ** 2 * w).sum() * (np.abs(B) ** 2 * w).sum()))


def chosen_pulse():
    bank = injections.sample_jasper(data.JASPER_DIR, per_energy=10, energy_step=2, seed=0)
    cand = {}
    for name, g in bank.items():
        pb = de.band_limit(np.r_[np.zeros(500), np.asarray(g, float), np.zeros(500)], FS)
        sp = events.spectral(pb, FS, 0, len(pb), band_hz=de.BAND)
        cyc = events.duration_db(events.hilbert_envelope(pb), FS, 0, len(pb), db=10) * sp["f_centroid"]
        if 5e3 <= sp["f_centroid"] <= 20e3 and np.isfinite(cyc):
            cand[name] = (cyc, sp["f_centroid"])
    name = min(cand, key=lambda k: abs(cand[k][0] - 1.0))
    print(f"pulse {name}: {cand[name][0]:.2f} cycles, centroid {cand[name][1] / 1e3:.1f} kHz")
    return np.asarray(bank[name], float)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", default=de.DEFAULT_CHECKPOINT)
    a = ap.parse_args()

    t = chosen_pulse()
    segs, _ = data.noise_segments("amadeus")
    _, held_out = data.noise_segments("amadeus", held_out=True)
    held_out = set(held_out.tolist())
    rj = np.random.default_rng(SEED)
    j = int(rj.integers(segs.shape[0]))
    while j not in held_out:
        j = int(rj.integers(segs.shape[0]))
    noise = np.asarray(segs[j], float)
    f_psd, psd = welch(noise, fs=FS, nperseg=4096)
    print(f"noise segment: row {j}")
    model, scaler, cfg = de.load(a.checkpoint)

    style.setup()
    fig, axs = plt.subplots(len(PEAK_SNRS), 2, figsize=style.figsize("full", 1.1), sharex=True)
    for k, s in enumerate(PEAK_SNRS):
        x, i_true, scale = injections.inject_peak_snr(noise, t, float(s), np.random.default_rng(SEED), fs=FS)
        i_start = i_true - int(np.argmax(np.abs(t)))
        truth = np.zeros_like(x)
        truth[i_start:i_start + len(t)] = scale * t
        truth = de.band_limit(truth, FS)
        bg, res, _ = de.separate(x, model, scaler, cfg, fs=FS)
        snr, env, _, r_band, _ = de.snr_trace(bg, res, fs=FS)
        hits = [e for e in events.hysteresis_events(env, FS) if abs(e[2] - i_true) <= TOLERANCE]
        best = max(hits, key=lambda e: snr[e[2]]) if hits else None
        xb = de.band_limit(x, FS)
        m5 = slice(i_true - WIN, i_true + WIN)
        print(f"peak SNR {s}: " + (f"found, DE SNR {snr[best[2]]:.2f}" if best else "not detected")
              + f"; mismatch (5 ms) DeepExtractor {mismatch(r_band[m5], truth[m5], f_psd, psd):.1f} %, "
              f"no extraction {mismatch(xb[m5], truth[m5], f_psd, psd):.1f} %")

        w = slice(i_true - HALF, i_true + HALF)
        tt = (np.arange(w.start, w.stop) - i_true) / FS * 1e3
        lim = 1.1 * max(np.abs(xb[w]).max(), np.abs(r_band[w]).max(), np.abs(truth[w]).max()) * 1e3
        axs[k, 0].plot(tt, xb[w] * 1e3, color=style.DATA, lw=0.6, label="recorded" if k == 0 else None)
        axs[k, 1].plot(tt, r_band[w] * 1e3, color="#13705d", lw=0.7, label="residual" if k == 0 else None)
        axs[k, 1].plot(tt, truth[w] * 1e3, color="k", lw=0.6, ls=(0, (3, 2)), label="injected" if k == 0 else None)
        for ax in axs[k]:
            ax.set_ylim(-lim, lim)
        axs[k, 0].set_ylabel(r"$p$ [mPa]")
    for ax in axs[0]:
        ax.legend(loc="upper right", markerfirst=False, ncol=2)
    for ax in axs[-1]:
        ax.set_xlabel("time from the injected peak [ms]")
    axs[0, 0].set_xlim(-1.5, 1.5)
    fig.tight_layout()
    print("->", style.save(fig, "appendix/chB_neutrino_injections"))


if __name__ == "__main__":
    main()
