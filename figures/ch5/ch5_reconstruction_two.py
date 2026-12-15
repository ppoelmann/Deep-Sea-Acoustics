"""Figure 5.5 (fig:ch5-reconstructie): DeepExtractor on two injections in recorded AMADEUS noise.

Left a neutrino pulse (ACoRNE template ``on_axis``), right a noise burst the network has never
seen (of the twelve bursts of the mismatch test, the one closest to four cycles, below 40 kHz
and shorter than 1.5 ms; zero-padded to the 2360 samples of the ACoRNE template). Both injected
at peak SNR 17 into a random segment of the noise pool (seeds 11 and 12). Rows: the input, the
background estimated by the network, the residual with the injected waveform (dashed); all
band-limited to 1-70 kHz, one vertical scale per column.

Input: the AMADEUS noise pool of ``pipeline/noise_segments.py merge`` (all 33,119 segments),
the ACoRNE templates (``ACOUSTICS_ACORNE``) and the network (``ACOUSTICS_CHECKPOINT``).

Usage
    python figures/ch5/ch5_reconstruction_two.py [--pool output/amadeus_backgrounds.npy]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_reconstruction_two.{png,pdf}
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from acoustics import data, deepextractor as de, events, injections, neutrino, style, validation

FS = de.FS
PEAK_SNR = 17.0
HALF_MS = 1.5
N_PAD = neutrino.TEMPLATE_SAMPLES     # 16.39 ms, the length of the ACoRNE templates


def burst_shape(g):
    """(cycles from the -10 dB duration, centroid frequency, Q) of a clean burst, padded with 500 zeros."""
    pb = de.band_limit(np.r_[np.zeros(500), np.asarray(g, float), np.zeros(500)], FS)
    sp = events.spectral(pb, FS, 0, len(pb), band_hz=de.BAND)
    d10 = events.duration_db(events.hilbert_envelope(pb), FS, 0, len(pb), db=10)
    return d10 * sp["f_centroid"], sp["f_centroid"], sp["q"]


def chosen_burst():
    bursts = {k: v["g"] for k, v in validation.mismatch_bursts().items()}
    cand = {k: burst_shape(g) for k, g in bursts.items() if len(g) / FS < 1.5e-3}
    cand = {k: v for k, v in cand.items() if v[1] < 40e3} or cand
    name = min(cand, key=lambda k: abs(cand[k][0] - 4.0))
    g = bursts[name]
    padded = np.zeros(N_PAD)
    p0 = (N_PAD - len(g)) // 2
    padded[p0:p0 + len(g)] = g
    print(f"noise burst {name}: {len(g) / FS * 1e3:.2f} ms, {cand[name][0]:.1f} cycles, "
          f"centroid {cand[name][1] / 1e3:.1f} kHz, Q {cand[name][2]:.1f}")
    return padded


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pool", default="output/amadeus_backgrounds.npy", help="noise pool of noise_segments.py merge")
    ap.add_argument("--checkpoint", default=de.DEFAULT_CHECKPOINT)
    a = ap.parse_args()

    segs = np.load(a.pool, mmap_mode="r")
    model, scaler, cfg = de.load(a.checkpoint)
    on_axis = os.path.join(data.ACORNE_DIR, "template_bank_large_ACORNE_atten", "on_axis.bin")
    shown = [("neutrino pulse", neutrino.load_templates([on_axis])["on_axis"], 11),
             ("noise burst", chosen_burst(), 12)]

    style.setup()
    fig, axs = plt.subplots(3, 2, figsize=style.figsize("full", 0.58), sharex="col", sharey="col")
    for k, (name, t, seed) in enumerate(shown):
        rng = np.random.default_rng(seed)
        j = int(rng.integers(0, segs.shape[0]))
        x, i0, scale = injections.inject_peak_snr(np.asarray(segs[j], float), t, PEAK_SNR, rng, fs=FS)
        _, res, _ = de.separate(x, model, scaler, cfg, fs=FS)
        inp, rec = de.band_limit(x, FS), de.band_limit(res, FS)
        bg = inp - rec
        i_start = i0 - int(np.argmax(np.abs(t)))
        truth = np.zeros(len(x))
        truth[i_start:i_start + len(t)] = scale * t
        truth = de.band_limit(truth, FS)
        print(f"{name}: segment {j}, seed {seed}, peak {np.abs(truth).max() * 1e3:.0f} mPa")

        tt = (np.arange(len(x)) - i0) / FS * 1e3
        m = (tt >= -HALF_MS) & (tt <= HALF_MS)
        axs[0, k].plot(tt[m], inp[m] * 1e3, color=style.DATA, lw=0.8, label=f"noise and injected {name}")
        axs[1, k].plot(tt[m], bg[m] * 1e3, color=style.GREY, lw=0.8, label="estimated background")
        axs[2, k].plot(tt[m], rec[m] * 1e3, color="#13705d", lw=1.0, label="residual")
        axs[2, k].plot(tt[m], truth[m] * 1e3, color="k", lw=0.8, ls=(0, (3, 2)), label=f"injected {name}")
        lo, hi = axs[0, k].get_ylim()            # room above the waveform for the legend
        axs[0, k].set_ylim(lo, hi + 0.22 * (hi - lo))
        for r in range(3):
            axs[r, k].legend(loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.2, handletextpad=0.4,
                             borderaxespad=0.2)
        axs[2, k].set_xlabel("time relative to the peak [ms]")
        axs[0, k].set_xlim(-HALF_MS, HALF_MS)
    for r in range(3):
        axs[r, 0].set_ylabel(r"$p$ [mPa]")
    print("->", style.save(fig, "ch5/ch5_reconstruction_two"))


if __name__ == "__main__":
    main()
