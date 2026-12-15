"""Figure B.4 (fig:appB-snr): the peak SNR and the DE SNR on one injection.

The injection of the left column of Figure 5.5 (ACoRNE ``on_axis`` pulse, seed 11, a segment of
the AMADEUS noise pool) at peak SNR 6. Left, the peak SNR: the injected pulse, its Teager-Kaiser
envelope A_g(t) and the rms sigma_n of the 2 s noise segment. Right, the DE SNR: the residual,
its envelope A(t) and the running rms sigma_b(t) of the estimated background. All band-limited
to 1-70 kHz; both panels share the axes.

Input: the AMADEUS noise pool of ``pipeline/noise_segments.py merge``, the ACoRNE templates
(``ACOUSTICS_ACORNE``) and the network (``ACOUSTICS_CHECKPOINT``).

Usage
    python figures/appendix/chB_snr_explained.py [--peak-snr 6] [--pool output/amadeus_backgrounds.npy]
Output: <ACOUSTICS_FIGURES>/appendix/chB_snr_explained.{png,pdf}
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from acoustics import data, deepextractor as de, events, injections, neutrino, style

FS = de.FS
SEED = 11
HALF_MS = 0.4
ENVELOPE, RESIDUAL, NOISE = "#c2410c", "#13705d", "#b5bcc2"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--peak-snr", type=float, default=6.0)
    ap.add_argument("--pool", default="output/amadeus_backgrounds.npy", help="noise pool of noise_segments.py merge")
    ap.add_argument("--checkpoint", default=de.DEFAULT_CHECKPOINT)
    a = ap.parse_args()

    segs = np.load(a.pool, mmap_mode="r")
    path = os.path.join(data.ACORNE_DIR, "template_bank_large_ACORNE_atten", "on_axis.bin")
    t = neutrino.load_templates([path])["on_axis"]
    rng = np.random.default_rng(SEED)
    j = int(rng.integers(0, segs.shape[0]))
    noise = np.asarray(segs[j], float)
    x, i0, scale = injections.inject_peak_snr(noise, t, a.peak_snr, rng, fs=FS)
    i_start = i0 - int(np.argmax(np.abs(t)))
    pulse = np.zeros(len(x))
    pulse[i_start:i_start + len(t)] = scale * t

    # peak SNR
    n_band, g_band = de.band_limit(noise, FS), de.band_limit(pulse, FS)
    env_g = events.teager(g_band)
    sigma_n = float(np.sqrt(np.mean(n_band ** 2)))
    # DE SNR, the calls of the scan
    model, scaler, cfg = de.load(a.checkpoint)
    bg, res, _ = de.separate(x, model, scaler, cfg, fs=FS)
    snr, env, sigma_b, r_band, b_band = de.snr_trace(bg, res, fs=FS)
    w = slice(i0 - int(2e-3 * FS), i0 + int(2e-3 * FS))
    ip = w.start + int(np.argmax(snr[w]))
    print(f"segment {j}: sigma_n {sigma_n * 1e3:.2f} mPa, peak SNR {env_g.max() / sigma_n:.2f}; "
          f"A {env[ip] * 1e3:.2f} mPa, sigma_b {sigma_b[ip] * 1e3:.2f} mPa, DE SNR {snr[ip]:.2f}")

    tt = (np.arange(len(x)) - i0) / FS * 1e3
    m = (tt >= -HALF_MS) & (tt <= HALF_MS)
    lo = 1.15 * min(g_band[m].min(), r_band[m].min(), n_band[m].min(), b_band[m].min()) * 1e3
    hi = 1.75 * max(env_g[m].max(), env[m].max(), n_band[m].max()) * 1e3

    style.setup()
    fig, axs = plt.subplots(1, 2, figsize=style.figsize("full", 0.40), sharey=True)
    ax = axs[0]
    ax.plot(tt[m], n_band[m] * 1e3, color=NOISE, lw=0.7, label="noise segment")
    ax.plot(tt[m], g_band[m] * 1e3, color="k", lw=1.0, label="injected pulse", zorder=4)
    ax.plot(tt[m], env_g[m] * 1e3, color=ENVELOPE, lw=1.0, label=r"envelope $A_g(t)$")
    ax.plot(tt[m], np.full(m.sum(), sigma_n * 1e3), color=style.DATA, lw=0.9, ls="--", label=r"$\sigma_n$")
    ax = axs[1]
    ax.plot(tt[m], b_band[m] * 1e3, color=NOISE, lw=0.7, label="estimated background")
    ax.plot(tt[m], r_band[m] * 1e3, color=RESIDUAL, lw=1.0, label="residual", zorder=4)
    ax.plot(tt[m], env[m] * 1e3, color=ENVELOPE, lw=1.0, label=r"envelope $A(t)$")
    ax.plot(tt[m], sigma_b[m] * 1e3, color=style.DATA, lw=0.9, ls="--", label=r"$\sigma_\mathrm{b}(t)$")
    for ax in axs:
        ax.set_xlim(-HALF_MS, HALF_MS)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("time relative to the peak [ms]")
        ax.legend(loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.4, handletextpad=0.4, borderaxespad=0.3)
    axs[0].set_ylabel(r"$p$ [mPa]")
    fig.tight_layout(pad=0.3)
    print("->", style.save(fig, "appendix/chB_snr_explained"))


if __name__ == "__main__":
    main()
