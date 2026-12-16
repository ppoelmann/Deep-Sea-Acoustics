"""Figure 5.5 (fig:ch5-keten): from residual to detection, on one transient of the catalogue.

Four panels on one time axis: the recorded pressure, the background estimated by DeepExtractor,
the residual (all band-limited to 1-70 kHz, one vertical scale), and the Teager-Kaiser envelope of
the residual as (A - median)/sigma_A with the two thresholds of the event finder (8 and 3 sigma_A; axis label
as in the thesis since 13 Dec 2026, the quantity of Section 5.1.4).
The search window of the hysteresis rule and the pulse itself (the -10 dB duration of the
Hilbert envelope) are shaded. Same calls as the catalogue scan.

Input: the extracted run (``ACOUSTICS_EXTRACTED``) and the network (``ACOUSTICS_CHECKPOINT``).
The thesis figure is Antares_033465, hydrophone 12880, t = 14399.935963 s, half width 0.8 ms.

Usage
    python figures/ch5/ch5_chain.py [RUN T_EVENT_S HALF_WIDTH_MS]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_chain.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from acoustics import catalogue, deepextractor as de, events, style

FS = de.FS
RESIDUAL = "#13705d"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", nargs="?", default="Antares_033465")
    ap.add_argument("t_event_s", nargs="?", type=float, default=14399.935963)
    ap.add_argument("half_ms", nargs="?", type=float, default=0.8)
    ap.add_argument("--checkpoint", default=de.DEFAULT_CHECKPOINT)
    a = ap.parse_args()

    clip, i_ev = catalogue.event_window(a.run, a.t_event_s)
    model, scaler, cfg = de.load(a.checkpoint)
    bg, res, _ = de.separate(clip, model, scaler, cfg, fs=FS)
    snr, env, _, r_band, b_band = de.snr_trace(bg, res, fs=FS)
    med, sig = events.noise_level(env)
    found = events.hysteresis_events(env, FS)
    i0, i1, ip = min(found, key=lambda e: abs(e[2] - i_ev))
    x_band = de.band_limit(clip, FS)
    half = int(a.half_ms * 1e-3 * FS)
    mid = (i0 + i1) // 2
    s0, s1 = max(0, mid - half), min(len(clip), mid + half)
    tt = (np.arange(s0, s1) - i0) / FS * 1e3
    z = (env - med) / sig

    # the pulse: around the peak, where the Hilbert envelope stays within 10 dB of its maximum
    env_h = events.hilbert_envelope(r_band)
    pk = i0 + int(np.argmax(env_h[i0:i1]))
    thr10 = env_h[pk] / 10 ** 0.5
    pa = pk
    while pa > i0 and env_h[pa - 1] >= thr10:
        pa -= 1
    pb = pk
    while pb < i1 - 1 and env_h[pb + 1] >= thr10:
        pb += 1
    print(f"{a.run} t = {a.t_event_s:.3f} s: {len(found)} events in the window; search window "
          f"{(i1 - i0) / FS * 1e3:.2f} ms, pulse {(pb - pa + 1) / FS * 1e3:.3f} ms, envelope peak {z[ip]:.0f} sigma, "
          f"DE SNR {snr[ip]:.1f}")

    style.setup()
    fig, axs = plt.subplots(4, 1, figsize=style.figsize("two_thirds", 1.0), sharex=True)
    m = 1.1 * np.abs(x_band[s0:s1]).max()
    for ax, v, colour, label in ((axs[0], x_band, style.DATA, "recorded"),
                                 (axs[1], b_band, style.GREY, "estimated background"),
                                 (axs[2], r_band, RESIDUAL, "residual")):
        ax.plot(tt, v[s0:s1] * 1e3, color=colour, lw=0.7, label=label)
        ax.set_ylim(-m * 1e3, m * 1e3)
        ax.set_ylabel(r"$p$ [mPa]")
        ax.legend(loc="upper left")
    axs[3].plot(tt, np.maximum(z[s0:s1], 0.3), color=RESIDUAL, lw=0.8, label="envelope")
    axs[3].axhline(events.N_ON, color="k", lw=0.7, ls="--", label=r"$8\,\sigma_A$")
    axs[3].axhline(events.N_OFF, color="k", lw=0.7, ls=":", label=r"$3\,\sigma_A$")
    for ax in axs[2:]:
        ax.fill_between([float(tt[i0 - s0]), float(tt[min(i1, s1 - 1) - s0])], 0, 1, transform=ax.get_xaxis_transform(),
                        facecolor="#d4a017", edgecolor="none", alpha=0.3, zorder=0,
                        label="search window" if ax is axs[2] else None)
        ax.fill_between([float(tt[pa - s0]) - 0.5e3 / FS, float(tt[pb - s0]) + 0.5e3 / FS], 0, 1,
                        transform=ax.get_xaxis_transform(), facecolor="#c2410c", edgecolor="none", alpha=0.45,
                        zorder=0.5, label="pulse" if ax is axs[2] else None)
    small = dict(fontsize=7, handlelength=1.4, markerfirst=False, handletextpad=0.5, borderaxespad=0.3)
    axs[3].set_yscale("log")
    axs[3].set_ylim(0.3, 60 * z[s0:s1].max())
    axs[3].set_ylabel(r"$(A - \tilde{A})/\sigma_A$")
    axs[3].legend(loc="upper right", **small)
    h, lab = axs[2].get_legend_handles_labels()
    axs[2].legend(h[:1], lab[:1], loc="upper left")
    axs[2].add_artist(axs[2].get_legend())
    axs[2].legend(h[1:], lab[1:], loc="upper right", **small)
    axs[3].set_xlabel("time from the start of the search window [ms]")
    axs[0].set_xlim(tt[0], tt[-1])
    print("->", style.save(fig, "ch5/ch5_chain"))


if __name__ == "__main__":
    main()
