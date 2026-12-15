"""Figure fig:ch5-unet-page: the U-Net of DeepExtractor on one tile, with what every block responds to.

The schematic of fig:ch5-unet drawn upright for a whole page. Beside every encoder and decoder
block and below the bottleneck: the mean absolute activation over the filters of that block
(frequency upward, time to the right; colour scale from the 2nd to the 99.8th percentile of each
map). Top: the spectrograms (dB, one colour scale) of the tile that enters the network, of the noise
that the network returns and of their difference, the transients.

The tile: 64 ms (tile 15 of 31) of one segment of recorded AMADEUS noise (seed 11 in the noise
pool), with three kinds of simulated transient added, each scaled to a peak SNR as
:func:`acoustics.injections.inject_peak_snr` does (peak of the Teager-Kaiser envelope over the rms
of the band-limited 2 s segment):

* the ACoRNE neutrino pulse ``on_axis``, peak at 12 ms into the tile, peak SNR 17;
* a linear chirp from 12 to 40 kHz of 4 ms (Tukey window 0.3) starting at 26 ms, peak SNR 4;
* three clicks (Gabor pulses, 30 kHz, Q 4) at 43, 48.5 and 57 ms, peak SNR 8.

The whitening spectrum is the Welch spectrum of the same 2 s of noise WITHOUT the transients. The
chain of the thesis (:func:`acoustics.deepextractor.separate`) estimates it from the clip with its
transients; with three strong transients in one tile that spectrum holds their cross terms. The
figure illustrates the network, not the whitening. Otherwise the steps are those of ``separate``:
whitening, the tile to its own median and MAD, the scaler, STFT 512/64/32.

Input: the AMADEUS noise pool of ``pipeline/noise_segments.py merge`` (all 33,119 segments), the
ACoRNE templates (``ACOUSTICS_ACORNE``) and the network (``ACOUSTICS_CHECKPOINT``). The maps are
written next to the figure; ``--maps FILE`` draws from such a file without the network.

Usage
    python figures/ch5/ch5_unet_feature_maps.py [--pool output/amadeus_backgrounds.npy] [--maps FILE]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_unet_feature_maps.{png,pdf,npz}
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from acoustics import style

ENCODER, DECODER, BOTTLENECK = "#156082", "#E97132", "0.6"
SEED, TILE = 11, 15
HEIGHT_IN = 8.1                     # the figure is as wide as the text and fills a page
W, H = 1.25, 0.5                    # block size [in]
BW, BH = 1.42, 1.0                  # image size [in]
Y = [6.15, 5.02, 3.89, 2.76]        # the four levels
YB = 1.72                           # bottleneck
LABELS = ["64 filters\n257 × 289", "128 filters\n128 × 144", "256 filters\n64 × 72", "512 filters\n32 × 36"]


def feature_maps(pool, checkpoint):
    """The tile with its transients through the network; returns the dict that is drawn."""
    import torch
    from scipy.signal import welch
    from scipy.signal.windows import tukey

    from acoustics import data, deepextractor as de, events, neutrino

    torch.set_num_threads(4)
    fs = de.FS
    segs = np.load(pool, mmap_mode="r")
    model, scaler, cfg = de.load(checkpoint)
    j = int(np.random.default_rng(SEED).integers(0, segs.shape[0]))
    noise = np.asarray(segs[j], float)
    x = noise.copy()
    sigma = np.sqrt(np.mean(de.band_limit(x, fs) ** 2))
    n = int(round(de.TILE_S * fs))
    t0 = TILE * n

    def add(w, t_ms, peak_snr, centre=True):
        """Add w with its peak (or, without `centre`, its start) at t_ms into the tile."""
        w = peak_snr * sigma / events.teager(de.band_limit(w, fs)).max() * w
        i = t0 + int(round(t_ms * 1e-3 * fs)) - (int(np.argmax(np.abs(w))) if centre else 0)
        x[i:i + len(w)] += w

    on_axis = os.path.join(data.ACORNE_DIR, "template_bank_large_ACORNE_atten", "on_axis.bin")
    add(neutrino.load_templates([on_axis])["on_axis"], 12.0, 17.0)
    tt = np.arange(int(0.004 * fs)) / fs
    add(tukey(len(tt), 0.3) * np.sin(2 * np.pi * (12e3 * tt + 0.5 * (40e3 - 12e3) / tt[-1] * tt ** 2)), 26.0, 4.0,
        centre=False)
    for t_click in (43.0, 48.5, 57.0):
        f, q = 30e3, 4.0
        s = q / (2 * np.pi * f)
        tg = (np.arange(int(8 * s * fs)) - int(8 * s * fs) / 2) / fs
        add(np.exp(-0.5 * (tg / s) ** 2) * np.sin(2 * np.pi * f * tg), t_click, 8.0)

    nper = int(round(min(de.WELCH_NPERSEG_S, len(x) / fs / 2) * fs))
    f_psd, psd = welch(noise, fs=fs, nperseg=max(256, min(nper, len(x))))      # the noise without the transients
    tile = de.whiten(x, f_psd, psd, fs)[t0:t0 + n]
    med = np.median(tile)
    mad = np.median(np.abs(tile - med)) * 1.4826
    tile = (tile - med) / mad * float(scaler.scale_[0]) + float(scaler.mean_[0])
    tile = scaler.transform(tile.reshape(-1, 1)).reshape(1, -1)
    spec = de.stft_mag_phase(tile, cfg)

    maps = {}

    def hook(name):
        def keep(_module, _input, output):
            maps[name] = output.detach().abs().mean(dim=1)[0].numpy()
        return keep

    for i, block in enumerate(model.downs):
        block.register_forward_hook(hook(f"enc{i + 1}"))
    model.bottleneck.register_forward_hook(hook("bottleneck"))
    for i, block in enumerate(model.ups[1::2]):
        block.register_forward_hook(hook(f"dec{4 - i}"))
    with torch.no_grad():
        out = model(spec)
    noise_td = de.istft_mag_phase(out, cfg, n).numpy()
    magnitude = lambda v: de.stft_mag_phase(np.atleast_2d(v), cfg)[0, 0].numpy()
    print(f"noise segment {j}, tile {TILE}, rms of the band-limited segment {sigma:.4g} Pa; rms of the tile / noise / "
          f"residual (scaled units): {np.std(tile):.4g} {np.std(noise_td):.4g} {np.std(tile - noise_td):.4g}")
    return dict(segment=j, tile=TILE, spec_recording=magnitude(tile), spec_noise=magnitude(noise_td),
                spec_residual=magnitude(tile - noise_td), input_magnitude=spec[0, 0].numpy(),
                output_magnitude=out[0, 0].numpy(), **maps)


def draw(fm):
    width = style.figsize("full", 1.0)[0]
    fig = plt.figure(figsize=(width, HEIGHT_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, HEIGHT_IN)
    ax.axis("off")
    xl, xr, xb = BW + 0.12 + W / 2, width - BW - 0.12 - W / 2, width / 2

    def box(x, y, colour, text, white):
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0.01,rounding_size=0.05",
                                    facecolor=colour, edgecolor="none"))
        ax.text(x, y, text, ha="center", va="center", fontsize=8, color="white" if white else "black")

    def arrow(p, q, ls="-", colour="0.2"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.9, ls=ls, color=colour,
                                     shrinkA=0, shrinkB=0))

    def image(x0, y0, z, vmin, vmax):
        ia = ax.inset_axes([x0, y0, BW, BH], transform=ax.transData)
        ia.imshow(z, origin="lower", aspect="auto", interpolation="nearest", cmap="viridis", vmin=vmin, vmax=vmax)
        ia.set_xticks([])
        ia.set_yticks([])
        for sp in ia.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.5)
            sp.set_color("0.3")

    def activation(x0, y0, z):
        lo, hi = np.percentile(z, [2, 99.8])
        image(x0, y0, z, lo, hi)

    for i, (y, label) in enumerate(zip(Y, LABELS)):
        box(xl, y, ENCODER, label, True)
        box(xr, y, DECODER, label, False)
        arrow((xl + W / 2 + 0.04, y), (xr - W / 2 - 0.04, y), ls=(0, (3, 2)), colour="0.5")
        activation(0.0, y - BH / 2, fm[f"enc{i + 1}"])
        activation(width - BW, y - BH / 2, fm[f"dec{i + 1}"])
    box(xb, YB, BOTTLENECK, "1024 filters\n16 × 18", True)
    for a, b in zip(Y[:-1], Y[1:]):
        arrow((xl, a - H / 2), (xl, b + H / 2))
        arrow((xr, b + H / 2), (xr, a - H / 2))
        ax.text(xl - 0.1, (a + b) / 2, "÷2", ha="right", va="center", fontsize=8)
        ax.text(xr + 0.1, (a + b) / 2, "×2", ha="left", va="center", fontsize=8)
    ym = (Y[-1] - H / 2 + YB) / 2
    ax.text(xl - 0.1, ym, "÷2", ha="right", va="center", fontsize=8)
    ax.text(xr + 0.1, ym, "×2", ha="left", va="center", fontsize=8)
    ax.plot([xl, xl], [Y[-1] - H / 2, YB], color="0.2", lw=0.9)
    arrow((xl, YB), (xb - W / 2, YB))
    ax.plot([xb + W / 2, xr], [YB, YB], color="0.2", lw=0.9)
    arrow((xr, YB), (xr, Y[-1] - H / 2))
    activation(xb - BW / 2, YB - H / 2 - 0.08 - BH, fm["bottleneck"])

    # input and output as spectrograms in dB, one colour scale
    db = {k: 20 * np.log10(np.maximum(fm[k], 1e-12)) for k in ("spec_recording", "spec_noise", "spec_residual")}
    vmax = db["spec_recording"].max()
    vmin = np.percentile(db["spec_recording"], 5)
    ys = Y[0] + H / 2 + 0.32

    def spectrogram(xc, key, label):
        image(xc - BW / 2, ys, db[key], vmin, vmax)
        ax.text(xc, ys + BH + 0.05, label, ha="center", va="bottom", fontsize=8, linespacing=1.2)

    spectrogram(xl, "spec_recording", "recording")
    arrow((xl, ys - 0.04), (xl, Y[0] + H / 2))
    spectrogram(xr, "spec_noise", "noise")
    arrow((xr, Y[0] + H / 2), (xr, ys - 0.04))
    spectrogram(width - BW / 2, "spec_residual", "transients\n(recording $-$ noise)")

    handles = [Patch(facecolor=ENCODER), Patch(facecolor=BOTTLENECK), Patch(facecolor=DECODER),
               Line2D([], [], color="0.2", ls="none", marker="$÷2$", markersize=10),
               Line2D([], [], color="0.2", ls="none", marker="$×2$", markersize=10),
               Line2D([], [], color="0.5", lw=0.9, ls=(0, (3, 2)))]
    ax.legend(handles, ["encoder", "bottleneck", "decoder", "halve the resolution", "double the resolution",
                        "skip connection"], loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
              fontsize=7.5, handlelength=1.8, columnspacing=1.2)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pool", default="output/amadeus_backgrounds.npy", help="noise pool of noise_segments.py merge")
    ap.add_argument("--checkpoint", default=None, help="network (default ACOUSTICS_CHECKPOINT)")
    ap.add_argument("--maps", default=None, help="draw from a stored npz of this script instead of running the network")
    a = ap.parse_args()
    if a.maps:
        fm = dict(np.load(a.maps))
    else:
        from acoustics import deepextractor as de
        fm = feature_maps(a.pool, a.checkpoint or de.DEFAULT_CHECKPOINT)
    style.setup()
    path = style.save(draw(fm), "ch5/ch5_unet_feature_maps")
    if not a.maps:
        np.savez(path + ".npz", **fm)
    print("->", path)


if __name__ == "__main__":
    main()
