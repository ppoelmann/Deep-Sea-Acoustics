"""Separation of a recording into background and residual with DeepExtractor.

DeepExtractor (T. Dooney, MIT licence) is a U-Net that takes the spectrogram of
a short tile of whitened data and returns the spectrogram of the background.
The residual, data minus background, holds the transients. This module wraps
the network as it is used in the thesis:

* the data are whitened with a Welch PSD of the whole clip (2 s),
* the network works on tiles of 64 ms (STFT 512 / 64 / 32 at 144 kHz),
* every tile is normalised to its own median and MAD before the network and
  scaled back afterwards,
* background and residual are dewhitened with the same filter, in Pa.

The DE SNR of an event is the Teager-Kaiser envelope of the band-limited
residual divided by the running rms (50 ms) of the band-limited background.
"""
import os

import joblib
import numpy as np
import torch
from deepextractor.models.architectures import UNET2D
from scipy.fft import irfft, rfft, rfftfreq
from scipy.signal import welch

from acoustics.transients import events

FS = 144000.0                  # sampling rate of the network (AMADEUS is resampled to it)
BAND = (1000.0, 70000.0)       # band in which events are measured
MODEL_BAND = (0.0, 72000.0)    # frequency bins the network sees
TILE_S = 0.064                 # tile length of the network
WELCH_NPERSEG_S = 0.5          # Welch segments of the PSD used for whitening
N_FFT, WIN_LENGTH, HOP_LENGTH = 512, 64, 32
FEATURES = [64, 128, 256, 512]  # channels of the U-Net levels
TILE_BATCH = 4                 # tiles per forward pass; only affects memory
SIGMA_WINDOW_MS = 50.0         # running rms window of the background

# Network used for both sites in the thesis (phase 2, epoch 29).
DEFAULT_CHECKPOINT = os.environ.get("ACOUSTICS_CHECKPOINT", "models/amadeus_short_phase2")


# --------------------------------------------------------------------------- helpers

def band_limit(x, fs=FS, band=BAND):
    """Zero all Fourier components outside `band`."""
    X = rfft(x)
    f = rfftfreq(len(x), 1 / fs)
    return irfft(np.where((f >= band[0]) & (f <= band[1]), X, 0), n=len(x))


def whiten(x, f_psd, psd, fs=FS):
    """Divide by sqrt(PSD) in the frequency domain."""
    n = x.shape[-1]
    f = np.fft.rfftfreq(n, d=1 / fs)
    p = np.interp(f, f_psd, psd, left=psd[0], right=psd[-1])
    floor = psd[psd > 0].min() if np.any(psd > 0) else 1.0
    p = np.where(p > 0, p, floor)
    return np.fft.irfft(np.fft.rfft(x, axis=-1) / np.sqrt(p), n=n, axis=-1)


def stft_config(fs=FS, n_fft=N_FFT, win_length=WIN_LENGTH, hop_length=HOP_LENGTH):
    """STFT settings; a Hann window with 50 % overlap satisfies overlap-add."""
    assert hop_length == win_length // 2 and win_length <= n_fft
    return dict(fs=fs, n_fft=n_fft, win_length=win_length, hop_length=hop_length,
                window=torch.hann_window(win_length))


def _band_bins(n_fft, fs, band):
    f = np.fft.rfftfreq(n_fft, d=1 / fs)
    return np.nonzero((f >= band[0]) & (f <= band[1]))[0]


def stft_mag_phase(x, cfg, band=MODEL_BAND):
    """(N, n) time series -> (N, 2, bins, frames) magnitude and phase."""
    s = torch.stft(torch.as_tensor(x, dtype=torch.float32), n_fft=cfg["n_fft"],
                   hop_length=cfg["hop_length"], win_length=cfg["win_length"],
                   window=cfg["window"], return_complex=True)
    s = s[..., _band_bins(cfg["n_fft"], cfg["fs"], band), :]
    return torch.stack([torch.abs(s), torch.angle(s)], dim=1)


def istft_mag_phase(spec, cfg, length, band=MODEL_BAND):
    """Inverse of stft_mag_phase; bins outside the band are set to zero."""
    idx = _band_bins(cfg["n_fft"], cfg["fs"], band)
    band_c = spec[:, 0] * torch.exp(1j * spec[:, 1])
    full = torch.zeros((band_c.shape[0], cfg["n_fft"] // 2 + 1, band_c.shape[2]),
                       dtype=band_c.dtype, device=band_c.device)
    full[:, idx, :] = band_c
    return torch.istft(full, n_fft=cfg["n_fft"], hop_length=cfg["hop_length"],
                       win_length=cfg["win_length"], window=cfg["window"].to(full.device),
                       length=length)


# --------------------------------------------------------------------------- network

def load(checkpoint_dir=DEFAULT_CHECKPOINT, device="cpu"):
    """Load the trained U-Net and its input scaler from a checkpoint directory
    holding best_model.pt and scaler.pkl. Returns (model, scaler, stft config)."""
    model = UNET2D(in_channels=2, out_channels=2, features=FEATURES)
    state = torch.load(os.path.join(checkpoint_dir, "best_model.pt"),
                       map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval().to(device)
    scaler = joblib.load(os.path.join(checkpoint_dir, "scaler.pkl"))
    return model, scaler, stft_config()


def separate(x_pa, model, scaler, cfg, fs=FS, device="cpu"):
    """Split a clip (in Pa) into background and residual, both in Pa.

    Returns (background, residual, covered); `covered` marks the samples that
    fall in a full tile. A tail shorter than one tile is left as data.
    """
    nper = int(round(min(WELCH_NPERSEG_S, len(x_pa) / fs / 2) * fs))
    f_psd, psd = welch(x_pa, fs=fs, nperseg=max(256, min(nper, len(x_pa))))
    w = whiten(x_pa, f_psd, psd, fs)

    n = int(round(TILE_S * fs))
    starts = list(range(0, len(w) - n + 1, n))
    bg_w = w.copy()
    covered = np.zeros(len(w), bool)
    if starts:
        tiles = np.stack([w[s:s + n] for s in starts])
        # Each tile to its own median and MAD, mapped onto the range of the scaler.
        med = np.median(tiles, axis=1, keepdims=True)
        mad = np.median(np.abs(tiles - med), axis=1, keepdims=True) * 1.4826
        mad = np.where(np.isfinite(mad) & (mad > 0), mad, 1.0)
        ref, off = float(scaler.scale_[0]), float(scaler.mean_[0])
        tiles_in = (tiles - med) / mad * ref + off
        scaled = scaler.transform(tiles_in.reshape(-1, 1)).reshape(tiles_in.shape)

        out = []
        for i in range(0, len(scaled), TILE_BATCH):
            spec = stft_mag_phase(scaled[i:i + TILE_BATCH], cfg).to(device)
            with torch.no_grad():
                bg_spec = model(spec).cpu()
            out.append(istft_mag_phase(bg_spec, cfg, n).numpy())
        tiles_bg = np.concatenate(out, axis=0)
        tiles_bg = scaler.inverse_transform(tiles_bg.reshape(-1, 1)).reshape(tiles_bg.shape)
        tiles_bg = (tiles_bg - off) / ref * mad + med
        for k, s in enumerate(starts):
            bg_w[s:s + n] = tiles_bg[k]
            covered[s:s + n] = True

    # Residual in the whitened domain, then both dewhitened with the same filter.
    res_w = w - bg_w
    f = rfftfreq(len(w), 1 / fs)
    p = np.interp(f, f_psd, psd, left=psd[0], right=psd[-1])
    p = np.where(p > 0, p, psd[psd > 0].min())
    dewhiten = lambda z: irfft(rfft(z) * np.sqrt(p), n=len(z))
    return dewhiten(bg_w), dewhiten(res_w), covered


def snr_trace(bg_pa, res_pa, fs=FS, sigma_window_ms=SIGMA_WINDOW_MS, band=BAND):
    """DE SNR trace of a window.

    Returns (snr, envelope, sigma_b, residual_band, background_band): the
    Teager-Kaiser envelope of the band-limited residual, the running rms of the
    band-limited background over `sigma_window_ms`, and their ratio.
    """
    r = band_limit(res_pa, fs, band)
    b = band_limit(bg_pa, fs, band)
    env = events.teager(r)
    nw = max(1, int(round(sigma_window_ms * 1e-3 * fs)))
    sigma_b = np.sqrt(np.convolve(b ** 2, np.ones(nw) / nw, mode="same"))
    floor = np.median(sigma_b[sigma_b > 0]) * 1e-3 if np.any(sigma_b > 0) else 1e-12
    return env / np.maximum(sigma_b, floor), env, sigma_b, r, b
