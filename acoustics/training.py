"""Training data of DeepExtractor: simulated noise, proxy glitches and the real noise pieces.

The network learns to return the background of a tile of 64 ms of whitened data. A training
pair is (background + injected proxy glitches, background), both whitened, scaled with one
StandardScaler and turned into a magnitude and phase spectrogram (STFT 512 / 64 / 32).

Phase 1 (pre-training) uses simulated Gaussian noise (Timmer and Koenig, 1995) coloured with
the mean AMADEUS PSD of sea state 3 and whitened against that same PSD, so the background is
white Gaussian noise. Phase 2 (transfer learning) uses real AMADEUS noise: 1613 of the 33,119
segments of 2 s of the training pool (seed 42), each whitened against its own Welch PSD and cut
into 31 pieces of 64 ms. The split into training and validation is made per segment (the first
20 % of the sorted rows validate), since pieces of one segment share their whitening.

Proxy glitches. The five waveform classes of Dooney et al. (2025) (chirp, sine, sine-Gaussian,
Gaussian pulse, ringdown), with three changes of scale for these data: duration 0.03 to 30 ms
log-uniform, frequencies 1 to 60 kHz, one to three injections per 64 ms. The SNR in the whitened
frame is uniform between 1 and 250. This is the generator of 7 Oct 2026, with which the network
of the thesis was trained; the source file was changed on 10 and 11 Oct (a sixth class), and the
version of 7 Oct is recovered as described in docs/PORTING_NOTES.md: it reproduces the stored
scaler of phase 2 to the last digit.

Waveform generators of the four library classes come from DeepExtractor
(deepextractor.generation.glitch_functions, MIT licence, T. Dooney). They draw from the global
numpy random state, which is why inject_glitches seeds it.
"""
import os

import numpy as np
from deepextractor.generation.glitch_functions import (
    generate_chirp, generate_gaussian_pulse, generate_sine, generate_sine_gaussian,
)
from deepextractor.utils.signal import quality_factor_conversion, rescale
from scipy.signal import welch

from acoustics import data
from acoustics import deepextractor as de

FS = de.FS                              # 144 kHz
TILE_N = int(round(de.TILE_S * FS))     # 9216 samples of 64 ms

# proxy glitches (scaled to the catalogue of transients: p1 and p99 of its duration dur_e95)
GLITCH_DURATION_S = (0.03e-3, 30.0e-3)  # log-uniform
GLITCH_BAND_HZ = (1000.0, 60000.0)
N_INJECT = (1, 3)                       # per tile
SNR_RANGE = (1.0, 250.0)                # in the whitened frame (Dooney et al. 2025)
SIGNAL_TYPES = ["chirp", "sine", "sine_gaussian", "gaussian_pulse", "ringdown"]

# phase 1: simulated noise
PHASE1_PSD = os.path.join(data.DATA_DIR, "amadeus_psd_ss3_v3.csv")

# phase 2: real noise
PHASE2_SEGMENTS = 1613                  # 2 s segments drawn from the pool
PHASE2_SEED = 42
VAL_FRACTION = 0.2


# --------------------------------------------------------------------------- simulated noise

def phase1_psd(path=PHASE1_PSD):
    """(f, psd) in Hz and Pa^2/Hz of the simulated noise of phase 1."""
    with open(path) as fh:
        rows = [line for line in fh if not line.startswith("#")][1:]     # comments, header
    t = np.loadtxt(rows, delimiter=",")
    return t[:, 0], t[:, 1] * 1e-12     # uPa^2/Hz -> Pa^2/Hz


def timmer_koenig(f_psd, psd, n, fs=FS, seed=None):
    """One trace of Gaussian noise with one-sided PSD `psd` (Timmer and Koenig 1995).

    Real and imaginary parts are Gaussian with amplitude sqrt(S fs n / 4); the DC and Nyquist
    bins are real and carry a factor sqrt(2). Checked against scipy.signal.welch.
    """
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(n, d=1 / fs)
    amp = np.sqrt(np.interp(f, f_psd, psd, left=psd[0], right=psd[-1]) * fs * n / 4.0)
    re = rng.normal(size=len(f)) * amp
    im = rng.normal(size=len(f)) * amp
    spec = re + 1j * im
    spec[0] = re[0] * np.sqrt(2)
    if n % 2 == 0:
        spec[-1] = re[-1] * np.sqrt(2)
    return np.fft.irfft(spec, n=n)


def noise_batch(f_psd, psd, n_traces, n, fs=FS, seed=None):
    """(n_traces, n) independent traces; with a seed every trace gets a seed drawn from it."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_traces, n))
    for i in range(n_traces):
        s = None if seed is None else rng.integers(0, 2 ** 32 - 1)
        out[i] = timmer_koenig(f_psd, psd, n, fs, seed=s)
    return out


# --------------------------------------------------------------------------- proxy glitches

def ringdown_band(duration, fs=FS, f_min=GLITCH_BAND_HZ[0], f_max=GLITCH_BAND_HZ[1]):
    """Damped sinusoid as deepextractor's ringdown(), with the frequency range as argument
    (the library fixes it to the LIGO Nyquist frequency). Reversed in time with probability 1/2."""
    t = np.linspace(0, duration, int(fs * duration))
    phi = np.random.uniform(0, 2 * np.pi)
    f0 = np.random.uniform(f_min, f_max, 1)
    t0 = np.random.uniform(t[-1] / 4, 3 * t[-1] / 4, 1)
    q = np.random.uniform(5, 150, 1)
    tau = np.maximum(quality_factor_conversion(q, f0), 0.01)
    f0, t0, tau = f0[:, None], t0[:, None], tau[:, None]
    h = np.exp(-(t - t0) / tau) * np.sin(2 * np.pi * f0 * (t - t0) + phi)
    h = rescale(((t - t0) > 0) * h)
    if np.random.rand() < 0.5:
        h = np.flip(h)
    return h[0]


def draw_glitch(duration, fs=FS, band=GLITCH_BAND_HZ):
    """One waveform of a class drawn uniformly from the five (global numpy random state)."""
    lo, hi = band
    kind = np.random.choice(SIGNAL_TYPES)
    if kind == "chirp":
        _, g = generate_chirp(duration, sample_rate=fs, f0_min=lo, f0_max=hi, f1_min=lo, f1_max=hi)
    elif kind == "sine":
        _, g = generate_sine(duration, sample_rate=fs, freq_min=lo, freq_max=hi)
    elif kind == "sine_gaussian":
        _, g = generate_sine_gaussian(duration, sample_rate=fs, freq_min=lo, freq_max=hi)
    elif kind == "gaussian_pulse":
        _, g = generate_gaussian_pulse(duration, sample_rate=fs, fc_min=lo, fc_max=hi)
    else:
        g = ringdown_band(duration, fs, lo, hi)
    return kind, g


def whitened_snr_scaling(g, snr, fs=FS):
    """Scale `g` to optimal SNR `snr` against a unit one-sided PSD (whitened frame).

    As deepextractor.utils.signal.whitened_snr_scaling, with the guard against a waveform of
    zero energy that the thesis environment carried as a local patch of that function.
    """
    g = np.asarray(g)
    df = fs / g.shape[-1]
    G = np.fft.rfft(g, axis=-1) / fs
    sigma_sq = 4.0 * df * np.sum(np.conj(G) * G, axis=-1).real
    return (g.T * snr / np.sqrt(sigma_sq + 1e-300)).T


def inject_glitches(white, fs=FS, band=GLITCH_BAND_HZ, duration=GLITCH_DURATION_S,
                    n_inject=N_INJECT, snr_range=SNR_RANGE, seed=None):
    """(input, target) for whitened traces `white` (n, samples): target is `white`, input has
    one to three proxy glitches added to every trace. A glitch as long as the trace is skipped."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)                # the library generators use the global state
    n_traces, n = white.shape
    inp, target = white.copy(), white.copy()
    lo, hi = np.log10(duration[0]), np.log10(duration[1])
    for i in range(n_traces):
        for _ in range(rng.integers(n_inject[0], n_inject[1] + 1)):
            dur = 10.0 ** rng.uniform(lo, hi)
            if int(round(dur * fs)) < 4:        # under four samples: draw again above that
                dur = 10.0 ** rng.uniform(np.log10(4.0 / fs), hi)
            snr = rng.uniform(*snr_range)
            _, g = draw_glitch(dur, fs, band)
            g = whitened_snr_scaling(g - np.mean(g), snr, fs)
            if len(g) >= n:
                continue
            start = rng.integers(0, n - len(g))
            inp[i, start:start + len(g)] += g
    return inp, target


def phase1_pairs(n, seed, f_psd, psd, fs=FS, tile_n=TILE_N):
    """n simulated tiles -> (input, target), whitened against the PSD they were made with."""
    white = de.whiten(noise_batch(f_psd, psd, n, tile_n, fs, seed=seed), f_psd, psd, fs)
    return inject_glitches(white, fs, seed=seed)


# --------------------------------------------------------------------------- real noise

def phase2_split(n_pool, n_use=PHASE2_SEGMENTS, val_fraction=VAL_FRACTION, seed=PHASE2_SEED):
    """(train rows, validation rows) of the pool: n_use rows at random, sorted; the first
    val_fraction of them validate."""
    rows = np.sort(np.random.default_rng(seed).permutation(n_pool)[:n_use])
    n_val = int(round(len(rows) * val_fraction))
    return rows[n_val:], rows[:n_val]


def whiten_segment(segment, fs=FS, tile_n=TILE_N):
    """A 2 s segment whitened against its own Welch PSD (0.5 s) and cut into tiles of 64 ms."""
    x = np.asarray(segment, dtype=np.float64)
    f, p = welch(x, fs=fs, nperseg=min(int(round(de.WELCH_NPERSEG_S * fs)), len(x)))
    w = de.whiten(x, f, p, fs)
    return [w[k * tile_n:(k + 1) * tile_n] for k in range(len(x) // tile_n)]
