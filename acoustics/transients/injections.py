"""Signals injected into recorded noise to measure what the search finds (Chapters 5 and 6).

Two kinds of signal are injected:

neutrino pulses
    Waveforms from the JASPER tables (see :mod:`acoustics.neutrino.neutrino`), a spread over energy,
    distance r and position z along the shower.

noise bursts
    Band-limited Gaussian noise under a Gaussian envelope. The envelope width T sets the
    duration and the bandwidth B sets Q, independently, so that the bursts cover the whole
    shape plane of the catalogue.

Strength
    A pulse is scaled to a peak SNR: the peak of the Teager-Kaiser envelope of the band-limited
    pulse over the rms of the band-limited noise segment. This is the same envelope the DE SNR
    is measured with, so both axes of an efficiency curve use the same detector. The matched
    filter comparison of Chapter 6 scales to rho_opt instead (:func:`acoustics.neutrino.neutrino.rho_opt`).
"""
import numpy as np
from scipy.signal import butter, filtfilt

from acoustics.transients import separation as de
from acoustics.transients import events
from acoustics.neutrino import neutrino

FS = 144000.0
PEAK_SNR_GRID = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6, 7.5, 10, 13, 17, 22, 30, 40, 60])
MIN_PEAK = 1e-9      # a JASPER cell with a smaller peak holds no pulse


# --- neutrino pulses -------------------------------------------------------------------------

def sample_jasper(directory, per_energy=10, energy_step=2, seed=0):
    """A spread of JASPER pulses, {name: waveform}.

    Every ``energy_step``-th energy is taken. Within an energy ``per_energy`` distances are
    spread logarithmically over r and for each a random z with a pulse is drawn.
    Names read ``<E>GeV_r<r>m_z<z>m``.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for name, path in list(neutrino.jasper_files(directory).items())[::energy_step]:
        W, r, z = neutrino.load_jasper(path)
        peak = np.abs(W).max(2)
        ir = np.unique(np.round(np.geomspace(1, len(r) - 1, per_energy)).astype(int))
        for i in ir:
            candidates = np.where(peak[i] > MIN_PEAK)[0]
            if not len(candidates):
                continue
            j = int(candidates[rng.integers(len(candidates))])
            out[f"{name}_r{r[i]:.0f}m_z{z[j]:+.0f}m"] = np.ascontiguousarray(W[i, j])
    return out


def comparison_pulses(directory, energy_step=3, per_energy=4, seed=0):
    """The pulses of the matched-filter comparison (Section 6.2), {name: (waveform, E, r, z)}.

    Every energy that is not a multiple of ``energy_step`` (those were kept for a template bank
    that the thesis does not use) contributes ``per_energy`` random (r, z) cells with a pulse.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for k, (name, path) in enumerate(neutrino.jasper_files(directory).items()):
        if k % energy_step == 0:
            continue
        W, r, z = neutrino.load_jasper(path)
        cells = np.argwhere(np.abs(W).max(2) > MIN_PEAK)
        for _ in range(per_energy):
            i, j = cells[rng.integers(len(cells))]
            out[f"{name}_r{r[i]:.0f}_z{z[j]:+.0f}"] = (np.ascontiguousarray(W[i, j]), float(name[:-3]),
                                                       float(r[i]), float(z[j]))
    return out


def r_z_from_name(name):
    """(r, z) in m from a name of :func:`sample_jasper`."""
    r = float(name.split("_r")[1].split("m")[0])
    z = float(name.split("_z")[1].rstrip("m"))
    return r, z


# --- noise bursts ----------------------------------------------------------------------------

def noise_burst(f0, T, B, rng, fs=FS, n_sigma=4.0):
    """Band-limited noise (centre f0, width B) under a Gaussian envelope of width T, peak 1.

    Returns None when the band is empty.
    """
    n = max(32, int(round(2.0 * n_sigma * T * fs)))
    lo, hi = max(500.0, f0 - B / 2), min(0.48 * fs, f0 + B / 2)
    if hi <= lo:
        return None
    x = rng.standard_normal(n + 2048)
    b, a = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    x = filtfilt(b, a, x)[1024:1024 + n]
    t = (np.arange(n) - (n - 1) / 2.0) / fs
    g = np.exp(-0.5 * (t / T) ** 2) * x
    m = np.abs(g).max()
    return g / m if m > 0 else None


def clean_shape(g, fs=FS):
    """(Q, cycles from the rms duration) of a waveform without noise, measured as the catalogue does."""
    n = len(g)
    pad = max(128, 4 * n)
    x = np.zeros(2 * pad + n)
    x[pad:pad + n] = g
    sp = events.spectral(x, fs, pad, pad + n, band_hz=de.BAND)
    sigma_c = events.duration_rms(x, fs, pad, pad + n)
    return float(sp["q"]), float(events.n_cycles(sigma_c, sp["f_centroid"]))


def sample_bursts(n, rng, fs=FS, max_s=0.4):
    """n bursts with f0 (4-50 kHz), T (20 us-20 ms) and B (1-60 kHz) drawn log-uniformly.

    Returns {name: dict(g, f0, T, B, q_inj, cyc_inj)}; q_inj and cyc_inj are the shape of the
    clean burst.
    """
    out, tries = {}, 0
    while len(out) < n and tries < 20 * n:
        tries += 1
        f0 = 10 ** rng.uniform(np.log10(4e3), np.log10(50e3))
        T = 10 ** rng.uniform(np.log10(2e-5), np.log10(2e-2))
        B = 10 ** rng.uniform(np.log10(1e3), np.log10(60e3))
        g = noise_burst(f0, T, B, rng, fs=fs)
        if g is None or len(g) > int(max_s * fs) or len(g) < 16:
            continue
        q, cyc = clean_shape(g, fs)
        if not (np.isfinite(q) and np.isfinite(cyc) and q > 0 and cyc > 0):
            continue
        out[f"nb{len(out):03d}"] = dict(g=g, f0=f0, T=T, B=B, q_inj=q, cyc_inj=cyc)
    return out


# --- injection ---------------------------------------------------------------------------------

def inject_peak_snr(noise, pulse, peak_snr, rng, fs=FS):
    """Add ``pulse`` to ``noise`` at a random place in the middle half, scaled to ``peak_snr``.

    Returns (data, sample of the pulse peak, scale) or (None, None, None) for an empty pulse.
    """
    sigma_n = np.sqrt(np.mean(de.band_limit(noise, fs) ** 2))
    a_t = events.teager(de.band_limit(pulse, fs)).max()
    if a_t <= 0 or sigma_n <= 0:
        return None, None, None
    scale = peak_snr * sigma_n / a_t
    lo, hi = int(.25 * len(noise)), int(.75 * len(noise)) - len(pulse)
    i0 = int(rng.integers(lo, max(lo + 1, hi)))
    x = noise.astype(float).copy()
    x[i0:i0 + len(pulse)] += scale * pulse
    return x, i0 + int(np.argmax(np.abs(pulse))), scale
