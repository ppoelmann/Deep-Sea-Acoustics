"""Coherence between hydrophones and the model of the noise field (Chapters 3 and 4).

The complex coherence of a pair of hydrophones is estimated with Welch segments that lie
inside stretches of clean, contiguous timeslices. For a vertical pair of a storey
(separation d = 0.855 m) it is compared with

* the field of surface noise of Cron and Sherman (dipole sources spread over the surface),
* a plane wave arriving at elevation theta_0,

and the measured coherence of a run is fitted as a_s * surface + a_h * plane wave.

The coherence of all pairs of the three IL07 storeys is computed per run at four window
lengths (:func:`run_all_pairs`), the vertical pairs also per data block of about 9 s
(:func:`block_cross_spectra`); :func:`vertical_mean` and :func:`class_spectra` reduce a run to
the quantities of the figures of Sections 4.2 and 4.3.
"""
import warnings
from itertools import combinations

import numpy as np

from acoustics import data

SOUND_SPEED = 1541.2            # m/s, used in the model of the vertical pairs
VERTICAL_SEPARATION = 0.855     # m, the two hydrophones of a vertical pair on a storey
STOREY_HEIGHT = {2: 180.0, 3: 195.0, 6: 305.0}   # height of the IL07 storeys above the sea floor in m
# The three vertical pairs of every IL07 storey (upper hydrophone second).
VERTICAL_PAIRS = {6: [(12880, 12881), (12882, 12883), (12884, 12885)],
                  3: [(12542, 12543), (12544, 12545)],
                  2: [(15930, 15931), (15932, 15933), (15934, 15935)]}
ELEVATION_GRID = np.arange(-10, 45.01, 0.5)   # degrees, grid of theta_0 in the fit
FIT_BAND = (1500.0, 9000.0)                   # Hz
MIN_SEGMENTS = 8


def sensor_position(sensor):
    """Position of a hydrophone in m: its place on the storey plus the height of the storey."""
    lcm = sensor // 10
    storey = data.STOREYS[lcm]
    p = np.array(data.HYDROPHONE_POSITIONS[lcm][sensor % 10], dtype=float)
    p[2] += STOREY_HEIGHT[storey]
    return p


def clean_stretches(blocks, mask, fs, samples_per_ts):
    """Lists of timeslice indices that are clean and follow each other in time (within 1.5 samples)."""
    dt = samples_per_ts / fs
    n = min(len(blocks), len(mask))
    breaks = np.abs(np.diff(blocks[:n, 0]) - dt) > 1.5 / fs
    out, cur = [], []
    for i in range(n):
        if i > 0 and breaks[i - 1] and cur:
            out.append(np.array(cur))
            cur = []
        if mask[i]:
            cur.append(i)
        elif cur:
            out.append(np.array(cur))
            cur = []
    if cur:
        out.append(np.array(cur))
    return out


def coherence(xs, ys, nperseg):
    """Complex coherence of two hydrophones.

    xs and ys are lists of (n_timeslices, samples) arrays, one per stretch. Hann segments with
    50 % overlap never cross the end of a stretch. The cross and auto spectra are summed over
    all segments before the ratio is taken. Returns (gamma, number of segments), or (None, 0)
    with fewer than MIN_SEGMENTS segments.
    """
    step = nperseg // 2
    win = np.hanning(nperseg)
    nf = nperseg // 2 + 1
    sxy = np.zeros(nf, dtype=complex)
    sxx = np.zeros(nf)
    syy = np.zeros(nf)
    n = 0
    for x2, y2 in zip(xs, ys):
        x, y = x2.ravel(), y2.ravel()
        for s0 in range(0, len(x) - nperseg + 1, step):
            a = (x[s0:s0 + nperseg] - x[s0:s0 + nperseg].mean()) * win
            b = (y[s0:s0 + nperseg] - y[s0:s0 + nperseg].mean()) * win
            A, B = np.fft.rfft(a), np.fft.rfft(b)
            sxy += A * np.conj(B)
            sxx += np.abs(A) ** 2
            syy += np.abs(B) ** 2
            n += 1
    if n < MIN_SEGMENTS:
        return None, 0
    return sxy / np.sqrt(sxx * syy), n


def run_coherence(run, pairs=None, nperseg=2048, mask=None):
    """Complex coherence of pairs of hydrophones of one run.

    Only timeslices that are clean on both hydrophones of a pair are used. Returns the
    frequencies in Hz and a dict {(a, b): (gamma, number of segments)}.
    """
    mask = mask if mask is not None else data.clean_mask(run, per_sensor=True)
    present = [int(s) for s in run.sensors if int(s) in mask]
    pairs = pairs if pairs is not None else list(combinations(present, 2))
    out = {}
    for a, b in pairs:
        if a not in mask or b not in mask:
            continue
        st = clean_stretches(run.blocks, mask[a] & mask[b], run.fs, run.meta["samples_per_ts"])
        if not st:
            continue
        xa, xb = run.waveforms[run.index(a)], run.waveforms[run.index(b)]
        g, n = coherence([xa[s] * run.vscale for s in st], [xb[s] * run.vscale for s in st], nperseg)
        if g is not None:
            out[(a, b)] = (g, n)
    return np.fft.rfftfreq(nperseg, 1.0 / run.fs), out


def storey_coherence(gammas, storey=6, min_segments=400):
    """Mean complex coherence of the vertical pairs of a storey, upper hydrophone first.

    ``gammas`` is the dict of :func:`run_coherence`. The coherence is conjugated so that
    hydrophone 1 is the upper one, as in Chapter 3. Returns (mean, number of pairs used).
    """
    acc, n = 0, 0
    for pair in VERTICAL_PAIRS[storey]:
        if pair not in gammas:
            continue
        g, L = gammas[pair]
        if L < min_segments or not np.isfinite(g).all():
            continue
        acc = acc + np.conj(g)
        n += 1
    return (acc / n if n else None), n


# --- coherence of all pairs of a run and per data block (Sections 4.2 to 4.5) ---------------
# The 17 working hydrophones of the three IL07 storeys; 12540 is left out (present in 113 of
# 2852 runs, at 0.14 times the level of its neighbours, no correlation with any other sensor).
# The order sets the order within a pair: the first sensor of a pair key is the one listed first.
IL07_SENSORS = ([15930, 15931, 15932, 15933, 15934, 15935]      # storey 2, HTI
                + [12541, 12542, 12543, 12544, 12545]           # storey 3, LTI
                + [12880, 12881, 12882, 12883, 12884, 12885])   # storey 6, HTI
# Windows of 8.2, 32.8, 131 and 524 ms. A pair must be read at a window well above its travel
# time (0.56 ms within a storey, 81 ms over 125 m).
NPERSEGS = [2048, 8192, 32768, 131072]
STORE_COMPLEX = {2048, 8192}        # complex gamma stored; |gamma|^2 at the longer windows
SPECTRUM_DECIMATE = {131072: 16}    # block mean of 16 bins before storing (about 31 Hz)
BANDS = {"1_5kHz": (1e3, 5e3), "5_10kHz": (5e3, 10e3), "10_30kHz": (10e3, 30e3), "30_50kHz": (30e3, 50e3)}
TRANSIT_SOUND_SPEED = 1545.0        # m/s; only for the stored label transit_ms

# Classes of pairs and the pairs read per class (Section 4.2). Within a storey: vertical
# (angle > 60 deg), horizontal (< 30 deg), diagonal; between storeys: 15, 110 and 125 m. All
# eight vertical pairs are used; for the other classes six pairs evenly spread over the sorted
# pair keys of a run with all 136 pairs (np.linspace(0, n - 1, 6) rounded down).
PAIR_CLASSES = ["0.86 m, vertical", "0.9 m, horizontal", "1.2 m, diagonal", "15 m", "110 m", "125 m"]
CLASS_PAIRS = {
    0: ["12542_12543", "12544_12545", "12880_12881", "12882_12883", "12884_12885",
        "15930_15931", "15932_15933", "15934_15935"],
    1: ["12541_12543", "12543_12545", "12881_12883", "12883_12885", "15931_15933", "15933_15935"],
    2: ["12541_12542", "12543_12544", "12881_12882", "12883_12884", "15931_15932", "15933_15934"],
    3: ["15930_12541", "15931_12541", "15932_12542", "15933_12543", "15934_12544", "15935_12545"],
    4: ["12541_12880", "12541_12885", "12542_12885", "12543_12885", "12544_12885", "12545_12885"],
    5: ["15930_12880", "15931_12881", "15932_12882", "15933_12883", "15934_12884", "15935_12885"],
}
MIN_L_WITHIN = 400                  # Welch segments needed at 8.2 ms (pairs within a storey)
MIN_L_BETWEEN = 50                  # Welch segments needed at 131 ms (pairs between storeys)

# Vertical pairs per data block (lower hydrophone first); storey 22 of Line 12 hangs upside down.
BLOCK_PAIRS = {6: ["12880_12881", "12882_12883", "12884_12885"],
               2: ["15930_15931", "15932_15933", "15934_15935"],
               22: ["13200_13201", "13202_13203", "13204_13205"],
               23: ["15982_15983", "15984_15985"]}
RECORDING_GAP_S = 1.0               # a new recording (data block) starts after a gap of more than 1 s


def pair_class(storeys, sep_m, angle_deg):
    """Class number of a pair (index into PAIR_CLASSES)."""
    a, b = storeys
    if a == b:
        return 0 if angle_deg > 60 else (1 if angle_deg < 30 else 2)
    return 3 if sep_m < 20 else (4 if sep_m < 118 else 5)


def stored_freqs(nperseg, fs):
    """Frequency axis of a stored spectrum (block means where the spectrum is decimated)."""
    f = np.fft.rfftfreq(nperseg, 1.0 / fs)
    dec = SPECTRUM_DECIMATE.get(nperseg, 1)
    if dec > 1:
        f = f[:len(f) // dec * dec].reshape(-1, dec).mean(1)
    return f


def run_all_pairs(run, sensors=IL07_SENSORS, npersegs=NPERSEGS, mask=None):
    """Coherence of every pair of ``sensors`` in a run at every window length.

    Only timeslices that are clean on both hydrophones enter a pair. Returns (summary, spectra):
    ``summary`` holds per pair the geometry, the class, the number of clean timeslices and per
    window the number of Welch segments L, the floor 1/L and the band means of |gamma|^2 (raw
    and debiased, (L g - 1) / (L - 1)); ``spectra`` holds ``<a>_<b>__<nperseg>`` (complex64
    gamma or float32 |gamma|^2) and ``freqs_<nperseg>``. Returns (None, None) without a pair.
    """
    fs, spt = run.fs, run.meta["samples_per_ts"]
    run_sensors = [int(s) for s in run.sensors]
    if mask is None:
        mask = data.clean_mask(run, per_sensor=True, sensors=[s for s in sensors if s in run_sensors])
    present = [s for s in sensors if s in run_sensors and s in mask]
    if len(present) < 2:
        return None, None
    summary = {"run_name": run.name, "run_num": run.meta["runNumber"], "sensors": present,
               "npersegs": list(npersegs), "fs": fs, "cells": {}}
    spectra = {f"freqs_{n}": stored_freqs(n, fs).astype(np.float32) for n in npersegs}
    for a, b in combinations(present, 2):
        both = mask[a] & mask[b]
        st = clean_stretches(run.blocks, both, fs, spt)
        if not st:
            continue
        xa, xb = run.waveforms[run.index(a)], run.waveforms[run.index(b)]
        xs = [xa[s] * run.vscale for s in st]
        ys = [xb[s] * run.vscale for s in st]
        key = f"{a}_{b}"
        d = sensor_position(a) - sensor_position(b)
        sep = float(np.linalg.norm(d))
        storeys = [data.STOREYS[a // 10], data.STOREYS[b // 10]]
        angle = float(np.degrees(np.arcsin(abs(d[2]) / sep)))
        types = sorted("LTI" if s // 10 == 1254 else "HTI" for s in (a, b))
        cell = {"sensors": [a, b], "storeys": storeys, "block": "-".join(types), "sep_m": sep,
                "angle_deg": angle, "class": pair_class(storeys, sep, angle),
                "transit_ms": float(sep / TRANSIT_SOUND_SPEED * 1e3),
                "n_clean": int(both.sum()), "n_stretches": len(st), "windows": {}}
        for npg in npersegs:
            gamma, L = coherence(xs, ys, npg)
            if gamma is None:
                continue
            f = np.fft.rfftfreq(npg, 1.0 / fs)
            coh = np.abs(gamma) ** 2
            raw = {n: float(coh[(f >= lo) & (f <= hi)].mean()) for n, (lo, hi) in BANDS.items()}
            cell["windows"][str(npg)] = {
                "L": int(L), "window_ms": float(npg / fs * 1e3), "floor": float(1.0 / L), "band_avgs": raw,
                "band_avgs_debiased": {n: float((L * v - 1.0) / (L - 1.0)) for n, v in raw.items()}}
            if npg in STORE_COMPLEX:
                spectra[f"{key}__{npg}"] = gamma.astype(np.complex64)
            else:
                dec = SPECTRUM_DECIMATE.get(npg, 1)
                store = coh if dec == 1 else coh[:len(coh) // dec * dec].reshape(-1, dec).mean(1)
                spectra[f"{key}__{npg}"] = store.astype(np.float32)
        if cell["windows"]:
            summary["cells"][key] = cell
    if not summary["cells"]:
        return None, None
    return summary, spectra


def block_cross_spectra(run, pairs, mask, nperseg=2048):
    """Cross and auto spectra of pairs summed per recording (data block of about 9 s).

    The estimator is that of :func:`coherence`, with the sums kept per recording. A recording
    starts where two timeslices are more than RECORDING_GAP_S apart. Returns a dict with t0 (time
    of the first timeslice of each recording), L, Sxy, Sxx, Syy (recording x pair x freq), the
    complex coherence conjugated to "upper hydrophone first" (NaN where L < MIN_SEGMENTS), its mean
    over the pairs G and the number of pairs n_pairs.
    """
    fs, spt = run.fs, run.meta["samples_per_ts"]
    t = run.blocks[:, 0].astype(float)
    rec = np.concatenate([[0], np.cumsum(np.diff(t) > RECORDING_GAP_S)])
    nrec = int(rec.max()) + 1
    win = np.hanning(nperseg)
    step = nperseg // 2
    nf = nperseg // 2 + 1
    npr = len(pairs)
    Sxy = np.zeros((nrec, npr, nf), complex)
    Sxx = np.zeros((nrec, npr, nf))
    Syy = np.zeros((nrec, npr, nf))
    L = np.zeros((nrec, npr), int)
    run_sensors = [int(s) for s in run.sensors]
    for k, key in enumerate(pairs):
        a, b = (int(x) for x in key.split("_"))
        if a not in run_sensors or b not in run_sensors or a not in mask or b not in mask:
            continue
        n = min(len(t), len(mask[a]), len(mask[b]))
        both = mask[a][:n] & mask[b][:n]
        wa, wb = run.waveforms[run.index(a)], run.waveforms[run.index(b)]
        for st in clean_stretches(run.blocks[:n], both, fs, spt):
            r = int(rec[st[0]])
            x = (wa[st, :] * run.vscale).ravel()
            y = (wb[st, :] * run.vscale).ravel()
            for s0 in range(0, len(x) - nperseg + 1, step):
                A = np.fft.rfft((x[s0:s0 + nperseg] - x[s0:s0 + nperseg].mean()) * win)
                B = np.fft.rfft((y[s0:s0 + nperseg] - y[s0:s0 + nperseg].mean()) * win)
                Sxy[r, k] += A * np.conj(B)
                Sxx[r, k] += np.abs(A) ** 2
                Syy[r, k] += np.abs(B) ** 2
                L[r, k] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.conj(Sxy / np.sqrt(Sxx * Syy))
    g[L < MIN_SEGMENTS] = np.nan
    n_pairs = np.sum(L >= MIN_SEGMENTS, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # recordings without a pair give NaN
        G = np.nanmean(g, 1)
    t0 = np.array([t[rec == r][0] for r in range(nrec)])
    return dict(t0=t0, L=L, n_pairs=n_pairs, Sxy=Sxy.astype(np.complex64), Sxx=Sxx.astype(np.float32),
                Syy=Syy.astype(np.float32), G=G.astype(np.complex64), pairs=np.array(pairs),
                f=np.fft.rfftfreq(nperseg, 1 / fs).astype(np.float32))


# --- reduction of the per-run results ----------------------------------------------------------

def vertical_mean(summary, spectra, pairs=CLASS_PAIRS[0], min_segments=MIN_L_WITHIN):
    """Mean complex coherence at 8.2 ms over the vertical ``pairs`` of a run, conjugated to
    "upper hydrophone first" (Chapter 3). Returns (mean, number of pairs); NaN without a pair."""
    acc = np.zeros(1025, complex)
    n = 0
    for key in pairs:
        c = summary["cells"].get(key)
        L = c["windows"].get("2048", {}).get("L", 0) if c else 0
        if L < min_segments or key + "__2048" not in spectra:
            continue
        g = spectra[key + "__2048"]
        if g.shape != (1025,) or not np.isfinite(g).all():
            continue
        acc += np.conj(g)
        n += 1
    return (acc / n if n else np.full(1025, np.nan)), n


def class_spectra(summary, spectra):
    """|gamma|^2 per class of pairs, mean over the pairs of the class present in a run.

    Within a storey (classes 0-2): window 8.2 ms, |gamma|^2 - 1/L, L >= 400, 1025 bins.
    Between storeys (classes 3-5): window 131 ms, (L g - 1) / (L - 1), L >= 50, block means of
    16 bins (1024 bins of 122 Hz). Returns (within (3, 1025), between (3, 1024)), NaN where absent.
    """
    gw = np.full((3, 1025), np.nan, np.float32)
    gb = np.full((3, 1024), np.nan, np.float32)
    for k in range(6):
        acc = []
        for key in CLASS_PAIRS[k]:
            c = summary["cells"].get(key)
            if not c:
                continue
            if k < 3:
                L = c["windows"].get("2048", {}).get("L", 0)
                if L < MIN_L_WITHIN or key + "__2048" not in spectra:
                    continue
                g = spectra[key + "__2048"]
                if g.shape == (1025,) and np.isfinite(g).all():
                    acc.append(np.abs(g) ** 2 - 1 / L)
            else:
                L = c["windows"].get("32768", {}).get("L", 0)
                if L < MIN_L_BETWEEN or key + "__32768" not in spectra:
                    continue
                g = spectra[key + "__32768"].astype(float)
                if g.shape == (16385,) and np.isfinite(g).all():
                    acc.append((L * g[:16384].reshape(1024, 16).mean(1) - 1) / (L - 1))
        if acc:
            (gw if k < 3 else gb)[k % 3] = np.mean(acc, axis=0)
    return gw, gb


# --- model -----------------------------------------------------------------------------------

def surface_field(x):
    """Coherence of surface noise (Cron and Sherman) for a vertical pair, x = k d."""
    return 2 * (np.sin(x) / x + (np.cos(x) - 1) / x ** 2) + 2j * (np.sin(x) / x ** 2 - np.cos(x) / x)


def plane_wave(x, theta_deg):
    """Coherence of a plane wave at elevation theta for a vertical pair, x = k d."""
    return np.exp(1j * x * np.sin(np.radians(theta_deg)))


def kd(f_hz, separation=VERTICAL_SEPARATION):
    return 2 * np.pi * np.asarray(f_hz, dtype=float) * separation / SOUND_SPEED


def two_terms(f_hz, a_s, a_h, theta_deg):
    """The two terms of the model, a_s * surface field and a_h * plane wave."""
    x = kd(np.maximum(f_hz, 1.0))
    return a_s * surface_field(x), a_h * plane_wave(x, theta_deg)


def fit_two_terms(f_hz, gamma, band=FIT_BAND, separation=VERTICAL_SEPARATION):
    """Fit a_s * surface + a_h * plane wave to the complex coherence of every run.

    ``gamma`` is (n_runs, n_freq). For every theta_0 of the grid the shares follow from linear
    least squares on the real and imaginary parts, with a_s, a_h >= 0; the theta_0 with the
    smallest residual is kept. "Not described" is sum |gamma - model|^2 / sum |gamma|^2 in %.
    ``separation`` is the distance of the vertical pair in m.

    Returns a_s, a_h, theta_0, not described, and a_s and not described for the surface field alone.
    """
    b = (f_hz >= band[0]) & (f_hz <= band[1])
    x = kd(f_hz[b], separation)
    y = gamma[:, b]
    gs = surface_field(x)

    def ip(u, v):
        return np.real(np.sum(np.conj(u) * v, -1))

    a11 = ip(gs, gs)
    y1 = ip(gs[None], y)
    yy = ip(y, y)
    a_only = np.maximum(y1 / a11, 0)
    left_only = 100 * (yy - 2 * a_only * y1 + a_only ** 2 * a11) / yy

    best = np.full(len(y), np.inf)
    a_s = np.zeros(len(y))
    a_h = np.zeros(len(y))
    theta = np.zeros(len(y))
    for th in ELEVATION_GRID:
        gw = plane_wave(x, th)
        a22 = ip(gw, gw)
        a12 = ip(gs, gw)
        y2 = ip(gw[None], y)
        det = a11 * a22 - a12 ** 2
        c1 = (a22 * y1 - a12 * y2) / det
        c2 = (a11 * y2 - a12 * y1) / det
        neg1, neg2 = c1 < 0, c2 < 0
        # a negative share is set to zero and the other share fitted alone
        c1 = np.where(neg2, np.maximum(y1 / a11, 0), c1)
        c2 = np.where(neg2, 0, c2)
        c2 = np.where(neg1 & ~neg2, np.maximum(y2 / a22, 0), c2)
        c1 = np.where(neg1 & ~neg2, 0, c1)
        left = 100 * (yy - 2 * (c1 * y1 + c2 * y2) + c1 ** 2 * a11 + c2 ** 2 * a22 + 2 * c1 * c2 * a12) / yy
        m = left < best
        best[m], a_s[m], a_h[m], theta[m] = left[m], c1[m], c2[m], th
    return a_s, a_h, theta, best, a_only, left_only


# --- analyses of the figures of Sections 4.3 to 4.5 ------------------------------------------
# (the five model fields of Chapter 3 are in acoustics.ambient.theory.closed_form_coherence)

BAND_EDGES = np.arange(1500.0, 9000.1, 1500.0)    # Hz, bands of the shares per frequency band
BLOCK_MIN_SEGMENTS = 200    # Welch segments every vertical pair needs for a data block to be fitted


def asymmetric_lobe(x, theta_deg):
    """Coherence of a horizontal lobe from 0 to theta (uniform in sin of the elevation), vertical pair, x = k d."""
    a = np.sin(np.radians(theta_deg))
    return (np.exp(1j * x * a) - 1) / (1j * x * a)


def cross_correlation(f_hz, gamma, delays, band=FIT_BAND, chunk=200):
    """Cross-correlation of a vertical pair from its complex coherence (Eq. ch3-crosscorr).

    psi(tau) = Re sum_f gamma(f) W(f) exp(-2 pi i f tau) / sum_f W(f), with a Hann window W over ``band``.
    ``delays`` are in units of d/c (d = VERTICAL_SEPARATION, c = SOUND_SPEED); with the upper hydrophone
    first a positive delay means sound from above. ``gamma`` is (n, n_freq) or (n_freq,); returns (n, n_delays).
    """
    b = (f_hz >= band[0]) & (f_hz <= band[1])
    W = np.hanning(b.sum())
    E = np.exp(-2j * np.pi * f_hz[None, b] * (np.asarray(delays) * VERTICAL_SEPARATION / SOUND_SPEED)[:, None])
    g = np.atleast_2d(gamma)
    return np.vstack([np.real((g[i:i + chunk, b] * W)[:, None, :] * E[None]).sum(2) / W.sum()
                      for i in range(0, len(g), chunk)])


def best_undescribed(f_hz, gamma, term, angles, band=FIT_BAND):
    """Smallest "not described" (%) over ``angles`` of the fit a_s * surface + a_t * term(x, angle).

    The fit is that of :func:`fit_two_terms` (least squares on Re and Im, a_s, a_t >= 0); ``term`` is
    :func:`plane_wave` or :func:`asymmetric_lobe`. ``gamma`` is (n, n_freq); returns (n,).
    """
    b = (f_hz >= band[0]) & (f_hz <= band[1])
    x = kd(f_hz[b])
    y = gamma[:, b]
    gs = surface_field(x)

    def ip(u, v):
        return np.real(np.sum(np.conj(u) * v, -1))

    a11 = ip(gs, gs)
    y1 = ip(gs[None], y)
    yy = ip(y, y)
    best = np.full(len(y), np.inf)
    for ang in angles:
        gt = term(x, ang)
        a22 = ip(gt, gt)
        a12 = ip(gs, gt)
        y2 = ip(gt[None], y)
        det = a11 * a22 - a12 ** 2
        c1 = (a22 * y1 - a12 * y2) / det
        c2 = (a11 * y2 - a12 * y1) / det
        neg1, neg2 = c1 < 0, c2 < 0
        c1 = np.where(neg2, np.maximum(y1 / a11, 0), c1)
        c2 = np.where(neg2, 0, c2)
        c2 = np.where(neg1 & ~neg2, np.maximum(y2 / a22, 0), c2)
        c1 = np.where(neg1 & ~neg2, 0, c1)
        left = 100 * (yy - 2 * (c1 * y1 + c2 * y2) + c1 ** 2 * a11 + c2 ** 2 * a22 + 2 * c1 * c2 * a12) / yy
        best = np.minimum(best, left)
    return best


def fit_shares_per_band(f_hz, gamma, theta_deg, edges=BAND_EDGES):
    """The two shares of :func:`fit_two_terms` per frequency band, with theta_0 fixed per row.

    Linear least squares on Re and Im inside each band, NOT forced to be non-negative (a share that cannot be
    negative would be biased upward in a mean over blocks). Bands are [lo, hi), the last one [lo, hi].
    ``gamma`` is (n, n_freq), ``theta_deg`` (n,); returns a_s and a_h, each (n, n_bands).
    """
    def ip(u, v):
        return np.real(np.sum(np.conj(u) * v, -1))

    nb = len(edges) - 1
    a_s = np.zeros((len(gamma), nb))
    a_h = np.zeros_like(a_s)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        b = (f_hz >= lo) & (f_hz < hi) if i < nb - 1 else (f_hz >= lo) & (f_hz <= hi)
        x = kd(f_hz[b])
        y = gamma[:, b]
        gs = np.broadcast_to(surface_field(x), y.shape)
        gw = plane_wave(x[None], np.asarray(theta_deg)[:, None])
        a11, a22, a12, y1, y2 = ip(gs, gs), ip(gw, gw), ip(gs, gw), ip(gs, y), ip(gw, y)
        det = a11 * a22 - a12 ** 2
        a_s[:, i] = (a22 * y1 - a12 * y2) / det
        a_h[:, i] = (a11 * y2 - a12 * y1) / det
    return a_s, a_h


def read_blocks(directory, min_segments=BLOCK_MIN_SEGMENTS):
    """The per-block coherence of one storey, from ``<out>/st<N>/`` of ``pipeline/coherence.py blocks``.

    Keeps the recordings in which every vertical pair has at least ``min_segments`` Welch segments and the
    mean coherence G is finite. Returns a dict with run (run number), rec (recording index in the run),
    t0, G (n, n_freq, upper hydrophone first) and f (Hz), in the order of the sorted run files.
    """
    import glob
    import os
    run, rec, t0, G, f = [], [], [], [], None
    for p in sorted(glob.glob(os.path.join(directory, "Antares_*.npz"))):
        with np.load(p) as z:
            rn = int(str(z["run"]).split("_")[-1])
            L, g = z["L"], z["G"]
            f = z["f"].astype(float)
            for r in range(len(L)):
                if (L[r] >= min_segments).all() and np.isfinite(g[r]).all():
                    run.append(rn)
                    rec.append(r)
                    t0.append(float(z["t0"][r]))
                    G.append(g[r])
    return dict(run=np.array(run), rec=np.array(rec), t0=np.array(t0), G=np.array(G), f=f)
