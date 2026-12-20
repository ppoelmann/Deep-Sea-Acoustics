"""Finding and describing events in the residual of DeepExtractor.

An event is found in three steps:

1. detection function: the Teager-Kaiser envelope of the residual,
2. event boundaries: a two-threshold (hysteresis) rule on that envelope,
3. descriptors: duration, centroid and peak frequency, quality factor and
   number of cycles of the waveform between the boundaries.

The strength of an event, the DE SNR, is the peak of the same envelope divided
by the running rms of the estimated background (see deepextractor.snr_trace).

References
    Zimmer, Passive Acoustic Monitoring of Cetaceans (2011): Teager-Kaiser
        operator p.131-136, two-threshold rule and rms duration p.181,
        centroid frequency p.183.
    Madsen and Wahlberg, Deep-Sea Res. I 54 (2007) 1421: -10 dB duration.
"""
import numpy as np
from scipy.signal import hilbert

# Settings of the catalogue (Chapter 5).
N_ON = 8.0        # an event starts above median + 8 sigma of the envelope
N_OFF = 3.0       # and ends below median + 3 sigma ...
T_GAP_MS = 0.5    # ... once it has stayed there for 0.5 ms
MERGE_MS = 1.0    # events closer than 1 ms are one event
DE_SNR_CUT = 5.0  # catalogue threshold on the DE SNR


def teager(x, fs=None):
    """Teager-Kaiser envelope sqrt(max(x[n]^2 - x[n-1] x[n+1], 0)), same length as x."""
    x = np.asarray(x, dtype=float)
    psi = np.empty_like(x)
    psi[1:-1] = x[1:-1] ** 2 - x[:-2] * x[2:]
    psi[0], psi[-1] = psi[1], psi[-2]
    return np.sqrt(np.clip(psi, 0, None))


def hilbert_envelope(x, fs=None):
    """Envelope of the analytic signal, |x + i H{x}|."""
    return np.abs(hilbert(x))


def noise_level(env, frac=0.15):
    """Median and MAD-based sigma of an envelope, taken from the outer 15 % of
    the window so that an event in the middle does not raise it."""
    n = len(env)
    m = max(4, int(n * frac))
    edge = np.concatenate([env[:m], env[-m:]])
    med = float(np.median(edge))
    sig = float(np.median(np.abs(edge - med)) * 1.4826)
    return med, sig


def hysteresis_events(env, fs, n_on=N_ON, n_off=N_OFF, t_gap_ms=T_GAP_MS,
                      merge_ms=MERGE_MS, noise=None):
    """Two-threshold event finder.

    An event starts where the envelope exceeds median + n_on * sigma and is
    extended back to where it last rose above median + n_off * sigma. It ends
    once the envelope has stayed below median + n_off * sigma for t_gap_ms.
    Events closer than merge_ms are joined.

    Returns a list of (i_start, i_stop, i_peak).
    """
    env = np.asarray(env, dtype=float)
    med, sig = noise_level(env) if noise is None else noise
    if not np.isfinite(sig) or sig <= 0:
        return []
    above_on = env > med + n_on * sig
    if not above_on.any():
        return []
    below_off = env < med + n_off * sig
    gap = max(1, int(round(t_gap_ms * 1e-3 * fs)))

    events, i, n = [], 0, len(env)
    while i < n:
        if not above_on[i]:
            i += 1
            continue
        start = i
        while start > 0 and not below_off[start - 1]:
            start -= 1
        j, run = i, 0
        while j < n - 1:
            j += 1
            run = run + 1 if below_off[j] else 0
            if run >= gap:
                break
        stop = j - run + 1
        events.append([start, max(stop, start + 1)])
        i = j + 1

    if merge_ms:
        m = int(round(merge_ms * 1e-3 * fs))
        merged = [events[0]]
        for a, b in events[1:]:
            if a - merged[-1][1] <= m:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        events = merged

    return [(a, b, a + int(np.argmax(env[a:b]))) for a, b in events]


def duration_db(env, fs, i0, i1, db=10.0):
    """Width around the peak where the envelope stays within `db` of its maximum."""
    seg = np.asarray(env[i0:i1], dtype=float)
    if len(seg) == 0 or seg.max() <= 0:
        return np.nan
    pk = int(np.argmax(seg))
    thr = seg[pk] / (10 ** (db / 20.0))
    a = pk
    while a > 0 and seg[a - 1] >= thr:
        a -= 1
    b = pk
    while b < len(seg) - 1 and seg[b + 1] >= thr:
        b += 1
    return (b - a + 1) / fs


def _energy(x, i0, i1):
    """Squared waveform between i0 and i1 minus the median of the whole window."""
    a2 = np.asarray(x[i0:i1], dtype=float) ** 2
    med, _ = noise_level(np.asarray(x, dtype=float) ** 2)
    return np.clip(a2 - med, 0, None)


def duration_rms(x, fs, i0, i1):
    """RMS duration sigma_c, the second moment of the energy in time (Zimmer Eq. 5.81-5.82)."""
    a2 = _energy(x, i0, i1)
    if len(a2) < 3 or a2.sum() <= 0:
        return np.nan
    t = np.arange(len(a2)) / fs
    tc = (t * a2).sum() / a2.sum()
    return float(np.sqrt(((t - tc) ** 2 * a2).sum() / a2.sum()))


def duration_energy(x, fs, i0, i1, frac=0.95):
    """Time that holds `frac` of the energy of the event."""
    a2 = _energy(x, i0, i1)
    if len(a2) < 3 or a2.sum() <= 0:
        return np.nan
    c = np.cumsum(a2) / a2.sum()
    lo = np.searchsorted(c, (1 - frac) / 2)
    hi = np.searchsorted(c, 1 - (1 - frac) / 2)
    return float(hi - lo) / fs


def spectral(x, fs, i0, i1, band_hz=None, pad=8):
    """Peak frequency, centroid frequency, bandwidths and quality factor
    Q = f_centroid / rms bandwidth of the waveform between i0 and i1."""
    nan = dict(f_peak=np.nan, f_centroid=np.nan, bw_3db=np.nan,
               bw_10db=np.nan, bw_rms=np.nan, q=np.nan)
    seg = np.asarray(x[i0:i1], dtype=float)
    n = len(seg)
    if n < 8:
        return nan
    nfft = int(2 ** np.ceil(np.log2(n * pad)))
    P = np.abs(np.fft.rfft(seg * np.hanning(n), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / fs)
    if band_hz is not None:
        keep = (f >= band_hz[0]) & (f <= band_hz[1])
        P, f = P[keep], f[keep]
    if P.sum() <= 0:
        return nan
    p = P / P.sum()
    fc = float((f * p).sum())
    bw_rms = float(np.sqrt((((f - fc) ** 2) * p).sum()))

    def width(db):
        k = np.flatnonzero(P >= P.max() / 10 ** (db / 10.0))
        return float(f[k[-1]] - f[k[0]]) if len(k) else np.nan

    return dict(f_peak=float(f[int(np.argmax(P))]), f_centroid=fc,
                bw_3db=width(3), bw_10db=width(10), bw_rms=bw_rms,
                q=fc / bw_rms if bw_rms > 0 else np.nan)


def n_cycles(duration_s, f_hz):
    """Number of cycles, duration times frequency."""
    return np.asarray(duration_s) * np.asarray(f_hz)


def describe(r_band, fs, i0, i1, env_hilbert, band_hz=None):
    """All descriptors of one event as stored in the catalogue.

    ``r_band`` is the band-limited residual of the window, ``env_hilbert`` its Hilbert envelope
    (computed once per window). The number of cycles uses the -10 dB duration.
    """
    sp = spectral(r_band, fs, i0, i1, band_hz=band_hz)
    sigma_c = duration_rms(r_band, fs, i0, i1)
    e95 = duration_energy(r_band, fs, i0, i1, frac=0.95)
    d10 = duration_db(env_hilbert, fs, i0, i1, db=10.0)
    return dict(sigma_c=sigma_c, dur_e95=e95, dur_10db=d10, span_s=(i1 - i0) / fs, **sp,
                cyc_10db=float(n_cycles(d10, sp["f_centroid"])))


# Window score of the scan (column ``d`` of the scan rows). A logistic combination of four statistics of
# the residual of the whole 2 s window, fitted in October 2026 to separate windows with and without an
# injected transient (2000 windows, cross-validated AUC 0.90). The catalogue of hydrophone 12880 keeps every
# window; the tables of the other five hydrophones of storey 6 keep the windows with a score of at least -1
# (see acoustics.transients.catalogue.MIN_SCORE_OTHER_SENSORS).
WINDOW_SCORE_FEATURES = ("crest", "kurt", "sparsity", "snr_peak")
WINDOW_SCORE_COEF = (0.6729634585108674, -0.7931025200592973, 4.369995522889283, 1.918211090032717)
WINDOW_SCORE_INTERCEPT = -4.381429777023819


def window_statistics(r_band, snr):
    """Crest factor, excess kurtosis, energy share of the loudest 1 % of the samples and the peak of the
    DE SNR trace of the band-limited residual of one window; None when the residual is zero."""
    from scipy.stats import kurtosis
    rms = float(np.sqrt(np.mean(r_band ** 2)))
    if rms <= 0:
        return None
    e = r_band ** 2
    k = max(1, int(0.01 * len(e)))
    top = np.partition(e, -k)[-k:]
    return dict(snr_peak=float(np.max(snr)), crest=float(np.max(np.abs(r_band)) / rms),
                kurt=float(kurtosis(r_band, fisher=True)),
                sparsity=float(top.sum() / e.sum()) if e.sum() > 0 else np.nan)


def window_score(stats):
    """The window score from :func:`window_statistics`: sum of coef * log(1 + |statistic|) plus the intercept."""
    x = np.array([np.log1p(abs(stats[f])) for f in WINDOW_SCORE_FEATURES])
    return float(np.dot(WINDOW_SCORE_COEF, x) + WINDOW_SCORE_INTERCEPT)
