"""Segments of recorded noise of 2 s at 144 kHz: training noise of DeepExtractor and the noise of
the injections (Sections 5.1 and 5.2, Chapter 6).

AMADEUS
    Per run, hydrophone 12880. The timeslices are tested with the three filters of the clean mask,
    but with the rate-of-change limit of the first global pass (4.4478e-3 V, before the correction
    of 31 Aug 2026 to 3.158e-4 V that the spectra and the coherence use); this is the selection the
    training noise was made with. A run is left out when more than 35 % of its clean timeslices
    hold a tonal line (a bin of the Hann periodogram more than 15 dB above the 15-bin running median
    of the spectrum). Each stretch of contiguous clean timeslices is cut into groups of 20
    timeslices; each group gives one segment: the first 500,000 samples (2 s at 250 kHz) in Pa
    (flat 145 dB re 1 uPa/V), resampled to 144 kHz. The pool of all runs has 33,119 segments; the
    injections use 2000 of them, drawn with ``default_rng(20261013).permutation(33119)[:2000]``,
    in the order of the pool.

Pylos
    1613 segments at random start times (``default_rng(20261202)``): a recording is drawn with a
    probability proportional to its usable length, then a start sample uniformly, after the first
    5 s. The 20 recordings of 29 and 30 Jan 2018 are left out (they held the earlier training and
    test noise). Channel 0, mean removed, in the units of the WAV file (not converted to Pa, not
    whitened, not selected). A segment that is not finite or constant is drawn again.
"""
import os

import numpy as np
from scipy.signal import medfilt, resample_poly

from acoustics import data

SEGMENT_S = 2.0
FS_OUT = 144000.0
SEGMENT_SAMPLES = 288000

# --- AMADEUS -------------------------------------------------------------------------------------
TRAINING_SENSOR = 12880
TRAINING_ROC_LIMIT = 0.004447800000000251    # V, rate-of-change limit of the first global pass
TONAL_THRESHOLD_DB = 15.0
TONAL_EDGE_BINS = 10                         # bins at both ends of the spectrum that are not tested
CONTAMINATION_LIMIT = 0.35                   # a run is left out above this share of tonal timeslices
N_RAW = int(round(SEGMENT_S * data.FS_AMADEUS))   # 500,000 samples at 250 kHz
SUBSET_SEED, SUBSET_SIZE = 20261013, 2000


def training_mask(wf, fs, vscale):
    """Clean timeslices of one hydrophone with the limits used for the training noise."""
    n = wf.shape[0]
    hf = np.array([data.hf_level(wf[t], fs, vscale) for t in range(n)])
    hf_ok = (hf >= data.CLEAN_HF_LIMITS[0]) & (hf <= data.CLEAN_HF_LIMITS[1])
    gauss_ok = np.abs(np.array([data.gauss_ratio(wf[t]) for t in range(n)]) - 1.0) < data.CLEAN_GAUSS_LIMIT
    sigma = np.std(wf * vscale, axis=1)
    roc_ok = np.ones(n, dtype=bool)
    for i in range(1, n):
        if abs(sigma[i] - sigma[i - 1]) > TRAINING_ROC_LIMIT:
            roc_ok[i] = roc_ok[i - 1] = False
        if i >= 2 and abs(sigma[i] - sigma[i - 2]) > TRAINING_ROC_LIMIT:
            roc_ok[i] = roc_ok[i - 1] = False
    return hf_ok & gauss_ok & roc_ok


def tonal_fraction(wf, clean, fs, vscale):
    """(number of clean timeslices with a tonal line, share of the clean timeslices)."""
    n_clean = int(clean.sum())
    if n_clean == 0:
        return 0, 0.0
    x = (wf[np.nonzero(clean)[0]] * vscale).astype(np.float64)
    X = np.abs(np.fft.rfft(x * np.hanning(x.shape[1])[None, :], axis=1)) ** 2
    logX = 10 * np.log10(X + 1e-30)
    prominence = logX - medfilt(logX, kernel_size=(1, 15))
    prominence[:, :TONAL_EDGE_BINS] = -999
    prominence[:, -TONAL_EDGE_BINS:] = -999
    n_tonal = int((prominence.max(axis=1) > TONAL_THRESHOLD_DB).sum())
    return n_tonal, n_tonal / n_clean


def amadeus_run_segments(run, sensor=TRAINING_SENSOR):
    """Noise segments of one run. Returns (segments (n, 288000) float32 in Pa, summary dict);
    segments is None when the sensor is missing."""
    if sensor not in [int(s) for s in run.sensors]:
        return None, dict(run_name=run.name, sensor_missing=True)
    wf = run.waveforms[run.index(sensor)]
    fs, vscale, blocks = run.fs, run.vscale, run.blocks
    n_ts = wf.shape[0]
    clean = training_mask(wf, fs, vscale)
    n_tonal, frac = tonal_fraction(wf, clean, fs, vscale)
    summary = dict(run_name=run.name, n_ts=n_ts, n_clean=int(clean.sum()), n_tonal_flagged=n_tonal,
                   contamination_fraction=frac)
    empty = np.zeros((0, SEGMENT_SAMPLES), dtype=np.float32)
    if clean.sum() == 0 or frac > CONTAMINATION_LIMIT:
        return empty, summary
    n_group = int(np.ceil(N_RAW / blocks[0, 1]))          # 20 timeslices of 26,214 samples
    expected_dt = blocks[:, 1] / fs
    joined = np.zeros(n_ts, dtype=bool)
    joined[1:] = np.abs((blocks[1:, 0] - blocks[:-1, 0]) - expected_dt[:-1]) < 1e-3
    segments = []
    i = 0
    while i < n_ts:
        if not clean[i]:
            i += 1
            continue
        j = i
        while j + 1 < n_ts and clean[j + 1] and joined[j + 1]:
            j += 1
        for c in range((j - i + 1) // n_group):
            start = i + c * n_group
            raw = (wf[start:start + n_group].reshape(-1).astype(np.float64) * vscale)[:N_RAW]
            segments.append(resample_poly(data.volt_to_pa(raw), data.RESAMPLE_UP, data.RESAMPLE_DOWN).astype(np.float32))
        i = j + 1
    return (np.stack(segments) if segments else empty), summary


def subset_rows(pool_size=data.TRAINING_POOL_SIZE, n=SUBSET_SIZE, seed=SUBSET_SEED):
    """Rows of the pool that form the noise set of the injections (sorted)."""
    return np.sort(np.random.default_rng(seed).permutation(pool_size)[:n])


# --- Pylos ---------------------------------------------------------------------------------------
PYLOS_SEED, PYLOS_N = 20261202, 1613
PYLOS_SKIP_S = 5


def pylos_recordings(wav_dir, left_out):
    """Sorted WAV names in ``wav_dir`` without those in ``left_out``, with their lengths in samples."""
    import soundfile as sf
    names = [f for f in sorted(os.listdir(wav_dir)) if f.endswith(".wav") and f not in set(left_out)]
    lengths = []
    for f in names:
        info = sf.info(os.path.join(wav_dir, f))
        if info.samplerate != data.FS_PYLOS:
            raise ValueError(f"{f}: {info.samplerate} Hz")
        lengths.append(info.frames)
    return names, np.array(lengths)


def pylos_random_segments(wav_dir, left_out, n=PYLOS_N, seed=PYLOS_SEED):
    """Draw ``n`` random segments; yields (row dict, segment float32) in draw order.

    The row dict holds the recording, the start sample and the rms of the segment.
    """
    import soundfile as sf
    names, lengths = pylos_recordings(wav_dir, left_out)
    fs = int(data.FS_PYLOS)
    room = np.maximum(lengths - PYLOS_SKIP_S * fs - SEGMENT_SAMPLES, 0)
    rng = np.random.default_rng(seed)
    done = 0
    while done < n:
        k = int(rng.choice(len(names), p=room / room.sum()))
        s = PYLOS_SKIP_S * fs + int(rng.integers(0, room[k] + 1))
        x, _ = sf.read(os.path.join(wav_dir, names[k]), start=s, frames=SEGMENT_SAMPLES, dtype="float64", always_2d=True)
        x = x[:, 0]
        if len(x) != SEGMENT_SAMPLES or not np.isfinite(x).all() or x.std() == 0:
            yield None, None                      # drawn again
            continue
        x = x - x.mean()
        done += 1
        yield dict(recording=names[k], start_sample=s, rms=float(x.std())), x.astype("<f4")
