"""Power spectral density of the ambient noise at both sites (Section 4.1).

AMADEUS
    Per run and hydrophone the Welch PSD (Hann, 2048 samples = 8.2 ms, 50 % overlap) of every
    timeslice of 104.9 ms, calibrated with the mean HTI sensitivity curve to uPa^2/Hz. Per run
    the median over the clean timeslices of the PSD in dB (the estimator of Kiessling 2013) and,
    next to it, the linear mean. The same is stored for the rejected timeslices, per filter.

Pylos
    The recordings are cut into segments of 10 s (after skipping the first 5 s of a file) and
    every segment into slices of 15,099 samples (104.9 ms at 144 kHz), the length of an AMADEUS
    timeslice. The filters of the clean mask are applied per slice as at AMADEUS, after a
    third-order Butterworth high-pass at 3.3 kHz (zero phase) that models the read-out of
    AMADEUS. Their limits are set over all slices of all files: HF level (45-70 kHz) within
    3 standard deviations of the mean, Gaussian ratio within 0.10 of 1, rate of change within
    3 robust widths of the one- and two-step differences of the slice rms. The spectrum of a
    segment is the median in dB over its clean slices of the Welch PSD (Hann, 2048 samples) of
    the raw data (no high-pass), with the nominal recorder calibration. The TNO correction of
    the recorder response is applied afterwards (:func:`acoustics.data.pylos_response_correction`).
"""
import datetime
import os

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

from acoustics import data
from acoustics.ambient.spectra import DEPTH_KM

# --- AMADEUS ---------------------------------------------------------------------------------
NPERSEG = 2048
CATEGORIES = ("clean", "all_rej", "hf_rej", "gauss_rej", "roc_rej", "unfiltered")
COUNTS = ("n_total", "n_clean", "n_hf_rej", "n_gauss_rej", "n_roc_rej", "n_multi_rej")
# Storey 22 of Line 12 is an HTI storey as well; it was computed in a separate pass.
STOREY22_SENSORS = list(range(13200, 13206))


def slice_psds(wf, fs, vscale):
    """Calibrated Welch PSD of every timeslice in uPa^2/Hz, shape (n_timeslices, n_freq).

    ``wf`` is (n_timeslices, samples) in ADC counts / gain, as stored.
    """
    return data.hti_psd(wf * vscale, fs, nperseg=NPERSEG)


def summarise(P, mask):
    """(median over the selected timeslices of the PSD in dB, the PSD in dB of their linear mean)."""
    if mask.sum() == 0:
        nan = np.full(P.shape[1], np.nan)
        return nan, nan
    Pm = P[mask]
    return np.median(10 * np.log10(Pm + 1e-30), axis=0), 10 * np.log10(Pm.mean(0) + 1e-30)


def run_psd(run, sensors=data.HTI_SENSORS, log=None):
    """PSD per hydrophone of one run, for every category of timeslices.

    Returns None when none of ``sensors`` is in the run, else a dict with the frequencies,
    the sensors present, the counts per filter and per category ``psd_<cat>_median`` and
    ``psd_<cat>_mean`` (float32, n_sensors x n_freq, dB re 1 uPa^2/Hz).
    """
    present = [s for s in sensors if s in [int(x) for x in run.sensors]]
    if not present:
        return None
    out = {c: [] for c in CATEGORIES}
    counts = {k: [] for k in COUNTS}
    freqs = None
    for s in present:
        wf = run.waveforms[run.index(s)]
        hf_ok, gauss_ok, roc_ok = data.filter_flags(wf, run.fs, run.vscale)
        clean = hf_ok & gauss_ok & roc_ok
        masks = {"clean": clean, "all_rej": ~clean,
                 "hf_rej": ~hf_ok & gauss_ok & roc_ok,
                 "gauss_rej": hf_ok & ~gauss_ok & roc_ok,
                 "roc_rej": hf_ok & gauss_ok & ~roc_ok,
                 "unfiltered": np.ones(len(clean), bool)}
        single = masks["hf_rej"] | masks["gauss_rej"] | masks["roc_rej"]
        counts["n_total"].append(len(clean))
        counts["n_clean"].append(int(clean.sum()))
        counts["n_hf_rej"].append(int(masks["hf_rej"].sum()))
        counts["n_gauss_rej"].append(int(masks["gauss_rej"].sum()))
        counts["n_roc_rej"].append(int(masks["roc_rej"].sum()))
        counts["n_multi_rej"].append(int((~clean & ~single).sum()))
        freqs, P = slice_psds(wf, run.fs, run.vscale)
        for c in CATEGORIES:
            out[c].append(summarise(P, masks[c]))
        if log:
            log(f"  {s}: n={len(clean)} clean={clean.sum()} hf={masks['hf_rej'].sum()} "
                f"gauss={masks['gauss_rej'].sum()} roc={masks['roc_rej'].sum()} multi={counts['n_multi_rej'][-1]}")
    res = dict(freqs=freqs, sensors=np.array(present), run_num=np.array([run.meta["runNumber"]]),
               **{k: np.array(v) for k, v in counts.items()})
    for c in CATEGORIES:
        res[f"psd_{c}_median"] = np.array([m for m, _ in out[c]], dtype=np.float32)
        res[f"psd_{c}_mean"] = np.array([a for _, a in out[c]], dtype=np.float32)
    return res


def storey_level(psd, sensors, lcm):
    """Per run the median over the hydrophones of storey ``lcm`` of the clean median PSD, (runs, freq) in dB."""
    cols = [i for i, s in enumerate(sensors) if int(s) // 10 == lcm]
    return np.nanmedian(psd[:, cols, :], axis=1)


def median_per_sea_state(levels, sea_state, min_runs=1):
    """Median spectrum over the runs of every sea state 0 to 6; returns {ss: (median, n_runs)}."""
    ok = np.isfinite(levels[:, 100])
    out = {}
    for s in range(7):
        m = (sea_state == s) & ok
        if m.sum() >= min_runs:
            out[s] = (np.nanmedian(levels[m], axis=0), int(m.sum()))
    return out


# --- Pylos -----------------------------------------------------------------------------------
PYLOS_SKIP_S = 5.0              # the first seconds of a file are skipped
PYLOS_SEGMENT_S = 10.0          # a spectrum per segment of 10 s
PYLOS_SLICE = 15099             # samples per slice, 104.9 ms at 144 kHz (one AMADEUS timeslice)
PYLOS_HIGHPASS_HZ = 3300.0      # model of the analogue high-pass of AMADEUS, for the filters only
PYLOS_HF_BAND = (45e3, 70e3)    # HF band of the filter; the Nyquist frequency is 72 kHz
PYLOS_FMAX = 30e3               # spectra are stored up to this frequency
PYLOS_HF_SIGMA = 3.0
PYLOS_GAUSS_LIMIT = 0.10
PYLOS_ROC_WIDTHS = 3.0


def pylos_file_time(name):
    """Start time of a recording from its name (``<id>.yymmddHHMMSS``), read as UTC, in s since 1970."""
    stamp = os.path.basename(name).split(".")[1][:12]
    return datetime.datetime.strptime(stamp, "%y%m%d%H%M%S").replace(tzinfo=datetime.timezone.utc).timestamp()


def pylos_segments(path):
    """Yield (segment number, first sample, samples of the segment in uPa with the mean removed)."""
    import soundfile as sf
    info = sf.info(path)
    fs = info.samplerate
    n_seg, skip = int(PYLOS_SEGMENT_S * fs), int(PYLOS_SKIP_S * fs)
    with sf.SoundFile(path) as fh:
        start, k = skip, 0
        while start + n_seg <= info.frames:
            fh.seek(start)
            seg = fh.read(n_seg, dtype="float64")
            if seg.ndim > 1:
                seg = seg[:, 0]
            yield k, start, (seg - seg.mean()) / data.PYLOS_V_PER_UPA
            start += n_seg
            k += 1


def _slices(x):
    n = len(x) // PYLOS_SLICE
    return x[:n * PYLOS_SLICE].reshape(n, PYLOS_SLICE)


def pylos_filter_inputs(path):
    """Inputs of the three filters per slice of one recording.

    Returns a dict with per slice: the segment number, the time (s since 1970), the rms in Pa
    (rate of change), the Gaussian ratio and the HF level in dB re 1 uPa^2/Hz.
    """
    import soundfile as sf
    fs = sf.info(path).samplerate
    t_file = pylos_file_time(path)
    sos = butter(3, PYLOS_HIGHPASS_HZ, btype="highpass", fs=fs, output="sos")
    f = np.fft.rfftfreq(PYLOS_SLICE, 1 / fs)
    hf = (f >= PYLOS_HF_BAND[0]) & (f <= PYLOS_HF_BAND[1])
    seg_no, t, sig, gr, hfl = [], [], [], [], []
    for k, start, x_upa in pylos_segments(path):
        sl = _slices(sosfiltfilt(sos, x_upa) * 1e-6)                    # Pa
        s = sl.std(axis=1)
        P = np.abs(np.fft.rfft(sl, axis=1)) ** 2 / (PYLOS_SLICE * fs / 2)   # Pa^2/Hz, one-sided as at AMADEUS
        seg_no.append(np.full(len(sl), k))
        t.append(t_file + (start + (np.arange(len(sl)) + 0.5) * PYLOS_SLICE) / fs)
        sig.append(s)
        gr.append(np.mean(np.abs(sl) <= s[:, None], axis=1) / 0.6827)
        hfl.append(np.mean(10 * np.log10(P[:, hf] / 1e-12 + 1e-30), axis=1))
    return dict(segment=np.concatenate(seg_no).astype(np.int32), time=np.concatenate(t),
                sigma=np.concatenate(sig).astype(np.float32), gauss_ratio=np.concatenate(gr).astype(np.float32),
                hf_level=np.concatenate(hfl).astype(np.float32), fs=fs)


def _robust_width(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def pylos_thresholds(parts):
    """Limits of the filters over all slices of all recordings; ``parts`` are dicts of
    :func:`pylos_filter_inputs`. Rate-of-change differences are taken within a file only."""
    hf = np.concatenate([p["hf_level"].astype(float) for p in parts])
    d1 = np.concatenate([np.diff(p["sigma"].astype(float)) for p in parts])
    d2 = np.concatenate([p["sigma"][2:].astype(float) - p["sigma"][:-2] for p in parts])
    return dict(hf_mean=float(hf.mean()), hf_sd=float(hf.std()), gauss_tol=PYLOS_GAUSS_LIMIT,
                roc1=float(PYLOS_ROC_WIDTHS * _robust_width(d1)), roc2=float(PYLOS_ROC_WIDTHS * _robust_width(d2)),
                n_files=len(parts), n_slices=int(len(hf)))


def pylos_flags(part, thr):
    """(HF, Gaussian, rate of change) pass flags of the slices of one recording."""
    s = part["sigma"].astype(float)
    hf_ok = np.abs(part["hf_level"] - thr["hf_mean"]) <= PYLOS_HF_SIGMA * thr["hf_sd"]
    gauss_ok = np.abs(part["gauss_ratio"] - 1) < thr["gauss_tol"]
    roc_ok = np.ones(len(s), bool)
    b = np.abs(np.diff(s)) > thr["roc1"]
    roc_ok[1:][b] = False
    roc_ok[:-1][b] = False
    b = np.abs(s[2:] - s[:-2]) > thr["roc2"]
    roc_ok[2:][b] = False
    roc_ok[1:-1][b] = False
    return hf_ok, gauss_ok, roc_ok


def pylos_segment_spectra(path, clean, segment):
    """Spectrum per segment of 10 s: median in dB over its clean slices (NaN without one).

    ``clean`` and ``segment`` are the clean flag and segment number of every slice of this
    recording. Returns the frequencies (up to 30 kHz), the spectra (float16, dB re 1 uPa^2/Hz,
    nominal calibration), the number of clean slices and the time of the middle of every segment.
    """
    import soundfile as sf
    fs = sf.info(path).samplerate
    t_file = pylos_file_time(path)
    n_seg = int(PYLOS_SEGMENT_S * fs)
    med, n_clean, t_mid = [], [], []
    f = sel = None
    for k, start, x_upa in pylos_segments(path):
        sl = _slices(x_upa)
        ok = clean[segment == k]
        f, P = welch(sl, fs=fs, window="hann", nperseg=2048, axis=1)
        sel = f <= PYLOS_FMAX
        L = 10 * np.log10(P[:, sel] + 1e-30)
        med.append(np.median(L[ok], axis=0) if ok.any() else np.full(sel.sum(), np.nan))
        n_clean.append(int(ok.sum()))
        t_mid.append(t_file + (start + n_seg / 2) / fs)
    return f[sel], np.array(med, dtype=np.float16), np.array(n_clean), np.array(t_mid)


# --- Spectra per sea state (Section 4.1) -----------------------------------------------------
# Inherent noise of an HTI hydrophone as fitted by Kiessling (2013), Fig. 4.24 and 4.25 (sensor 21):
# frequencies in kHz and level in dB re 1 uPa^2/Hz, linear in between.
HTI_SELF_NOISE = ([3, 18, 20, 22.5, 25], [28.2, 28.2, 27.6, 27.0, 26.2])


def run_wind_sea_state(run_num):
    """ERA5 wind speed in knots (``kn_blocks``) and Douglas sea state (``ss_blocks``) of every run,
    from :func:`acoustics.data.run_conditions`; NaN and -1 for a run that is not in the tables."""
    rc = data.run_conditions()
    runs = np.asarray(run_num, dtype=int)
    kn = rc["kn_blocks"].reindex(runs).to_numpy(dtype=float)
    ss = rc["ss_blocks"].reindex(runs).fillna(-1).to_numpy().astype(int)
    return kn, ss


def storey_level_aligned(merged, lcm, run_num):
    """:func:`storey_level` of a merged PSD file (output of ``amadeus-merge``) on the rows of ``run_num``;
    NaN for runs that are not in the file. Used for storey 22, which was merged separately."""
    level = storey_level(merged["psd_clean_median"], merged["sensors"], lcm)
    row = {int(r): i for i, r in enumerate(merged["run_num"])}
    out = np.full((len(run_num), level.shape[1]), np.nan, dtype=level.dtype)
    for i, r in enumerate(run_num):
        if int(r) in row:
            out[i] = level[row[int(r)]]
    return out


def knudsen_fit_sites(amadeus_path, pylos_path, fmin_khz=5, fmax_khz=25, lcm=1288):
    """Input of the fit of :func:`acoustics.ambient.spectra.fit_noise_model` (Section 4.1) for both sites.

    ANTARES: per run the level of storey ``lcm`` (:func:`storey_level`, output of ``amadeus-merge``) with the
    wind and sea state of the run conditions. Pylos: the spectra per segment (``pylos-merge``) with the TNO
    correction; wind and sea state of the segment, NaN and -1 for segments without a clean slice.
    Returns {"ANTARES": (f_khz, levels, wind_kn, sea_state, depth_km), "Pylos": (...)}.
    """
    z = np.load(amadeus_path)
    f = z["freqs"] / 1e3
    sel = (f >= fmin_khz) & (f <= fmax_khz)
    level = storey_level(z["psd_clean_median"], z["sensors"], lcm)[:, sel]
    kn, ss = run_wind_sea_state(z["run_num"])
    sp = np.load(pylos_path)
    fp, Lp = pylos_band(sp, fmin_khz * 1e3, fmax_khz * 1e3)
    ok = sp["n_clean"] > 0
    vp = np.where(ok, sp["wind_kn"], np.nan)
    ssp = np.where(ok, sp["sea_state"], -1)
    return {"ANTARES": (f[sel], level, kn, ss, DEPTH_KM["amadeus"]),
            "Pylos": (fp, Lp, vp, ssp, DEPTH_KM["pylos"])}


# Data sets of the fit of Table 4.1 at ANTARES: name -> LCM id of the storey.
FIT_STOREYS = {"ANTARES, storey 6": 1288, "ANTARES, storey 2": 1593, "ANTARES, storey 22": 1320}


def knudsen_fit_sets(amadeus_path, storey22_path, pylos_path, fmin_khz=5, fmax_khz=25):
    """The four data sets of Table 4.1, in the order of the table: ANTARES storeys 6, 2 and 22, and Pylos.

    Storeys 6 and 2 come from the merged spectra per run (``amadeus-merge``), storey 22 from its own
    merge, on the rows of the main file (:func:`storey_level_aligned`); Pylos as in
    :func:`knudsen_fit_sites`. Returns {name: (f_khz, levels, wind_kn, depth_km)}.
    """
    z = np.load(amadeus_path)
    f = z["freqs"] / 1e3
    sel = (f >= fmin_khz) & (f <= fmax_khz)
    kn, _ = run_wind_sea_state(z["run_num"])
    sets = {}
    for name, lcm in FIT_STOREYS.items():
        if lcm == 1320:
            level = storey_level_aligned(np.load(storey22_path), lcm, z["run_num"])[:, sel]
        else:
            level = storey_level(z["psd_clean_median"], z["sensors"], lcm)[:, sel]
        sets[name] = (f[sel], level, kn, DEPTH_KM["amadeus"])
    fp, Lp, vp, _, hp = knudsen_fit_sites(amadeus_path, pylos_path, fmin_khz, fmax_khz)["Pylos"]
    sets["Pylos"] = (fp, Lp, vp, hp)
    return sets


def pylos_median_per_sea_state(spectra):
    """Median Pylos spectrum per sea state 0 to 6 from the merged spectra per segment (``pylos-merge``).

    The median runs over the segments of a sea state that hold at least one clean slice; the TNO
    correction of the recorder response is subtracted afterwards. Returns the frequencies in Hz,
    the medians (7, n_freq) in dB re 1 uPa^2/Hz and the number of segments per sea state.
    """
    f = spectra["freqs"]
    P = spectra["psd_dB"].astype(np.float32)
    ok = spectra["n_clean"] > 0
    ss = spectra["sea_state"]
    corr = data.pylos_response_correction(f)
    med = np.array([np.nanmedian(P[ok & (ss == s)], axis=0) - corr for s in range(7)])
    return f, med, [int((ok & (ss == s)).sum()) for s in range(7)]


def pylos_band(spectra, fmin_hz, fmax_hz):
    """Pylos spectra per segment between ``fmin_hz`` and ``fmax_hz`` with the TNO correction applied
    (float32, dB re 1 uPa^2/Hz); returns the frequencies in kHz and the spectra (segments, n_freq)."""
    f = spectra["freqs"]
    sel = (f >= fmin_hz) & (f <= fmax_hz)
    corr = data.pylos_response_correction(f[sel]).astype(np.float32)
    return f[sel] / 1e3, spectra["psd_dB"][:, sel].astype(np.float32) - corr


def write_sea_state_csv(path, f_khz, medians):
    """Median spectra per sea state as a csv: f_kHz, SS0..SS6 (3 decimals)."""
    np.savetxt(path, np.c_[f_khz, np.asarray(medians).T], delimiter=",", fmt="%.3f",
               header="f_kHz," + ",".join(f"SS{s}" for s in range(len(medians))))


def read_sea_state_csv(path):
    """Inverse of :func:`write_sea_state_csv`: the frequencies in kHz and {sea state: median spectrum}."""
    with open(path) as fh:
        head = fh.readline().lstrip("# ").strip().split(",")
    a = np.loadtxt(path, delimiter=",")
    return a[:, 0], {int(k[2:]): a[:, j] for j, k in enumerate(head[1:], 1)}
