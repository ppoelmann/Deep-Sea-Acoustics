"""Reading the data of both sites.

AMADEUS
    Runs extracted with :mod:`acoustics.extract` (one directory per run). A run holds the
    timeslices of all hydrophones at 250 kHz in volt (after ``Vscale``); the flat sensitivity
    of 145 dB re 1 uPa/V converts them to pressure. The clean mask follows Kiessling (2013):
    a timeslice is clean when, on every hydrophone, its level above 45 kHz, its Gaussian shape
    and the change of its rms with respect to the previous timeslices all stay within fixed
    limits taken over the whole archive.

Pylos
    WAV files of 144 kHz from the recorder at the Pylos site. The samples are converted to Pa
    with the nominal gain and hydrophone sensitivity; the recorder response measured by TNO in
    2017 is a separate correction used for the spectra.

Run conditions
    Wind speed and Douglas sea state (ERA5) for every AMADEUS run.

Paths can be set with environment variables:

    ACOUSTICS_EXTRACTED   directory with the extracted AMADEUS runs
    ACOUSTICS_PYLOS_WAV   directory with the Pylos WAV files
    ACOUSTICS_DATA        directory with the small tables of this repository (default: data/)
    ACOUSTICS_NOISE_AMADEUS, ACOUSTICS_NOISE_PYLOS
                          noise segments of 2 s used for the injections
    ACOUSTICS_JASPER      directory with the JASPER tables of simulated neutrino pulses
    ACOUSTICS_ACORNE      directory with the ACoRNE template banks of the matched filter
"""
import csv
import json
import os
from dataclasses import dataclass

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRACTED_DIR = os.environ.get("ACOUSTICS_EXTRACTED", "/data/km3net/users/ppoelman/extracted")
PYLOS_WAV_DIR = os.environ.get("ACOUSTICS_PYLOS_WAV", "/dcache/km3net/users/ppoelman/pylos_wav")
DATA_DIR = os.environ.get("ACOUSTICS_DATA", os.path.join(REPO, "data"))

# ---------------------------------------------------------------------------------------------
# AMADEUS
# ---------------------------------------------------------------------------------------------
FS_AMADEUS = 250000.0
SENSITIVITY_DB = 145.0                  # dB re 1 uPa/V
RESAMPLE_UP, RESAMPLE_DOWN = 72, 125    # 250 kHz -> 144 kHz, the rate of DeepExtractor
CONTEXT_S = 8.0                         # length of the pieces that are scanned; most runs have
                                        # stretches of 8 to 9 s without a gap

# LCM id -> storey number (IL07: 2, 3, 6; Line 12: 21, 22, 23). Sensor id = LCM id * 10 + hydrophone.
STOREYS = {1593: 2, 1254: 3, 1288: 6, 1294: 21, 1320: 22, 1598: 23}
HTI_SENSORS = list(range(12880, 12886)) + list(range(15930, 15936))   # storeys 6 and 2
REFERENCE_SENSOR = 12880                # hydrophone of the catalogue scan

# Positions of the six hydrophones of a storey in m, relative to the centre of the storey
# (x, y, z), as measured for the AMADEUS geometry. Line 12 storey 21 from the June 2009 survey.
HYDROPHONE_POSITIONS = {
    1593: [(0.507572, -0.00853515, 0.65949), (0.482637, 1.40589e-09, 1.51308),
           (-0.262081, -0.441398, 0.661991), (-0.240887, -0.425762, 1.51308),
           (-0.255624, 0.439701, 0.666162), (-0.243785, 0.410733, 1.51308)],
    1254: [(0.523891, -0.0085331, 0.658827), (0.492382, 1.44088e-09, 1.5072),
           (-0.254395, -0.426457, 0.651021), (-0.234377, -0.41419, 1.5072),
           (-0.228997, 0.442949, 0.650327), (-0.224716, 0.428755, 1.5072)],
    1288: [(0.516288, 0.00604681, 0.656298), (0.509693, 1.50302e-09, 1.51275),
           (-0.255908, -0.430784, 0.653262), (-0.251831, -0.431952, 1.51275),
           (-0.247475, 0.456185, 0.655323), (-0.244555, 0.445518, 1.51275)],
    1294: [(0.595, -0.107, 0.555), (0.596, 0.103, 0.543),
           (-0.388, -0.465, 0.549), (-0.206, -0.567, 0.545),
           (-0.207, 0.571, 0.545), (-0.387, 0.463, 0.544)],
    1320: [(0.504311, 0.00249144, 0.496284), (0.485934, 1.41773e-09, 1.35808),
           (-0.252584, -0.452081, 0.510054), (-0.230889, -0.43406, 1.35808),
           (-0.26797, 0.423581, 0.511736), (-0.258093, 0.411002, 1.35808)],
    1598: [(0.56587, 0.000604464, 0.620399), (0.545757, 1.63248e-09, 1.48016),
           (-0.203987, -0.431873, 0.636456), (-0.187447, -0.417017, 1.48016),
           (-0.194547, 0.454337, 0.640645), (-0.175849, 0.432904, 1.48016)],
}

# Fixed limits of the clean mask, taken over all 2852 runs (19.5 million rows of
# timeslice x hydrophone). HF level: mean +- 3 standard deviations of the level in 45-80 kHz.
# RoC: 3 x the MAD width of the change of the rms between timeslices, in V.
CLEAN_HF_BAND = (45e3, 80e3)
CLEAN_HF_LIMITS = (6.766372172213529, 44.21576553049638)        # dB
CLEAN_GAUSS_LIMIT = 0.10                                         # |fraction within 1 sigma / 0.6827 - 1|
CLEAN_ROC_LIMITS = (0.0003157938000003158, 0.0003157938000003158)  # V, step 1 and step 2


@dataclass
class Run:
    """One extracted AMADEUS run."""
    name: str
    waveforms: np.ndarray       # (n_sensors, n_timeslices, samples_per_ts), ADC counts / gain
    blocks: np.ndarray          # (n_timeslices, 2): start time in s, number of samples
    sensors: np.ndarray         # (n_sensors,) sensor ids
    meta: dict

    @property
    def fs(self):
        return self.meta["fs"]

    @property
    def vscale(self):
        return self.meta["Vscale"]

    def index(self, sensor):
        """Row of a sensor in ``waveforms``."""
        return list(self.sensors).index(sensor)

    def volt(self, sensor):
        """(n_timeslices, samples_per_ts) array of one hydrophone in V."""
        return self.waveforms[self.index(sensor)].astype(np.float64) * self.vscale


def run_dir(name):
    return name if os.path.isdir(name) else os.path.join(EXTRACTED_DIR, name)


def load_run(name, mmap=False):
    """Load an extracted run by name (``Antares_030468``) or by directory.

    With ``mmap`` the waveforms stay on disk (memory map) and are read when used.
    """
    d = run_dir(name)
    with open(os.path.join(d, "metadata.json")) as fh:
        meta = json.load(fh)
    return Run(name=os.path.basename(os.path.normpath(d)),
               waveforms=np.load(os.path.join(d, "waveforms.npy"), mmap_mode="r" if mmap else None),
               blocks=np.load(os.path.join(d, "blocks.npy")),
               sensors=np.load(os.path.join(d, "sensors.npy")),
               meta=meta)


def volt_to_pa(v):
    """AMADEUS voltage to pressure in Pa with the flat sensitivity of 145 dB re 1 uPa/V."""
    return v * 10 ** (SENSITIVITY_DB / 20.0) * 1e-6


# --- clean mask -------------------------------------------------------------------------------

def hf_level(ts, fs, vscale, band=CLEAN_HF_BAND):
    """Mean level in dB of one timeslice in ``band`` (periodogram of the whole timeslice).

    The 145 dB of the sensitivity are added to a PSD in V^2/Hz, as in Kiessling (2013).
    """
    nfft = len(ts)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    psd = np.abs(np.fft.rfft(ts * vscale)) ** 2 / (nfft * fs / 2) * 2
    m = (f >= band[0]) & (f <= band[1])
    return float(np.mean(10 * np.log10(psd[m] + 1e-30) + SENSITIVITY_DB))


def gauss_ratio(ts):
    """Fraction of the samples within one standard deviation, relative to a Gaussian (0.6827)."""
    sigma = np.std(ts)
    return float(np.sum(np.abs(ts) <= sigma) / len(ts) / 0.6827)


def filter_flags(wf, fs, vscale):
    """The three tests of the clean mask for the timeslices of one hydrophone.

    ``wf`` is (n_timeslices, samples) in ADC counts / gain. Returns three boolean arrays
    (HF level, Gaussian shape, rate of change), True where the timeslice passes.
    """
    n = wf.shape[0]
    hf = np.array([hf_level(wf[t], fs, vscale) for t in range(n)])
    hf_ok = (hf >= CLEAN_HF_LIMITS[0]) & (hf <= CLEAN_HF_LIMITS[1])
    gauss_ok = np.abs(np.array([gauss_ratio(wf[t]) for t in range(n)]) - 1.0) < CLEAN_GAUSS_LIMIT
    sigma = np.std(wf * vscale, axis=1)
    roc_ok = np.ones(n, dtype=bool)
    for i in range(1, n):
        if abs(sigma[i] - sigma[i - 1]) > CLEAN_ROC_LIMITS[0]:
            roc_ok[i] = roc_ok[i - 1] = False
        if i >= 2 and abs(sigma[i] - sigma[i - 2]) > CLEAN_ROC_LIMITS[1]:
            roc_ok[i] = roc_ok[i - 1] = False
    return hf_ok, gauss_ok, roc_ok


def clean_mask(run, per_sensor=False, sensors=None):
    """Clean timeslices of a run.

    Returns a boolean array (n_timeslices,) that is True where all hydrophones pass the three
    tests, or with ``per_sensor=True`` a dict {sensor: boolean array}. ``sensors`` limits the
    hydrophones that are tested (the tests of one hydrophone do not depend on the others).
    """
    passes = {}
    for j, sensor in enumerate(run.sensors):
        if sensors is not None and int(sensor) not in sensors:
            continue
        hf_ok, gauss_ok, roc_ok = filter_flags(run.waveforms[j], run.fs, run.vscale)
        passes[int(sensor)] = hf_ok & gauss_ok & roc_ok
    if per_sensor:
        return passes
    return np.all(np.array(list(passes.values())), axis=0)


# --- calibration ------------------------------------------------------------------------------

def hti_sensitivity(f):
    """Mean measured sensitivity of the HTI hydrophones in dB re 1 V/uPa at frequency f in Hz."""
    c = np.loadtxt(os.path.join(DATA_DIR, "hti_calibration_mean.csv"), delimiter=",", skiprows=1)
    return np.interp(f, c[:, 0] * 1e3, c[:, 1], left=c[0, 1], right=c[-1, 1])


def hti_psd(v, fs, nperseg=2048):
    """Welch PSD of HTI data in V (last axis = time), calibrated to uPa^2/Hz with the HTI curve."""
    from scipy.signal import welch
    f, p = welch(v, fs=fs, nperseg=nperseg, window="hann", scaling="density", axis=-1)
    return f, p * 10 ** (-hti_sensitivity(f) / 10.0)


# --- continuous pieces ------------------------------------------------------------------------

def stretches(run):
    """(first, last) timeslice index of every stretch without a gap.

    Two timeslices are contiguous when the second starts where the first ends, within 1 ms.
    """
    t0, n = run.blocks[:, 0], run.blocks[:, 1]
    joined = np.abs(np.diff(t0) - n[:-1] / run.fs) < 1e-3
    out, i = [], 0
    while i < len(t0):
        j = i
        while j + 1 < len(t0) and joined[j]:
            j += 1
        out.append((i, j))
        i = j + 1
    return out


def data_blocks(run, gap_factor=10.0):
    """(start, end) index ranges (end exclusive) of the data blocks of about 10 s.

    A step in start time of more than ``gap_factor`` times the median step starts a new block.
    """
    t0 = run.blocks[:, 0]
    step = np.diff(t0)
    edges = np.flatnonzero(step > gap_factor * np.median(step)) + 1
    starts = np.concatenate([[0], edges])
    ends = np.concatenate([edges, [len(t0)]])
    return list(zip(starts.tolist(), ends.tolist()))


def amadeus_pieces(run, sensor=REFERENCE_SENSOR, length_s=CONTEXT_S):
    """Yield (start time in s, pressure in Pa at 250 kHz) for consecutive pieces of one hydrophone.

    The pieces are cut from the stretches without a gap; a remainder shorter than ``length_s``
    is dropped. The mean of every piece is removed. The clean mask is not applied: the
    catalogue scans all data.
    """
    if sensor not in list(run.sensors):
        return
    wf = run.waveforms[run.index(sensor)]
    n = int(round(length_s * run.fs))
    for i, j in stretches(run):
        x = wf[i:j + 1].reshape(-1).astype(np.float64) * run.vscale
        for pos in range(0, len(x) - n + 1, n):
            piece = x[pos:pos + n]
            yield float(run.blocks[i, 0]) + pos / run.fs, volt_to_pa(piece - np.mean(piece))


def to_model_rate(x):
    """Resample AMADEUS data from 250 kHz to the 144 kHz of DeepExtractor."""
    from scipy.signal import resample_poly
    return resample_poly(x, RESAMPLE_UP, RESAMPLE_DOWN)


# ---------------------------------------------------------------------------------------------
# Pylos
# ---------------------------------------------------------------------------------------------
FS_PYLOS = 144000.0
PYLOS_GAIN_DB = 33.0
PYLOS_SENSITIVITY_DB = -201.0           # dB re 1 V/uPa
PYLOS_V_PER_UPA = 10 ** ((PYLOS_GAIN_DB + PYLOS_SENSITIVITY_DB) / 20.0)


def wav_to_pa(x):
    """Pylos WAV samples to pressure in Pa, mean removed."""
    x = np.asarray(x, dtype=np.float64)
    return (x - np.mean(x)) / PYLOS_V_PER_UPA * 1e-6


def pylos_pieces(path, length_s=CONTEXT_S, start_s=0.0, duration_s=None):
    """Yield (start time in s, pressure in Pa at 144 kHz) for consecutive pieces of a WAV file.

    ``start_s`` and ``duration_s`` select a part of the file, so that a file of two hours can be
    split over several jobs.
    """
    import soundfile as sf
    with sf.SoundFile(path) as fh:
        n_total, sr = len(fh), fh.samplerate
    if sr != FS_PYLOS:
        raise ValueError(f"{path}: {sr} Hz, expected {FS_PYLOS:.0f}")
    n = int(round(length_s * sr))
    i = int(round(start_s * sr))
    end = n_total if duration_s is None else min(n_total, i + int(round(duration_s * sr)))
    while i + n <= end:
        raw, _ = sf.read(path, start=i, frames=n)
        if raw.ndim > 1:
            raw = raw[:, 0]
        yield i / sr, wav_to_pa(raw)
        i += n


def pylos_response_correction(f):
    """Response of the Pylos recorder minus the reference in dB (TNO calibration, 12 Oct 2017).

    Smoothed curve; subtract it from a PSD in dB that used the nominal values.
    """
    c = np.loadtxt(os.path.join(DATA_DIR, "pylos_calibration_tno2017.csv"), delimiter=",", skiprows=1)
    return np.interp(f, c[:, 0], c[:, 2])


# ---------------------------------------------------------------------------------------------
# Run conditions (ERA5)
# ---------------------------------------------------------------------------------------------
CONDITION_FILES = ("run_wind", "run_wind_supplement", "run_wind_meta")
CONDITION_COLUMNS = ["run_num", "utc_start", "span_s", "n_blocks", "net_s", "kn_start", "kn_blocks",
                     "kn_span", "kn_start_capcepet", "ss_start", "ss_blocks", "ss_span", "ss_start_capcepet"]


def run_conditions():
    """Wind and sea state of every AMADEUS run as a DataFrame with index ``run_num``.

    The three tables cover different months of 2007-2009 and must not overlap. The columns
    used in the thesis are ``kn_blocks`` (wind speed in knots, averaged over the data blocks)
    and ``ss_blocks`` (Douglas sea state of the same average).
    """
    import pandas as pd
    rows = {}
    for name in CONDITION_FILES:
        path = os.path.join(DATA_DIR, name + ".csv")
        with open(path) as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames != CONDITION_COLUMNS:
                raise ValueError(f"{path}: unexpected columns {reader.fieldnames}")
            for r in reader:
                run = int(r["run_num"])
                if run in rows:
                    raise ValueError(f"run {run} is in {rows[run]['source']} and in {name}")
                r["source"] = name
                rows[run] = r
    df = pd.DataFrame(list(rows.values()))
    for k in CONDITION_COLUMNS:
        if k != "utc_start":
            df[k] = pd.to_numeric(df[k])
    return df.set_index("run_num").sort_index()


def pylos_wind():
    """Hourly ERA5 wind at the Pylos site (cell 36.5 N 21.5 E): (time in s since 1970 UTC, knots, sea state).

    Fetched from the Open-Meteo archive with ``models=era5`` on 19 Nov 2026; sea state with the limits of
    Kiessling (2013), Table 3.2, in knots.
    """
    import datetime
    t, kn, ss = [], [], []
    with open(os.path.join(DATA_DIR, "pylos_wind_era5.csv")) as fh:
        for r in csv.DictReader(fh):
            t.append(datetime.datetime.fromisoformat(r["datetime_utc"]).timestamp())
            kn.append(float(r["wind_speed_kn"]))
            ss.append(int(r["sea_state"]))
    return np.array(t), np.array(kn), np.array(ss)


def pylos_sea_state(t):
    """Sea state of the ERA5 hour nearest to each time t (s since 1970, the file-name time read as UTC);
    -1 when no hour lies within 1 h."""
    wt, _, wss = pylos_wind()
    t = np.asarray(t, dtype=float)
    i = np.clip(np.searchsorted(wt, t), 1, len(wt) - 1)
    j = np.where(np.abs(wt[i - 1] - t) <= np.abs(wt[i] - t), i - 1, i)
    return np.where(np.abs(wt[j] - t) <= 3600, wss[j], -1)


def pylos_wind_speed(t):
    """ERA5 wind speed in knots interpolated linearly to each time t (s since 1970 UTC)."""
    wt, kn, _ = pylos_wind()
    return np.interp(np.asarray(t, dtype=float), wt, kn)


# ---------------------------------------------------------------------------------------------
# Noise segments and simulated pulses for the injections (Chapters 5 and 6)
# ---------------------------------------------------------------------------------------------
# Segments of 2 s at 144 kHz, one per row, made by pipeline/noise_segments.py. AMADEUS: 2000
# segments in Pa drawn from the 33,119 segments of the training pool, with their row in that pool
# in the index file. Pylos: 1613 segments drawn at random from the recordings, in the units of the
# WAV file (mean removed; not converted to Pa, not whitened, not selected). The strengths of the
# injections are relative to the noise of the segment, so this scale does not enter them; absolute
# columns such as bg_rms are in WAV units for Pylos.
NOISE_FILES = {
    "amadeus": os.environ.get("ACOUSTICS_NOISE_AMADEUS",
                              "/project/antares/ppoelman/real_amadeus_backgrounds_subset2000.npy"),
    "pylos": os.environ.get("ACOUSTICS_NOISE_PYLOS",
                            "/data/km3net/users/ppoelman/pylos_p2_willekeurig_2026-12-02/"
                            "real_pylos_backgrounds_willekeurig1613.npy"),
}
TRAINING_POOL_SIZE = 33119      # AMADEUS segments the training sets were drawn from
TRAINING_PHASE2_SIZE = 1613     # of which these were used in phase 2 (permutation with seed 42)
JASPER_DIR = os.environ.get("ACOUSTICS_JASPER", "/project/antares/ppoelman/neutrino")
ACORNE_DIR = os.environ.get("ACOUSTICS_ACORNE", "/project/antares/ppoelman/Telescope/template_banks")


def noise_segments(site, held_out=False):
    """(segments, rows) of the noise set of a site; segments is a memory map of shape (n, 288000).

    With ``held_out`` the AMADEUS rows that were used in training are left out.
    """
    segs = np.load(NOISE_FILES[site], mmap_mode="r")
    rows = np.arange(len(segs))
    if site == "amadeus" and held_out:
        index = np.load(NOISE_FILES[site].replace(".npy", "_index.npy"))
        trained = np.random.default_rng(42).permutation(TRAINING_POOL_SIZE)[:TRAINING_PHASE2_SIZE]
        rows = rows[~np.isin(index, trained)]
    return segs, rows


def acorne_templates():
    """The 11 ACoRNE templates of the matched filter: the ten of the large bank plus the
    geometrical optimum of the simple bank (Section 6.2)."""
    import glob
    from acoustics.neutrino import neutrino
    paths = sorted(glob.glob(os.path.join(ACORNE_DIR, "template_bank_large_ACORNE_atten", "*.bin")))
    paths.append(os.path.join(ACORNE_DIR, "template_bank_simple_ACORNE_atten", "geometrical_optimum.bin"))
    return neutrino.load_templates(paths)
