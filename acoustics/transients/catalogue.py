"""The transient catalogue of Chapter 5: events, live time, time and sea state of every event,
and the direction of the events of AMADEUS from the six hydrophones of storey 6.

Merge
    ``pipeline/scan_catalogue.py`` writes one row per event and scan window; the windows of 2 s
    overlap by 1 s, so most events appear twice. The catalogue of the thesis is made from these
    rows in four steps, the same at both sites:

    1. edge rule: a row whose peak lies in the first 0.1 ms or the last 16 ms of its window is
       dropped (the whitening makes the window a ring and the last 16 ms fall outside the 31 tiles
       of 64 ms); the neighbouring window keeps its measurement of the event,
    2. doubles: events of one run (AMADEUS) or one shard of 30 min (Pylos) closer than 2 ms are one
       event, the row with the highest DE SNR stays,
    3. AMADEUS only: the runs Antares_030468 to Antares_030502 (5 to 7 Dec 2007, another detector
       state) are left out,
    4. rows without a peak frequency (no spectrum, f_peak NaN) are dropped; this is the frequency
       cut f_peak >= FMIN of the thesis with FMIN = 0. No cut on the DE SNR: every threshold is
       applied afterwards.

    Hydrophone 12880 (the catalogue) and Pylos keep the rows of every scan window. The tables of
    the other five hydrophones of storey 6 (12881 to 12885), used for the directions and for the
    six curves of the count figure, keep only the windows with a window score ``d`` of at least -1
    (MIN_SCORE_OTHER_SENSORS) before step 1: this is how they were built for the thesis.

    Since doubles are only merged within a run or shard, the catalogue is merged file by file
    (:func:`merge_folder`); this equals merging all rows at once.

Live time
    The scan cuts the data into pieces of 8 s and scans each with 7 windows of 2 s at a step of
    1 s, which together cover the whole piece. The live time is 8 s per scanned piece, i.e. 8/7 s
    per scan window (LIVE_S_PER_WINDOW); a remainder shorter than 8 s is not scanned and does not
    count. ``pipeline/scan_catalogue.py`` writes the start of every scanned piece into a json file
    next to each csv (:func:`write_scan_record`).

Time and sea state of an event (AMADEUS)
    The hour of the day and the sea state of an event are those of its scanned piece of 8 s (a
    "block"), not those of the start of its run: a run lasts 3 to 4.4 h. :func:`blocks` gives one
    row per block with the UTC of its middle (start of the run from ``data/run_utc.json`` plus the
    block time) and the Douglas sea state of the ERA5 wind at the detector at that moment, linearly
    interpolated between the hours (``data/amadeus_site_wind.csv``; class limits 3, 6, 10, 16, 21,
    27 kn). :func:`at_event` gives every event the block it falls in. Events and live time are
    binned the same way. Runs without a start time are left out of both.

Time and sea state of a shard (Pylos)
    Per shard of 30 min: the time in the WAV file name plus the start of the shard, read as UTC;
    the hour of the day and the sea state (nearest ERA5 hour, ``data.pylos_sea_state``) are those
    of the middle of the shard (:func:`pylos_shards`).

Directions (AMADEUS, storey 6)
    For every event of 12880 the nearest event on each other hydrophone of the storey within
    1.5 ms gives an arrival-time difference. With at least three partners a plane wave
    t_i - t_0 = -(r_i - r_0) . s is fitted by least squares; s = u / c with u the unit vector
    towards the source. Outliers: with all five partners, one refit without the partner with the
    largest residual when the rms exceeds 3 samples (kept when it lowers the rms). Output per
    event: elevation (positive from above), azimuth in the frame of the storey, the fitted wave
    speed and the rms of the fit (:func:`six_hydrophone_directions`).

Windows
    Figures that show a catalogue event cut a window of 2.048 s around the event time out of the
    same 8 s pieces that the scan reads (``data.amadeus_pieces``), resample it to 144 kHz and
    remove its mean, so that the network sees the event as it did in the scan.
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from acoustics import data
from acoustics.transients import separation as de

MERGE_S = 2e-3
WINDOW_N, TILES_N = 288000, 285696          # samples of a 2 s scan window and of its 31 tiles of 64 ms
EDGE_FIRST_S = 1e-4
EXCLUDED_RUNS = (30468, 30502)              # run numbers, both included
MIN_SCORE_OTHER_SENSORS = -1.0              # window score kept for hydrophones 12881 to 12885
PIECE_S, WINDOWS_PER_PIECE = 8.0, 7
LIVE_S_PER_WINDOW = PIECE_S / WINDOWS_PER_PIECE
SEA_STATE_KN = (3, 6, 10, 16, 21, 27)       # upper limit (<=) of SS0 to SS5 in knots; above: SS6
OTHER_SENSORS = (12881, 12882, 12883, 12884, 12885)
PARTNER_TOL_S = 1.5e-3
SOUND_SPEED = 1541.2                        # m/s, used for checks only


# ---------------------------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------------------------

def scan_files(folder):
    """The per-run (AMADEUS) or per-shard (Pylos) csv files of a scan folder, sorted by name."""
    return sorted(glob.glob(os.path.join(folder, "*.csv")) + glob.glob(os.path.join(folder, "*.csv.gz")))


def read_scan_file(path, columns=None):
    """Rows of one scan file (inf -> NaN), or None when the file holds no event."""
    if path.endswith(".csv") and os.path.getsize(path) < 20:
        return None
    try:
        t = pd.read_csv(path, usecols=(lambda c: c in columns) if columns else None)
    except pd.errors.EmptyDataError:
        return None
    return t.replace([np.inf, -np.inf], np.nan) if len(t) else None


def read_scan(folder):
    """All rows of the csv files of a scan folder, in the order of the sorted file names."""
    out = [t for t in map(read_scan_file, scan_files(folder)) if t is not None]
    return pd.concat(out, ignore_index=True)


def on_window_edge(c, fs=de.FS):
    """True for rows whose peak lies in the first 0.1 ms or the last 16 ms of their scan window
    (t_window_s is the middle of the window); counted in whole samples."""
    k = np.rint((c.t_event_s.to_numpy() - c.t_window_s.to_numpy() + 1.0) * fs)
    return (k < EDGE_FIRST_S * fs) | (k >= TILES_N)


def deduplicate(c, tol_s=MERGE_S):
    """Per run, events closer than tol_s to the previous one form a group; the row with the highest
    snr_peak of each group stays, in the original row order."""
    c = c.sort_values(["run", "t_event_s"])
    g = (c.run.ne(c.run.shift()) | (c.t_event_s.diff() > tol_s)).cumsum().to_numpy()
    keep = c.assign(_g=g).groupby("_g").snr_peak.idxmax()
    return c.loc[np.sort(keep.to_numpy())]


def excluded(runs):
    """Boolean per AMADEUS run name: one of the runs left out of the catalogue."""
    nr = pd.Series(runs).astype(str).str.extract(r"Antares_(\d+)$")[0].astype(float).to_numpy()
    return (nr >= EXCLUDED_RUNS[0]) & (nr <= EXCLUDED_RUNS[1])


def merge(rows, merge_s=MERGE_S, min_score=None, site="amadeus"):
    """The catalogue from the scan rows (steps 1 to 4 above), index from 0. ``min_score``: keep only
    rows of windows with at least this window score (hydrophones 12881 to 12885)."""
    if min_score is not None:
        rows = rows[rows.d >= min_score]
    c = rows[~on_window_edge(rows)].drop(columns="t_window_s")
    c = deduplicate(c, merge_s).reset_index(drop=True)
    keep = c.f_peak >= 0
    if site == "amadeus":
        keep &= ~excluded(c.run)
    return c[keep].reset_index(drop=True)


def merge_folder(folder, min_score=None, site="amadeus", columns=None):
    """:func:`merge` applied file by file to a scan folder (one run or shard per file) and
    concatenated in the order of the file names. ``columns``: read only these scan columns
    (t_window_s, run, t_event_s, snr_peak, f_peak and, with min_score, d are always read)."""
    if columns is not None:
        columns = set(columns) | {"run", "t_event_s", "t_window_s", "snr_peak", "f_peak"} | ({"d"} if min_score is not None else set())
    out = []
    for p in scan_files(folder):
        t = read_scan_file(p, columns)
        if t is not None:
            m = merge(t, min_score=min_score, site=site)
            if len(m):
                out.append(m)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------------------------
# Live time
# ---------------------------------------------------------------------------------------------

def record_path(csv_path):
    return re.sub(r"\.csv(\.gz)?$", ".json", csv_path)


def write_scan_record(csv_path, label, starts, n_events):
    """Write the live time of one scan next to its csv: the start (s) of every scanned piece of 8 s."""
    rec = dict(label=label, pieces=len(starts), windows=WINDOWS_PER_PIECE * len(starts),
               live_time_s=PIECE_S * len(starts), events=int(n_events), piece_starts_s=[float(s) for s in starts])
    with open(record_path(csv_path), "w") as fh:
        json.dump(rec, fh)


def scan_records(folder):
    """One row per scanned run or shard: label, windows, live_time_s (s), piece_starts_s (array)."""
    rows = []
    for p in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(p) as fh:
            r = json.load(fh)
        rows.append(dict(label=r["label"], windows=int(r["windows"]),
                         piece_starts_s=np.asarray(r["piece_starts_s"], dtype=float)))
    R = pd.DataFrame(rows, columns=["label", "windows", "piece_starts_s"])
    R["live_time_s"] = R.windows * LIVE_S_PER_WINDOW
    return R


def live_time_s(folder, site="amadeus"):
    """Scanned seconds of a scan folder (windows x 8/7 s); AMADEUS without the excluded runs."""
    R = scan_records(folder)
    if site == "amadeus":
        R = R[~excluded(R.label)]
    return float(R.windows.sum()) * LIVE_S_PER_WINDOW


# ---------------------------------------------------------------------------------------------
# Time and sea state of AMADEUS blocks and events
# ---------------------------------------------------------------------------------------------

def run_start_utc(path=None):
    """{run number: start of the run in s since 1970 UTC} from data/run_utc.json."""
    with open(path or os.path.join(data.DATA_DIR, "run_utc.json")) as fh:
        u = json.load(fh)
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return {int(k): (pd.Timestamp(v["utc_start"]) - epoch).total_seconds() for k, v in u.items()}


def amadeus_site_wind(path=None):
    """Hourly ERA5 wind at the ANTARES site: (time in s since 1970 UTC, knots)."""
    W = pd.read_csv(path or os.path.join(data.DATA_DIR, "amadeus_site_wind.csv"), usecols=["datetime_utc", "wind_speed_kn"])
    t = (pd.to_datetime(W.datetime_utc, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    return t.to_numpy(), W.wind_speed_kn.to_numpy()


def sea_state_from_knots(kn):
    """Douglas sea state 0 to 6 from the wind speed in knots (limits SEA_STATE_KN, upper limit included); NaN -> -1."""
    kn = np.asarray(kn, float)
    return np.where(np.isfinite(kn), np.searchsorted(SEA_STATE_KN, kn, side="left"), -1).astype(int)


def blocks(scan_folder, run_utc=None, wind=None):
    """One row per scanned block of 8 s of the AMADEUS scan (hydrophone 12880), without the excluded
    runs and only for runs with a start time: run, block (number in the run), t_block_s (start, s
    from the first frame of the run), T_s (8 s), t_unix and t (UTC of the middle), hour_utc, kn, ss."""
    U = run_start_utc(run_utc)
    wt, wk = amadeus_site_wind(wind)
    R = scan_records(scan_folder)
    rows = []
    for label, st in zip(R.label, R.piece_starts_s):
        nr = int(label.split("_")[1])
        if not len(st) or nr not in U or excluded([label])[0]:
            continue
        rows += [(label, k, s, U[nr] + s + PIECE_S / 2) for k, s in enumerate(st)]
    B = pd.DataFrame(rows, columns=["run", "block", "t_block_s", "t_unix"])
    B["T_s"] = PIECE_S
    B["t"] = pd.to_datetime(B.t_unix, unit="s", utc=True)
    B["hour_utc"] = B.t.dt.hour
    B["kn"] = np.interp(B.t_unix, wt, wk, left=np.nan, right=np.nan)
    B["ss"] = sea_state_from_knots(B.kn)
    return B


def at_event(cat, B):
    """For every row of ``cat`` (columns run, t_event_s) the block it falls in: DataFrame with the same
    index and the columns block_row (row in ``B``, -1 = none), hour_utc and ss (-1 = no block)."""
    out = pd.DataFrame({"block_row": -1, "hour_utc": -1, "ss": -1}, index=cat.index)
    t = cat.t_event_s.to_numpy()
    row = np.full(len(cat), -1)
    per_run = B.groupby("run").indices
    s_all = B.t_block_s.to_numpy()
    for run, ix in cat.groupby("run").indices.items():
        if run not in per_run:
            continue
        b = per_run[run]
        s = s_all[b]
        k = np.searchsorted(s, t[ix], side="right") - 1
        ok = (k >= 0) & (t[ix] - s[np.clip(k, 0, None)] < PIECE_S + 1e-6)
        row[ix[ok]] = b[k[ok]]
    m = row >= 0
    out["block_row"] = row
    out.loc[m, "hour_utc"] = B.hour_utc.to_numpy()[row[m]]
    out.loc[m, "ss"] = B.ss.to_numpy()[row[m]]
    return out


def rate_table(cat, B, snr_min=5.0, n_boot=1000, seed=1):
    """Events per hour above a DE SNR against the sea state and the hour of the day (AMADEUS).

    Events (sea state and hour of their block) and live time (blocks) are binned the same way. Rate =
    events of the bin / live time of the bin. Spread: 16 and 84 % of the pooled rate over ``n_boot``
    resamples of the runs with blocks in the bin (a run enters a bin with its events and live time in
    that bin). One random generator for both axes, sea state first. Returns one row per (axis, bin).
    """
    rng = np.random.default_rng(seed)
    ev = at_event(cat, B)
    x = cat.assign(hour_utc=ev.hour_utc, ss=ev.ss)[(ev.block_row >= 0) & (cat.snr_peak >= snr_min)]
    rows = []
    for axis in ("ss", "hour_utc"):
        T_rb = B.groupby([axis, "run"]).T_s.sum() / 3600
        n_rb = x.groupby([axis, "run"]).size()
        if not n_rb.index.isin(T_rb.index).all():
            raise RuntimeError("events in a bin without live time")
        n_rb = n_rb.reindex(T_rb.index).fillna(0)
        for k in sorted(T_rb.index.get_level_values(0).unique()):
            if k < 0:
                continue
            T, n = T_rb.loc[k].to_numpy(), n_rb.loc[k].to_numpy()
            i = rng.integers(0, len(T), (n_boot, len(T)))
            bs = n[i].sum(1) / T[i].sum(1)
            rows.append(dict(axis=axis, bin=int(k), hours=T.sum(), runs=len(T), events=int(n.sum()),
                             per_hour=n.sum() / T.sum(), p16=np.percentile(bs, 16), p84=np.percentile(bs, 84)))
    return pd.DataFrame(rows)


def random_phase_reference(folder, edge_rule=True):
    """(DE SNR of every event, live time in s) of the random-phase reference of a site: recorded
    noise segments of 2 s with random Fourier phases, scanned like the data (the calibration run that
    made them, ``kalibreer_site.py --hits --scramble`` / ``kalibreer_kruis_2026-12-07.py`` of the
    research repository, is not a step of this repository). ``folder`` holds part_*.csv (events: seg,
    t_s, snr_peak, f_peak) and seg_*.csv (segments: seg, d; a segment with d NaN was not scanned).
    The catalogue rules are applied: edge rule (the strips it removes do not count as live time, since
    a segment has no neighbouring window), doubles within 2 ms, f_peak defined."""
    h = pd.concat((pd.read_csv(p) for p in sorted(glob.glob(os.path.join(folder, "part_*.csv")))), ignore_index=True)
    s = pd.concat((pd.read_csv(p) for p in sorted(glob.glob(os.path.join(folder, "seg_*.csv")))), ignore_index=True).dropna(subset=["d"])
    h = h[h.seg.isin(s.seg)].rename(columns={"seg": "run", "t_s": "t_event_s"})
    T = 2.0 * len(s)
    if edge_rule:
        k = np.rint(h.t_event_s.to_numpy() * de.FS)
        h = h[~((k < EDGE_FIRST_S * de.FS) | (k >= TILES_N))]
        T *= (TILES_N - np.ceil(EDGE_FIRST_S * de.FS)) / WINDOW_N
    h = deduplicate(h, MERGE_S)
    return h.snr_peak[h.f_peak >= 0].to_numpy(), T


# ---------------------------------------------------------------------------------------------
# Pylos: the catalogue of the full deployment and its shards
# ---------------------------------------------------------------------------------------------

def shard_name_time(label):
    """(time in the WAV file name, start of the shard in the file in s) of a label <wav>_s<start>."""
    m = re.search(r"\.(\d{12})_s(\d+)$", label)
    return pd.to_datetime(m.group(1), format="%y%m%d%H%M%S"), int(m.group(2))


def pylos_shards(scan_folder, cat, cuts=(1, 2, 5, 12, 20, 50)):
    """One row per scanned Pylos shard: label, wav, start_s, windows, T_s (live time in s), the start
    time of the shard (file-name time + start, read as UTC), the hour of the day and the sea state of
    the middle of the shard, and the number of events n and n<cut> above each DE SNR cut."""
    R = scan_records(scan_folder)
    S = pd.DataFrame(dict(label=R.label, windows=R.windows, T_s=R.live_time_s))
    S["wav"] = [l.rsplit("_s", 1)[0] for l in S.label]
    nt = [shard_name_time(l) for l in S.label]
    S["start_s"] = [s for _, s in nt]
    S["t_start"] = [t + pd.Timedelta(seconds=s) for t, s in nt]
    middle = S.t_start + pd.Timedelta(seconds=900)
    S["hour"] = middle.dt.hour
    S["ss"] = data.pylos_sea_state((middle - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy())
    g = cat.groupby("run")
    S["n"] = S.label.map(g.size()).fillna(0).astype(int)
    for c in cuts:
        S[f"n{c}"] = S.label.map(cat[cat.snr_peak >= c].groupby("run").size()).fillna(0).astype(int)
    return S


def read_shards(path):
    """The shard table written by pipeline/catalogue.py. The WAV name is read as text: as a number it
    loses digits and different files would fall together."""
    return pd.read_csv(path, dtype={"wav": str, "label": str})


def shard_rate_table(S, n_col="n5", n_boot=1000, seed=1):
    """Pylos events per hour against the sea state and the hour of the day from the shard table: events
    of the shards of the bin / their live time; spread 16 and 84 % over ``n_boot`` resamples of the WAV
    files with shards in the bin. One random generator, sea state first."""
    rng = np.random.default_rng(seed)
    rows = []
    for axis, col in (("ss", "ss"), ("hour_utc", "hour")):
        for b, g in S.groupby(col):
            w = g.groupby("wav").agg(n=(n_col, "sum"), T=("T_s", "sum"))
            n, T = w.n.to_numpy(), w["T"].to_numpy()
            ix = rng.integers(0, len(w), (n_boot, len(w)))
            bt = n[ix].sum(1) / T[ix].sum(1) * 3600
            rows.append(dict(axis=axis, bin=int(b), hours=T.sum() / 3600, per_hour=n.sum() / T.sum() * 3600,
                             p16=np.percentile(bt, 16), p84=np.percentile(bt, 84)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Directions from the six hydrophones of storey 6
# ---------------------------------------------------------------------------------------------

def partner_delays(cat, others, tol_s=PARTNER_TOL_S, shift_s=0.0):
    """Arrival-time difference (s) of the nearest event on each other hydrophone within ``tol_s`` of
    every event of ``cat``; NaN when there is none. ``others``: list of catalogues of the other
    hydrophones (only their runs that are in ``cat`` are used). ``shift_s`` moves the times of the
    other hydrophones within their run (random coincidences). Returns an array len(cat) x len(others)."""
    runs = {r: i for i, r in enumerate(sorted(cat.run.unique()))}
    ta = cat.run.map(runs).to_numpy() * 1e5 + cat.t_event_s.to_numpy()
    DT = np.full((len(cat), len(others)), np.nan)
    for k, b in enumerate(others):
        b = b[b.run.isin(runs)]
        tb = np.sort(b.run.map(runs).to_numpy() * 1e5 + b.t_event_s.to_numpy() + shift_s)
        i = np.clip(np.searchsorted(tb, ta), 1, len(tb) - 1)
        j = np.where(np.abs(tb[i - 1] - ta) <= np.abs(tb[i] - ta), i - 1, i)
        dt = tb[j] - ta
        DT[:, k] = np.where(np.abs(dt) <= tol_s, dt, np.nan)
    return DT


COINCIDENCE_SHIFT_S = 1.0                   # far beyond the 0.8 ms that sound needs across the storey


def coincidence_table(cat, others, edges=np.logspace(0, 2.5, 16), min_events=50):
    """On how many of the other hydrophones an event of ``cat`` has a partner within 1.5 ms, per bin of
    DE SNR (bins with at least ``min_events``): shares on all of them (all5), on at least three (ge3),
    on none; and the same shares by chance, the mean over the other hydrophones' times shifted by +1 s
    and -1 s within the run (acc_ge1, acc_ge3, acc_all5)."""
    def count(shift):
        return np.isfinite(partner_delays(cat, others, shift_s=shift)).sum(1)
    n0 = count(0.0)
    nt = [count(+COINCIDENCE_SHIFT_S), count(-COINCIDENCE_SHIFT_S)]
    snr = cat.snr_peak.to_numpy()
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (snr >= lo) & (snr < hi)
        if k.sum() < min_events:
            continue
        rows.append(dict(snr_lo=lo, snr_hi=hi, snr_mid=np.sqrt(lo * hi), n=int(k.sum()), all5=(n0[k] == 5).mean(),
                         ge3=(n0[k] >= 3).mean(), none=(n0[k] == 0).mean(),
                         acc_ge1=np.mean([(x[k] >= 1).mean() for x in nt]), acc_ge3=np.mean([(x[k] >= 3).mean() for x in nt]),
                         acc_all5=np.mean([(x[k] == 5).mean() for x in nt])))
    return pd.DataFrame(rows), n0


def plane_wave_fit(DT, positions, fs=de.FS):
    """Least-squares plane wave from the delays DT (n x 5, s) to the reference hydrophone, with
    ``positions`` the six hydrophone positions (reference first). Returns (slowness n x 3, rms of the
    fit residual in s, number of partners used); NaN where fewer than three partners exist."""
    D = np.asarray(positions, float)[1:] - np.asarray(positions, float)[0]
    n_hyd = DT.shape[1]
    bits = 1 << np.arange(n_hyd)
    pattern = np.isfinite(DT) @ bits
    S = np.full((len(DT), 3), np.nan)
    RMS = np.full(len(DT), np.nan)
    NG = np.zeros(len(DT), int)
    for pid in np.unique(pattern):
        m = np.array([(pid >> k) & 1 for k in range(n_hyd)], bool)
        if m.sum() < 3:
            continue
        rows = np.flatnonzero(pattern == pid)
        A = -D[m]
        y = DT[rows][:, m]
        s = y @ np.linalg.pinv(A).T
        res = y - s @ A.T
        rms = np.sqrt((res ** 2).mean(1))
        ng = np.full(len(rows), int(m.sum()))
        if m.sum() >= 5:                     # one refit without the worst partner where the fit is poor
            for r in np.flatnonzero(rms > 3 / fs):
                keep = np.ones(m.sum(), bool)
                keep[np.argmax(np.abs(res[r]))] = False
                s2 = np.linalg.lstsq(A[keep], y[r][keep], rcond=None)[0]
                r2 = np.sqrt(((y[r][keep] - A[keep] @ s2) ** 2).mean())
                if r2 < rms[r]:
                    s[r], rms[r], ng[r] = s2, r2, keep.sum()
        S[rows], RMS[rows], NG[rows] = s, rms, ng
    return S, RMS, NG


def six_hydrophone_directions(cat, others, positions=None):
    """Direction of every event of ``cat`` (hydrophone 12880) from the six hydrophones of storey 6.
    ``others``: catalogues of 12881 to 12885 in that order. Returns a DataFrame with the index of
    ``cat``: n_partners, n_fit, c_fit (m/s), rms_us, elev, azim (degrees) and dt_<sensor> (s)."""
    pos = data.HYDROPHONE_POSITIONS[1288] if positions is None else positions
    cat = cat.reset_index(drop=True)
    DT = partner_delays(cat, others)
    S, RMS, NG = plane_wave_fit(DT, pos)
    norm = np.linalg.norm(S, axis=1)
    u = S / norm[:, None]
    out = cat[["run", "t_event_s", "snr_peak", "f_peak", "f_centroid", "q", "dur_10db"]].copy()
    out["n_partners"] = np.isfinite(DT).sum(1)
    out["n_fit"] = NG
    out["c_fit"] = 1 / norm
    out["rms_us"] = 1e6 * RMS
    out["elev"] = np.degrees(np.arcsin(np.clip(u[:, 2], -1, 1)))
    out["azim"] = np.degrees(np.arctan2(u[:, 1], u[:, 0]))
    for k, s in enumerate(OTHER_SENSORS[:DT.shape[1]]):
        out[f"dt_{s}"] = DT[:, k]
    return out


VERTICAL_SPACING_M = 0.857                  # between the two hydrophones of a vertical pair


def vertical_elevation(directions, c=SOUND_SPEED, spacing_m=VERTICAL_SPACING_M):
    """Elevation (degrees, positive from above) of every event from the three vertical pairs of
    storey 6 (hydrophones 1-2, 3-4 and 5-6, i.e. 12880-12881, 12882-12883, 12884-12885): the median
    of the delays of the pairs that are both found, arcsin(-c dt / 0.857 m), clipped at +-90 degrees;
    NaN without any complete pair. This is the elevation of the direction figures of Section 5.4."""
    D = directions[[f"dt_{s}" for s in OTHER_SENSORS]].to_numpy()
    vert = np.column_stack([D[:, 0], D[:, 2] - D[:, 1], D[:, 4] - D[:, 3]])
    nv = np.isfinite(vert).sum(1)
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(nv[:, None] > 0, vert, 0.0), axis=1)
    e = np.degrees(np.arcsin(np.clip(-c * med / spacing_m, -1, 1)))
    e[nv == 0] = np.nan
    return e


# ---------------------------------------------------------------------------------------------
# Reading the tables of pipeline/catalogue.py
# ---------------------------------------------------------------------------------------------

def load(events_folder, site, sensor=12880, columns=None):
    """(catalogue, live time in s) of a site from the output folder of ``pipeline/catalogue.py``.
    AMADEUS: hydrophone ``sensor``; the live time is that of the scan of 12880 (amadeus_runs.csv).
    Pylos: the full deployment; the live time is the sum over its shards (pylos_shards.csv)."""
    if site == "amadeus":
        c = pd.read_pickle(os.path.join(events_folder, f"amadeus_{sensor}.pkl"))
        T = pd.read_csv(os.path.join(events_folder, "amadeus_runs.csv")).live_time_s.sum()
    else:
        c = pd.read_pickle(os.path.join(events_folder, "pylos.pkl"))
        T = read_shards(os.path.join(events_folder, "pylos_shards.csv")).T_s.sum()
    return (c[columns] if columns else c), float(T)


# ---------------------------------------------------------------------------------------------
# Windows around an event and the neutrino cluster
# ---------------------------------------------------------------------------------------------
WINDOW_S = 2.048


def event_window(run, t_event_s, sensor=data.REFERENCE_SENSOR, window_s=WINDOW_S):
    """(clip in Pa at 144 kHz, sample of the event in the clip) or (None, None).

    ``run`` is a run name or a loaded :class:`acoustics.data.Run`. The window is centred on the
    event and shifted inward at the edges of its 8 s piece.
    """
    if isinstance(run, str):
        run = data.load_run(run)
    n = int(round(window_s * de.FS))
    for t0, piece in data.amadeus_pieces(run, sensor=sensor):
        if not (t0 <= t_event_s < t0 + data.CONTEXT_S):
            continue
        x = data.to_model_rate(piece)
        i = int(round((t_event_s - t0) * de.FS))
        lo = int(np.clip(i - n // 2, 0, max(0, len(x) - n)))
        if lo + n > len(x):
            return None, None
        clip = x[lo:lo + n]
        return clip - np.mean(clip), i - lo
    return None, None


def neutrino_injections(efficiency_folder):
    """All rows of the neutrino injections of pipeline/efficiency.py (``<out>/<site>_neutrino``), with the
    distance r and the position z along the shower of every pulse."""
    from acoustics.transients import injections
    files = sorted(glob.glob(os.path.join(efficiency_folder, "eff_*.csv")))
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).replace([np.inf, -np.inf], np.nan)
    rz = np.array([injections.r_z_from_name(k) for k in t.template])
    t["r"], t["z"] = rz[:, 0], rz[:, 1]
    t["found"] = t.found.astype(bool)
    return t


def neutrino_cluster(efficiency_folder):
    """The neutrino cluster of a site from the neutrino injections of pipeline/efficiency.py
    (``<out>/<site>_neutrino``): see :meth:`acoustics.neutrino.neutrino.NeutrinoCluster.from_injections`."""
    from acoustics.neutrino import neutrino
    return neutrino.NeutrinoCluster.from_injections(neutrino_injections(efficiency_folder))


def main():
    """Kept for the command of Figure B.6: ``python -m acoustics.transients.catalogue merge <scan folder> <out.pkl>``;
    the other steps are in pipeline/catalogue.py."""
    import argparse
    ap = argparse.ArgumentParser(description="merge the scan rows of one hydrophone into the catalogue")
    ap.add_argument("mode", choices=["merge"])
    ap.add_argument("scan", help="folder with the per-run csv files of pipeline/scan_catalogue.py")
    ap.add_argument("out", help="output pickle")
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise FileExistsError(a.out)
    c = merge(read_scan(a.scan))
    c.to_pickle(a.out)
    print(f"{len(c)} events of {c.run.nunique()} runs -> {a.out}")


if __name__ == "__main__":
    main()
