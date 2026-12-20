"""Export the transient catalogue of Chapter 5 as plain tables (data/catalogue/, see its README.md).

One row per transient above a DE SNR of 5 for AMADEUS (hydrophone 12880, with the group of Table 5.1
and the direction from the six hydrophones of storey 6) and for Pylos (full deployment, with the
group of Table 5.2), one row per run (AMADEUS) and per recording (Pylos) with the live time and the
number of events above several DE SNR, and one row per click train of AMADEUS. Nothing is computed
anew except three columns that follow from the stored ones by a rule of the thesis: the level
(20 log10 of the peak pressure), the Pylos group (rhythm chains of acoustics.transients.groups, as Table 5.2) and
the neutrino cluster of Section 6.1 (acoustics.neutrino.neutrino.NeutrinoCluster; only with --efficiency).

Input (--events): the tables of ``pipeline/catalogue.py``
    amadeus_12880.pkl, amadeus_groups.pkl, amadeus_directions.pkl, amadeus_trains.csv,
    amadeus_runs.csv, pylos.pkl, pylos_shards.csv
and ``data/run_utc.json`` (start of every AMADEUS run). With --efficiency the neutrino injections of
``pipeline/efficiency.py`` (``<efficiency>/{amadeus,pylos}_neutrino/eff_*.csv``); without them the
column ``in_neutrino_cluster`` is left out.

Output (--out, default data/catalogue; an existing file is not overwritten without --overwrite)
    amadeus_events_snr5.csv.gz, amadeus_runs.csv, amadeus_click_trains.csv,
    pylos_events_snr5.csv.gz, pylos_recordings.csv
A table above 45 MB is split at run or recording boundaries into <name>_part<k>of<n>.csv.gz.
The gzip files carry no time stamp, so the same input gives the same bytes.

Usage
    python pipeline/export_catalogue.py [--events output/events] [--efficiency output/efficiency]
                                        [--out data/catalogue] [--site amadeus|pylos|both] [--overwrite]
Memory: the Pylos catalogue holds about 47 million rows (about 7 GB); the AMADEUS part needs 3 GB.
"""
import argparse
import glob
import gzip
import os

import numpy as np
import pandas as pd

from acoustics import data
from acoustics.transients import catalogue, groups

REPO_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
SNR_MIN = groups.SNR_MIN                    # the catalogue of the thesis: events above a DE SNR of 5
CUTS = (1, 2, 5, 12, 20, 50)                # DE SNR cuts counted per run and per recording
MAX_BYTES = 45_000_000                      # GitHub warns above 50 MB and refuses above 100 MB
PYLOS_CV_MAX = 0.10                         # a rhythm chain is a click train when its intervals vary less than this
TONE_MIN_CYCLES = groups.PING_MIN_CYCLES    # Pylos: an event of at least 20 cycles is a tone

# Group names as in Table 5.1 (AMADEUS) and Table 5.2 (Pylos) of the thesis.
GROUP = {"instrument": "instrument tones", "fast train": "fast click trains", "slow train": "slow click trains",
         "track >= 8": "series of at least eight", "track 2-7": "two to seven events",
         "alone": "alone in its direction", "no direction": "no direction"}
KIND = {"": "", "positioning": "positioning system", "tone 12 kHz": "tones near 12 kHz",
        "pinger 27 kHz": "pinger near 27 kHz"}
P_FAST, P_SLOW_LOW, P_SLOW_HIGH = "fast click trains", "slow click trains below 15 kHz", "slow click trains above 15 kHz"
P_OTHER, P_TONE = "other events", "tones"

# Output column -> (column of the pipeline tables, printf format). Seconds, Hz and Pa as in the pipeline.
SHAPE = [("snr_de", "snr_peak", "%.6g"), ("peak_pa", "peak_pa", "%.5g"), ("level_db", None, "%.2f"),
         ("bg_rms", "bg_rms", "%.5g"), ("f_centroid", "f_centroid", "%.1f"), ("f_peak", "f_peak", "%.1f"),
         ("q", "q", "%.5g"), ("dur_10db", "dur_10db", "%.6g"), ("n_cycles", None, "%.7g"),
         ("sigma_c", "sigma_c", "%.5g"), ("dur_e95", "dur_e95", "%.6g"), ("span_s", "span_s", "%.6g"),
         ("bw_3db", "bw_3db", "%.5g"), ("bw_10db", "bw_10db", "%.5g"), ("bw_rms", "bw_rms", "%.5g")]


# ---------------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------------

def fmt(values, spec):
    """Text of a float column with a printf format; NaN and inf give an empty field."""
    v = np.asarray(values, dtype=float)
    out = np.char.mod(spec, v).astype(object)
    out[~np.isfinite(v)] = ""
    return out


def whole(values, missing=None):
    """Text of an integer column; NaN or the value ``missing`` gives an empty field."""
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v) if missing is None else np.isfinite(v) & (v != missing)
    out = np.full(len(v), "", dtype=object)
    out[ok] = v[ok].astype(np.int64).astype(str)
    return out


def shape_columns(out, c):
    """The measured columns of SHAPE from the catalogue rows ``c`` into the dict ``out``."""
    level = 20 * np.log10(c.peak_pa.to_numpy() / 1e-6)
    cycles = (c.dur_10db * c.f_centroid).to_numpy()
    for name, source, spec in SHAPE:
        out[name] = fmt({"level_db": level, "n_cycles": cycles}[name] if source is None else c[source], spec)
    return cycles


def free(path, overwrite):
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} exists (use --overwrite or another --out)")
    return path


def write_gz(table, path):
    with open(path, "wb") as fh:
        fh.write(gzip.compress(table.to_csv(index=False).encode(), compresslevel=9, mtime=0))
    return os.path.getsize(path)


def write_events(table, key, stem, out, overwrite):
    """Write ``table`` as <stem>.csv.gz, or in parts of whole ``key`` groups when it exceeds MAX_BYTES."""
    for old in glob.glob(os.path.join(out, f"{stem}.csv.gz")) + glob.glob(os.path.join(out, f"{stem}_part*of*.csv.gz")):
        free(old, overwrite)
        os.remove(old)
    path = os.path.join(out, f"{stem}.csv.gz")
    size = write_gz(table, path)
    if size <= MAX_BYTES:
        print(f"  {path}: {len(table):,} rows, {size / 1e6:.1f} MB")
        return
    os.remove(path)
    n = int(np.ceil(1.15 * size / MAX_BYTES))
    first = np.flatnonzero(table[key].to_numpy()[1:] != table[key].to_numpy()[:-1]) + 1      # first row of every group
    cut = [0] + [int(first[np.searchsorted(first, len(table) * k / n)]) for k in range(1, n)] + [len(table)]
    for k in range(n):
        path = os.path.join(out, f"{stem}_part{k + 1}of{n}.csv.gz")
        part = table.iloc[cut[k]:cut[k + 1]]
        size = write_gz(part, path)
        if size > MAX_BYTES:
            raise RuntimeError(f"{path} is {size / 1e6:.1f} MB, above the limit")
        print(f"  {path}: {len(part):,} rows ({part[key].iloc[0]} to {part[key].iloc[-1]}), {size / 1e6:.1f} MB")


def cluster_flag(efficiency, site, q, cycles):
    """Inside the neutrino cluster of the site (Section 6.1), or None without the injections."""
    folder = os.path.join(efficiency, f"{site}_neutrino") if efficiency else ""
    if not folder or not glob.glob(os.path.join(folder, "eff_*.csv")):
        print(f"  no neutrino injections for {site}: column in_neutrino_cluster left out")
        return None
    cl = catalogue.neutrino_cluster(folder)
    inside = cl.contains(q, cycles)
    print(f"  neutrino cluster of {site}: drawn on {cl.n} pulses, holds {int(inside.sum()):,} events")
    return inside


def counts_per(label, snr, cuts=CUTS):
    """Events per label: all of them (n_events) and above each DE SNR cut (n_snr<cut>)."""
    t = pd.DataFrame({"label": np.asarray(label), "snr": np.asarray(snr)})
    out = pd.DataFrame({"n_events": t.groupby("label", observed=True).size()})
    for c in cuts:
        out[f"n_snr{c}"] = t[t.snr >= c].groupby("label", observed=True).size()
    return out.fillna(0).astype(int)


def utc_text(seconds):
    """ISO 8601 text of times in s since 1970 UTC, cut to the whole second; NaN gives an empty field."""
    s = pd.Series(np.asarray(seconds, dtype=float))
    out = pd.to_datetime(np.floor(s), unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return out.where(s.notna(), "").to_numpy(dtype=object)


# ---------------------------------------------------------------------------------------------
# AMADEUS
# ---------------------------------------------------------------------------------------------

def amadeus(events, efficiency, out, overwrite):
    print("AMADEUS")
    c = pd.read_pickle(os.path.join(events, f"amadeus_{data.REFERENCE_SENSOR}.pkl")).reset_index(drop=True)
    g = pd.read_pickle(os.path.join(events, "amadeus_groups.pkl"))
    R = pd.read_csv(os.path.join(events, "amadeus_runs.csv"))
    missing = {"peak_pa", "bg_rms"} - set(c.columns)
    if missing:
        raise KeyError(f"amadeus_{data.REFERENCE_SENSOR}.pkl has no column {sorted(missing)}: build it with pipeline/catalogue.py amadeus")
    s = c[c.snr_peak >= SNR_MIN]
    if not (s.index.equals(g.index) and (s.run.to_numpy() == g.run.to_numpy()).all()
            and (s.t_event_s.to_numpy() == g.t_event_s.to_numpy()).all()):
        raise ValueError("amadeus_groups.pkl does not hold the rows of the catalogue above the DE SNR cut")
    D = pd.read_pickle(os.path.join(events, "amadeus_directions.pkl"))
    DT = D[[f"dt_{k}" for k in catalogue.OTHER_SENSORS]].to_numpy()[s.index]
    del D
    if not (np.isfinite(DT).sum(1) == g.npart.to_numpy()).all():
        raise ValueError("amadeus_directions.pkl and amadeus_groups.pkl disagree on the number of partners")

    start = catalogue.run_start_utc()                                       # run number -> s since 1970 UTC
    number = lambda runs: pd.Series(runs).str.extract(r"(\d+)$")[0].astype(int).to_numpy()
    nr = number(s.run)
    t0 = pd.Series(nr).map(start).to_numpy(dtype=float)

    e = {"run": nr, "t_event_s": fmt(s.t_event_s, "%.6f"), "time_utc": utc_text(t0 + s.t_event_s.to_numpy()),
         "hydrophone": data.REFERENCE_SENSOR}
    cycles = shape_columns(e, s)
    e["n_hydrophones"] = g.npart.to_numpy() + 1
    for k, sensor in enumerate(catalogue.OTHER_SENSORS):
        e[f"dt_{sensor}_us"] = fmt(1e6 * DT[:, k], "%.2f")
    e["elevation_deg"] = fmt(g.elev6, "%.2f")
    e["series_id"] = whole(g.track, missing=-1)
    e["series_size"] = whole(g.n_track)
    e["train_id"] = whole(g.train, missing=-1)
    e["group"] = g.group.map(GROUP).to_numpy()
    e["instrument_kind"] = g.kind.map(KIND).to_numpy()
    if pd.isna(e["group"]).any() or pd.isna(e["instrument_kind"]).any():
        raise ValueError("a group or kind of amadeus_groups.pkl has no name in GROUP / KIND")
    inside = cluster_flag(efficiency, "amadeus", s.q.to_numpy(), cycles)
    if inside is not None:
        e["in_neutrino_cluster"] = inside
    E = pd.DataFrame(e)
    write_events(E, "run", "amadeus_events_snr5", out, overwrite)

    # runs: live time and counts; runs without a scanned piece of 8 s are left out
    R = R[R.windows > 0].copy()
    n = counts_per(c.run, c.snr_peak)
    if not set(n.index) <= set(R.label):
        raise ValueError("events in a run without live time")
    n = n.reindex(R.label).fillna(0).astype(int).reset_index(drop=True)
    rn = number(R.label)
    T = pd.DataFrame({"run": rn, "start_utc": utc_text(pd.Series(rn).map(start)), "live_time_s": fmt(R.live_time_s, "%.0f"),
                      "n_pieces": (R.windows // catalogue.WINDOWS_PER_PIECE).to_numpy()})
    T = pd.concat([T, n], axis=1)
    T[f"rate_snr{SNR_MIN:g}_per_hour"] = fmt(n[f"n_snr{SNR_MIN:g}"].to_numpy() / R.live_time_s.to_numpy() * 3600, "%.1f")
    T.to_csv(free(os.path.join(out, "amadeus_runs.csv"), overwrite), index=False)

    # click trains (the events point at them with train_id)
    tr = pd.read_csv(os.path.join(events, "amadeus_trains.csv"))
    kind = np.select([tr.ici < groups.FAST_ICI_S, tr.f_centroid < groups.SLOW_MAX_HZ], ["fast", "slow"], default="other")
    pd.DataFrame({"train_id": tr.train, "run": number(tr.run), "t_start_s": fmt(tr.t0, "%.6f"), "duration_s": fmt(tr.dur_s, "%.6f"),
                  "n_clicks": tr.n, "interval_s": fmt(tr.ici, "%.6g"), "interval_cv": fmt(tr.ici_cv, "%.4f"), "kind": kind,
                  "f_centroid": fmt(tr.f_centroid, "%.1f"), "f_peak": fmt(tr.f_peak, "%.1f"), "dur_10db": fmt(tr.dur_10db, "%.6g"),
                  "q": fmt(tr.q, "%.5g"), "snr_de": fmt(tr.snr, "%.6g"), "elevation_deg": fmt(tr.elev, "%.2f"),
                  "series_size": tr.n_track}).to_csv(free(os.path.join(out, "amadeus_click_trains.csv"), overwrite), index=False)

    hours = R.live_time_s.sum() / 3600
    print(f"  {len(E):,} events above a DE SNR of {SNR_MIN:g} in {hours:.2f} h ({len(E) / hours:.0f} per hour), "
          f"{E.run.nunique()} runs with such an event, {len(T)} runs with live time; all events: {len(c):,}")
    print("  per hour above DE SNR " + " / ".join(f"{k}: {n[f'n_snr{k}'].sum() / hours:.0f}" for k in CUTS))
    print(f"  events with a start time of the run: {int((E.time_utc != '').sum()):,}; click trains: {len(tr)} "
          f"({(kind == 'fast').sum()} fast, {(kind == 'slow').sum()} slow, {(kind == 'other').sum()} other)")
    share = E.group.value_counts()
    for name in GROUP.values():
        print(f"    {name:26s} {share[name]:7d}  {100 * share[name] / len(E):5.1f} %  {share[name] / hours:6.0f} per hour")
    for name, k in E.instrument_kind[E.instrument_kind != ""].value_counts().items():
        print(f"      {name:24s} {k:7d}  {100 * k / len(E):5.1f} %  {k / hours:6.0f} per hour")


# ---------------------------------------------------------------------------------------------
# Pylos
# ---------------------------------------------------------------------------------------------

def pylos_groups(s):
    """Group of Table 5.2 for the Pylos events ``s`` (all above the DE SNR cut): rhythm chains per shard
    (acoustics.transients.groups.chains) whose intervals vary by less than PYLOS_CV_MAX are click trains, fast below
    a median interval of 0.3 s and slow from there, split at a median centroid of 15 kHz; an event of at
    least 20 cycles is a tone; all others are 'other events'."""
    label = np.full(len(s), P_OTHER, dtype=object)
    fc_all = s.f_centroid.to_numpy()
    position = pd.Series(np.arange(len(s)), index=s.index)
    for _, part in s.sort_values(["run", "t_event_s"]).groupby("run", observed=True):
        t = part.t_event_s.to_numpy()
        rows = position[part.index].to_numpy()
        for kk in groups.chains(t):
            ici = np.diff(t[kk])
            m = np.median(ici)
            if ici.std() / m >= PYLOS_CV_MAX:
                continue
            fc = np.median(fc_all[rows[kk]])
            label[rows[kk]] = P_FAST if m < groups.FAST_ICI_S else (P_SLOW_LOW if fc < groups.SLOW_MAX_HZ else P_SLOW_HIGH)
    label[(s.dur_10db * s.f_centroid).to_numpy() >= TONE_MIN_CYCLES] = P_TONE
    return label


def pylos(events, efficiency, out, overwrite):
    print("Pylos")
    S = catalogue.read_shards(os.path.join(events, "pylos_shards.csv"))
    c = pd.read_pickle(os.path.join(events, "pylos.pkl"))
    n_all = len(c)
    s = c[c.snr_peak >= SNR_MIN].reset_index(drop=True)
    del c
    s["run"] = s.run.astype(str)
    if not set(s.run) <= set(S.label):
        raise ValueError("events in a shard without live time")
    wav = s.run.str.rsplit("_s", n=1).str[0]
    name_time = {w: catalogue.shard_name_time(f"{w}_s0")[0] for w in wav.unique()}
    clock = wav.map(name_time) + pd.to_timedelta(np.floor(s.t_event_s), unit="s")

    e = {"recording": (wav + ".wav").to_numpy(), "t_event_s": fmt(s.t_event_s, "%.6f"),
         "time_file_clock": clock.dt.strftime("%Y-%m-%dT%H:%M:%S").to_numpy()}
    cycles = shape_columns(e, s)
    e["group"] = pylos_groups(s)
    inside = cluster_flag(efficiency, "pylos", s.q.to_numpy(), cycles)
    if inside is not None:
        e["in_neutrino_cluster"] = inside
    E = pd.DataFrame(e)
    write_events(E, "recording", "pylos_events_snr5", out, overwrite)

    # recordings: live time and counts, summed over the shards of 30 min of each WAV file
    cols = ["n"] + [f"n{k}" for k in CUTS]
    if not set(cols) <= set(S.columns):
        raise KeyError(f"pylos_shards.csv has no columns {cols}")
    W = S.groupby("wav", sort=True).agg(windows=("windows", "sum"), T_s=("T_s", "sum"), **{k: (k, "sum") for k in cols}).reset_index()
    T = pd.DataFrame({"recording": W.wav + ".wav",
                      "start_file_clock": [name_time.get(w, catalogue.shard_name_time(f"{w}_s0")[0]).strftime("%Y-%m-%dT%H:%M:%S") for w in W.wav],
                      "live_time_s": fmt(W.T_s, "%.0f"), "n_pieces": W.windows // catalogue.WINDOWS_PER_PIECE, "n_events": W.n})
    for k in CUTS:
        T[f"n_snr{k}"] = W[f"n{k}"]
    T[f"rate_snr{SNR_MIN:g}_per_hour"] = fmt(W[f"n{SNR_MIN:g}"] / W.T_s * 3600, "%.1f")
    T.to_csv(free(os.path.join(out, "pylos_recordings.csv"), overwrite), index=False)

    hours = S.T_s.sum() / 3600
    if int(W[f"n{SNR_MIN:g}"].sum()) != len(E) or int(W.n.sum()) != n_all:
        raise ValueError("pylos_shards.csv and pylos.pkl disagree on the number of events")
    print(f"  {len(E):,} events above a DE SNR of {SNR_MIN:g} in {hours:.2f} h ({len(E) / hours:.0f} per hour), "
          f"{E.recording.nunique()} recordings with such an event, {len(T)} recordings; all events: {n_all:,}")
    print("  per hour above DE SNR " + " / ".join(f"{k}: {W[f'n{k}'].sum() / hours:.0f}" for k in CUTS))
    share = E.group.value_counts()
    for name in (P_FAST, P_SLOW_LOW, P_SLOW_HIGH, P_OTHER, P_TONE):
        k = int(share.get(name, 0))
        print(f"    {name:32s} {k:7d}  {100 * k / len(E):5.1f} %  {k / hours:6.0f} per hour")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", default="output/events", help="output folder of pipeline/catalogue.py")
    ap.add_argument("--efficiency", default="output/efficiency", help="output folder of pipeline/efficiency.py (neutrino cluster)")
    ap.add_argument("--out", default=os.path.join(REPO_DATA, "catalogue"))
    ap.add_argument("--site", choices=["amadeus", "pylos", "both"], default="both")
    ap.add_argument("--overwrite", action="store_true", help="replace existing tables in --out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.site in ("amadeus", "both"):
        amadeus(a.events, a.efficiency, a.out, a.overwrite)
    if a.site in ("pylos", "both"):
        pylos(a.events, a.efficiency, a.out, a.overwrite)


if __name__ == "__main__":
    main()
