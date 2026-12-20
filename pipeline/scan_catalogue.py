"""Build the transient catalogue of one AMADEUS run (one hydrophone) or one Pylos WAV file.

The data are cut into pieces of 8 s without a gap, resampled to 144 kHz (AMADEUS) and scanned
in windows of 2 s with a step of 1 s. In every window DeepExtractor separates background and
residual; the events of the DE SNR trace are found with hysteresis and described by their
duration, spectrum and number of cycles. One row per event is written; nothing is selected,
so that every threshold stays free afterwards. Because the windows overlap, an event can
appear twice; doubles are merged in the analysis (events closer than 2 ms).

Usage
    python pipeline/scan_catalogue.py amadeus Antares_030468 --sensors 12880 --out output/catalogue
    python pipeline/scan_catalogue.py amadeus runs.txt --list --shard 0 --n-shards 10 \\
        --sensors 12880,12881,12882,12883,12884,12885 --out output/catalogue
    python pipeline/scan_catalogue.py pylos /path/file.wav --start-s 0 --dur-s 1800 --out output/catalogue_pylos

The output file is output/.../<run or file>[_s<start>].csv; an existing file is not overwritten.
Next to it, <...>.json records the start time of every scanned piece of 8 s: the live time of the
scan (7 windows of 2 s cover one piece; see acoustics.transients.catalogue.LIVE_S_PER_WINDOW). Every row also
holds the window score ``d`` (acoustics.transients.events.window_score), used by the tables of the hydrophones
other than 12880.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from acoustics import data
from acoustics.transients import catalogue, separation as de, events

WINDOW_S = 2.0
STEP_S = 1.0


def scan_window(x, model, scaler, cfg, device="cpu"):
    """Events of one window at 144 kHz: list of (i_peak, descriptors), plus the rms of the background."""
    bg, res, _ = de.separate(x, model, scaler, cfg, fs=de.FS, device=device)
    snr, env, _, r_band, b_band = de.snr_trace(bg, res, fs=de.FS)
    stats = events.window_statistics(r_band, snr)
    if stats is None:                         # residual exactly zero: the window holds nothing
        return [], 0.0
    score = events.window_score(stats)
    found = events.hysteresis_events(env, de.FS)
    if not found:
        return [], 0.0
    env_h = events.hilbert_envelope(r_band)
    bg_rms = float(np.sqrt(np.mean(b_band ** 2)))
    out = []
    for i0, i1, ip in found:
        d = events.describe(r_band, de.FS, i0, i1, env_h, band_hz=de.BAND)
        d["d"] = score
        d["snr_peak"] = float(snr[ip])
        d["peak_pa"] = float(np.max(np.abs(r_band[i0:i1]))) if i1 > i0 else np.nan
        d["cyc_sigma"] = float(events.n_cycles(d["sigma_c"], d["f_centroid"]))
        d["cyc_e95"] = float(events.n_cycles(d["dur_e95"], d["f_centroid"]))
        out.append((ip, d))
    return out, bg_rms


def scan(pieces, label, model, scaler, cfg, resample, device="cpu", max_pieces=None, starts=None):
    """Scan an iterator of (start time, pressure) pieces; returns a DataFrame with one row per event.
    When ``starts`` is a list, the start time of every scanned piece is appended to it (the live time)."""
    n = int(round(WINDOW_S * de.FS))
    step = int(round(STEP_S * de.FS))
    rows = []
    for k, (t0, piece) in enumerate(pieces):
        if max_pieces is not None and k >= max_pieces:
            break
        if starts is not None:
            starts.append(float(t0))
        x = data.to_model_rate(piece) if resample else piece
        for i0w in range(0, len(x) - n + 1, step):
            found, bg_rms = scan_window(x[i0w:i0w + n], model, scaler, cfg, device)
            for ip, d in found:
                rows.append(dict(run=label, t_event_s=t0 + (i0w + ip) / de.FS,
                                 t_window_s=t0 + (i0w + n / 2) / de.FS, bg_rms=bg_rms,
                                 n_events_in_window=len(found), **d))
    return pd.DataFrame(rows)


def output_path(site, source, sensor, out, start_s=0.0, dur_s=None):
    """Label and output file of one scan."""
    if site == "amadeus":
        return source, os.path.join(out, f"h{sensor}", f"{source}.csv")
    label = os.path.basename(source)[:-4]
    if start_s or dur_s is not None:
        label += f"_s{int(start_s):06d}"
    return label, os.path.join(out, f"{label}.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("site", choices=["amadeus", "pylos"])
    ap.add_argument("source", help="run name or WAV path; with --list a text file with one per line")
    ap.add_argument("--list", action="store_true", help="source is a list; scan the shard --shard of --n-shards")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--sensors", default=str(data.REFERENCE_SENSOR),
                    help="AMADEUS hydrophones, comma separated")
    ap.add_argument("--start-s", type=float, default=0.0, help="Pylos: start of the part of the file")
    ap.add_argument("--dur-s", type=float, default=None, help="Pylos: length of the part of the file")
    ap.add_argument("--checkpoint", default=de.DEFAULT_CHECKPOINT)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--max-pieces", type=int, default=None, help="scan only the first pieces (tests)")
    a = ap.parse_args()

    sources = [a.source]
    if a.list:
        with open(a.source) as fh:
            sources = [ln.strip() for ln in fh if ln.strip()][a.shard::a.n_shards]
    sensors = [int(s) for s in a.sensors.split(",")]
    model, scaler, cfg = de.load(a.checkpoint, device=a.device)   # loaded once for all sources

    for source in sources:
        run = data.load_run(source) if a.site == "amadeus" else None
        for sensor in (sensors if a.site == "amadeus" else [None]):
            label, out = output_path(a.site, source, sensor, a.out, a.start_s, a.dur_s)
            if os.path.exists(out):
                print(f"already done: {out}")
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            if a.site == "amadeus":
                pieces = data.amadeus_pieces(run, sensor=sensor)
            else:
                pieces = data.pylos_pieces(source, start_s=a.start_s, duration_s=a.dur_s)
            t = time.time()
            starts = []
            df = scan(pieces, label, model, scaler, cfg, resample=(a.site == "amadeus"),
                      device=a.device, max_pieces=a.max_pieces, starts=starts)
            catalogue.write_scan_record(out, label, starts, len(df))   # live time, before the csv
            df.to_csv(out + ".part", index=False)
            os.replace(out + ".part", out)     # a file only appears when its scan is complete
            print(f"{label} {sensor or ''}: {len(df)} events -> {out} [{(time.time() - t) / 60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
