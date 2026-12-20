"""From the scan rows to the catalogue tables of Chapter 5 (see acoustics/transients/catalogue.py for the rules).

Modes
    amadeus     the catalogue of hydrophone 12880, the tables of 12881 to 12885 (windows with a
                score of at least -1), the live time per run and the block table (time and sea
                state of every scanned piece of 8 s)
    directions  the direction of every event of 12880 from the six hydrophones of storey 6
    groups      the click trains of AMADEUS (direction and rhythm, six hydrophones) and the group of
                every event above DE SNR 5 (acoustics/transients/groups.py); needs the tone table --tones
                (data/amadeus_tones.csv.gz; the tone measurement itself is not in this repository)
    pylos       the catalogue of the full Pylos deployment and the table of its shards of 30 min

Usage
    python pipeline/catalogue.py amadeus --scan output/catalogue --out output/events
    python pipeline/catalogue.py directions --out output/events
    python pipeline/catalogue.py groups --out output/events [--tones data/amadeus_tones.csv.gz]
    python pipeline/catalogue.py pylos --scan output/catalogue_pylos --out output/events

Input: the folders of pipeline/scan_catalogue.py (``<scan>/h<sensor>/`` for AMADEUS, one folder of
shards for Pylos), each csv with the json of its live time.
Output in --out (an existing file is not overwritten):
    amadeus_12880.pkl, amadeus_1288{1..5}.pkl, amadeus_runs.csv, amadeus_blocks.pkl,
    amadeus_directions.pkl, amadeus_groups.pkl, amadeus_trains.csv, pylos.pkl, pylos_shards.csv
Memory: the Pylos catalogue of 551 h holds about 19 million rows (about 4 GB); run it on a worker
node rather than on a login node. The AMADEUS steps need about 2 GB.
"""
import argparse
import os
import time

import pandas as pd

from acoustics.transients import catalogue, groups

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

SENSOR = 12880


def _free(path):
    if os.path.exists(path):
        raise FileExistsError(path)
    return path


def amadeus(scan, out):
    t = time.time()
    c = catalogue.merge_folder(os.path.join(scan, f"h{SENSOR}"))
    c.to_pickle(_free(os.path.join(out, f"amadeus_{SENSOR}.pkl")))
    print(f"{SENSOR}: {len(c):,} events in {c.run.nunique()} runs [{time.time() - t:.0f} s]", flush=True)
    for s in catalogue.OTHER_SENSORS:
        folder = os.path.join(scan, f"h{s}")
        if not os.path.isdir(folder):
            print(f"{s}: no scan folder, skipped")
            continue
        b = catalogue.merge_folder(folder, min_score=catalogue.MIN_SCORE_OTHER_SENSORS)
        b.to_pickle(_free(os.path.join(out, f"amadeus_{s}.pkl")))
        print(f"{s}: {len(b):,} events in {b.run.nunique()} runs", flush=True)
    R = catalogue.scan_records(os.path.join(scan, f"h{SENSOR}"))
    R = R[~catalogue.excluded(R.label)]
    R[["label", "windows", "live_time_s"]].to_csv(_free(os.path.join(out, "amadeus_runs.csv")), index=False)
    B = catalogue.blocks(os.path.join(scan, f"h{SENSOR}"))
    B.to_pickle(_free(os.path.join(out, "amadeus_blocks.pkl")))
    print(f"live time {R.live_time_s.sum() / 3600:.2f} h in {len(R)} runs; {len(B)} blocks with a start time "
          f"({B.T_s.sum() / 3600:.2f} h)")


def directions(out):
    c = pd.read_pickle(os.path.join(out, f"amadeus_{SENSOR}.pkl"))
    others = [pd.read_pickle(os.path.join(out, f"amadeus_{s}.pkl")) for s in catalogue.OTHER_SENSORS]
    d = catalogue.six_hydrophone_directions(c, others)
    d.to_pickle(_free(os.path.join(out, "amadeus_directions.pkl")))
    m = d.snr_peak >= 5
    print(f"{len(d):,} events; above DE SNR 5 with a plane-wave fit: {int((m & (d.n_fit >= 3)).sum()):,} of {int(m.sum()):,}")


def event_groups(out, tones):
    c = pd.read_pickle(os.path.join(out, f"amadeus_{SENSOR}.pkl"))
    d = pd.read_pickle(os.path.join(out, "amadeus_directions.pkl"))
    ev, tr = groups.six_hydrophone_trains(c, d)
    t = pd.read_csv(tones, float_precision="round_trip").set_index(["run", "t_event_s"])
    key = pd.MultiIndex.from_arrays([ev.run.astype(str), ev.t_event_s])
    found = key.isin(t.index)
    if not found.all():
        raise ValueError(f"{tones}: no row for {int((~found).sum())} of the {len(ev)} events above DE SNR {groups.SNR_MIN:g}")
    t = t.reindex(key)
    ev["group6"] = groups.labels(ev, tr)
    ev["group"], ev["kind"] = groups.instrument_groups(ev, ev.group6, t)
    ev.to_pickle(_free(os.path.join(out, "amadeus_groups.pkl")))
    tr.to_csv(_free(os.path.join(out, "amadeus_trains.csv")), index=False)
    print(f"{len(tr)} trains; groups of the {len(ev):,} events above DE SNR {groups.SNR_MIN:g}:")
    print(ev.group.value_counts().to_string())


def pylos(scan, out):
    t = time.time()
    c = catalogue.merge_folder(scan, site="pylos")
    c["run"] = c.run.astype("category")
    c.to_pickle(_free(os.path.join(out, "pylos.pkl")))
    S = catalogue.pylos_shards(scan, c)
    S.to_csv(_free(os.path.join(out, "pylos_shards.csv")), index=False)
    print(f"Pylos: {len(c):,} events in {len(S)} shards, {S.T_s.sum() / 3600:.2f} h [{time.time() - t:.0f} s]")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["amadeus", "directions", "groups", "pylos"])
    ap.add_argument("--scan", help="scan folder of pipeline/scan_catalogue.py")
    ap.add_argument("--out", default="output/events")
    ap.add_argument("--tones", default=os.path.join(DATA, "amadeus_tones.csv.gz"), help="tone table (groups mode)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.mode == "amadeus":
        amadeus(a.scan, a.out)
    elif a.mode == "directions":
        directions(a.out)
    elif a.mode == "groups":
        event_groups(a.out, a.tones)
    else:
        pylos(a.scan, a.out)


if __name__ == "__main__":
    main()
