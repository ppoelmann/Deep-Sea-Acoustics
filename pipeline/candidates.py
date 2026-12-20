"""Search for the transients closest to a simulated neutrino pulse (Section 6.1, fig:ch6-kandidaten).

See :mod:`acoustics.neutrino.candidates` for the measures and the events.

Steps
    saturation  per AMADEUS event above DE SNR 5: does the raw recording saturate within +-2 ms
                (reads the extracted runs; about 6 min).
    list        the events to search with their funnel flags, divided over 40 AMADEUS shards (whole
                runs) and 20 Pylos shards (whole WAV files).
    run         one shard: every event through the network (CPU), correlated with the simulated pulses.
                Writes the row of every event and, for the survivors of the funnel, the controls and
                every event with a full-window similarity of at least 0.8, the recording and the
                residual within +-1 ms.
    join        all shards in one table, with the distribution of the measures per group.

Usage
    python pipeline/candidates.py saturation --events output/events --out output/candidates
    python pipeline/candidates.py list --events output/events --efficiency output/efficiency --out output/candidates
    python pipeline/candidates.py run --shard 0 --out output/candidates          (60 shards)
    python pipeline/candidates.py join --out output/candidates

Input: amadeus_groups.pkl and pylos.pkl of ``pipeline/catalogue.py``; ``<efficiency>/{amadeus,pylos}_neutrino``
of ``pipeline/efficiency.py`` (neutrino cluster); the extracted runs, the Pylos recordings, the JASPER
pulses and the network.
Output in <out>: saturation.pkl, list.csv, shard_NNN.csv, shard_NNN.npz (keys ``x|<key>`` recording and
``r|<key>`` residual), candidates.csv. An existing file is not overwritten.
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd

from acoustics import data
from acoustics.transients import catalogue, separation as de
from acoustics.neutrino import candidates

FS = de.FS
TEXT = {"run": str, "key": str}


def _free(path):
    if os.path.exists(path):
        raise FileExistsError(path)
    return path


def saturation(events, out):
    path = _free(os.path.join(out, "saturation.pkl"))
    g = pd.read_pickle(os.path.join(events, "amadeus_groups.pkl")).reset_index(drop=True)
    flag, raw_max = candidates.saturation(g, log=lambda *s: print(*s, flush=True))
    pd.DataFrame(dict(run=g.run, t_event_s=g.t_event_s, saturated=flag, raw_max=raw_max)).to_pickle(path)
    print(f"flag for {int(np.isfinite(flag).sum())} of {len(g)} events, saturated {int(np.nansum(flag))} -> {path}")


def make_list(events, efficiency, out):
    path = _free(os.path.join(out, "list.csv"))
    g = pd.read_pickle(os.path.join(events, "amadeus_groups.pkl")).reset_index(drop=True)
    s = pd.read_pickle(os.path.join(out, "saturation.pkl"))
    assert (s.run.to_numpy() == g.run.to_numpy()).all() and np.allclose(s.t_event_s, g.t_event_s)
    am = candidates.amadeus_list(g, s.saturated.to_numpy(), catalogue.neutrino_cluster(os.path.join(efficiency, "amadeus_neutrino")))
    am["shard"] = candidates.assign_shards(am, candidates.N_SHARDS["amadeus"])
    cat, _ = catalogue.load(events, "pylos")
    py = candidates.pylos_list(cat, catalogue.neutrino_cluster(os.path.join(efficiency, "pylos_neutrino")))
    py["shard"] = candidates.assign_shards(py, candidates.N_SHARDS["pylos"], offset=candidates.N_SHARDS["amadeus"])
    table = pd.concat([am, py], ignore_index=True)
    table.to_csv(path, index=False)
    print(table.groupby(["site", "kind"]).size().to_string())
    print(f"AMADEUS funnel 30 deg: {int(am.funnel30.sum())}, 10 deg: {int(am.funnel10.sum())} -> {path}")


def run_shard(events, tag, out, checkpoint, max_events=None):
    """Search the events of the table ``events`` (rows of list.csv); writes <out>/<tag>.csv and .npz."""
    csv, npz = _free(os.path.join(out, tag + ".csv")), _free(os.path.join(out, tag + ".npz"))
    bank = candidates.templates()
    network = de.load(checkpoint)
    rows, snippets, t0 = [], {}, time.time()

    def do(ev, clip, i_event):
        m = candidates.measure(clip, i_event, network, bank)
        if m is None:
            return
        sim, x, r = m
        rows.append({**ev.to_dict(), **sim})
        if ev.kind != "cluster" or ev.funnel30 or sim["full"] >= 0.8:
            snippets[f"x|{ev.key}"] = x.astype(np.float32)
            snippets[f"r|{ev.key}"] = r.astype(np.float32)
        if len(rows) % 25 == 0:
            print(f"{len(rows)} events, {time.time() - t0:.0f} s", flush=True)

    n = int(round(catalogue.WINDOW_S * FS))
    for run, x in events.groupby("run", sort=False):
        x = x.sort_values("t_event_s")
        if max_events is not None and len(rows) >= max_events:
            break
        if x.site.iloc[0] == "pylos":
            import soundfile as sf
            path = os.path.join(data.PYLOS_WAV_DIR, f"{run}.wav")
            for _, ev in x.iterrows():
                i0 = int(round((ev.t_event_s - 1.0) * FS))
                if i0 < 0:
                    continue
                raw, sr = sf.read(path, start=i0, frames=int(2 * FS))
                assert sr == FS
                if raw.ndim > 1:
                    raw = raw[:, 0]
                if len(raw) < int(2 * FS):
                    continue
                do(ev, data.wav_to_pa(raw), int(1.0 * FS))
            continue
        times, k = x.t_event_s.to_numpy(), 0
        for t_piece, piece in data.amadeus_pieces(data.load_run(str(run))):       # every piece of 8 s is read once
            if k >= len(times):
                break
            sel = []
            while k < len(times) and times[k] < t_piece + data.CONTEXT_S:
                if times[k] >= t_piece:
                    sel.append(k)
                k += 1
            if not sel:
                continue
            rec = data.to_model_rate(piece)
            for kk in sel:
                ev = x.iloc[kk]
                i = int(round((ev.t_event_s - t_piece) * FS))
                lo = int(np.clip(i - n // 2, 0, max(0, len(rec) - n)))
                if lo + n > len(rec):
                    continue
                seg = rec[lo:lo + n]
                do(ev, seg - np.mean(seg), i - lo)
    np.savez(npz, **snippets)
    pd.DataFrame(rows).to_csv(csv, index=False)
    print(f"done: {len(rows)} events in {time.time() - t0:.0f} s -> {csv}", flush=True)


def join(out):
    path = _free(os.path.join(out, "candidates.csv"))
    R = pd.concat([pd.read_csv(f, dtype=TEXT) for f in sorted(glob.glob(os.path.join(out, "shard_*.csv")))], ignore_index=True)
    R.to_csv(path, index=False)
    control = R[R.kind.str.startswith("control")]
    groups = {"AMADEUS cluster (all)": R[(R.site == "amadeus") & (R.kind == "cluster")],
              "AMADEUS funnel 30 deg": R[(R.funnel30 == True) & (R.site == "amadeus")],      # noqa: E712 (NaN for the controls)
              "AMADEUS funnel 10 deg": R[(R.funnel10 == True) & (R.site == "amadeus")],      # noqa: E712
              "control slow trains": R[R.kind == "control_slow"], "control fast trains": R[R.kind == "control_fast"],
              "Pylos funnel": R[R.site == "pylos"]}
    print(f"events: {len(R)}")
    print(f"{'group':26s} {'n':>5s} | core, full_plus, full: median / 90 % / max")
    for k, g in groups.items():
        f = lambda c: f"{g[c].median():.2f} / {g[c].quantile(.9):.2f} / {g[c].max():.2f}"
        print(f"{k:26s} {len(g):5d} | {f('core')} | {f('full_plus')} | {f('full')}")
    for c in ("full_plus", "full"):
        q99 = control[c].quantile(0.99)
        print(f"99 % quantile of the click-train controls on {c}: {q99:.3f}, largest {control[c].max():.3f}; above the quantile: "
              + ", ".join(f"{k} {int((g[c] > q99).sum())}" for k, g in groups.items() if not k.startswith("control")))
    print("->", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["saturation", "list", "run", "join"])
    ap.add_argument("--events", default="output/events", help="output folder of pipeline/catalogue.py")
    ap.add_argument("--efficiency", default="output/efficiency", help="output folder of pipeline/efficiency.py")
    ap.add_argument("--out", default="output/candidates")
    ap.add_argument("--shard", type=int)
    ap.add_argument("--checkpoint", default=de.DEFAULT_CHECKPOINT)
    ap.add_argument("--max-events", type=int, default=None, help="run: stop after the run in which this many events are reached (test)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.step == "saturation":
        saturation(a.events, a.out)
    elif a.step == "list":
        make_list(a.events, a.efficiency, a.out)
    elif a.step == "run":
        L = pd.read_csv(os.path.join(a.out, "list.csv"), dtype=TEXT)
        run_shard(L[L.shard == a.shard], f"shard_{a.shard:03d}", a.out, a.checkpoint, a.max_events)
    else:
        join(a.out)


if __name__ == "__main__":
    main()
