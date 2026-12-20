"""Efficiency of the transient search: which share of injected signals is found (Section 5.2).

Signals are added to segments of 2 s of recorded noise at a known peak SNR and passed through
the same chain as the catalogue (DeepExtractor, DE SNR trace, hysteresis). An injection counts as
found when an event peaks within 5 ms of the pulse peak; the strongest of those events is
described as in the catalogue. Every row is written, found or not, so that thresholds and time
windows can be chosen afterwards.

Signal sets
    neutrino   JASPER pulses: every second energy, ten distances per energy, a random z
               for each (about 126 pulses per shard), every pulse once at each of 16 peak SNRs.
    bursts     20 noise bursts per shard, each twice at each of the 16 peak SNRs.

The thesis used 12 shards for the neutrino pulses and 16 for the bursts at each site; the
network is that of AMADEUS at both sites.

Usage
    python pipeline/efficiency.py amadeus neutrino --shard 0 --out output/efficiency
    python pipeline/efficiency.py pylos bursts --shard 3 --out output/efficiency

Output: <out>/<site>_<signal>/eff_<shard>.csv; an existing file is not overwritten.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from acoustics import data
from acoustics.transients import separation as de, events, injections

TOLERANCE_S = 5e-3
SETS = {
    "neutrino": dict(trials=1),
    "bursts": dict(trials=2, n_bursts=20),
}


def signals(kind, shard, rng):
    """{name: waveform} and {name: clean shape} of one shard."""
    if kind == "neutrino":
        return injections.sample_jasper(data.JASPER_DIR, per_energy=10, energy_step=2, seed=shard), {}
    bursts = injections.sample_bursts(SETS["bursts"]["n_bursts"], rng)
    return {k: v["g"] for k, v in bursts.items()}, bursts


def measure(x, i_true, model, scaler, cfg, device="cpu"):
    """Found flag, number of events and the descriptors of the strongest event near i_true."""
    bg, res, _ = de.separate(x, model, scaler, cfg, fs=de.FS, device=device)
    snr, env, _, r_band, b_band = de.snr_trace(bg, res, fs=de.FS)
    found = events.hysteresis_events(env, de.FS)
    near = [e for e in found if abs(e[2] - i_true) <= TOLERANCE_S * de.FS]
    row = dict(found=bool(near), n_events=len(found), bg_rms=float(np.sqrt(np.mean(b_band ** 2))))
    if not near:
        return row
    i0, i1, ip = max(near, key=lambda e: snr[e[2]])
    d = events.describe(r_band, de.FS, i0, i1, events.hilbert_envelope(r_band), band_hz=de.BAND)
    d["cyc_sigma"] = float(events.n_cycles(d["sigma_c"], d["f_centroid"]))
    d["cyc_e95"] = float(events.n_cycles(d["dur_e95"], d["f_centroid"]))
    row.update(snr_meas=float(snr[ip]), dt_ms=1e3 * (ip - i_true) / de.FS, **d)
    return row


def run_shard(site, kind, shard, model, scaler, cfg, device="cpu", max_rows=None, log=print):
    rng = np.random.default_rng(1000 + shard)
    segs, rows = data.noise_segments(site)
    pulses, meta = signals(kind, shard, rng)
    trials = SETS[kind]["trials"]
    log(f"{site} {kind} shard {shard}: {len(pulses)} signals x {len(injections.PEAK_SNR_GRID)} strengths x {trials}")
    out, t0 = [], time.time()
    for name, g in pulses.items():
        for peak_snr in injections.PEAK_SNR_GRID:
            for _ in range(trials):
                if max_rows is not None and len(out) >= max_rows:
                    return pd.DataFrame(out)
                j = int(rows[rng.integers(0, len(rows))])
                x, i_true, scale = injections.inject_peak_snr(np.asarray(segs[j], float), g, peak_snr, rng)
                if x is None:
                    continue
                m = meta.get(name, {})
                row = dict(template=name, snr_inj=float(peak_snr), seg=j, scale=scale,
                           q_inj=m.get("q_inj", np.nan), cyc_inj=m.get("cyc_inj", np.nan),
                           f0_inj=m.get("f0", np.nan), T_inj=m.get("T", np.nan), B_inj=m.get("B", np.nan))
                row.update(measure(x, i_true, model, scaler, cfg, device))
                out.append(row)
        log(f"  {name}: {len(out)} rows, {time.time() - t0:.0f} s")
    return pd.DataFrame(out)


COLUMNS = ["template", "snr_inj", "seg", "scale", "q_inj", "cyc_inj", "f0_inj", "T_inj", "B_inj", "found",
           "n_events", "snr_meas", "dt_ms", "sigma_c", "dur_e95", "span_s", "f_centroid", "f_peak", "bw_3db",
           "bw_10db", "bw_rms", "q", "cyc_sigma", "cyc_e95", "dur_10db", "cyc_10db", "bg_rms"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("site", choices=["amadeus", "pylos"])
    ap.add_argument("signal", choices=list(SETS))
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--checkpoint", default=de.DEFAULT_CHECKPOINT)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rows", type=int, default=None, help="stop after this many rows (for a test)")
    a = ap.parse_args()

    folder = os.path.join(a.out, f"{a.site}_{a.signal}")
    path = os.path.join(folder, f"eff_{a.shard:04d}.csv")
    if os.path.exists(path):
        print(f"{path} exists, nothing done")
        return
    os.makedirs(folder, exist_ok=True)
    model, scaler, cfg = de.load(a.checkpoint, device=a.device)
    t0 = time.time()
    df = run_shard(a.site, a.signal, a.shard, model, scaler, cfg, a.device, a.max_rows,
                   log=lambda *t: print(*t, flush=True))
    df = df.reindex(columns=COLUMNS)
    df.to_csv(path + ".part", index=False)
    os.replace(path + ".part", path)
    print(f"{len(df)} injections -> {path} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
