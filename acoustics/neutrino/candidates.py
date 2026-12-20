"""Search of the catalogues for the transients that look most like a neutrino pulse (Section 6.1, fig:ch6-kandidaten).

For every event the band-limited residual of DeepExtractor around its peak is correlated with
simulated far-field neutrino pulses (JASPER, r >= 300 m, less than 2 degrees out of the plane of the
pancake; the pulses of the neutrino cluster). Three measures, all normalised correlations maximised
over the templates and over a shift:

core        +-0.5 ms around the peak, shifts of +-0.2 ms, either sign. Nearly every short bipolar pulse
            scores about 0.9 on it.
full_plus   the whole window of +-1 ms, shifts of +-0.3 ms, the template in the sign as simulated.
            Oscillations before and after the main cycle that the simulated pulse does not have lower it.
full_minus  the same with the template inverted; full = the larger of the two.

Events that are searched
    AMADEUS  every event of the catalogue above a DE SNR of 5 inside the neutrino cluster whose
             recording is not saturated, with the flags of the funnel of Table 6.1 (alone in its
             direction, no burst, frequency band, elevation within 30 and within 10 degrees);
             as a control 300 random events of the slow and 300 of the fast click trains.
    Pylos    the events inside the cluster of Pylos that are alone within 2 s and inside the frequency band.
"""
import json
import os

import numpy as np
import pandas as pd

from acoustics import data
from acoustics.transients import separation as de, injections
from acoustics.neutrino import neutrino

FS = de.FS
HALF_FULL = int(1e-3 * FS)          # +-1 ms
HALF_CORE = int(0.5e-3 * FS)        # +-0.5 ms
LAG_CORE = int(0.2e-3 * FS)
LAG_FULL = int(0.3e-3 * FS)
TEMPLATE_SEEDS = range(12)          # the shards of the neutrino injections of pipeline/efficiency.py
TEMPLATE_MAX_DEG = 2.0
SATURATION_ADC = 3200               # counts; the digitiser saturates near +-3280
SNR_MIN = 5.0
N_CONTROL = 300
BAND_AMADEUS = ((2.6e3, 32.8e3), (3.7e3, 24.9e3))   # (peak frequency, centroid frequency) of the funnel
BAND_PYLOS = ((1.0e3, 18.0e3), (3.7e3, 23.3e3))
N_SHARDS = {"amadeus": 40, "pylos": 20}
COLUMNS = ["site", "kind", "key", "run", "t_event_s", "snr_peak", "f_peak", "f_centroid", "q", "cyc10", "elev6", "group",
           "alone", "burst_free", "band", "w30", "w10", "funnel30", "funnel10"]


# --- saturation of the recording ---------------------------------------------------------------

def saturation(events, sensor=data.REFERENCE_SENSOR, log=print):
    """(flag, largest |ADC count|) per event: flag 1 when the raw recording of ``sensor`` reaches
    SATURATION_ADC within +-2 ms of the event time, 0 when it does not, NaN when the recording of the
    run is not on disk or the event time lies in no data block."""
    flag, raw_max = np.full(len(events), np.nan), np.full(len(events), np.nan)
    pos = pd.Series(np.arange(len(events)), index=events.index)
    for k, (run, g) in enumerate(events.groupby("run", sort=True)):
        p = data.run_dir(run)
        try:
            W = np.load(os.path.join(p, "waveforms.npy"), mmap_mode="r")
            bl = np.load(os.path.join(p, "blocks.npy"))
            sensors = list(np.load(os.path.join(p, "sensors.npy")))
            fs = json.load(open(os.path.join(p, "metadata.json")))["fs"]
        except (FileNotFoundError, ValueError, NotADirectoryError):
            continue
        si = sensors.index(sensor)
        h, h3 = int(2e-3 * fs), int(3e-3 * fs)
        start, length = bl[:, 0], bl[:, 1] / fs
        for idx, t in zip(g.index, g.t_event_s.to_numpy()):
            i = np.where((start <= t) & (t < start + length))[0]
            if len(i) != 1:
                continue
            i = i[0]
            j = int(round((t - start[i]) * fs))
            a0, a1 = max(j - h3, 0), min(j + h3, int(bl[i, 1]))
            raw = np.asarray(W[si, i, a0:a1], dtype=np.float64)
            jj = j - a0
            raw_max[pos[idx]] = np.abs(raw[max(jj - h, 0):jj + h]).max()
            flag[pos[idx]] = float(raw_max[pos[idx]] >= SATURATION_ADC)
        if k % 500 == 0:
            log(f"  saturation: run {k}")
    return flag, raw_max


# --- the lists of events -------------------------------------------------------------------------

def _has_partner(a, per_run, i):
    """Another event of the run within 3 s at the same peak frequency (10 %) and elevation (3 degrees)."""
    ts, fp, el, idx = per_run[a.run[i]]
    t, f, e = a.t_event_s[i], a.f_peak[i], a.elev6[i]
    i0, i1 = np.searchsorted(ts, [t - 3, t + 3])
    k = np.arange(i0, i1)
    k = k[idx[k] != i]
    return bool(np.any((np.abs(fp[k] - f) <= 0.1 * f) & np.isfinite(el[k]) & (np.abs(el[k] - e) <= 3)))


def amadeus_list(groups, saturated, cluster, seed=0):
    """The AMADEUS events to search, from the group table of ``pipeline/catalogue.py groups`` (all events
    above DE SNR 5 with elev6, cyc10 and group), the saturation flag per row and the neutrino cluster."""
    a = groups.reset_index(drop=True)
    ok = (a.snr_peak.to_numpy() >= SNR_MIN) & (np.asarray(saturated) == 0)
    per_run = {r: (x.t_event_s.to_numpy(), x.f_peak.to_numpy(), x.elev6.to_numpy(), x.index.to_numpy())
               for r, x in a.sort_values("t_event_s").groupby("run")}
    d = a[cluster.contains(a.q, a.cyc10) & ok].copy()
    d["kind"] = "cluster"
    d["alone"] = (d.group == "alone").to_numpy()
    d["burst_free"] = False
    ii = d.index[d.alone]
    d.loc[ii, "burst_free"] = [not _has_partner(a, per_run, i) for i in ii]
    (p_lo, p_hi), (c_lo, c_hi) = BAND_AMADEUS
    d["band"] = (d.f_peak.between(p_lo, p_hi) & d.f_centroid.between(c_lo, c_hi)).to_numpy()
    d["w30"] = (np.isfinite(d.elev6) & (d.elev6.abs() <= 30)).to_numpy()
    d["w10"] = (np.isfinite(d.elev6) & (d.elev6.abs() <= 10)).to_numpy()
    d["funnel30"] = d.alone & d.burst_free & d.band & d.w30
    d["funnel10"] = d.funnel30 & d.w10
    rng = np.random.default_rng(seed)
    control = []
    for label, kind in (("slow train", "control_slow"), ("fast train", "control_fast")):
        k = np.flatnonzero(ok & (a.group == label).to_numpy())
        k = rng.choice(k, size=min(N_CONTROL, len(k)), replace=False)
        c = a.loc[k].copy()
        c["kind"] = kind
        control.append(c)
    am = pd.concat([d] + control)           # the controls have no funnel flags (NaN)
    am["site"] = "amadeus"
    am["key"] = am.run.astype(str) + "_" + am.t_event_s.map(lambda x: f"{x:.6f}")
    return am.drop_duplicates("key")[COLUMNS]


def pylos_list(cat, cluster):
    """The Pylos events to search, from the Pylos catalogue of ``pipeline/catalogue.py pylos``."""
    c = cat[cat.snr_peak >= SNR_MIN].reset_index(drop=True)
    c["wav"] = [str(r).rsplit("_s", 1)[0] for r in c.run]
    c = c.sort_values(["wav", "t_event_s"])
    alone = np.zeros(len(c), bool)
    for _, x in c.groupby("wav", sort=False):
        t = x.t_event_s.to_numpy()
        alone[c.index.get_indexer(x.index)] = (np.r_[np.inf, np.diff(t)] > 2) & (np.r_[np.diff(t), np.inf] > 2)
    c["alone_2s"] = alone
    c = c.sort_index()
    (p_lo, p_hi), (c_lo, c_hi) = BAND_PYLOS
    m = (cluster.contains(c.q, c.dur_10db * c.f_centroid) & c.alone_2s.to_numpy()
         & (c.f_peak.between(p_lo, p_hi) & c.f_centroid.between(c_lo, c_hi)).to_numpy())
    py = c[m].copy()
    py["site"], py["kind"] = "pylos", "pylos_funnel"
    py["run"] = py.wav.astype(str)
    py["key"] = py.run + "_" + py.t_event_s.map(lambda x: f"{x:.4f}")
    py["cyc10"] = py.dur_10db * py.f_centroid
    for k in ("elev6", "group"):
        py[k] = np.nan
    for k in ("alone", "burst_free", "band", "funnel30"):
        py[k] = True
    for k in ("w30", "w10", "funnel10"):
        py[k] = False
    return py[COLUMNS]


def assign_shards(table, n, offset=0):
    """Whole runs (or WAV files) per shard, the fullest runs first, each into the emptiest shard."""
    filled, shard = np.zeros(n), {}
    for run, count in table.run.value_counts().items():
        j = int(np.argmin(filled))
        shard[run] = j
        filled[j] += count
    return table.run.map(shard) + offset


# --- templates and similarity ----------------------------------------------------------------------

def templates(jasper_dir=None):
    """(names, core templates, full templates): the far-field pulses of the neutrino injections,
    band-limited, cut to +-0.5 ms and +-1 ms around their peak and normalised."""
    pulses = {}
    for seed in TEMPLATE_SEEDS:
        for name, w in injections.sample_jasper(jasper_dir or data.JASPER_DIR, per_energy=10, energy_step=2, seed=seed).items():
            r, z = injections.r_z_from_name(name)
            if r >= neutrino.FAR_FIELD_R and np.degrees(np.arctan2(abs(z), r)) < TEMPLATE_MAX_DEG:
                pulses[name] = w
    names, core, full = list(pulses), [], []
    for name in names:
        wb = de.band_limit(np.r_[np.zeros(2000), pulses[name], np.zeros(2000)], FS)
        ip = int(np.argmax(np.abs(wb)))
        c, v = wb[ip - HALF_CORE:ip + HALF_CORE], wb[ip - HALF_FULL:ip + HALF_FULL]
        core.append(c / np.linalg.norm(c))
        full.append(v / np.linalg.norm(v))
    return names, np.array(core), np.array(full)


def similarity(rb, ip, names, core, full):
    """The measures of the module docstring for the band-limited residual ``rb`` with its peak at sample ``ip``."""
    view = np.lib.stride_tricks.sliding_window_view
    W = view(rb[ip - HALF_CORE - LAG_CORE:ip + HALF_CORE + LAG_CORE], 2 * HALF_CORE)
    C = (W @ core.T) / (np.linalg.norm(W, axis=1)[:, None] + 1e-30)
    j = np.unravel_index(np.argmax(np.abs(C)), C.shape)
    out = dict(core=float(abs(C[j])), core_template=names[j[1]])
    W = view(rb[ip - HALF_FULL - LAG_FULL:ip + HALF_FULL + LAG_FULL], 2 * HALF_FULL)
    C = (W @ full.T) / (np.linalg.norm(W, axis=1)[:, None] + 1e-30)
    jp, jm = np.unravel_index(np.argmax(C), C.shape), np.unravel_index(np.argmin(C), C.shape)
    out.update(full_plus=float(C[jp]), full_plus_template=names[jp[1]], full_plus_lag=int(jp[0] - LAG_FULL),
               full_minus=float(-C[jm]), full_minus_template=names[jm[1]], full_minus_lag=int(jm[0] - LAG_FULL))
    out["full"] = max(out["full_plus"], out["full_minus"])
    return out


def measure(clip, i_event, network, bank):
    """(similarity dict, recording, residual) of the event at sample ``i_event`` of a clip in Pa; recording and
    residual band-limited, +-1 ms around the peak of the residual. None when the peak is too close to an edge."""
    _, res, _ = de.separate(clip, *network, fs=FS)
    rb, xb = de.band_limit(res, FS), de.band_limit(clip, FS)
    w = int(0.5e-3 * FS)
    ip = max(0, i_event - w) + int(np.argmax(np.abs(rb[max(0, i_event - w):i_event + w])))
    if ip - HALF_FULL - LAG_FULL < 0 or ip + HALF_FULL + LAG_FULL > len(rb):
        return None
    return similarity(rb, ip, *bank), xb[ip - HALF_FULL:ip + HALF_FULL], rb[ip - HALF_FULL:ip + HALF_FULL]
