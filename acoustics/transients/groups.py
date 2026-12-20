"""Click trains and the groups of the AMADEUS catalogue (Section 5.4, Table 5.1).

Tracks
    Events of hydrophone 12880 with a DE SNR of at least 5 that are found on at least two of the
    other five hydrophones of storey 6 carry arrival-time differences (acoustics.transients.catalogue). Within
    a run, in time order, an event joins the open track whose last event agrees within 2 samples
    (14.5 us) on every difference that both have (at least two in common) and lies less than 3 s
    back; the closest such track (mean difference) wins; otherwise the event opens a track. The
    comparison is with the last event of the track, so a source may move.

Click trains
    Inside a track of at least 8 events, events are chained while the interval lies between 5 ms
    and 1.5 s and differs less than 35 % from the previous interval; a train has at least 8 clicks
    (:func:`chains`). Fast train: median interval below 0.3 s; slow train: interval of at least
    0.3 s and median centroid frequency below 15 kHz.

Groups (one per event above a DE SNR of 5)
    ping            peak frequency within 0.7 kHz of a frequency of the positioning system and at
                    least 20 cycles (-10 dB duration times centroid frequency)
    fast train, slow train
    no direction    fewer than two partners
    track >= 8, track 2-7, alone   by the size of the track of the event
    Two corrections give the groups of the thesis (:func:`instrument_groups`): events in a tone of
    the length of a ping (1.9 to 2.3 ms above half of the envelope maximum in the raw recording)
    are pings as well (saturated pings), events in a longer tone with its strongest component below
    20 kHz form "tone 12 kHz"; and events with a peak frequency of 26.7 to 27.4 kHz from below
    (elevation below -45 degrees) are the 27 kHz pinger. The three kinds together form the group
    "instrument". The tone measurement (toon_catalogus_2026-12-06.py of the research repository,
    on the raw recordings) is not a step of this repository; its table is an input.

Pylos
    One hydrophone, no direction: trains from rhythm alone on all events above a DE SNR of 5 of a
    recording shard, with the same chain rule (:func:`rhythm_trains`).
"""
import numpy as np
import pandas as pd

from acoustics.transients import catalogue

SNR_MIN = 5.0
TRACK_TOL_S = 14.5e-6           # 2 samples at 144 kHz
TRACK_GAP_S = 3.0
ICI_MIN, ICI_MAX, JUMP, N_MIN = 0.005, 1.5, 0.35, 8
FAST_ICI_S = 0.3
SLOW_MAX_HZ = 15e3
PING_HZ = np.array([56889., 44522., 46545., 53895., 60235., 51200., 48762., 47000., 50000.])
PING_TOL_HZ, PING_MIN_CYCLES = 700.0, 20.0
ORDER = ["ping", "fast train", "slow train", "track >= 8", "track 2-7", "alone", "no direction"]


def tracks(t, D, tol=TRACK_TOL_S, gap=TRACK_GAP_S):
    """Track number per event of one run (time-ordered times t, delays D: n x 5, NaN = not found)."""
    nr = np.empty(len(t), int)
    open_ = []
    nxt = 0
    F = np.isfinite(D)
    for k in range(len(t)):
        open_ = [o for o in open_ if t[k] - o[0] <= gap]
        best, bd = None, None
        for o in open_:
            g = F[k] & np.isfinite(o[1])
            if g.sum() < 2:
                continue
            d = np.abs(D[k][g] - o[1][g])
            if d.max() <= tol and (bd is None or d.mean() < bd):
                best, bd = o, d.mean()
        if best is None:
            best = [t[k], D[k].copy(), nxt]
            open_.append(best)
            nxt += 1
        else:
            best[0] = t[k]
            best[1] = np.where(F[k], D[k], best[1])
        nr[k] = best[2]
    return nr


def chains(t):
    """Chains on rhythm in time-ordered times t: list of index arrays with at least N_MIN clicks."""
    out, cur = [], [0]
    for k in range(1, len(t)):
        d = t[k] - t[cur[-1]]
        if ICI_MIN < d < ICI_MAX and (len(cur) < 2 or abs(d - (t[cur[-1]] - t[cur[-2]])) < JUMP * (t[cur[-1]] - t[cur[-2]])):
            cur.append(k)
        else:
            if len(cur) >= N_MIN:
                out.append(np.array(cur))
            cur = [k]
    if len(cur) >= N_MIN:
        out.append(np.array(cur))
    return out


def _events(cat, directions):
    """The events above SNR_MIN with their delays, partner count and elevation (index = row in cat)."""
    cat = cat.reset_index(drop=True)
    DT = directions[[f"dt_{s}" for s in catalogue.OTHER_SENSORS]].to_numpy()
    s = cat[cat.snr_peak >= SNR_MIN].copy()
    s["npart"] = np.isfinite(DT[s.index]).sum(1)
    s["elev6"] = catalogue.vertical_elevation(directions.iloc[s.index])
    s["cyc10"] = s.dur_10db * s.f_centroid
    return s, DT


def six_hydrophone_trains(cat, directions):
    """Tracks and click trains of the AMADEUS catalogue. Returns (events, trains): ``events`` holds the
    events above SNR_MIN (index = row in ``cat``) with npart, elev6, cyc10, track (number, -1 without
    one), n_track (size of its track, NaN without one) and train (number, -1 outside a train);
    ``trains`` one row per train (run, t0, duration, n clicks, median interval and its cv, median
    centroid and peak frequency, -10 dB duration, Q, DE SNR, elevation, horizontal delay, track size)."""
    s, DT = _events(cat, directions)
    s["track"], s["n_track"], s["train"] = -1, np.nan, -1
    r = s[s.npart >= 2].sort_values(["run", "t_event_s"])
    rows, base = [], 0
    for run, g in r.groupby("run", sort=False):
        t = g.t_event_s.to_numpy()
        sp = tracks(t, DT[g.index])
        size = pd.Series(sp).map(pd.Series(sp).value_counts()).to_numpy()
        s.loc[g.index, "track"] = sp + base
        s.loc[g.index, "n_track"] = size
        base += sp.max() + 1
        for j in np.unique(sp):
            ix = np.flatnonzero(sp == j)
            if len(ix) < N_MIN:
                continue
            tt = t[ix]
            for kk in chains(tt):
                m = ix[kk]
                ici = np.diff(tt[kk])
                q = s.loc[g.index[m]]
                el = q.elev6[q.elev6.abs() < 89.99]
                rows.append(dict(train=len(rows), run=run, t0=tt[kk][0], dur_s=tt[kk][-1] - tt[kk][0], n=len(m),
                                 ici=np.median(ici), ici_cv=ici.std() / np.median(ici), f_centroid=q.f_centroid.median(),
                                 f_peak=q.f_peak.median(), dur_10db=q.dur_10db.median(), q=q.q.median(), snr=q.snr_peak.median(),
                                 elev=el.median(), th_us=1e6 * np.nanmedian(DT[g.index[m], 1]), n_track=len(ix)))
                s.loc[g.index[m], "train"] = rows[-1]["train"]
    return s, pd.DataFrame(rows)


def labels(events, trains):
    """Group per event (ORDER) from :func:`six_hydrophone_trains`."""
    tr = trains.set_index("train")
    ici = events.train.map(tr.ici).to_numpy(dtype=float)
    fc = events.train.map(tr.f_centroid).to_numpy(dtype=float)
    n = events.n_track.to_numpy(dtype=float)
    ping = (np.abs(events.f_peak.to_numpy()[:, None] - PING_HZ[None, :]).min(1) < PING_TOL_HZ) & (events.cyc10 >= PING_MIN_CYCLES).to_numpy()
    return np.select([ping, ici < FAST_ICI_S, (ici >= FAST_ICI_S) & (fc < SLOW_MAX_HZ), np.isnan(n), n >= 8, n >= 2],
                     ["ping", "fast train", "slow train", "no direction", "track >= 8", "track 2-7"], default="alone")


def instrument_groups(events, group, tones):
    """The groups of the thesis: ``group`` of :func:`labels` with the tone and pinger corrections. ``tones``
    holds, row-aligned with ``events``, L_ms (length of the tone above half of its envelope maximum, NaN when
    not measured) and f_dom_khz (its strongest component). Returns (group, kind) with kind 'positioning',
    'tone 12 kHz', 'pinger 27 kHz' for the group 'instrument' and '' otherwise."""
    g = pd.Series(np.asarray(group, dtype=object), index=events.index)
    L = pd.Series(np.asarray(tones.L_ms, float), index=events.index)
    f = pd.Series(np.asarray(tones.f_dom_khz, float), index=events.index)
    g7 = g.copy()
    g7[(g != "ping") & L.between(1.9, 2.3)] = "ping"
    g7[(g != "ping") & (L > 2.3) & (f < 20)] = "tone 12 kHz"
    p27 = events.f_peak.between(26.7e3, 27.4e3) & (events.elev6 < -45) & ~g7.isin(["ping", "tone 12 kHz"])
    kind = pd.Series("", index=events.index, dtype=object)
    kind[g7 == "ping"] = "positioning"
    kind[g7 == "tone 12 kHz"] = "tone 12 kHz"
    kind[p27] = "pinger 27 kHz"
    return np.where(kind != "", "instrument", g7), kind.to_numpy()


def rhythm_trains(cat, snr_min=SNR_MIN):
    """Trains from rhythm alone (Pylos): per run or shard, all events above ``snr_min`` in time order,
    chained with the rule of :func:`chains`. One row per train: run, t0, n, ici (median interval), ici_cv,
    f_peak and dur_e95 (medians) and f_centroid (median over its clicks)."""
    c = cat[cat.snr_peak >= snr_min]
    rows = []
    for run, g in c.sort_values(["run", "t_event_s"]).groupby("run", observed=True):
        t = g.t_event_s.to_numpy()
        for kk in chains(t):
            ici = np.diff(t[kk])
            m = np.median(ici)
            rows.append(dict(train=len(rows), run=run, t0=t[kk[0]], n=len(kk), ici=m, ici_cv=ici.std() / m,
                             f_peak=np.median(g.f_peak.to_numpy()[kk]), dur_e95=np.median(g.dur_e95.to_numpy()[kk]),
                             f_centroid=g.f_centroid.iloc[kk].median()))
    return pd.DataFrame(rows)
