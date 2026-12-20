"""Cross-correlation between hydrophones per data block, within and between storeys (Section 4.4).

For every data block of a run (a stretch of at least 3 s without a gap of more than 0.12 s):

1. the rms (in ADC counts) and the kurtosis of the band-passed pressure (1.5-9 kHz) of one
   hydrophone of storey 6;
2. the whitened cross-correlation (the coherence transformed to the lag domain, band 1.5-9 kHz)
   of the vertical baselines that are present, with its three strongest peaks within the travel
   time over the baseline:
       st6        12880 / 12881    0.857 m
       st2        15930 / 15931    0.851 m
       st2_st3    15931 / 12541    15 m      (storeys 2 and 3)
       st2_st6    15931 / 12881    125 m     (storeys 2 and 6)
       st22       13200 / 13201    0.862 m   (inverted storey of Line 12)
       st22_st23  13201 / 15981    15 m      (Line 12)
   A missing hydrophone is replaced by another one at the same height of the same storey;
3. the direction of the strongest source in the frame of storeys 6, 2 and 22: the steered
   response of all 15 pairs of a storey (mean pair correlation at the delays of a plane wave),
   on a grid of 2 deg refined to 0.25 deg, and a search of the azimuth within 4 deg of the
   elevation given by the best vertical baseline;
4. the correlation between storey 6 (IL07) and storey 22 (Line 12), 258 m apart;
5. the positioning pings: for every pinger frequency whose envelope (2 ms mean) exceeds 50 times
   its median, the direction of arrival at storeys 6 and 2 from the envelope delays.

Conventions: lag > 0 means that the second hydrophone of a pair receives later. For a vertical
pair (lower, upper) the elevation is -asin(lag / travel time), positive for sound from above.
Directions are unit vectors towards the source in the frame of the storey (azimuth from +x
towards +y, elevation positive upwards). No clean mask is applied: every block is analysed.
"""
import numpy as np
from scipy import signal, stats

from acoustics import data

SOUND_SPEED = 1541.2
BAND = (1500.0, 9000.0)
BLOCK_GAP_S = 0.12              # a new block starts after a gap of more than this
MIN_BLOCK_S = 3.0
# Pinger frequencies of the ANTARES positioning system (aTools.Frequencies of the AMADEUS software).
PING_FREQUENCIES = [56889.0, 44522.0, 46545.0, 53895.0, 60235.0, 51200.0, 48762.0, 47000.0, 50000.0]
BASELINES = [("st6", 12880, 12881, 0.857), ("st2", 15930, 15931, 0.851), ("st2_st3", 15931, 12541, 15.0),
             ("st2_st6", 15931, 12881, 125.0), ("st22", 13200, 13201, 0.862), ("st22_st23", 13201, 15981, 15.0)]
# Replacements at the same height of the same storey, in order of preference.
ALTERNATIVES = {12541: [12543, 12545], 15981: [15983, 15985, 15980, 15982], 12881: [12883, 12885],
                15931: [15933, 15935], 13201: [13203, 13205]}
# Order in which the vertical baselines give the elevation of the constrained search.
ELEVATION_ORDER = ("st2_st3", "st22_st23", "st6", "st2", "st22")
STOREY_FRAMES = ((1288, 12880), (1593, 15930), (1320, 13200))   # (LCM, first sensor)


def positions(lcm):
    return np.array(data.HYDROPHONE_POSITIONS[lcm], dtype=float)


def xcorr(x, y, N, fs, band=BAND):
    """Whitened cross-correlation of x and y (Hann segments of N samples, 50 % overlap).

    Returns (lags in s, correlation, number of segments); (None, None, 0) with fewer than 4 segments.
    """
    f = np.fft.rfftfreq(N, 1 / fs)
    inband = (f >= band[0]) & (f <= band[1])
    w = np.hanning(N)
    n = (len(x) - N) // (N // 2) + 1
    if n < 4:
        return None, None, 0
    S = np.zeros(len(f), complex)
    Sx = np.zeros(len(f))
    Sy = np.zeros(len(f))
    for i in range(n):
        X = np.fft.rfft(w * x[i * N // 2:i * N // 2 + N])
        Y = np.fft.rfft(w * y[i * N // 2:i * N // 2 + N])
        S += np.conj(X) * Y
        Sx += abs(X) ** 2
        Sy += abs(Y) ** 2
    c = np.fft.fftshift(np.fft.irfft(np.where(inband, S / np.sqrt(Sx * Sy + 1e-30), 0), N)) * N / inband.sum() / 2
    return (np.arange(N) - N // 2) / fs, c, n


def peaks(lags, c, tmax, k=3, sep=None):
    """The k strongest |c| within |lag| <= tmax and at least ``sep`` apart, as [value, lag in ms];
    the lag is refined with a parabola through three points."""
    sep = sep or max(1.5e-4, 0.02 * tmax)
    a = np.abs(c) * (np.abs(lags) <= tmax)
    out = []
    for _ in range(k):
        i = int(np.argmax(a))
        if a[i] <= 0 or i < 1 or i > len(c) - 2:
            break
        y0, y1, y2 = abs(c[i - 1]), abs(c[i]), abs(c[i + 1])
        den = y0 - 2 * y1 + y2
        d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        out.append([float(c[i]), float((lags[i] + d * (lags[1] - lags[0])) * 1e3)])
        a[np.abs(lags - lags[i]) < sep] = 0
    return out


def _unit(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


def steered_response(X, hyd, fs, el0=None):
    """Direction (azimuth, elevation in the storey frame) that maximises the mean correlation of
    the pairs of one storey at the delays of a plane wave; None with fewer than 6 pairs."""
    CC = {}
    for a in range(6):
        for b in range(a + 1, 6):
            if X[a] is None or X[b] is None:
                continue
            lg, c, _ = xcorr(X[a], X[b], 4096, fs)
            if c is not None:
                CC[(a, b)] = (lg, c)
    if len(CC) < 6:
        return None

    def power(az, el):
        u = _unit(az, el).reshape(-1, 3)
        tot = 0
        for (a, b), (lg, c) in CC.items():
            tot = tot + np.interp(-((hyd[b] - hyd[a]) @ u.T) / SOUND_SPEED, lg, c)
        return (tot / len(CC)).reshape(np.shape(az))

    AZ, EL = np.meshgrid(np.arange(-180, 180, 2.0), np.arange(-88, 89, 2.0))
    p = power(AZ, EL)
    k = np.unravel_index(np.argmax(p), p.shape)
    A2, E2 = np.meshgrid(AZ[k] + np.arange(-3, 3.01, 0.25), EL[k] + np.arange(-3, 3.01, 0.25))
    p2 = power(A2, E2)
    k2 = np.unravel_index(np.argmax(p2), p2.shape)
    # second source: the strongest grid point more than 20 deg away from the first
    away = np.degrees(np.arccos(np.clip(_unit(AZ, EL) @ _unit(AZ[k], EL[k]), -1, 1))) > 20
    kk = np.unravel_index(np.argmax(np.where(away, p, -9)), p.shape)
    r = dict(az=float(A2[k2]), el=float(E2[k2]), peak=float(p2[k2]), median=float(np.median(p)), std=float(np.std(p)),
             n_pairs=len(CC), az2=float(AZ[kk]), el2=float(EL[kk]), peak2=float(p[kk]))
    if el0 is not None:
        A3, E3 = np.meshgrid(np.arange(-180, 180, 0.5), el0 + np.arange(-4, 4.01, 1.0))
        p3 = power(A3, E3)
        k3 = np.unravel_index(np.argmax(p3), p3.shape)
        profile = p3.max(0)
        r.update(az_c=float(A3[k3]), el_c=float(E3[k3]), peak_c=float(p3[k3]), az_median_c=float(np.median(profile)),
                 az_std_c=float(np.std(profile)), el0=float(el0))
    return r


def pings(X, hyd, fs):
    """Directions of arrival of the positioning pings in one block (see the module docstring)."""
    out = []
    ref = next((x for x in X if x is not None), None)
    if ref is None or sum(x is not None for x in X) < 5:
        return out
    A = np.c_[np.ones(6), hyd]
    for fq in PING_FREQUENCIES:
        sos = signal.butter(4, [fq - 2500, fq + 2500], btype="band", fs=fs, output="sos")
        env = np.abs(signal.hilbert(signal.sosfiltfilt(sos, ref)))
        sm = signal.convolve(env, np.ones(500) / 500, mode="same")
        k = int(np.argmax(sm))
        snr = float(sm[k] / (np.median(sm) + 1e-12))
        if snr < 50:
            continue
        W = int(6e-3 * fs)
        k = min(max(k, W), len(ref) - W)
        Y = [None if x is None else signal.hilbert(signal.sosfiltfilt(sos, x[k - W:k + W])) for x in X]
        i0 = next(i for i, y in enumerate(Y) if y is not None)
        tp = np.full(6, np.nan)
        tp[i0] = 0.0
        for j in range(6):
            if j == i0 or Y[j] is None:
                continue
            n = len(Y[i0])
            cc = np.fft.ifft(np.conj(np.fft.fft(Y[i0], 2 * n)) * np.fft.fft(Y[j], 2 * n))
            cc = np.concatenate([cc[-n:], cc[:n]])
            lg = np.arange(-n, n) / fs
            e = np.abs(cc) * (np.abs(lg) < 1e-3)
            i = int(np.argmax(e))
            den = e[i - 1] - 2 * e[i] + e[i + 1]
            tp[j] = lg[i] + (0.5 * (e[i - 1] - e[i + 1]) / den if den != 0 else 0) / fs
        ok = np.isfinite(tp)
        sol = np.linalg.lstsq(A[ok], tp[ok], rcond=None)[0]
        s = sol[1:]
        res = tp[ok] - A[ok] @ sol
        u = -s / np.linalg.norm(s)
        out.append(dict(f_khz=fq / 1e3, snr=snr, t_s=float(k / fs), az=float(np.degrees(np.arctan2(u[1], u[0]))),
                        el=float(np.degrees(np.arcsin(u[2]))), sc=float(np.linalg.norm(s) * SOUND_SPEED),
                        res_us=float(np.sqrt((res ** 2).mean()) * 1e6), n_hyd=int(ok.sum())))
    return out


def block_signal(run, sensor, block):
    """Samples of one hydrophone in one data block (ADC counts, as float), blocks numbered as in :func:`analyse_run`."""
    t0 = run.blocks[:, 0]
    gaps = np.where(np.diff(t0) > BLOCK_GAP_S)[0]
    first = np.concatenate([[0], gaps + 1])
    last = np.concatenate([gaps, [len(t0) - 1]])
    i = [int(s) for s in run.sensors].index(sensor)
    return np.asarray(run.waveforms[i, first[block]:last[block] + 1]).reshape(-1).astype(float)


def analyse_run(run):
    """All blocks of one run; returns a list of dicts, one per block (keys as in the module docstring)."""
    fs = run.fs
    sens = [int(s) for s in run.sensors]
    t0 = run.blocks[:, 0]
    gaps = np.where(np.diff(t0) > BLOCK_GAP_S)[0]
    first = np.concatenate([[0], gaps + 1])
    last = np.concatenate([gaps, [len(t0) - 1]])
    sos = signal.butter(4, list(BAND), btype="band", fs=fs, output="sos")
    hyd = {lcm: positions(lcm) for lcm, _ in STOREY_FRAMES}
    out = []
    for bl in range(len(first)):
        dur = (last[bl] - first[bl] + 1) * run.meta["samples_per_ts"] / fs
        if dur < MIN_BLOCK_S:
            continue
        cache = {}

        def get(s):
            if s not in cache:
                cache[s] = (np.asarray(run.waveforms[sens.index(s), first[bl]:last[bl] + 1]).reshape(-1).astype(float)
                            if s in sens else None)
            return cache[s]

        def choose(s):
            for q in [s] + ALTERNATIVES.get(s, []):
                if get(q) is not None:
                    return q
            return None

        rec = dict(block=bl, t_s=float(t0[first[bl]]), dur_s=float(dur), vert={}, srp={}, pings={})
        s6 = choose(12881)
        if s6:
            y = signal.sosfiltfilt(sos, get(s6))
            rec["rms_counts"] = float(y.std())
            rec["kurtosis"] = float(stats.kurtosis(y))
        for name, a, b, dm in BASELINES:
            a2 = choose(a) if a in ALTERNATIVES else (a if get(a) is not None else None)
            b2 = choose(b) if b in ALTERNATIVES else (b if get(b) is not None else None)
            if not a2 or not b2:
                continue
            N = 2 ** 16 if dm > 5 else 2 ** 13
            lg, c, n = xcorr(get(a2), get(b2), N, fs)
            if c is None:
                continue
            td = dm / SOUND_SPEED
            far = np.abs(lg) > min(2 * td + 5e-3, 0.8 * lg[-1])
            rec["vert"][name] = dict(a=a2, b=b2, d_m=dm, n_seg=n, floor=float(np.std(c[far])),
                                     peaks=peaks(lg, c, 1.08 * td + 2e-5))
        el0 = None
        for name in ELEVATION_ORDER:          # best available vertical baseline first
            v = rec["vert"].get(name)
            if v and v["peaks"] and abs(v["peaks"][0][0]) > 10 * v["floor"]:
                el0 = float(-np.degrees(np.arcsin(np.clip(v["peaks"][0][1] * 1e-3 / (v["d_m"] / SOUND_SPEED), -1, 1))))
                break
        rec["el0"] = el0
        for lcm, base in STOREY_FRAMES:
            X = [get(base + i) for i in range(6)]
            r = steered_response(X, hyd[lcm], fs, el0)
            if r:
                rec["srp"][str(lcm)] = r
            if lcm != 1320:
                p = pings(X, hyd[lcm], fs)
                if p:
                    rec["pings"][str(lcm)] = p
        a2, b2 = choose(12881), choose(13201)
        if a2 and b2:
            lg, c, n = xcorr(get(a2), get(b2), 2 ** 17, fs)
            if c is not None:
                rec["cross_st6_st22"] = dict(a=a2, b=b2, n_seg=n, floor=float(np.std(c[np.abs(lg) > 0.2])),
                                             peaks=peaks(lg, c, 0.176))
        out.append(rec)
    return out


def table_rows(run_num, blocks, conditions):
    """One row per block for the table of Section 4.4.

    ``conditions`` is the row of :func:`acoustics.data.run_conditions` of the run, or None. Per
    baseline the strongest peak (value h, lag, floor, elevation) and the value and elevation of
    the next two peaks; the steered-response direction per storey.
    """
    rows = []
    for b in blocks:
        w = conditions
        row = dict(run=run_num, block=b["block"], t_s=b["t_s"], dur_s=b["dur_s"], kurt=b.get("kurtosis"),
                   rms=b.get("rms_counts"), ss=int(w["ss_blocks"]) if w is not None else -1,
                   kn=float(w["kn_blocks"]) if w is not None else np.nan, utc=w["utc_start"] if w is not None else "",
                   n_ping=len(b.get("pings", {})))
        for name, v in b.get("vert", {}).items():
            if not v.get("peaks"):
                continue
            h, lag = v["peaks"][0]
            s = -lag * 1e-3 * SOUND_SPEED / v["d_m"]
            row[f"{name}_h"] = h
            row[f"{name}_lag"] = lag
            row[f"{name}_floor"] = v["floor"]
            row[f"{name}_el"] = np.degrees(np.arcsin(s)) if abs(s) <= 1 else np.nan
            for i, pk in enumerate(v["peaks"][1:3], start=2):
                s_i = -pk[1] * 1e-3 * SOUND_SPEED / v["d_m"]
                row[f"{name}_h{i}"] = pk[0]
                row[f"{name}_el{i}"] = np.degrees(np.arcsin(s_i)) if abs(s_i) <= 1 else np.nan
        k = b.get("cross_st6_st22")
        if k and k.get("peaks"):
            row["cross_h"], row["cross_lag"], row["cross_floor"] = k["peaks"][0][0], k["peaks"][0][1], k["floor"]
        for st, v in b.get("srp", {}).items():
            row[f"srp{st}_az"], row[f"srp{st}_el"], row[f"srp{st}_peak"] = v["az"], v["el"], v["peak"]
        rows.append(row)
    return rows
