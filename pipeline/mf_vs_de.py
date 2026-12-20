"""Matched filter against DeepExtractor at an equal false-alarm rate (Section 6.2, Figures 6.4 and 6.5).

Both searches run on the same segments of 2 s that were not used in training, once in the
recorded noise and once in the same noise with random Fourier phases (Gaussian noise with the
same spectrum). Even rows of the noise set give the false hits, odd rows receive the pulses, so
that no segment is used for both.

run
    noise   every segment without a pulse: all DeepExtractor events (merged within 10 ms) with
            their shape, and all matched-filter hits with an MF SNR of at least 3.
    low     simulated far-field pulses (r >= 300 m, less than 2 degrees out of the plane of the
            pancake) at rho_opt 2 to 30,
    high    the same at rho_opt 40 to 150. A pulse is scaled to rho_opt against the spectrum of
            the noise before the injection; per search the strongest hit within 5 ms is kept.
    Per shard 60 of the 72 comparison pulses are drawn; the random draws are those of the thesis
    runs, including the draws of the pulses that are not computed.

analyse
    The threshold of each search is the lowest statistic that gives at most 100 mHz of false
    hits on the noise segments. Searches: matched filter, DeepExtractor, DeepExtractor with the
    neutrino cluster (the event must lie inside the cluster), matched filter with the neutrino
    cluster (a hit counts only with a DeepExtractor event inside the cluster within 5 ms, since
    the matched filter returns no waveform). For the pulses only the strongest DeepExtractor
    hit is tested against the cluster.

Usage
    python pipeline/mf_vs_de.py run amadeus --shard 0 --part noise --out output/mf_vs_de
    python pipeline/mf_vs_de.py analyse amadeus --out output/mf_vs_de \\
        --efficiency output/efficiency/amadeus_neutrino

The thesis used 20 shards x 3 parts per site, CPU only. Files that exist are not overwritten.
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd

from acoustics import data
from acoustics.transients import separation as de, injections
from acoustics.neutrino import neutrino

N_SHARDS = 20
N_NOISE = 80                       # at most this many noise segments per shard
N_PULSES = 60                      # pulses drawn per shard
RHO = {"low": [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30], "high": [40, 50, 60, 70, 85, 100, 125, 150]}
SEED = {"low": 500, "high": 1500}  # the high part draws segment and position from its own stream
MAX_DEG = 2.0
FALSE_ALARM_MHZ = 100.0
SEGMENT_S = 2.0
SHAPE = ["f_centroid", "bw_rms", "dur_10db", "q"]
NOISES = ("recorded", "gaussian")


def noises(x, row):
    """The recorded segment and its version with random phases (seed = row of the segment)."""
    return (("recorded", x), ("gaussian", neutrino.scramble(x, int(row))))


class Searches:
    """DeepExtractor and the matched filter with the 11 ACoRNE templates, set up once."""

    def __init__(self, checkpoint, n, device="cpu"):
        self.model, self.scaler, self.cfg = de.load(checkpoint, device=device)
        self.bank = neutrino.TemplateBank(data.acorne_templates(), n, device=device)
        self.device = device

    def de(self, x):
        hits, res, bg = neutrino.de_hits(x, self.model, self.scaler, self.cfg, self.device)
        return neutrino.merge_hits(hits)

    def mf(self, x, m):
        S, _ = neutrino.noise_spectrum(x, len(x))
        y, arg = self.bank.snr(x, S, m)
        return self.bank.hits(y, arg)


def run_noise(shard, s, segs, rows, max_segments=None, log=print):
    n = segs.shape[1]
    m = neutrino.band_mask(np.fft.rfftfreq(n, 1 / neutrino.FS))
    out = []
    for j in rows[0::2][shard::N_SHARDS][:N_NOISE][:max_segments]:
        for noise, x in noises(np.asarray(segs[j], float), j):
            for ip, stat, d in s.de(x):
                out.append(dict(seg=int(j), noise=noise, search="de", t_s=ip / neutrino.FS, stat=stat,
                                **{k: d[k] for k in SHAPE}))
            for i, stat in s.mf(x, m):
                out.append(dict(seg=int(j), noise=noise, search="mf", t_s=i / neutrino.FS, stat=stat))
            out.append(dict(seg=int(j), noise=noise, search="_segment"))
        log(f"  noise segment {j}: {len(out)} rows")
    return pd.DataFrame(out).reindex(columns=["seg", "noise", "search", "t_s", "stat", *SHAPE])


def run_pulses(shard, part, s, segs, rows, pulses, max_rows=None, log=print):
    n = segs.shape[1]
    names = list(pulses)
    pool = rows[1::2][shard::N_SHARDS]
    rng = np.random.default_rng(SEED["low"] + shard)
    choice = rng.choice(len(names), size=min(N_PULSES, len(names)), replace=False)
    rng_pos = rng if part == "low" else np.random.default_rng(SEED["high"] + shard)
    out = []
    for c in choice:
        name = names[c]
        w, energy, r, z = pulses[name]
        for rho in RHO[part]:
            j = int(pool[rng_pos.integers(len(pool))])
            i0 = int(rng_pos.integers(int(.25 * n), int(.75 * n) - len(w)))
            if not neutrino.is_far_field(r, z, MAX_DEG) or (max_rows is not None and len(out) >= max_rows):
                continue                                  # the draws above are always consumed
            i_true = i0 + int(np.argmax(np.abs(w)))
            for noise, x0 in noises(np.asarray(segs[j], float), j):
                S, fk = neutrino.noise_spectrum(x0, n)
                m = neutrino.band_mask(fk)
                amp = rho / neutrino.rho_opt(w, n, S, m)
                x = x0.copy()
                x[i0:i0 + len(w)] += amp * w
                row = dict(noise=noise, pulse=name, E_GeV=energy, r_m=r, z_m=z, seg=j, rho_opt=rho, amp=amp,
                           t_true_s=i_true / neutrino.FS, de=0.0, mf=0.0)
                best = neutrino.best_hit(s.de(x), i_true)
                if best is not None:
                    row.update(de=best[1], de_t_s=best[0] / neutrino.FS, **{k: best[2][k] for k in SHAPE})
                best = neutrino.best_hit(s.mf(x, m), i_true)
                if best is not None:
                    row.update(mf=best[1], mf_t_s=best[0] / neutrino.FS)
                out.append(row)
        log(f"  {part}: {len(out)} rows")
    return pd.DataFrame(out).reindex(columns=["noise", "pulse", "E_GeV", "r_m", "z_m", "seg", "rho_opt", "amp",
                                              "t_true_s", "de", "de_t_s", *SHAPE, "mf", "mf_t_s"])


def output_file(out, site, part, shard):
    return os.path.join(out, site, f"{part}_{shard:03d}.csv")


def run(a):
    path = output_file(a.out, a.site, a.part, a.shard)
    if os.path.exists(path):
        print(f"{path} exists, nothing done")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t0 = time.time()
    segs, rows = data.noise_segments(a.site, held_out=True)
    s = Searches(a.checkpoint, segs.shape[1], a.device)
    log = lambda *t: print(f"[{a.site} {a.part} {a.shard}]", *t, flush=True)
    if a.part == "noise":
        df = run_noise(a.shard, s, segs, rows, a.max_rows, log)
    else:
        pulses = injections.comparison_pulses(data.JASPER_DIR)
        df = run_pulses(a.shard, a.part, s, segs, rows, pulses, a.max_rows, log)
    df.to_csv(path + ".part", index=False)
    os.replace(path + ".part", path)
    log(f"{len(df)} rows -> {path} ({(time.time() - t0) / 60:.1f} min)")


# --- analysis ----------------------------------------------------------------------------------

def threshold(stats, live_s, rate_mhz=FALSE_ALARM_MHZ):
    """Lowest threshold with at most rate_mhz of false hits: just above the (k+1)-th largest value,
    k the number of hits allowed in live_s."""
    s = np.sort(np.asarray(stats, float))[::-1]
    k = int(np.floor(rate_mhz * 1e-3 * live_s))
    return float(s[k]) + 1e-9 if len(s) > k else 0.0


def cluster_from_efficiency(folder):
    """Neutrino cluster of a site from the neutrino injections of pipeline/efficiency.py."""
    files = sorted(glob.glob(os.path.join(folder, "eff_*.csv")))
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).replace([np.inf, -np.inf], np.nan)
    rz = np.array([injections.r_z_from_name(k) for k in t.template])
    t["r"], t["z"] = rz[:, 0], rz[:, 1]
    t["found"] = t.found.astype(bool)
    return neutrino.NeutrinoCluster.from_injections(t)


def rho_50(rhos, found):
    """rho_opt at which half of the pulses is found, interpolated in log rho_opt (first crossing)."""
    lr = np.log10(rhos)
    for i in range(1, len(found)):
        if found[i - 1] < 0.5 <= found[i]:
            return 10 ** (lr[i - 1] + (0.5 - found[i - 1]) / (found[i] - found[i - 1]) * (lr[i] - lr[i - 1]))
    return np.nan


def _near_cluster_event(mf_hits, de_inside, tol_s=neutrino.MATCH_TOLERANCE_S):
    """For every MF hit: is there a DE event inside the cluster within tol_s in the same segment?"""
    times = {k: np.sort(g.t_s.to_numpy()) for k, g in de_inside.groupby(["shard", "seg"])}
    out = np.zeros(len(mf_hits), bool)
    for n, h in enumerate(mf_hits.itertuples()):
        t = times.get((h.shard, h.seg))
        if t is not None:
            i = np.searchsorted(t, h.t_s)
            out[n] = any(0 <= k < len(t) and abs(t[k] - h.t_s) <= tol_s for k in (i - 1, i))
    return out


def analyse(a):
    path = os.path.join(a.out, f"{a.site}_found.csv")
    if os.path.exists(path):
        raise FileExistsError(path)
    shard = lambda f: int(os.path.basename(f).split("_")[-1].split(".")[0])
    read = lambda pattern: pd.concat([pd.read_csv(f).assign(shard=shard(f))
                                      for f in sorted(glob.glob(os.path.join(a.out, a.site, pattern)))],
                                     ignore_index=True)
    noise_rows = read("noise_*.csv")
    pulses = pd.concat([read("low_*.csv"), read("high_*.csv")], ignore_index=True)
    for t in (noise_rows, pulses):
        t["cycles"] = t.dur_10db * t.f_centroid
    cluster = cluster_from_efficiency(a.efficiency)
    print(f"{a.site}: cluster from {cluster.n} found pulses")

    result = []
    for noise in NOISES:
        nr = noise_rows[noise_rows.noise == noise]
        live_s = SEGMENT_S * int((nr.search == "_segment").sum())
        de_hits, mf_hits = nr[nr.search == "de"], nr[nr.search == "mf"]
        de_inside = de_hits[cluster.contains(de_hits.q, de_hits.cycles)]
        mf_with_cluster = mf_hits[_near_cluster_event(mf_hits, de_inside)]
        thr = {"mf": threshold(mf_hits.stat, live_s), "de": threshold(de_hits.stat, live_s),
               "de+cluster": threshold(de_inside.stat, live_s), "mf+cluster": threshold(mf_with_cluster.stat, live_s)}
        print(f"\n{noise}: {live_s / 60:.1f} min of noise; thresholds "
              + ", ".join(f"{k} {v:.2f}" for k, v in thr.items()))

        p = pulses[pulses.noise == noise].reset_index(drop=True)
        inside = cluster.contains(p.q, p.cycles) & (p.de > 0).to_numpy()
        found = {"mf": p.mf >= thr["mf"], "de": p.de >= thr["de"],
                 "de+cluster": inside & (p.de >= thr["de+cluster"]),
                 "mf+cluster": inside & (p.mf >= thr["mf+cluster"])}
        rhos = sorted(p.rho_opt.unique())
        for search, f in found.items():
            f = np.asarray(f)
            share = [float(f[(p.rho_opt == r).to_numpy()].mean()) for r in rhos]
            print(f"  {search:11s} rho_50 {rho_50(rhos, share):6.1f}")
            result += [dict(noise=noise, search=search, threshold=thr[search], rho_opt=r,
                            n=int((p.rho_opt == r).sum()), found=v) for r, v in zip(rhos, share)]
    pd.DataFrame(result).to_csv(path, index=False)
    print(f"-> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["run", "analyse"])
    ap.add_argument("site", choices=["amadeus", "pylos"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--part", choices=["noise", "low", "high"], default="noise")
    ap.add_argument("--checkpoint", default=de.DEFAULT_CHECKPOINT)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-rows", type=int, default=None, help="noise segments or pulses per part (for a test)")
    ap.add_argument("--efficiency", help="folder with the neutrino injections of the site (analyse)")
    a = ap.parse_args()
    run(a) if a.mode == "run" else analyse(a)


if __name__ == "__main__":
    main()
