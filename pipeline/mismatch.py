"""Mismatch between the residual of DeepExtractor and an injected waveform (Section 5.2.1, fig:ch5-mismatch).

Neutrino pulses (the three ACoRNE templates mid_field_in_pancake, near_field_in_pancake and
on_axis) and noise bursts that the network has never seen (:func:`acoustics.transients.validation.mismatch_bursts`)
are added at a random peak SNR to a random segment of the AMADEUS injection noise and separated by
the network. Of every injection the band-limited input, residual and injected waveform within 20 ms
of the injected peak are kept (``run``), so that the mismatch can be evaluated afterwards in any
window (``table``).

Steps
    neutrino  one job: 20 injections of one template, peak SNR uniform 1 to 45
              (seed 900 + 10 * template + part). The thesis used parts 0 to 9 of templates 0 to 2.
    bursts    one job: 10 injections of every second burst, peak SNR uniform 2 to 45.
              The thesis used 12 bursts of seed 2026 and 24 bursts of seed 2027, shards 0 and 1.
    table     the noise-weighted mismatch (:func:`acoustics.transients.validation.noise_weighted_mismatch`) in
              5 ms around the injected peak: of the residual (mm_de), of the input without extraction
              (mm_raw) and, with ``--phase1``, of the residual of a second network on the same
              injections (mm_p1). Noise spectrum: Welch (4096 points) of the noise segment without
              the injection. Injections on a segment used in phase 2 of the training are left out.

The thesis ran ``neutrino`` and ``bursts`` twice: with the network of the
thesis and with the network after phase 1 of the training (``--checkpoint``), into two folders.

Usage
    python pipeline/mismatch.py neutrino --template 0 --part 0 --out output/mismatch/phase2
    python pipeline/mismatch.py bursts --seed 2026 --templates 12 --shard 0 --out output/mismatch/phase2
    python pipeline/mismatch.py table --run output/mismatch/phase2 --phase1 output/mismatch/phase1 \
        --out output/mismatch/mismatch_5ms.csv

Output: <out>/<kind>_*.csv (one row per injection) and <out>/<kind>_*.npz (keys xb, rb, truth: input,
residual, injected waveform, float32, 5760 samples; psd, f_psd: Welch spectrum of the input); the
table csv. An existing file is not overwritten.
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd
from scipy.signal import welch

from acoustics import data
from acoustics.transients import separation as de, injections, validation
from acoustics.neutrino import neutrino

FS = de.FS
N_PAD = neutrino.TEMPLATE_SAMPLES       # bursts are zero-padded to the length of the ACoRNE templates
SNIPPET_HALF = int(20e-3 * FS)          # samples kept on each side of the injected peak
WINDOW_MS = 5.0                         # window of the mismatch in the table
NEUTRINO_TEMPLATES = ["mid_field_in_pancake", "near_field_in_pancake", "on_axis"]
N_SHARDS = 2                            # the bursts of one seed are divided over two jobs


class Snippets:
    def __init__(self):
        self.rows = []

    def add(self, xb, rb, truth, i_peak):
        _, psd = welch(xb, fs=FS, nperseg=4096)
        a, b = i_peak - SNIPPET_HALF, i_peak + SNIPPET_HALF
        self.rows.append(dict(xb=xb[a:b].astype(np.float32), rb=rb[a:b].astype(np.float32),
                              truth=truth[a:b].astype(np.float32), psd=psd.astype(np.float32)))

    def save(self, path):
        np.savez_compressed(path, **{k: np.stack([q[k] for q in self.rows]) for k in self.rows[0]},
                            f_psd=np.fft.rfftfreq(4096, 1 / FS))


def one_injection(noise, t, peak_snr, rng, network, snippets):
    """Inject t, separate, keep the snippet. Returns False for an empty pulse."""
    x, i_peak, scale = injections.inject_peak_snr(noise, t, peak_snr, rng, fs=FS)
    if x is None:
        return False
    i_start = i_peak - int(np.argmax(np.abs(t)))
    truth = np.zeros_like(x)
    truth[i_start:i_start + len(t)] = scale * t
    truth = de.band_limit(truth, FS)
    _, res, _ = de.separate(x, *network, fs=FS)
    snippets.add(de.band_limit(x, FS), de.band_limit(res, FS), truth, int(np.argmax(np.abs(truth))))
    return True


def run_neutrino(k, part, n_draws, network, segs, max_rows=None, log=print):
    name = NEUTRINO_TEMPLATES[k]
    path = os.path.join(data.ACORNE_DIR, "template_bank_large_ACORNE_atten", name + ".bin")
    t = neutrino.load_templates([path])[name]
    rng = np.random.default_rng(900 + 10 * k + part)
    rows, snippets, t0 = [], Snippets(), time.time()
    for peak_snr in rng.uniform(1.0, 45.0, n_draws):
        j = int(rng.integers(segs.shape[0]))
        if not one_injection(np.asarray(segs[j], float), t, float(peak_snr), rng, network, snippets):
            continue
        rows.append(dict(template=name, len_ms=len(t) / FS * 1e3, snr_inj=float(peak_snr), seg=j))
        if len(rows) % 5 == 0:
            log(f"{name}: {len(rows)} rows, {time.time() - t0:.0f} s")
        if max_rows and len(rows) >= max_rows:
            break
    return pd.DataFrame(rows), snippets


def run_bursts(n_templates, n_draws, shard, seed, network, segs, max_rows=None, log=print):
    bursts = validation.mismatch_bursts(n_templates, seed)
    if seed != validation.BURST_SEED:
        bursts = {f"nb{seed}_{k[2:]}": v for k, v in bursts.items()}
    rng = np.random.default_rng(500 + shard + (0 if seed == validation.BURST_SEED else seed))
    rows, snippets, t0 = [], Snippets(), time.time()
    for name, m in list(bursts.items())[shard::N_SHARDS]:
        g = m["g"]
        p0 = (N_PAD - len(g)) // 2
        t = np.zeros(N_PAD)
        t[p0:p0 + len(g)] = g
        for peak_snr in rng.uniform(2.0, 45.0, n_draws):
            j = int(rng.integers(segs.shape[0]))
            if not one_injection(np.asarray(segs[j], float), t, float(peak_snr), rng, network, snippets):
                continue
            rows.append(dict(template=name, f0=m["f0"], T_ms=m["T"] * 1e3, B=m["B"], q=m["q"], cyc=m["cyc"],
                             len_ms=len(g) / FS * 1e3, snr_inj=float(peak_snr), seg=j))
            if max_rows and len(rows) >= max_rows:
                break
        log(f"{name}: {len(rows)} rows, {time.time() - t0:.0f} s")
        if max_rows and len(rows) >= max_rows:
            break
    return pd.DataFrame(rows), snippets


def table(run, phase1=None, window_ms=WINDOW_MS, log=print):
    """One row per injection of the folder `run` (and of `phase1`, the same injections with another network)."""
    segs, _ = data.noise_segments("amadeus")
    pool_row = np.load(data.NOISE_FILES["amadeus"].replace(".npy", "_index.npy"))
    trained = np.random.default_rng(42).permutation(data.TRAINING_POOL_SIZE)[:data.TRAINING_PHASE2_SIZE]
    half = int(window_ms * 1e-3 * FS / 2)
    mm = validation.noise_weighted_mismatch
    out = []
    for kind in ("neutrino", "burst"):
        rows = []
        for p in sorted(glob.glob(os.path.join(run, f"{kind}_*.csv"))):
            d = pd.read_csv(p)
            z = np.load(p[:-4] + ".npz")
            rb, truth, xb = z["rb"], z["truth"], z["xb"]
            assert len(d) == len(rb), p
            if phase1:
                d1 = pd.read_csv(os.path.join(phase1, os.path.basename(p)))
                rb1 = np.load(os.path.join(phase1, os.path.basename(p)[:-4] + ".npz"))["rb"]
                assert len(d1) == len(d) and np.allclose(d1.snr_inj, d.snr_inj) and (d1.seg == d.seg).all(), p
            m = slice(rb.shape[1] // 2 - half, rb.shape[1] // 2 + half)
            for i in range(len(d)):
                f_psd, psd = welch(np.asarray(segs[d.seg[i]], float), fs=FS, nperseg=4096)
                tr = truth[i, m].astype(float)
                rows.append(dict(kind=kind, template=d.template[i], snr_inj=d.snr_inj[i], seg=pool_row[d.seg[i]],
                                 mm_de=mm(rb[i, m].astype(float), tr, f_psd, psd),
                                 mm_raw=mm(xb[i, m].astype(float), tr, f_psd, psd),
                                 mm_de_psd_x=mm(rb[i, m].astype(float), tr, z["f_psd"], z["psd"][i]),
                                 mm_p1=mm(rb1[i, m].astype(float), tr, f_psd, psd) if phase1 else np.nan))
        d = pd.DataFrame(rows)
        n0 = len(d)
        d = d[~np.isin(d.seg, trained)].dropna(subset=["mm_raw", "mm_de"])
        log(f"{kind}: {n0 - len(d)} of {n0} left out (training noise); {len(d)} left; median mismatch DeepExtractor "
            f"{d.mm_de.median():.2f} %, no extraction {d.mm_raw.median():.1f} %; below 10 % above peak SNR 10: "
            f"{100 * (d.mm_de[d.snr_inj >= 10] < 10).mean():.1f} %")
        out.append(d)
    return pd.concat(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)
    n = sub.add_parser("neutrino")
    n.add_argument("--template", type=int, required=True, choices=range(len(NEUTRINO_TEMPLATES)))
    n.add_argument("--part", type=int, required=True)
    n.add_argument("--draws", type=int, default=20)
    b = sub.add_parser("bursts")
    b.add_argument("--seed", type=int, default=validation.BURST_SEED, help="seed of the bursts (2026 or 2027)")
    b.add_argument("--templates", type=int, default=validation.N_BURSTS, help="number of bursts of that seed (12 or 24)")
    b.add_argument("--shard", type=int, required=True, choices=range(N_SHARDS))
    b.add_argument("--draws", type=int, default=10)
    for p in (n, b):
        p.add_argument("--checkpoint", default=de.DEFAULT_CHECKPOINT)
        p.add_argument("--out", required=True)
        p.add_argument("--max-rows", type=int, default=None, help="stop after this many rows (for a test)")
    t = sub.add_parser("table")
    t.add_argument("--run", required=True, help="folder of the runs with the network of the thesis")
    t.add_argument("--phase1", default=None, help="folder of the same runs with the network after phase 1")
    t.add_argument("--out", required=True, help="csv to write")
    a = ap.parse_args()

    if a.step == "table":
        if os.path.exists(a.out):
            print(f"{a.out} exists, nothing done")
            return
        d = table(a.run, a.phase1)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        d.to_csv(a.out, index=False)
        print(f"{len(d)} injections -> {a.out}")
        return

    name = f"neutrino_t{a.template}_p{a.part:02d}" if a.step == "neutrino" else f"burst_s{a.seed}_{a.shard}"
    path = os.path.join(a.out, name)
    if os.path.exists(path + ".csv"):
        print(f"{path}.csv exists, nothing done")
        return
    os.makedirs(a.out, exist_ok=True)
    network = de.load(a.checkpoint)
    segs, _ = data.noise_segments("amadeus")
    log = lambda *s: print(*s, flush=True)
    if a.step == "neutrino":
        d, snippets = run_neutrino(a.template, a.part, a.draws, network, segs, a.max_rows, log)
    else:
        d, snippets = run_bursts(a.templates, a.draws, a.shard, a.seed, network, segs, a.max_rows, log)
    snippets.save(path + ".npz")
    d.to_csv(path + ".csv.part", index=False)
    os.replace(path + ".csv.part", path + ".csv")
    print(f"{len(d)} injections -> {path}.csv")


if __name__ == "__main__":
    main()
