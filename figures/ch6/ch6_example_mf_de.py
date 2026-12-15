"""Figure 6.4 (fig:ch6-voorbeeld): a false hit of the matched filter and an injected neutrino pulse
in one recorded AMADEUS noise segment.

Columns: +-2 ms around a loud transient that the matched filter takes for a pulse (left) and
around a far-field neutrino pulse injected at rho_opt 25 elsewhere in the same segment (right).
Rows: the data (1-70 kHz) in units of its rms, the MF SNR (11 ACoRNE templates, whitened with the
spectrum of the data, dated at the peak of the template), the residual of DeepExtractor, and the
matched filter on the residual (whitened with the spectrum of the estimated background).

Choice of the example, from the noise hits of ``pipeline/mf_vs_de.py run`` (recorded noise): the
false MF hits at or above the 100 mHz threshold (46.15) whose nearest DeepExtractor event (within
5 ms) lies outside the neutrino cluster and that have no other MF hit >= 20 within 0.3 s; of those
the one closest to their median MF SNR. The pulse is the first far-field comparison pulse
(r >= 300 m, < 5 degrees) whose DeepExtractor hit lies inside the cluster, placed (seed 11) at
least 0.3 s from the transient.

Input: <mf_vs_de>/amadeus/noise_*.csv of ``pipeline/mf_vs_de.py run``, the neutrino injections
of ``pipeline/efficiency.py`` (cluster), the AMADEUS injection noise (``ACOUSTICS_NOISE_AMADEUS``),
JASPER, ACoRNE and the network. CPU, about a minute per tried pulse.

Usage
    python figures/ch6/ch6_example_mf_de.py [--mf-vs-de output/mf_vs_de] [--efficiency output/efficiency]
Output: <ACOUSTICS_FIGURES>/ch6/ch6_example_mf_de.{png,pdf}
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from acoustics import catalogue, data, deepextractor as de, injections, neutrino, style

FS = neutrino.FS
MF_THRESHOLD = 46.15     # MF SNR at 100 mHz of false hits, recorded AMADEUS noise (pipeline/mf_vs_de.py analyse)
RHO = 25
TOL = neutrino.MATCH_TOLERANCE_S * FS


def read_noise(folder):
    shard = lambda f: int(os.path.basename(f).split("_")[-1].split(".")[0])
    t = pd.concat([pd.read_csv(f).assign(shard=shard(f)) for f in sorted(glob.glob(os.path.join(folder, "noise_*.csv")))],
                  ignore_index=True)
    t["cycles"] = t.dur_10db * t.f_centroid
    t["q"] = t.f_centroid / t.bw_rms
    return t


def choose_transient(noise, cluster):
    mf = noise[(noise.noise == "recorded") & (noise.search == "mf")]
    dh = noise[(noise.noise == "recorded") & (noise.search == "de")]
    cand = []
    for r in mf[mf.stat >= MF_THRESHOLD].itertuples():
        v = dh[dh.seg == r.seg]
        d = np.abs(v.t_s.to_numpy() - r.t_s)
        if not len(v) or d.min() > 5e-3:
            continue
        e = v.iloc[int(d.argmin())]
        if cluster.contains(np.array([e.q]), np.array([e.cycles]))[0]:
            continue
        near = mf[(mf.seg == r.seg) & (np.abs(mf.t_s - r.t_s) < 0.3) & (np.abs(mf.t_s - r.t_s) > 5e-3) & (mf.stat >= 20)]
        if len(near):
            continue
        cand.append((r.seg, r.t_s, r.stat, e.stat))
    k = pd.DataFrame(cand, columns=["seg", "t_s", "mf", "de"])
    k0 = k.iloc[int(np.abs(k.mf - k.mf.median()).argmin())]
    print(f"{len(k)} candidates; chosen row {int(k0.seg)}, t = {k0.t_s:.4f} s, MF SNR {k0.mf:.1f}, DE SNR {k0.de:.1f}")
    return int(k0.seg), float(k0.t_s)


def trace_at_peak(y0, arg, peak, n):
    """MF SNR dated at the peak of the best template instead of its start."""
    idx = np.arange(n) + peak[arg]
    ok = idx < n
    y = np.zeros(n)
    np.maximum.at(y, idx[ok], y0[ok])
    return pd.Series(np.where(y > 0, y, np.nan)).ffill().fillna(0).to_numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mf-vs-de", default="output/mf_vs_de", help="output folder of pipeline/mf_vs_de.py")
    ap.add_argument("--efficiency", default="output/efficiency", help="output folder of pipeline/efficiency.py")
    ap.add_argument("--checkpoint", default=de.DEFAULT_CHECKPOINT)
    a = ap.parse_args()

    cluster = catalogue.neutrino_cluster(os.path.join(a.efficiency, "amadeus_neutrino"))
    row, t_click = choose_transient(read_noise(os.path.join(a.mf_vs_de, "amadeus")), cluster)
    segs, _ = data.noise_segments("amadeus", held_out=True)
    n = segs.shape[1]
    x0 = np.asarray(segs[row], float)
    bank = neutrino.TemplateBank(data.acorne_templates(), n)
    model, scaler, cfg = de.load(a.checkpoint)
    S, fk = neutrino.noise_spectrum(x0, n)
    m = neutrino.band_mask(fk)
    i_click = int(round(t_click * FS))
    shape = lambda h: (h[2]["f_centroid"] / h[2]["bw_rms"], h[2]["dur_10db"] * h[2]["f_centroid"])

    rng = np.random.default_rng(11)
    for name, (w, energy, r, z) in injections.comparison_pulses(data.JASPER_DIR).items():
        if not neutrino.is_far_field(r, z):
            continue
        for _ in range(20):
            i0 = int(rng.integers(int(.25 * n), int(.75 * n) - len(w)))
            i_true = i0 + int(np.argmax(np.abs(w)))
            if abs(i_true - i_click) > 0.3 * FS:
                break
        x = x0.copy()
        x[i0:i0 + len(w)] += RHO / neutrino.rho_opt(w, n, S, m) * w
        hits, res, bg = neutrino.de_hits(x, model, scaler, cfg)
        hits = neutrino.merge_hits(hits)
        hp = [h for h in hits if abs(h[0] - i_true) <= TOL]
        hk = [h for h in hits if abs(h[0] - i_click) <= TOL]
        if not hp or not hk:
            continue
        hp = max(hp, key=lambda h: h[1])
        if cluster.contains(np.array([shape(hp)[0]]), np.array([shape(hp)[1]]))[0]:
            break
        print(f"  {name}: DE hit of the pulse outside the cluster, next")
    print(f"pulse {name} ({energy:g} GeV, r = {r:.0f} m, z = {z:+.0f} m) at t = {i_true / FS:.4f} s, rho_opt {RHO}")

    S2, _ = neutrino.noise_spectrum(x, n)
    y0, arg = bank.snr(x, S2, m)
    y = trace_at_peak(y0, arg, bank.peak, n)
    Sb, _ = neutrino.noise_spectrum(bg, n)
    yr0, argr = bank.snr(res, Sb, m)
    yr = trace_at_peak(yr0, argr, bank.peak, n)
    for label, hits_mf in (("data", bank.hits(y0, arg)), ("residual", bank.hits(yr0, argr))):
        print(f"MF on the {label}: transient {neutrino.best_near(hits_mf, i_click):.1f}, pulse {neutrino.best_near(hits_mf, i_true):.1f}")

    sos = butter(4, [1000, 70000], btype="band", fs=FS, output="sos")
    xb = sosfiltfilt(sos, x)
    rms = np.sqrt(np.mean(xb ** 2))
    W = int(2e-3 * FS)
    t = np.arange(-W, W + 1) / FS * 1e3
    style.setup()
    fig, A = plt.subplots(4, 2, sharex=True, sharey="row", figsize=style.figsize("full", 0.7))
    for j, ic in enumerate((i_click, i_true)):
        sl = slice(ic - W, ic + W + 1)
        A[0, j].plot(t, xb[sl] / rms, color="0.3", lw=0.6)
        A[1, j].plot(t, y[sl], color="#d95f02", lw=0.8)
        A[2, j].plot(t, res[sl] / rms, color="#7570b3", lw=0.6)
        A[3, j].plot(t, yr[sl], color="#1b9e77", lw=0.8)
    A[0, 0].set_ylabel("data / rms")
    A[1, 0].set_ylabel("MF SNR")
    A[2, 0].set_ylabel("residual / rms")
    A[3, 0].set_ylabel("MF, residual")
    A[3, 0].set_xlabel("time from the transient [ms]")
    A[3, 1].set_xlabel("time from the pulse [ms]")
    A[3, 0].set_ylim(0, None)
    A[1, 0].set_ylim(0, None)
    print("->", style.save(fig, "ch6/ch6_example_mf_de"))


if __name__ == "__main__":
    main()
