"""Figure fig:ch6-kandidaten: the transients closest to a simulated neutrino pulse.

Four events of the search of ``pipeline/candidates.py``, one per column: three AMADEUS survivors
of the funnel of Table 6.1 within 30 degrees of the horizontal and one Pylos survivor, chosen by
hand among the events with the highest full-window similarity (different frequencies, one at a lower
DE SNR, one from Pylos). Top: the band-limited recording. Bottom: the band-limited residual of
DeepExtractor (red) with the simulated far-field pulse that fits best (dashed; scaled by least
squares and placed at its best shift). Window of +-1 ms around the peak of the residual; no
vertical scale.

Input: candidates.csv and shard_*.npz of ``pipeline/candidates.py`` (recording and residual of the
events), the JASPER pulses (``ACOUSTICS_JASPER``).

Usage
    python figures/ch6/ch6_candidates.py [--candidates output/candidates] [--keys KEY,KEY,KEY,KEY]
Output: <ACOUSTICS_FIGURES>/ch6/ch6_candidates.{png,pdf}
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustics import candidates, injections, style

FS = candidates.FS
H = candidates.HALF_FULL
KEYS = "Antares_042377_5401.415815,Antares_033901_12598.953985,Antares_030597_5407.396080,201650198.180213005741_6247.9557"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--candidates", default="output/candidates", help="output folder of pipeline/candidates.py")
    ap.add_argument("--keys", default=KEYS, help="the events to draw (column key of candidates.csv), comma separated")
    a = ap.parse_args()
    keys = a.keys.split(",")
    R = pd.read_csv(os.path.join(a.candidates, "candidates.csv"), dtype={"run": str, "key": str}).set_index("key")
    Z = {}
    for f in glob.glob(os.path.join(a.candidates, "shard_*.npz")):
        z = np.load(f)
        for k in z.files:
            if k.split("|", 1)[1] in keys:
                Z[k] = z[k]
    names, _, full = candidates.templates()
    template = dict(zip(names, full))

    style.setup()
    fig, ax = plt.subplots(2, len(keys), figsize=style.figsize("full", 0.5), sharex=True)
    tt = (np.arange(2 * H) - H) / FS * 1e3
    for j, k in enumerate(keys):
        r = R.loc[k]
        x, res = Z[f"x|{k}"], Z[f"r|{k}"]
        lag = int(r.full_plus_lag)
        tv = np.zeros(2 * H)
        lo, hi = max(0, lag), min(2 * H, lag + 2 * H)
        tv[lo:hi] = template[r.full_plus_template][lo - lag:hi - lag]
        c = np.dot(res[lo:hi], tv[lo:hi]) / (np.linalg.norm(res[lo:hi]) * np.linalg.norm(tv[lo:hi]))
        scale = np.dot(res, tv) / np.dot(tv, tv)
        pr, pz = injections.r_z_from_name(r.full_plus_template)
        ax[0, j].plot(tt, x, color="0.3", lw=0.7)
        ax[1, j].plot(tt, res, color="#d62728", lw=0.8, label="residual")
        ax[1, j].plot(tt, scale * tv, "--", color="0.2", lw=0.8, label=f"simulated\n$r$ = {pr / 1e3:g} km, $z$ = {pz:+g} m")
        lo_, hi_ = min(res.min(), (scale * tv).min()), max(res.max(), (scale * tv).max())
        ax[1, j].set_ylim(lo_ - 0.05 * (hi_ - lo_), hi_ + 0.6 * (hi_ - lo_))
        ax[1, j].legend(frameon=False, fontsize=6, loc="upper left")
        ax[1, j].set_xlabel("time [ms]")
        for b in ax[:, j]:
            b.set_yticks([])
        print(f"column {j + 1}: {k} ({r.site}) DE SNR {r.snr_peak:.1f}, f_peak {r.f_peak / 1e3:.1f} kHz, f_centroid {r.f_centroid / 1e3:.1f} kHz, "
              f"elev6 {r.elev6:.1f}, full_plus {r.full_plus:.3f} (recomputed on the stored snippet {c:.3f}), template {r.full_plus_template}, lag {lag}")
    ax[0, 0].set_ylabel("recording")
    ax[1, 0].set_ylabel("residual")
    fig.tight_layout()
    print("->", style.save(fig, "ch6/ch6_candidates", dpi=200))


if __name__ == "__main__":
    main()
