"""Figure 5.9 (fig:ch5-terugvinden): share of the injected pulses that is found, against the peak SNR.

Four sets of ``pipeline/efficiency.py``: far-field neutrino pulses (r >= 300 m, less than 5 degrees
out of the plane of the pancake) and noise bursts with an envelope sigma above 2 ms, each in
AMADEUS and in Pylos noise, both with the AMADEUS network. Found: an event within 2 ms of the
injection (the de-duplication distance of the catalogue) with a DE SNR above the detection
threshold of the site. The threshold is the highest DE SNR in about one hour of the same noise
with random Fourier phases, after the catalogue rules: 0.85 at AMADEUS and 1.07 at Pylos (runs
of 1 and 7 Dec 2026; that calibration run is not a step of this repository). Error bars: 68 %
Wilson interval.

Input: <efficiency>/{amadeus,pylos}_{neutrino,bursts}/eff_*.csv of pipeline/efficiency.py.

Usage
    python figures/ch5/ch5_efficiency.py [--efficiency output/efficiency] [--threshold-amadeus 0.85 --threshold-pylos 1.07]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_efficiency.{png,pdf}
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustics import injections, style

TOLERANCE_MS = 2.0
LONG_BURST_S = 2e-3
FAR_FIELD_R, FAR_FIELD_DEG = 300.0, 5.0


def read(folder):
    files = sorted(glob.glob(os.path.join(folder, "eff_*.csv")))
    if not files:
        raise FileNotFoundError(f"no eff_*.csv in {folder}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True).replace([np.inf, -np.inf], np.nan)


def found(d, threshold):
    return d.found.astype(bool) & (d.dt_ms.abs() <= TOLERANCE_MS) & (d.snr_meas >= threshold)


def far_field(d):
    rz = np.array([injections.r_z_from_name(t) for t in d.template])
    r, z = rz[:, 0], np.abs(rz[:, 1])
    return d[(r >= FAR_FIELD_R) & (np.degrees(np.arctan2(z, r)) < FAR_FIELD_DEG)]


def wilson(k, n, z=1.0):
    p = k / n
    m = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return m - h, m + h


def curve(d, threshold):
    """Per peak SNR: n, k, share found and its Wilson interval."""
    g = found(d, threshold).groupby(d.snr_inj)
    n, k = g.size(), g.sum()
    lo, hi = wilson(k, n)
    return pd.DataFrame(dict(snr_inj=n.index, n=n.to_numpy(), k=k.to_numpy(), frac=(k / n).to_numpy(),
                             lo=lo.to_numpy(), hi=hi.to_numpy()))


def curves(folder, thresholds):
    """{label: curve} of the four sets of the figure."""
    out = {}
    for site, name in (("amadeus", "AMADEUS"), ("pylos", "Pylos")):
        nu = far_field(read(os.path.join(folder, f"{site}_neutrino")))
        out[f"neutrino pulses, {name}"] = curve(nu, thresholds[site])
    for site, name in (("amadeus", "AMADEUS"), ("pylos", "Pylos")):
        b = read(os.path.join(folder, f"{site}_bursts"))
        out[f"long noise bursts, {name}"] = curve(b[b.T_inj > LONG_BURST_S], thresholds[site])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--efficiency", default="output/efficiency", help="output folder of pipeline/efficiency.py")
    ap.add_argument("--threshold-amadeus", type=float, default=0.85)
    ap.add_argument("--threshold-pylos", type=float, default=1.07)
    a = ap.parse_args()

    c = curves(a.efficiency, {"amadeus": a.threshold_amadeus, "pylos": a.threshold_pylos})
    style.setup()
    fig, ax = plt.subplots(figsize=style.figsize("two_thirds", 0.62))
    colour = {"AMADEUS": style.SITE_COLOUR["amadeus"], "Pylos": style.SITE_COLOUR["pylos"]}
    for label in ("neutrino pulses, AMADEUS", "neutrino pulses, Pylos", "long noise bursts, AMADEUS", "long noise bursts, Pylos"):
        d = c[label]
        fmt = "o-" if label.startswith("neutrino") else "^--"
        ax.errorbar(d.snr_inj, 100 * d.frac, yerr=(100 * np.clip(d.frac - d.lo, 0, None), 100 * np.clip(d.hi - d.frac, 0, None)),
                    fmt=fmt, ms=3.5, lw=1.0, color=colour[label.split(", ")[1]], capsize=1.5, label=label)
        print(f"{label}: n {d.n.iloc[0]} per strength; found [%] " + " ".join(f"{100 * v:.1f}" for v in d.frac))
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 104)
    ax.set_xlabel("peak SNR")
    ax.set_ylabel("injected pulses found [%]")
    ax.legend(loc="lower right")
    print("->", style.save(fig, "ch5/ch5_efficiency"))


if __name__ == "__main__":
    main()
