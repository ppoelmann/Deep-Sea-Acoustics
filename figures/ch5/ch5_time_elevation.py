"""Figure fig:ch5-time-elevation: arrival time and elevation of recovered neutrino pulses (Section 5.2.4).

Left: arrival time of the event minus the time of the pressure peak of the injected pulse, in bins of
one sample (1/144 kHz). Right: elevation from the vertical pairs of storey 6 minus the true elevation
of the injected plane wave, bins of 0.25 degree. Fraction of the found pulses, at peak SNR 5, 10 and
30; 40 far-field neutrino pulses per peak SNR, injected as plane waves from random directions into
six-hydrophone noise of storey 6.

Input: the per-job csv files (amadeus_*.csv; columns found, klasse, snr_inj, dt_us, elev6, elev_waar)
of the injection run onzekerheid_catalogus_2026-12-11.py of the research repository (Condor CPU jobs
of 11 Dec 2026). That run is not a step of this repository; this script only plots its output.

Usage
    python figures/ch5/ch5_time_elevation.py --parts DIR
Output: <ACOUSTICS_FIGURES>/ch5/ch5_time_elevation.{png,pdf}
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustics import style

SNR = [5.0, 10.0, 30.0]
COLOURS = ["#9ecae1", "#4292c6", "#08306b"]
SAMPLE_US = 1e6 / 144000


def read(parts, pattern):
    files = sorted(glob.glob(os.path.join(parts, pattern)))
    files = [f for f in files if "test" not in os.path.basename(f)]
    if not files:
        raise FileNotFoundError(f"no {pattern} in {parts}")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return d[d.found & (d.klasse == "puls")].copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--parts", required=True, help="folder of the injection run (amadeus_*.csv)")
    a = ap.parse_args()
    d = read(a.parts, "amadeus_*.csv")
    d["dth"] = d.elev6 - d.elev_waar
    style.setup()
    fig, ax = plt.subplots(1, 2, figsize=style.figsize("full", 0.36))
    bt = (np.arange(-7, 8) - 0.5) * SAMPLE_US
    be = np.arange(-3, 3.001, 0.25)
    for s, k in zip(SNR, COLOURS):
        g = d[d.snr_inj == s]
        e = g.dth.dropna()
        ax[0].hist(g.dt_us, bins=bt, weights=np.full(len(g), 1 / len(g)), histtype="step", color=k, lw=1.3,
                   label=fr"$\mathrm{{SNR_p}} = {s:g}$")
        ax[1].hist(e, bins=be, weights=np.full(len(e), 1 / len(e)), histtype="step", color=k, lw=1.3)
        print(f"SNR_p {s:4g}: n {len(g)}, dt median {g.dt_us.median():+.1f} us, 68 % of |dt| {g.dt_us.abs().quantile(.68):.1f} us; "
              f"elevation n {len(e)}, median {e.median():+.2f} deg, 68 % of |dtheta| {e.abs().quantile(.68):.2f} deg")
    ax[0].set_xlabel(r"$t_\mathrm{rec} - t_\mathrm{inj}$ [$\mu$s]")
    ax[0].set_ylabel("fraction of pulses")
    ax[1].set_xlabel(r"$\theta_\mathrm{rec} - \theta_\mathrm{inj}$ [$^\circ$]")
    ax[1].set_ylabel("fraction of pulses")
    ax[0].set_xlim(bt[0], bt[-1])
    ax[1].set_xlim(be[0], be[-1])
    ax[0].legend(loc="upper left")
    print("->", style.save(fig, "ch5/ch5_time_elevation"))


if __name__ == "__main__":
    main()
