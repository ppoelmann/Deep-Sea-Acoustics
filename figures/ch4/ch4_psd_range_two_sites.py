"""Figure 4.3 (fig:ch4-range-antares, fig:ch4-range-pylos): spread of the spectra per sea state at both sites.

Top row ANTARES (one spectrum per run, storey 6 of IL07), bottom row Pylos (one spectrum per 10 s
segment), sea states 0, 2, 4 and 6, 3 to 25 kHz. Line: median; dark band: 10th to 90th percentile;
light band: lowest to highest spectrum. Grey line: the noise of the instrument; ANTARES the inherent
noise of an HTI hydrophone (Kiessling 2013, Fig. 4.25), Pylos the recorder in the tank without a
source (``data/pylos_recorder_noise_tank_2017.csv``, corrected response, running median over 21 bins).

Input: ``output/psd_amadeus_per_run.npz`` (``pipeline/psd.py amadeus-merge``) with the sea state of
the run conditions, and ``output/pylos_spectra_per_segment.npz`` (``pipeline/psd.py pylos-merge``)
with the TNO correction.

Usage: python figures/ch4/ch4_psd_range_two_sites.py [--amadeus NPZ] [--pylos NPZ]
"""
import argparse
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np

from acoustics import data, psd, style

SEA_STATES = (0, 2, 4, 6)
STOREY6 = 1288


def recorder_noise():
    """Pylos recorder in the tank (corrected level), smoothed with a running median over 21 bins, 3 to 25 kHz."""
    e = np.loadtxt(os.path.join(data.DATA_DIR, "pylos_recorder_noise_tank_2017.csv"), delimiter=",", skiprows=1)
    sm = np.array([np.median(e[max(i - 10, 0):i + 11, 2]) for i in range(len(e))])
    m = (e[:, 0] >= 3) & (e[:, 0] <= 25)
    return e[m, 0], sm[m]


def site_rows(amadeus_path, pylos_path):
    """Per site: (name, frequencies in kHz, [spectra of each sea state in SEA_STATES], grey line)."""
    z = np.load(amadeus_path)
    fa = z["freqs"] / 1e3
    level = psd.storey_level(z["psd_clean_median"], z["sensors"], STOREY6)
    _, ssa = psd.run_wind_sea_state(z["run_num"])
    sa = (fa >= 3) & (fa <= 25)
    oka = np.isfinite(level[:, 100])
    sp = np.load(pylos_path)
    fp, Lp = psd.pylos_band(sp, 3000, 25000)
    okp = sp["n_clean"] > 0
    ssp = sp["sea_state"]
    return (("ANTARES", fa[sa], [level[oka & (ssa == s)][:, sa] for s in SEA_STATES], psd.HTI_SELF_NOISE),
            ("Pylos", fp, [Lp[okp & (ssp == s)] for s in SEA_STATES], recorder_noise()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--amadeus", default="output/psd_amadeus_per_run.npz")
    ap.add_argument("--pylos", default="output/pylos_spectra_per_segment.npz")
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN rows of runs without a clean timeslice

    style.setup()
    fig, axs = plt.subplots(2, 4, figsize=style.figsize("full", 0.56), sharex=True, sharey=True)
    for r, (site, f, spectra_ss, grey) in enumerate(site_rows(a.amadeus, a.pylos)):
        i5 = np.argmin(abs(f - 5))
        for i, (s, D) in enumerate(zip(SEA_STATES, spectra_ss)):
            ax, c = axs[r, i], style.SEA_STATE_COLOUR[s]
            ax.fill_between(f, np.nanmin(D, 0), np.nanmax(D, 0), color=c, alpha=0.15, lw=0)
            ax.fill_between(f, np.nanpercentile(D, 10, 0), np.nanpercentile(D, 90, 0), color=c, alpha=0.35, lw=0)
            ax.plot(f, np.nanmedian(D, 0), color=c, label=f"SS{s}")
            ax.plot(*grey, color=style.GREY, lw=0.9)
            style.psd_axes(ax, fmin=3, fmax=25, ymin=25, ymax=85, xlabel=(r == 1), ylabel=False)
            if r == 0:
                ax.legend(loc="upper right", handlelength=1.0)
            q = np.nanpercentile(D[:, i5], [0, 10, 50, 90, 100])
            print(f"{site} SS{s}: {len(D)} spectra; 5 kHz min / p10 / median / p90 / max: "
                  + " / ".join(f"{x:.1f}" for x in q))
    fig.supylabel(style.PSD_LABEL, fontsize=9)
    print("->", style.save(fig, "ch4/ch4_psd_range_two_sites"))


if __name__ == "__main__":
    main()
