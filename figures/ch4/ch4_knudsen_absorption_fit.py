"""Figure 4.4 (fig:ch4-knudsen-abs): fit of a floor plus Knudsen noise with absorption, shown per sea state.

Model of Section 4.1 (:func:`acoustics.spectra.noise_model`): a floor N5 (f / 5 kHz)^-a that does
not depend on the wind plus Knudsen noise W5 (v / 10 kn)^n (f / 5 kHz)^-1.7 after the absorption of
surface noise over the depth of the hydrophone (2.2 km at ANTARES, 0.85 km at Pylos). The four
parameters are fitted by least squares in dB to the median spectra per 2 kn of wind (at least 15 runs
or 500 segments per bin), 5 to 25 kHz. The figure shows, for ANTARES storey 6 (left) and Pylos
(right), the median spectrum of every sea state (solid) and the fitted model at the median wind speed
of that sea state (dashed).

Input: ``output/psd_amadeus_per_run.npz`` (``pipeline/psd.py amadeus-merge``) with the wind and sea
state of the run conditions, and ``output/pylos_spectra_per_segment.npz`` (``pipeline/psd.py
pylos-merge``: ERA5 wind interpolated to the segment, sea state of the nearest hour) with the TNO
correction.

Usage: python figures/ch4/ch4_knudsen_absorption_fit.py [--amadeus NPZ] [--pylos NPZ]
"""
import argparse
import warnings

import matplotlib.pyplot as plt
import numpy as np

from acoustics import psd, spectra, style

STOREY6 = 1288
MIN_COUNT = {"ANTARES": 15, "Pylos": 500}     # runs or segments per wind bin


def site_data(amadeus_path, pylos_path):
    """Per site: frequencies in kHz (5 to 25), spectra, wind speed in kn, sea state, depth in km."""
    z = np.load(amadeus_path)
    f = z["freqs"] / 1e3
    sel = (f >= 5) & (f <= 25)
    level = psd.storey_level(z["psd_clean_median"], z["sensors"], STOREY6)[:, sel]
    kn, ss = psd.run_wind_sea_state(z["run_num"])
    sp = np.load(pylos_path)
    fp, Lp = psd.pylos_band(sp, 5000, 25000)
    ok = sp["n_clean"] > 0
    vp = np.where(ok, sp["wind_kn"], np.nan)
    ssp = np.where(ok, sp["sea_state"], -1)
    return {"ANTARES": (f[sel], level, kn, ss, spectra.DEPTH_KM["amadeus"]),
            "Pylos": (fp, Lp, vp, ssp, spectra.DEPTH_KM["pylos"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--amadeus", default="output/psd_amadeus_per_run.npz")
    ap.add_argument("--pylos", default="output/pylos_spectra_per_segment.npz")
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN rows of runs without a clean timeslice

    style.setup()
    fig, axs = plt.subplots(1, 2, figsize=style.figsize("full", 0.46), sharey=True)
    for ax, (site, (f, L, v, ss, h)) in zip(axs, site_data(a.amadeus, a.pylos).items()):
        V, M, n = spectra.median_per_wind(L, v, MIN_COUNT[site])
        p, rms, worst, crossover = spectra.fit_noise_model(f, V, M, h)
        print(f"{site}: {n} runs/segments in {len(V)} wind bins ({V[0]:.0f} to {V[-1]:.0f} kn): N5 {p[0]:.2f} dB, "
              f"a {p[1]:.2f}, W5 {p[2]:.2f} dB, n {p[3]:.2f}; floor = wind term at {crossover:.1f} kn; "
              f"rms {rms:.2f} dB, largest {worst:.1f} dB")
        v_med = []
        for s in range(7):
            m = (ss == s) & np.isfinite(v) & np.isfinite(L[:, 10])
            v_med.append(np.nanmedian(v[m]))
            ax.plot(f, np.nanmedian(L[m], axis=0), color=style.SEA_STATE_COLOUR[s], label=f"SS{s}")
        model = spectra.noise_model(p, f, np.array(v_med), h)
        for s in range(7):
            ax.plot(f, model[s], color=style.SEA_STATE_COLOUR[s], lw=0.8, ls="--")
        style.psd_axes(ax, fmin=5, fmax=25, ymin=25, ymax=65, ylabel=(ax is axs[0]))
        print(f"{site} median wind per sea state [kn]:", np.round(v_med, 1))
    # legend: SS0 to SS2 in the left column, SS3 to SS6 in the right one (an empty entry as the fourth)
    h, lab = axs[1].get_legend_handles_labels()
    h.insert(3, plt.Line2D([], [], alpha=0))
    lab.insert(3, "")
    axs[1].legend(h, lab, ncol=2, loc="upper right")
    fig.set_layout_engine("tight")
    print("->", style.save(fig, "ch4/ch4_knudsen_absorption_fit"))


if __name__ == "__main__":
    main()
