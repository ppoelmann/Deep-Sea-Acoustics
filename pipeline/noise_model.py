"""Fit of the noise model to the spectra of all runs (Section 4.1, Table 4.1).

The model (:func:`acoustics.ambient.spectra.noise_model`) is a noise floor plus wind noise after absorption.
It is fitted between 5 and 25 kHz to the median spectra per 2 kn of wind, for ANTARES storeys 6, 2 and 22
and for Pylos. A wind bin needs at least 15 runs (ANTARES) or 500 data blocks (Pylos).
The uncertainty of a parameter is its standard deviation over ``--n-boot`` resamplings of the spectra.

Run ``pipeline/psd.py`` first: ``amadeus-merge`` (storey 22 in its own file) and ``pylos-merge``.

Usage
    python pipeline/noise_model.py --out output/noise_model
    python pipeline/noise_model.py --out output/noise_model --sets "ANTARES, storey 6" Pylos

Output: <out>.csv with the rows of Table 4.1 and <out>.npz with the median spectra, their spread and the
parameters of every resampling. A file that exists is not overwritten.
"""
import argparse
import os
import warnings

import numpy as np

from acoustics.ambient import psd, spectra

MIN_COUNT = {"ANTARES": 15, "Pylos": 500}     # runs or data blocks per wind bin
SEED = 20261215                               # one generator serves the four data sets in order
COLUMNS = ("data set,entries,wind bins,N5 [dB],sigma,alpha,sigma,W5 [dB],sigma,n,sigma,rms [dB],largest [dB],"
           "crossover at 5 kHz [kn]")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--amadeus", default="output/psd_amadeus_per_run.npz")
    ap.add_argument("--storey22", default="output/psd_amadeus_st22_per_run.npz")
    ap.add_argument("--pylos", default="output/pylos_spectra_per_segment.npz")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--sets", nargs="+", default=None, help="data sets to fit (default: all four)")
    ap.add_argument("--out", default="output/noise_model", help="output path without extension")
    a = ap.parse_args()
    if os.path.exists(a.out + ".csv"):
        print(f"{a.out}.csv exists, nothing done")
        return
    warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN rows of runs without a clean time slice

    rng = np.random.default_rng(SEED)
    rows, arrays = [], {}
    for name, (f, levels, wind, depth) in psd.knudsen_fit_sets(a.amadeus, a.storey22, a.pylos).items():
        centres, medians, n = spectra.median_per_wind(levels, wind, MIN_COUNT[name.split(",")[0]])
        wanted = a.sets is None or name in a.sets
        # for a set that is left out the generator only advances, so the result of the others does not change
        resampled, sigma = spectra.bootstrap_noise_model(f, levels, wind, centres, depth, a.n_boot, rng,
                                                         advance_only=not wanted)
        if not wanted:
            continue
        p, rms, largest, crossover = spectra.fit_noise_model(f, centres, medians, depth)
        s = resampled.std(0)
        print(f"{name}: {n} spectra, N5 {p[0]:.1f} +- {s[0]:.2f} dB, alpha {p[1]:.2f} +- {s[1]:.2f}, "
              f"W5 {p[2]:.1f} +- {s[2]:.2f} dB, n {p[3]:.2f} +- {s[3]:.2f}, rms {rms:.1f} dB")
        rows.append(f"{name.replace(',', '')},{n},{len(centres)}," + ",".join(f"{x:.3f},{e:.3f}" for x, e in zip(p, s))
                    + f",{rms:.2f},{largest:.1f},{crossover:.1f}")
        key = name.replace(", ", "_").replace(" ", "_")
        arrays.update({f"{key}_wind": centres, f"{key}_freq": f, f"{key}_median": medians, f"{key}_sigma": sigma,
                       f"{key}_params": p, f"{key}_bootstrap_params": resampled})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out + ".npz", **arrays)
    with open(a.out + ".csv", "w") as fh:
        fh.write(COLUMNS + "\n" + "\n".join(rows) + "\n")
    print("->", a.out + ".csv and .npz")


if __name__ == "__main__":
    main()
