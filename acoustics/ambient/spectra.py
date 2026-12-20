"""Models of the ambient-noise spectrum (Chapters 3 and 4).

All levels in dB re 1 uPa^2/Hz, frequencies in kHz unless stated otherwise.

* :func:`knudsen` and :func:`thermal` are the reference curves of Kiessling (2013).
* :func:`absorption_terms` is the absorption of sea water (Ainslie and McColm 1998, in the form
  of Erbe et al. 2022, Eq. 6.9).
* :func:`surface_absorption` is the share of the power of surface noise that is left after
  absorption over the path from a surface of uniform dipole sources to a hydrophone at depth h.
* :func:`noise_model` is the model of Section 4.1: a floor that does not depend on the wind plus
  Knudsen noise that grows with the wind and is reduced by the absorption.
* :func:`crossover_wind` is the wind speed at which the two terms of that model are equal.
* :func:`bootstrap_noise_model` gives the spread of the fit and of the median spectra over
  resamplings of the runs or segments (Table 4.1, error bars of Figure 4.4).
"""
import numpy as np
from scipy.optimize import least_squares

# Conditions at the ANTARES site used for the absorption.
TEMPERATURE_C = 13.2
SALINITY_PSU = 38.0
PH = 8.0
DEPTH_KM = {"amadeus": 2.2, "pylos": 0.85}   # depth of the hydrophones

_MU = np.linspace(1e-3, 1, 3000)            # cosine of the angle from the vertical
_trapz = getattr(np, "trapezoid", None) or np.trapz


def knudsen(f_khz, sea_state):
    """Knudsen spectrum as parametrised by Kiessling (2013), Eq. 3.3."""
    return 44.5 - 17.0 * np.log10(f_khz) + 30.0 * np.log10(1.0 + sea_state)


def thermal(f_khz):
    """Thermal noise after Mellen (1952), as in Kiessling (2013)."""
    return -15.0 + 20.0 * np.log10(f_khz)


def absorption_terms(f_khz, T=TEMPERATURE_C, S=SALINITY_PSU, z=DEPTH_KM["amadeus"], pH=PH):
    """Absorption in dB/km of boric acid, magnesium sulphate and pure water (z in km)."""
    f = np.asarray(f_khz, dtype=float)
    f1 = 0.78 * np.sqrt(S / 35) * np.exp(T / 26)
    f2 = 42 * np.exp(T / 17)
    boric = 0.106 * f1 * f ** 2 / (f1 ** 2 + f ** 2) * np.exp((pH - 8) / 0.56)
    mgso4 = 0.52 * (1 + T / 43) * (S / 35) * f2 * f ** 2 / (f2 ** 2 + f ** 2) * np.exp(-z / 6)
    water = 4.9e-4 * f ** 2 * np.exp(-(T / 27 + z / 17))
    return boric, mgso4, water


def absorption(f_khz, z_km=DEPTH_KM["amadeus"]):
    """Total absorption in dB/km."""
    return np.sum(absorption_terms(f_khz, z=z_km), axis=0)


def surface_absorption(f_khz, h_km):
    """Fraction of the surface-noise power that reaches a hydrophone at depth h after absorption.

    Dipole sources at the surface radiate as cos^2; a source at angle arccos(mu) from the
    vertical is seen over the path h / mu. The absorption is taken at half the depth.
    """
    alpha = absorption(np.asarray(f_khz, dtype=float), h_km / 2)
    return np.array([_trapz(2 * _MU * 10 ** (-a * h_km / _MU / 10), _MU) for a in np.atleast_1d(alpha)])


def noise_model(params, f_khz, wind_kn, h_km, parts=False, surface=None):
    """Noise level for every wind speed (rows) and frequency (columns).

    P(f, v) = N5 (f / 5 kHz)^-a  +  W5 (v / 10 kn)^n (f / 5 kHz)^-1.7 A(f, h)

    params = (N5 in dB, a, W5 in dB, n). With ``parts=True`` the floor alone is returned as well.
    ``surface`` is A(f, h) = :func:`surface_absorption` if it was computed before (it does not depend on
    the parameters, so a fit computes it once).
    """
    n5, a, w5, n = params
    f = np.asarray(f_khz, dtype=float)
    if surface is None:
        surface = surface_absorption(f, h_km)
    floor = 10 ** (n5 / 10) * (f / 5) ** (-a)
    wind = 10 ** (w5 / 10) * (np.asarray(wind_kn)[:, None] / 10) ** n \
        * ((f / 5) ** (-1.7) * surface)[None, :]
    total = 10 * np.log10(floor[None, :] + wind)
    return (total, 10 * np.log10(floor)) if parts else total


def median_per_wind(levels, wind_kn, min_count, bin_kn=2.0, max_kn=40.0):
    """Median spectrum per wind bin of ``bin_kn``; bins with fewer than ``min_count`` spectra are dropped.

    Returns the bin centres, the median spectra and the number of spectra used.
    """
    centres, medians, counts = [], [], []
    for lo in np.arange(0, max_kn, bin_kn):
        m = np.isfinite(wind_kn) & (wind_kn >= lo) & (wind_kn < lo + bin_kn) & np.isfinite(levels[:, 10])
        if m.sum() >= min_count:
            centres.append(lo + bin_kn / 2)
            medians.append(np.nanmedian(levels[m], axis=0))
            counts.append(int(m.sum()))
    return np.array(centres), np.array(medians), int(np.sum(counts))


def fit_noise_model(f_khz, wind_kn, medians, h_km, start=(44, 2, 46, 2)):
    """Least-squares fit in dB of :func:`noise_model` to median spectra per wind bin.

    Returns the parameters, the rms and the largest deviation in dB, and the wind speed at which
    the wind term at 5 kHz equals the floor.
    """
    A = surface_absorption(np.asarray(f_khz, dtype=float), h_km)
    r = least_squares(lambda p: (noise_model(p, f_khz, wind_kn, h_km, surface=A) - medians).ravel(), list(start))
    d = noise_model(r.x, f_khz, wind_kn, h_km, surface=A) - medians
    n5, _, w5, n = r.x
    crossover = 10 * 10 ** ((n5 - (w5 + 10 * np.log10(surface_absorption(np.array([5.0]), h_km)[0]))) / (10 * n))
    return r.x, float(np.sqrt(np.mean(d ** 2))), float(np.abs(d).max()), float(crossover)


def bootstrap_noise_model(f_khz, levels, wind_kn, centres, h_km, n_boot, rng, bin_kn=2.0, fit=True, advance_only=False):
    """Bootstrap of the fit of :func:`fit_noise_model` over the spectra (runs or segments).

    Every resampling draws as many spectra as there are, with replacement, among those with a wind
    speed and a level; takes the median spectrum in the wind bins of the fit (``centres``) and fits
    the model again. Returns the fitted parameters per resampling (n_boot, 4; None with
    ``fit=False``) and the standard deviation over the resamplings of the median per wind bin and
    frequency. With ``advance_only=True`` nothing is computed: the generator is only advanced by the
    ``n_boot`` draws of this data set, and (None, None) is returned.
    """
    good = np.where(np.isfinite(wind_kn) & np.isfinite(levels[:, 10]))[0]
    if advance_only:
        for _ in range(n_boot):
            rng.choice(good, len(good))
        return None, None
    half = bin_kn / 2
    params, medians = [], []
    for _ in range(n_boot):
        j = rng.choice(good, len(good))
        vj = wind_kn[j]
        medians.append(np.array([np.nanmedian(levels[j[(vj >= c - half) & (vj < c + half)]], axis=0) for c in centres]))
        if fit:
            params.append(fit_noise_model(f_khz, centres, medians[-1], h_km)[0])
    return (np.array(params) if fit else None), np.std(np.array(medians), axis=0)


def crossover_wind(params, f_khz, h_km):
    """Wind speed in kn at which the wind term of :func:`noise_model` equals the floor, per frequency.

    Below it the floor is the larger term, above it the wind noise.
    """
    n5, a, w5, n = params
    f = np.asarray(f_khz, dtype=float)
    floor = n5 - 10 * a * np.log10(f / 5)
    wind_at_10kn = w5 - 17 * np.log10(f / 5) + 10 * np.log10(surface_absorption(f, h_km))
    return 10 * 10 ** ((floor - wind_at_10kn) / (10 * n))
