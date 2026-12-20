"""Analytic illustrations of Chapters 2 and 3: noise fields of a vertical pair and the matched filter.

Noise fields (Section 3.3, Figs. 3.9 and 3.10)
    Five models of the directional density F of the noise against mu = sin(elevation):
    isotropic, surface noise (F proportional to mu for mu > 0), a notch (nothing within 45 deg of
    the horizontal plane), a symmetric horizontal lobe (within 3 deg of it) and an asymmetric
    horizontal lobe (0 to 5 deg above it). The coherence of a vertical pair with separation d is
    gamma = 1/2 int F(mu) exp(i k d mu) dmu (Buckingham 2011, Eq. 4a), integrated numerically.
    d = 0.86 m and c = 1541 m/s, the round values of the figures of Chapter 3 (the fit of
    Chapter 4 uses 0.855 m and 1541.2 m/s, :mod:`acoustics.ambient.directionality`).

Matched filter on synthetic noise (Section 2.3, Fig. 2.7; Section 3.2, Fig. 3.6)
    The JASPER pulse of 1e11 GeV at r = 1 km in the plane of maximum emission, stationary
    Gaussian noise with a given one-sided PSD on the rfft grid of 2^20 samples, and the filter
    rho(t) = (s|h_t) / sqrt(h|h) with (a|b) = 4 Re int a~ b~* / S_n df (DC bin left out).
"""
import numpy as np

from acoustics import data
from acoustics.ambient import directionality
from acoustics.neutrino import neutrino

_trapz = getattr(np, "trapezoid", None) or np.trapz

# ---------------------------------------------------------------------------------------------
# Noise fields of a vertical pair
# ---------------------------------------------------------------------------------------------
PAIR_SEPARATION = 0.86      # m
SOUND_SPEED = 1541.0        # m/s
NOTCH_DEG = 45.0            # notch: no sound within this angle of the horizontal plane
LOBE_DEG = 3.0              # symmetric horizontal lobe: within +- this angle
LOBE_ABOVE_DEG = 5.0        # asymmetric horizontal lobe: 0 to this angle above the horizontal plane
FIELDS = ["isotropic", "surface", "notch", "lobe", "lobe_above"]


def field_densities(mu):
    """Directional density F(mu) of the five models (not normalised), as a dict in FIELDS order."""
    e = np.degrees(np.arcsin(mu))
    return {
        "isotropic": np.ones_like(mu),
        "surface": np.where(mu > 0, mu, 0.0),
        "notch": np.where(np.abs(e) > NOTCH_DEG, 1.0, 0.0),
        "lobe": np.where(np.abs(e) < LOBE_DEG, 1.0, 0.0),
        "lobe_above": np.where((e > 0) & (e < LOBE_ABOVE_DEG), 1.0, 0.0),
    }


def normalise_density(F, mu):
    """F scaled so that 1/2 int F dmu = 1 (coherence 1 at zero frequency)."""
    return F / (0.5 * _trapz(F, mu))


def field_coherence(F, mu, x):
    """Complex coherence 1/2 int F(mu) exp(i x mu) dmu for every x = k d; F must be normalised."""
    return 0.5 * _trapz(F[None, :] * np.exp(1j * np.asarray(x)[:, None] * mu[None, :]), mu, axis=1)


def closed_form_coherence(name, x):
    """Closed forms of the coherence of the five models (equations of Section 3.3), x = k d."""
    if name == "isotropic":
        return np.sin(x) / x
    if name == "surface":
        return directionality.surface_field(x)
    if name == "lobe":
        s = np.sin(np.radians(LOBE_DEG))
        return np.sin(x * s) / (x * s)
    if name == "notch":
        s = np.sin(np.radians(NOTCH_DEG))
        return (np.sin(x) - np.sin(x * s)) / (x * (1 - s))
    a = np.sin(np.radians(LOBE_ABOVE_DEG))
    return (np.exp(1j * x * a) - 1) / (1j * x * a)


# ---------------------------------------------------------------------------------------------
# Matched filter on synthetic noise
# ---------------------------------------------------------------------------------------------
FS = neutrino.FS
PULSE_ENERGY = "1e11GeV"
PULSE_DISTANCE = 1000.0     # m
N_NOISE = 2 ** 20           # samples per noise realisation (7.3 s at 144 kHz)


def illustration_pulse(jasper_dir=data.JASPER_DIR):
    """The JASPER pulse at r nearest 1 km in the plane of maximum emission, cut to 2 ms around its peak.

    Returns (pulse in Pa, half length n0 in samples, r, z). The plane of maximum emission is the z
    index with the largest peak amplitude (z = +6.65 m, not z = 0).
    """
    W, r, z = neutrino.load_jasper(neutrino.jasper_files(jasper_dir)[PULSE_ENERGY])
    i = int(np.argmin(np.abs(r - PULSE_DISTANCE)))
    j = int(np.argmax(np.abs(W[i]).max(axis=1)))
    w = np.asarray(W[i, j], float)
    k = int(np.argmax(np.abs(w)))
    n0 = int(1e-3 * FS)
    return w[k - n0:k + n0 + 1], n0, r[i], z[j]


def template_at_zero(h, n0, n=N_NOISE):
    """The pulse on a circular grid of n samples with its centre at sample 0."""
    h_t0 = np.zeros(n)
    h_t0[np.arange(-n0, n0 + 1) % n] = h
    return h_t0


def gaussian_noise(S, rng, n=N_NOISE):
    """One realisation of stationary Gaussian noise with one-sided PSD S (Pa^2/Hz) on the rfft grid of n samples."""
    amp = np.sqrt(n * FS * S / 2.0)
    X = amp * (rng.standard_normal(len(S)) + 1j * rng.standard_normal(len(S))) / np.sqrt(2.0)
    X[0] = 0.0
    X[-1] = X[-1].real * np.sqrt(2.0)
    return np.fft.irfft(X, n)


def matched_filter(s, h_t0, S, n=N_NOISE):
    """rho(t) = (s|h_t) / sigma for a template with its centre at sample 0 (circular); returns (rho, sigma).

    sigma = sqrt(h|h) is the optimal SNR rho_opt of the template itself.
    """
    dt = 1.0 / FS
    df = FS / n
    weight = np.zeros_like(S)
    weight[1:] = 1.0 / S[1:]
    H = np.fft.rfft(h_t0)
    sigma = np.sqrt(4.0 * df * dt ** 2 * np.sum(np.abs(H) ** 2 * weight))
    out = 2.0 * dt * np.fft.irfft(np.fft.rfft(s) * np.conj(H) * weight, n)
    return out / sigma, sigma
