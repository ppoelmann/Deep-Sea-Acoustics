"""Injection tests of DeepExtractor in Section 5.2.

The mismatch test injects, besides neutrino pulses, twelve noise bursts (band-limited Gaussian
noise under a Gaussian envelope, :func:`acoustics.transients.injections.noise_burst`) that the network has
never seen. They are drawn with seed 2026: centre frequency 5 to 45 kHz, envelope sigma 0.02 to
0.5 ms and bandwidth 3 to 50 kHz, all log-uniform; a burst is kept when its clean Q and number
of cycles are finite and Q > 0. Figures 5.6 and B.3 show some of them.
"""
import numpy as np

from acoustics.transients import injections

FS = injections.FS
N_BURSTS = 12
BURST_SEED = 2026


def mismatch_bursts(n=N_BURSTS, seed=BURST_SEED, fs=FS):
    """{'nb00': dict(g, f0, T, B, q, cyc), ...}, the bursts of the mismatch test in the order drawn."""
    rng = np.random.default_rng(seed)
    out = {}
    while len(out) < n:
        f0 = 10 ** rng.uniform(np.log10(5e3), np.log10(45e3))
        T = 10 ** rng.uniform(np.log10(2e-5), np.log10(5e-4))
        B = 10 ** rng.uniform(np.log10(3e3), np.log10(50e3))
        g = injections.noise_burst(f0, T, B, rng, fs=fs)
        if g is None or len(g) < 16:
            continue
        q, cyc = injections.clean_shape(g, fs=fs)
        if np.isfinite(q) and np.isfinite(cyc) and q > 0:
            out[f"nb{len(out):02d}"] = dict(g=g, f0=f0, T=T, B=B, q=q, cyc=cyc)
    return out


def noise_weighted_mismatch(a, b, f_psd, psd, fs=FS, band=(1e3, 70e3)):
    """Mismatch [%] between two waveforms of equal length (Eq. 5.3 of the thesis, after Dooney et al. 2025).

    100 (1 - match); the match is the maximum over a time shift and a constant phase of
    <a|b> / sqrt(<a|a> <b|b>), with the inner product weighted by 1 / psd inside ``band``.
    ``f_psd``, ``psd``: the spectrum of the noise (interpolated onto the frequencies of the waveforms).
    """
    n = len(a)
    f = np.fft.rfftfreq(n, 1 / fs)
    w = ((f >= band[0]) & (f <= band[1])) / np.interp(f, f_psd, psd)
    A, B = np.fft.rfft(a), np.fft.rfft(b)
    X = np.zeros(n, complex)
    X[:len(A)] = A * np.conj(B) * w
    return 100 * (1 - n * np.abs(np.fft.ifft(X)).max() / np.sqrt((np.abs(A) ** 2 * w).sum() * (np.abs(B) ** 2 * w).sum()))
