"""Neutrino pulses, the matched filter and the neutrino cluster (Chapters 5 and 6).

Simulated pulses
    The JASPER tables hold the pressure pulse of a hadronic shower for 28 energies on a grid of
    distance r from the shower axis and position z along it (z = 0 is the plane of the pancake),
    2360 samples at 144 kHz.

Matched filter
    A bank of templates is correlated with the data in the frequency domain, every frequency
    weighted by the noise spectrum of the segment itself. The output is in units of its own
    standard deviation (MF SNR). The optimal SNR rho_opt of a pulse is the MF SNR that a filter
    with the exact pulse as template would reach.

DeepExtractor hits
    Events of the DE SNR trace with the descriptors of the catalogue.

Neutrino cluster
    The highest-density region in the plane (log Q, log cycles) that holds 85 % of the simulated
    far-field pulses found in the recorded noise of a site.
"""
import glob
import os
import re

import numpy as np
from scipy.signal import find_peaks, welch
from scipy.stats import gaussian_kde

from acoustics.transients import separation as de
from acoustics.transients import events

FS = 144000.0
BAND = (1000.0, 70000.0)
MATCH_TOLERANCE_S = 5e-3        # a pulse counts as found with a hit within 5 ms
MF_MERGE_S = 0.010              # MF hits are local maxima at least 10 ms apart
MF_MIN_SNR = 3.0
DE_MERGE_S = 0.010
FAR_FIELD_R = 300.0             # m
FAR_FIELD_DEG = 5.0             # out of the plane of the pancake
CLUSTER_FRACTION = 0.85
TEMPLATE_SAMPLES = 2360


# --- simulated pulses ------------------------------------------------------------------------

def jasper_files(directory):
    """{'1e10GeV': path, ...} sorted by energy."""
    out = {}
    for f in glob.glob(os.path.join(directory, "JASPER_rztptab_*_resampled_144kHz.bin")):
        m = re.search(r"rztptab_([0-9]+e[0-9]+)GeV", os.path.basename(f))
        if m:
            out[m.group(1) + "GeV"] = f
    return dict(sorted(out.items(), key=lambda kv: float(kv[0][:-3])))


def load_jasper(path):
    """Pulses of one energy as an array (n_r, n_z, n_t) plus the r and z values in m.

    The file is a flat float64 table with columns (r, z, t, p), t varying slowest and r fastest.
    The grid differs per energy and is read from the data.
    """
    table = np.fromfile(path, dtype=np.float64).reshape(-1, 4)
    r, z, t = np.unique(table[:, 0]), np.unique(table[:, 1]), np.unique(table[:, 2])
    if len(r) * len(z) * len(t) != table.shape[0]:
        raise ValueError(f"{path}: {table.shape[0]} rows, grid {len(r)} x {len(z)} x {len(t)}")
    return table[:, 3].reshape(len(t), len(z), len(r)).transpose(2, 1, 0), r, z


def is_far_field(r, z, max_deg=FAR_FIELD_DEG):
    """At least 300 m from the shower and less than ``max_deg`` out of the plane of the pancake."""
    return r >= FAR_FIELD_R and np.degrees(np.arctan2(abs(z), r)) < max_deg


def load_templates(paths):
    """{name: waveform} from raw float64 files of 2360 samples (the ACoRNE templates)."""
    t = {os.path.basename(p)[:-4]: np.fromfile(p, dtype=np.float64) for p in paths}
    for k, v in t.items():
        if len(v) != TEMPLATE_SAMPLES or not np.isfinite(v).all():
            raise ValueError(f"template {k}: {len(v)} samples")
    return t


def scramble(x, seed):
    """Gaussian noise with the spectrum of x: the same amplitudes with random phases."""
    X = np.fft.rfft(x)
    phase = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(X))
    phase[0] = 0
    phase[-1] = 0
    return np.fft.irfft(np.abs(X) * np.exp(1j * phase), n=len(x))


# --- matched filter --------------------------------------------------------------------------

def noise_spectrum(x, n):
    """E|X_k|^2 on the rfft grid of length n, from a Welch estimate of x."""
    f, p = welch(x, fs=FS, nperseg=4096, noverlap=2048)
    fk = np.fft.rfftfreq(n, 1 / FS)
    return np.maximum(np.interp(fk, f, p) * FS * n / 2, 1e-30), fk


def band_mask(fk):
    return (fk >= BAND[0]) & (fk <= BAND[1])


def rho_opt(h, n, S, m):
    """Optimal SNR of waveform h against the noise spectrum S over the band m."""
    H = np.fft.rfft(h, n)
    w = np.where(m, 2.0, 0.0)
    return float(np.sqrt(np.sum(w * np.abs(H) ** 2 / S)))


class TemplateBank:
    """Templates in the frequency domain, whitened again for every segment."""

    def __init__(self, templates, n, device="cpu"):
        import torch
        self.torch, self.device, self.n = torch, device, n
        self.names = list(templates)
        T = np.stack([np.pad(templates[k], (0, n - len(templates[k]))) for k in self.names])
        self.H = torch.fft.rfft(torch.as_tensor(T, dtype=torch.float64, device=device), dim=1)
        self.peak = np.array([int(np.argmax(np.abs(templates[k]))) for k in self.names])

    def snr(self, x, S, m, batch=64):
        """MF SNR per sample: the largest |output| over the bank in units of its standard deviation,
        plus the index of the template that gives it."""
        torch = self.torch
        X = torch.fft.rfft(torch.as_tensor(x, dtype=torch.float64, device=self.device))
        Si = torch.as_tensor(np.where(m, 1.0 / S, 0.0), dtype=torch.float64, device=self.device)
        w = torch.as_tensor(np.where(m, 2.0, 0.0), dtype=torch.float64, device=self.device)
        best = torch.zeros(self.n, dtype=torch.float64, device=self.device)
        arg = torch.zeros(self.n, dtype=torch.long, device=self.device)
        for i in range(0, len(self.names), batch):
            H = self.H[i:i + batch]
            norm = torch.sqrt((w * H.abs() ** 2 * Si).sum(1, keepdim=True))
            y = torch.fft.irfft(X[None] * H.conj() * Si, n=self.n, dim=1) * self.n / norm
            a, j = y.abs().max(0)
            better = a > best
            best = torch.where(better, a, best)
            arg = torch.where(better, j + i, arg)
        return best.cpu().numpy(), arg.cpu().numpy()

    def hits(self, snr, arg, threshold=MF_MIN_SNR):
        """(sample of the pulse peak, MF SNR) of the local maxima above ``threshold``, at least 10 ms apart."""
        k, _ = find_peaks(snr, height=threshold, distance=max(1, int(MF_MERGE_S * FS)))
        return [(int(i + self.peak[arg[i]]), float(snr[i])) for i in k]


def best_near(hits, i_true, tolerance_s=MATCH_TOLERANCE_S):
    """Largest statistic of the hits within the tolerance of sample i_true, 0 if there is none."""
    tol = tolerance_s * FS
    v = [s for (i, s, *_) in hits if abs(i - i_true) <= tol]
    return max(v) if v else 0.0


def best_hit(hits, i_true, tolerance_s=MATCH_TOLERANCE_S):
    """The hit with the largest statistic within the tolerance of i_true, or None."""
    tol = tolerance_s * FS
    v = [h for h in hits if abs(h[0] - i_true) <= tol]
    return max(v, key=lambda h: h[1]) if v else None


# --- DeepExtractor hits ----------------------------------------------------------------------

def de_hits(x, model, scaler, cfg, device="cpu", n_on=events.N_ON, n_off=events.N_OFF):
    """Events of DeepExtractor in a segment at 144 kHz.

    Returns the hits as (sample of the peak, DE SNR, descriptors), the residual and the
    estimated background.
    """
    bg, res, _ = de.separate(x, model, scaler, cfg, fs=FS, device=device)
    snr, env, _, r_band, _ = de.snr_trace(bg, res, fs=FS)
    env_h = events.hilbert_envelope(r_band)
    hits = []
    for i0, i1, ip in events.hysteresis_events(env, FS, n_on=n_on, n_off=n_off):
        hits.append((int(ip), float(snr[ip]), events.describe(r_band, FS, i0, i1, env_h, band_hz=de.BAND)))
    return hits, res, bg


def merge_hits(hits, merge_s=DE_MERGE_S):
    """Hits closer than ``merge_s`` become one, the one with the largest statistic."""
    if not hits:
        return []
    hits = sorted(hits, key=lambda h: h[0])
    out, group = [], [hits[0]]
    for h in hits[1:]:
        if h[0] - group[-1][0] > merge_s * FS:
            out.append(max(group, key=lambda q: q[1]))
            group = [h]
        else:
            group.append(h)
    out.append(max(group, key=lambda q: q[1]))
    return out


# --- neutrino cluster ------------------------------------------------------------------------

class NeutrinoCluster:
    """Highest-density region of found pulses in the plane (log10 Q, log10 cycles).

    A Gaussian kernel density (Scott bandwidth) is fitted on the pulses; the region is where the
    density is at least its value at the (1 - fraction) quantile of the pulses themselves.
    """

    def __init__(self, q, cycles, fraction=CLUSTER_FRACTION):
        X = np.c_[np.log10(q), np.log10(cycles)].T
        self.kde = gaussian_kde(X)
        self.level = float(np.quantile(self.kde(X), 1 - fraction))
        self.n = X.shape[1]

    def contains(self, q, cycles, chunk=200000):
        """Boolean array, False for values <= 0 or NaN."""
        q, cycles = np.asarray(q, float), np.asarray(cycles, float)
        ok = (q > 0) & (cycles > 0) & np.isfinite(q) & np.isfinite(cycles)
        out = np.zeros(len(q), bool)
        X = np.c_[np.log10(q[ok]), np.log10(cycles[ok])]
        inside = np.empty(len(X), bool)
        for k in range(0, len(X), chunk):
            inside[k:k + chunk] = self.kde(X[k:k + chunk].T) >= self.level
        out[ok] = inside
        return out

    @classmethod
    def from_injections(cls, table, max_deg=2.0, min_snr=events.DE_SNR_CUT, max_f_peak=40e3):
        """Cluster from a table of injections with columns r, z, found, q, cyc_10db, f_peak, snr_meas.

        The pulses are the found far-field pulses less than ``max_deg`` out of the plane, with a
        peak frequency below 40 kHz and a DE SNR of at least 5.
        """
        sel = cls.pulses(table, max_deg, min_snr, max_f_peak)
        return cls(table["q"][sel], table["cyc_10db"][sel])

    @staticmethod
    def pulses(table, max_deg=2.0, min_snr=events.DE_SNR_CUT, max_f_peak=40e3):
        """Boolean mask of the rows of an injection table that the cluster is drawn on (see from_injections)."""
        angle = np.degrees(np.arctan2(np.abs(table["z"]), table["r"]))
        return ((table["r"] >= FAR_FIELD_R) & (angle < max_deg) & table["found"].astype(bool)
                & (table["q"] > 0) & (table["cyc_10db"] > 0) & (table["f_peak"] < max_f_peak)
                & (table["snr_meas"] >= min_snr))


# Arrival elevation of neutrino pulses at a storey (Section 5.4.2, own geometric estimate). Neutrino
# directions uniform in cos(zenith) over the upper hemisphere with a flat azimuth (as Baetsen 2025,
# Sec. 4.3); interaction vertex uniform within R of the storey and inside the water (sea surface
# SURFACE_ABOVE_M above the storey, sea floor FLOOR_BELOW_M below it); a pulse reaches the storey when
# the storey lies within 2 degrees of the plane of the pancake; straight rays, no refraction,
# attenuation or energy weighting. FLOOR_BELOW_M = 275 m is the value used for the thesis figures
# (Aguilar et al. 2011 give 305 m for storey 6; the difference changes the shares by less than 1 point).
SURFACE_ABOVE_M = 2200.0
FLOOR_BELOW_M = 275.0
PANCAKE_DEG = 2.0


def arrival_elevations(n=6_000_000, radius_m=2000.0, seed=2, floor_below_m=FLOOR_BELOW_M,
                       surface_above_m=SURFACE_ABOVE_M):
    """Elevations (degrees, positive from above) of the simulated pulses that reach the storey."""
    rng = np.random.default_rng(seed)
    c = rng.uniform(0, 1, n)
    s = np.sqrt(1 - c ** 2)
    ph = rng.uniform(0, 2 * np.pi, n)
    nu = np.stack([s * np.cos(ph), s * np.sin(ph), -c], 1)
    v = rng.uniform(-1, 1, (n, 3)) * radius_m
    m = (np.linalg.norm(v, axis=1) < radius_m) & (v[:, 2] > -floor_below_m) & (v[:, 2] < surface_above_m)
    v, nu = v[m], nu[m]
    r = np.linalg.norm(v, axis=1)
    u = -v / r[:, None]
    k = np.degrees(np.arcsin(np.abs((u * nu).sum(1)))) < PANCAKE_DEG
    return np.degrees(np.arcsin(v[k, 2] / r[k]))
