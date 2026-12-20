"""Shared figure style of the thesis.

Every figure uses the same fonts, sizes and colours. Figures are bare: no title,
no text or guide lines inside the plot area, a legend only for the data curves.

Typical use in a figure script::

    from acoustics import style
    style.setup()
    fig, ax = plt.subplots(figsize=style.figsize("full", 0.55))
    ax.plot(f_khz, psd, color=style.SEA_STATE_COLOUR[3], label="SS3")
    style.psd_axes(ax)
    style.save(fig, "ch4/psd_per_sea_state")

Conventions
    frequency   kHz on a log axis, 1 to 100 kHz for spectra
    level       dB re 1 uPa^2/Hz
    below 3 kHz the analogue high-pass filter of AMADEUS removes most of the
                signal; measured spectra are shaded there (unreliable_band)
    elevation   0 deg horizontal, +90 deg from above, -90 deg from below
    sea state   SS0 (calm, blue) to SS6 (rough, red)
"""
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = os.environ.get("ACOUSTICS_FIGURES", "output/figures")

TEXT_WIDTH_IN = 6.2  # width of the text block of the thesis
_WIDTH = {"full": 1.0, "two_thirds": 0.67, "half": 0.49, "third": 0.32}

SEA_STATE_COLOUR = {0: "#2b6cb0", 1: "#4a5fb5", 2: "#6d53b0", 3: "#8f48a3",
                    4: "#b03f8a", 5: "#c93a64", 6: "#d62f2f"}
SEA_STATE_WIND_KN = {0: (0, 3), 1: (4, 6), 2: (7, 10), 3: (11, 16),
                     4: (17, 21), 5: (22, 27), 6: (28, None)}
SITE_COLOUR = {"amadeus": "#2a6fdb", "pylos": "#c2410c"}

MODEL_COLOUR = {"isotropic": "#666666", "surface": "#c0392b", "notch": "#1f7db6",
                "lobe": "#d4a017", "lobe_above": "#6a3d9a"}
MODEL_LABEL = {"isotropic": "isotropic", "surface": "surface noise", "notch": "notch",
               "lobe": "symmetric horizontal lobe", "lobe_above": "asymmetric horizontal lobe"}
PLANE_WAVE_COLOUR = MODEL_COLOUR["lobe_above"]

DATA = "#08306b"
GREY = "#666666"
HIGHPASS_KHZ = 3.0
PSD_LABEL = r"PSD [dB re 1 $\mu$Pa$^2$/Hz]"
FREQ_LABEL = "frequency [kHz]"
ELEV_LABEL = r"elevation [$^\circ$]"


def setup():
    """Fonts, sizes and spines; call once at the top of a figure script."""
    mpl.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "lines.linewidth": 1.2, "legend.frameon": False, "legend.handlelength": 1.6,
        "figure.dpi": 150, "savefig.dpi": 300, "figure.constrained_layout.use": True,
        "pdf.fonttype": 42,
    })


def figsize(width="full", aspect=0.6):
    """Figure size in inches at the printed width, so font sizes are physical."""
    w = TEXT_WIDTH_IN * _WIDTH[width]
    return (w, w * aspect)


def psd_axes(ax, fmin=1.0, fmax=100.0, ymin=15, ymax=75, xlabel=True, ylabel=True):
    """Standard spectrum axes: log frequency in kHz, level in dB re 1 uPa^2/Hz."""
    ax.set_xscale("log")
    ax.set_xlim(fmin, fmax)
    ax.set_ylim(ymin, ymax)
    ticks = [x for x in (1, 2, 3, 5, 10, 20, 30, 50, 100) if fmin <= x <= fmax]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(x) for x in ticks])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_yticks(np.arange(int(np.ceil(ymin / 10) * 10), ymax + 1, 10))
    if xlabel:
        ax.set_xlabel(FREQ_LABEL)
    if ylabel:
        ax.set_ylabel(PSD_LABEL)


def unreliable_band(ax, upto_khz=HIGHPASS_KHZ):
    """Light grey background below the pass band of the AMADEUS read-out."""
    ax.axvspan(ax.get_xlim()[0], upto_khz, color="0.90", lw=0, zorder=0)


def appendix_axes(fig):
    """Axes and grid of the appendix figures: tick labels on every y axis and a light grid behind the data.

    The figures of the main text stay bare; the appendix scripts call this just before they save.
    """
    for ax in fig.axes:
        ax.grid(True, which="major", color="0.88", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(labelleft=True)


def save(fig, name, **kw):
    """Write <OUTPUT_DIR>/<name>.png and .pdf (keywords go to savefig); returns the path without extension."""
    path = os.path.join(OUTPUT_DIR, name)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", **kw)
    plt.close(fig)
    return path
