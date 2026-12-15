"""Figure 3.15 (fig:ch3-filter-opname): one recording with the timeslices that the clean mask accepts
(green) and rejects (red).

Run 35356, data block 1 (a recording of about 9 s; a new block starts after a gap of more than 1 s),
hydrophone 12880 of storey 6. A timeslice is clean when it passes the three tests of the clean mask
on this hydrophone (:func:`acoustics.data.filter_flags`: HF level, Gaussian shape, rate of change,
with the fixed limits over the whole archive; the rate of change is taken over all timeslices of
the run). Pressure: median of the recording removed, flat sensitivity of -147.9 dB re 1 V/uPa (mean
of the HTI calibration below 18 kHz); drawn as the envelope (minimum and maximum) per 64 samples.

Input: the extracted run (``ACOUSTICS_EXTRACTED``, :func:`acoustics.data.load_run`).

Usage: python figures/ch3/ch3_filter_recording.py [--run Antares_035356] [--block 1]
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from acoustics import data, style

SENSOR = 12880
SENSITIVITY_DB = 147.9      # dB re 1 V/uPa, mean of the HTI calibration below 18 kHz
RECORDING_GAP_S = 1.0
ENVELOPE_STEP = 64          # samples per envelope point (keeps the peaks)
CLEAN_COLOUR, REJECTED_COLOUR = "#1b7837", "#c62828"


def recording(run, block):
    """Timeslices of one hydrophone in one data block: (pressure in mPa (n, samples), clean flags (n,))."""
    wf = np.asarray(run.waveforms[run.index(SENSOR)], dtype=np.float64)
    hf_ok, gauss_ok, roc_ok = data.filter_flags(wf, run.fs, run.vscale)
    clean = hf_ok & gauss_ok & roc_ok
    t = run.blocks[:, 0]
    blk = np.concatenate([[0], np.cumsum(np.diff(t) > RECORDING_GAP_S)])
    idx = np.flatnonzero(blk == block)
    X = wf[idx[0]:idx[-1] + 1]
    X = (X - np.median(X)) * run.vscale * 10 ** (SENSITIVITY_DB / 20) * 1e-6 * 1e3
    return X, clean[idx]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="Antares_035356", help="run name or directory")
    ap.add_argument("--block", type=int, default=1, help="data block (recording) of the run")
    a = ap.parse_args()
    run = data.load_run(a.run, mmap=True)
    X, clean = recording(run, a.block)
    n = X.shape[1]

    style.setup()
    fig, ax = plt.subplots(figsize=style.figsize("full", 0.36))
    for j in range(len(X)):
        x = X[j][: n // ENVELOPE_STEP * ENVELOPE_STEP].reshape(-1, ENVELOPE_STEP)
        t = (j * n + np.arange(x.shape[0]) * ENVELOPE_STEP) / run.fs
        first = j in (np.argmax(clean), np.argmin(clean))
        label = ("clean" if clean[j] else "rejected") if first else None
        ax.fill_between(t, x.min(1), x.max(1), color=CLEAN_COLOUR if clean[j] else REJECTED_COLOUR, lw=0.25,
                        label=label)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("pressure [mPa]")
    ax.set_xlim(0, len(X) * n / run.fs)
    handles, labels = ax.get_legend_handles_labels()
    order = np.argsort(labels)
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper right", ncol=2,
              columnspacing=1.0, handlelength=1.0)
    print(f"{run.name} block {a.block}: {len(X)} timeslices ({len(X) * n / run.fs:.1f} s), "
          f"{int((~clean).sum())} rejected; largest |p| {np.abs(X).max():.0f} mPa")
    print("->", style.save(fig, "ch3/ch3_filter_recording"))


if __name__ == "__main__":
    main()
