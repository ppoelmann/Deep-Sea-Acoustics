"""Figure fig:ch5-coincidence: one event on the six hydrophones of storey 6 (left) and the share of the
events of hydrophone 1 (12880) that is found on the others, against its DE SNR (right).

Left: the DeepExtractor residual (band 1 to 70 kHz) of the six hydrophones, +-2.2 ms around the event
Antares_041672, t = 10804.227389 s on hydrophone 1; each from the 2.048 s window of the scan around
the event time on that hydrophone, all divided by one common scale (1.2 times the largest |residual|).
Grey band: the largest delay that the geometry of the storey allows (0.796 ms); dashed: the 1.5 ms
within which a partner is searched.
Right: events with a partner within 1.5 ms on all five other hydrophones and on at least three, in 15
logarithmic bins of DE SNR from 1 to 316 (bins with at least 50 events); dotted: at least three by
chance, the other hydrophones' times shifted by +-1 s within the run.

Input: amadeus_1288?.pkl of ``pipeline/catalogue.py``; the extracted run and the network.

Usage
    python figures/ch5/ch5_coincidence.py [--events output/events] [--run Antares_041672 --t 10804.227389]
Output: <ACOUSTICS_FIGURES>/ch5/ch5_coincidence.{png,pdf}, ch5_coincidence_snr.csv
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from acoustics import catalogue, data, deepextractor as de, style

SENSORS = [12880, *catalogue.OTHER_SENSORS]
T_GEOMETRY = 0.796e-3
HALF_S = 2.2e-3


def residuals(run_name, t_event, checkpoint):
    model, scaler, cfg = de.load(checkpoint)
    run = data.load_run(run_name, mmap=True)
    w = int(round(HALF_S * de.FS))
    out = []
    for s in SENSORS:
        clip, i_ev = catalogue.event_window(run, t_event, sensor=s)
        if clip is None:
            raise RuntimeError(f"no window around {t_event} s on {s}")
        _, r, _ = de.separate(clip, model, scaler, cfg, fs=de.FS)
        rb = de.band_limit(r, de.FS)
        out.append(rb[i_ev - w:i_ev + w])
        print(f"hydrophone {s - 12879} ({s}): event at sample {i_ev}; largest |residual| within +-2.2 ms at "
              f"{1e3 * (np.argmax(np.abs(out[-1])) - w) / de.FS:+.3f} ms")
    return np.array(out), np.arange(-w, w) / de.FS * 1e3


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", default="output/events", help="output folder of pipeline/catalogue.py")
    ap.add_argument("--run", default="Antares_041672")
    ap.add_argument("--t", type=float, default=10804.227389, help="event time on hydrophone 1 [s]")
    ap.add_argument("--checkpoint", default=de.DEFAULT_CHECKPOINT)
    a = ap.parse_args()
    cat, _ = catalogue.load(a.events, "amadeus", columns=["run", "t_event_s", "snr_peak"])
    others = [catalogue.load(a.events, "amadeus", sensor=s, columns=["run", "t_event_s"])[0] for s in catalogue.OTHER_SENSORS]
    t, n0 = catalogue.coincidence_table(cat.reset_index(drop=True), others)
    snr = cat.snr_peak.to_numpy()
    for c in (1, 2, 5, 12, 20, 50):
        k = snr >= c
        print(f"DE SNR >= {c}: {k.sum()} events; on all five others {100 * (n0[k] == 5).mean():.1f} %, "
              f"on at least three {100 * (n0[k] >= 3).mean():.1f} %, on none {100 * (n0[k] == 0).mean():.1f} %")
    X, tt = residuals(a.run, a.t, a.checkpoint)
    sc = 1.2 * np.abs(X).max()

    style.setup()
    fig, (a0, a1) = plt.subplots(1, 2, figsize=style.figsize("full", 0.5), gridspec_kw=dict(width_ratios=[1, 1.25]))
    a0.add_patch(Rectangle((-T_GEOMETRY * 1e3, -5.7), 2 * T_GEOMETRY * 1e3, 6.4, color="0.5", alpha=0.35, lw=0, zorder=0))
    for x in (-catalogue.PARTNER_TOL_S * 1e3, catalogue.PARTNER_TOL_S * 1e3):
        a0.axvline(x, color="0.5", ls="--", lw=0.8, zorder=1)
    for q in range(6):
        a0.plot(tt, X[q] / sc - q, color=style.DATA, lw=0.6, zorder=2)
    a0.set_yticks(-np.arange(6))
    a0.set_yticklabels([str(q + 1) for q in range(6)])
    a0.set_ylim(-5.7, 0.7)
    a0.set_xlim(tt[0], tt[-1])
    a0.set_xlabel("time from hydrophone 1 [ms]")
    a0.set_ylabel("hydrophone")
    c = style.SITE_COLOUR["amadeus"]
    a1.plot(t.snr_mid, 100 * t.all5, "o-", color=c, ms=3, label="6 hydrophones")
    a1.plot(t.snr_mid, 100 * t.ge3, "s--", color=c, ms=3, mfc="white", label=r"$\geq$4 hydrophones")
    a1.plot(t.snr_mid, 100 * t.acc_ge3, ":", color="0.5", label=r"$\geq$4 hydrophones, random coincidences")
    a1.set_xscale("log")
    a1.set_ylim(0, 100)
    a1.set_xlim(1, 300)
    a1.set_xlabel("DE SNR on hydrophone 1")
    a1.set_ylabel("events found [%]")
    a1.legend(loc="lower right", bbox_to_anchor=(1.0, 0.21), frameon=False, fontsize="small", handlelength=2.2)
    fig.tight_layout()
    p = style.save(fig, "ch5/ch5_coincidence", dpi=200)
    t.to_csv(p + "_snr.csv", index=False)
    print("->", p)


if __name__ == "__main__":
    main()
