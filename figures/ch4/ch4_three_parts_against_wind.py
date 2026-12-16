"""Figure 4.15 (fig:ch4-shares): the shares of the noise power against wind speed.

Per data block the two-term fit of storey 6 (Figure 4.14): surface noise a_s, plane wave a_h and the part
that is not shared, a_ns = 1 - a_s - a_h; and the height of the cross-correlation peak between storeys 2 and
3 (15 m), which measures the share of the plane wave without a model. Points: median over the blocks per
3 kn of wind (at least 50 fitted blocks; the peak where at least 30 blocks of the block table have it).
Error bars: 16th to 84th percentile of the median over 1000 bootstrap samples (seed = lower edge of the
wind bin in kn; +100 for the peak).

Input: ``pipeline/two_terms.py blocks`` and ``pipeline/interstorey.py table`` (columns kn, st2_st3_h).

Usage
    python figures/ch4/ch4_three_parts_against_wind.py [--fit output/two_terms_blocks.npz] [--table output/interstorey_blocks.csv]
Output: <ACOUSTICS_FIGURES>/ch4/ch4_three_parts_against_wind.{png,pdf}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from acoustics import style

COLOUR_NOT_SHARED = "0.5"
COLOUR_PEAK = "#9e9ac8"
MIN_BLOCKS = 50
MIN_PEAKS = 30
N_BOOT = 1000


def median_err(v, seed):
    """Median and its distance to the 16th and 84th percentile of the bootstrap medians."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    bs = np.median(v[rng.integers(0, len(v), (N_BOOT, len(v)))], 1)
    md = np.median(v)
    return md, md - np.percentile(bs, 16), np.percentile(bs, 84) - md


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", default="output/two_terms_blocks.npz", help="output of pipeline/two_terms.py blocks")
    ap.add_argument("--table", default="output/interstorey_blocks.csv", help="output of pipeline/interstorey.py table")
    a = ap.parse_args()
    R = np.load(a.fit)
    df = pd.read_csv(a.table)
    peaks = df[df.st2_st3_h.notna() & np.isfinite(df.kn)]
    T = pd.DataFrame({k: R[k] for k in ("run", "ss", "kn", "a_s", "a_h")})
    T["rest"] = 1 - T.a_s - T.a_h
    T = T[np.isfinite(T.kn)]
    rows = []
    for lo in np.arange(0, 36, 3.0):
        d = T[(T.kn >= lo) & (T.kn < lo + 3)]
        if len(d) < MIN_BLOCKS:
            continue
        dp = peaks[(peaks.kn >= lo) & (peaks.kn < lo + 3)].st2_st3_h
        r = dict(kn=lo + 1.5, n=len(d), n_peak=len(dp))
        for k in ("a_s", "a_h", "rest"):
            r[k], r[k + "_lo"], r[k + "_hi"] = median_err(d[k], int(lo))
        if len(dp) >= MIN_PEAKS:
            r["peak"], r["peak_lo"], r["peak_hi"] = median_err(dp, int(lo) + 100)
        else:
            r.update(peak=np.nan, peak_lo=np.nan, peak_hi=np.nan)
        rows.append(r)
    Q = pd.DataFrame(rows)
    for _, r in Q.iterrows():
        print(f"   {r.kn:4.1f} kn: blocks {int(r.n):4d} ({int(r.n_peak)} with the peak); a_s {r.a_s:.3f}, a_h {r.a_h:.3f}, "
              f"a_ns {r.rest:.3f}, peak 15 m {r.peak:.3f}")

    style.setup()
    fig, ax = plt.subplots(figsize=style.figsize("two_thirds", 0.5))
    eb = dict(ms=3, capsize=2, elinewidth=0.8)
    ax.errorbar(Q.kn, Q.a_s, yerr=[Q.a_s_lo, Q.a_s_hi], fmt="-o", color=style.MODEL_COLOUR["surface"], label=r"$a_\mathrm{s}$", **eb)
    ax.errorbar(Q.kn, Q.a_h, yerr=[Q.a_h_lo, Q.a_h_hi], fmt="-o", color=style.PLANE_WAVE_COLOUR, label=r"$a_\mathrm{h}$", **eb)
    ax.errorbar(Q.kn, Q.rest, yerr=[Q.rest_lo, Q.rest_hi], fmt="-o", color=COLOUR_NOT_SHARED, label=r"$a_\mathrm{ns}$", **eb)
    ax.errorbar(Q.kn, Q.peak, yerr=[Q.peak_lo, Q.peak_hi], fmt="o", color=COLOUR_PEAK, label="peak, 15 m", zorder=5, **eb)
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_xlabel("wind speed [kn]")
    ax.set_ylabel("share of the noise power")
    fig.legend(loc="outside upper center", ncol=4, fontsize=10)
    print("->", style.save(fig, "ch4/ch4_three_parts_against_wind"))


if __name__ == "__main__":
    main()
