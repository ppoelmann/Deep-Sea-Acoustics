"""Figure 4.17 (fig:ch4-lobe-or-wave): part of the coherence not described by a plane wave or by a horizontal lobe, against wind.

Per data block of storey 6 (mean of its three vertical pairs, 1.5 to 9 kHz) two fits, each with the
surface-noise field: a plane wave at elevation -10 to +45 deg, and the asymmetric horizontal lobe from 0 to
theta_A with theta_A from 1 to 45 deg (both in steps of 0.5 deg); least squares on Re and Im with
non-negative shares, best angle per block. Not described = sum |measured - model|^2 / sum |measured|^2 (as in
Figure 4.10). Points: median over the blocks per 3 kn of wind (at least 50 blocks).

Input: ``pipeline/two_terms.py blocks`` (blocks and wind speed) and ``pipeline/coherence.py blocks`` (st6/).

Usage
    python figures/ch4/ch4_lobe_or_wave_wind.py [--fit output/two_terms_blocks.npz] [--blocks output/coherence_blocks]
Output: <ACOUSTICS_FIGURES>/ch4/ch4_lobe_or_wave_wind.{png,pdf}
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from acoustics import directionality as dr, style

WAVE_ANGLES = np.arange(-10, 45.01, 0.5)
LOBE_ANGLES = np.arange(1, 45.01, 0.5)
MIN_BLOCKS = 50


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", default="output/two_terms_blocks.npz", help="output of pipeline/two_terms.py blocks")
    ap.add_argument("--blocks", default="output/coherence_blocks", help="output directory of pipeline/coherence.py blocks")
    a = ap.parse_args()
    R = np.load(a.fit)
    blk = dr.read_blocks(os.path.join(a.blocks, "st6"))
    if not (np.array_equal(blk["run"], R["run"]) and np.array_equal(blk["rec"], R["rec"])):
        raise ValueError(f"{a.fit} was not made from the blocks in {a.blocks}")
    kn = R["kn"]
    u_wave = dr.best_undescribed(blk["f"], blk["G"], dr.plane_wave, WAVE_ANGLES)
    u_lobe = dr.best_undescribed(blk["f"], blk["G"], dr.asymmetric_lobe, LOBE_ANGLES)
    rows = []
    for lo in np.arange(0, 36, 3.0):
        m = np.isfinite(kn) & (kn >= lo) & (kn < lo + 3)
        if m.sum() >= MIN_BLOCKS:
            rows.append((lo + 1.5, np.median(u_wave[m]), np.median(u_lobe[m]), m.sum()))
    Q = np.array(rows)
    for r in Q:
        print(f"{r[0]:4.1f} kn ({int(r[3])} blocks): plane wave {r[1]:5.1f} %, horizontal lobe {r[2]:5.1f} %")

    style.setup()
    fig, ax = plt.subplots(figsize=style.figsize("two_thirds", 0.50))
    ax.plot(Q[:, 0], Q[:, 1], "-o", color=style.PLANE_WAVE_COLOUR, ms=4, label="plane wave")
    ax.plot(Q[:, 0], Q[:, 2], "-o", color=style.DATA, ms=4, label="horizontal lobe")
    ax.set_xlabel("wind speed [kn]")
    ax.set_xlim(0, Q[-1, 0] + 1.5)
    ax.set_ylim(0, None)
    ax.set_ylabel("undescribed [%]")
    ax.legend()
    print("->", style.save(fig, "ch4/ch4_lobe_or_wave_wind"))


if __name__ == "__main__":
    main()
