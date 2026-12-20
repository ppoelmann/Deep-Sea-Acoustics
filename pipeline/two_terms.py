"""Two-term model of the coherence per data block (Section 4.5, Figures 4.9 and 4.15 to 4.18).

The model of a vertical pair is a_s * (surface-noise field of Cron and Sherman) + a_h * (plane wave at
elevation theta_0), fitted between 1.5 and 9 kHz to the mean complex coherence of the vertical pairs of a
storey in one data block (:func:`acoustics.ambient.directionality.fit_two_terms`). A block is fitted when every
vertical pair of the storey has at least 200 Welch segments in it. All steps run on the login node.

blocks   storey 6, every block (d = 0.855 m). Output: run, rec, ss, kn, a_s, a_h, theta0, not_described,
         a_s_only, not_described_only (the last two for the surface field alone).
bands    the shares per band of 1.5 kHz between 1.5 and 9 kHz, theta_0 of the block from `blocks`
         (unconstrained least squares). Output: run, rec, ss, theta0, edges, a_s[block, band], a_h[block, band].
storeys  storeys 6, 2, 22 (Line 12, inverted) and 23 (Line 12) in the same blocks: the blocks that storeys 6,
         2 and 22 all have (same run, recording and start time), each storey with its own pair distance.
         Output: run, rec, ss, kn, and a_s_<s>, a_h_<s>, theta0_<s>, nd_<s> per storey (NaN where it is absent).

ss and kn are the sea state and the wind speed of the run (data.run_conditions: ss_blocks, kn_blocks).

Usage
    python pipeline/two_terms.py blocks --blocks output/coherence_blocks --out output/two_terms_blocks.npz
    python pipeline/two_terms.py bands --blocks output/coherence_blocks --fit output/two_terms_blocks.npz --out output/two_terms_bands.npz
    python pipeline/two_terms.py storeys --blocks output/coherence_blocks --out output/two_terms_storeys.npz

``--blocks`` is the output directory of ``pipeline/coherence.py blocks`` (with st6/, st2/, st22/, st23/).
A file that exists is not overwritten.
"""
import argparse
import os

import numpy as np

from acoustics import data
from acoustics.ambient import directionality as dr

# Distance of the vertical pairs per storey in m, as used in the thesis: the mean separation of the vertical
# pairs present in the first 200 runs of the per-run coherence. The plain mean over the pairs of a storey
# (data.HYDROPHONE_POSITIONS) differs by less than 1e-4 relative.
STOREY_SEPARATION = {6: 0.8578318405770902, 2: 0.850996386106095, 22: 0.8523917389790363, 23: 0.8420083353129464}


def save_npz(path, **arrays):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".part", "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(path + ".part", path)


def conditions(runs):
    """Sea state and wind speed per run (NaN without ERA5 conditions)."""
    c = data.run_conditions().reindex([int(r) for r in runs])
    return c["ss_blocks"].to_numpy(float), c["kn_blocks"].to_numpy(float)


def cmd_blocks(a):
    blk = dr.read_blocks(os.path.join(a.blocks, "st6"))
    ss, kn = conditions(blk["run"])
    a_s, a_h, th, u, a0, u0 = dr.fit_two_terms(blk["f"], blk["G"])
    save_npz(a.out, run=blk["run"], rec=blk["rec"], ss=ss, kn=kn, a_s=a_s, a_h=a_h, theta0=th, not_described=u,
             a_s_only=a0, not_described_only=u0)
    print(f"{len(blk['run'])} blocks in {len(np.unique(blk['run']))} runs -> {a.out}")


def cmd_bands(a):
    R = np.load(a.fit)
    blk = dr.read_blocks(os.path.join(a.blocks, "st6"))
    if not (np.array_equal(blk["run"], R["run"]) and np.array_equal(blk["rec"], R["rec"])):
        raise ValueError(f"{a.fit} was not made from the blocks in {a.blocks}")
    a_s, a_h = dr.fit_shares_per_band(blk["f"], blk["G"], R["theta0"])
    save_npz(a.out, run=R["run"], rec=R["rec"], ss=R["ss"], theta0=R["theta0"], edges=dr.BAND_EDGES, a_s=a_s, a_h=a_h)
    print(f"{len(R['run'])} blocks, {len(dr.BAND_EDGES) - 1} bands -> {a.out}")


def cmd_storeys(a):
    blocks = {}
    f = None
    for s in STOREY_SEPARATION:
        blk = dr.read_blocks(os.path.join(a.blocks, f"st{s}"))
        blocks[s] = {(int(r), int(k)): (t, g) for r, k, t, g in zip(blk["run"], blk["rec"], blk["t0"], blk["G"])}
        f = blk["f"] if blk["f"] is not None else f
    print("blocks per storey:", {s: len(b) for s, b in blocks.items()})
    keys = sorted(k for k in blocks[6] if k in blocks[22] and k in blocks[2]
                  and blocks[6][k][0] == blocks[22][k][0] == blocks[2][k][0])
    run = np.array([k[0] for k in keys])
    rec = np.array([k[1] for k in keys])
    ss, kn = conditions(run)
    out = dict(run=run, rec=rec, ss=ss, kn=kn)
    for s, d in STOREY_SEPARATION.items():
        if not blocks[s]:
            continue
        m = np.array([k in blocks[s] and blocks[s][k][0] == blocks[6][k][0] for k in keys])
        res = dr.fit_two_terms(f, np.array([blocks[s][k][1] for k, mm in zip(keys, m) if mm]), separation=d)
        for name, v in zip(("a_s", "a_h", "theta0", "nd"), res[:4]):
            col = np.full(len(keys), np.nan)
            col[m] = v
            out[f"{name}_{s}"] = col
    save_npz(a.out, **out)
    n23 = int(np.isfinite(out["a_s_23"]).sum()) if "a_s_23" in out else 0
    print(f"{len(keys)} blocks in {len(np.unique(run))} runs with storeys 6, 2 and 22; storey 23 in {n23} -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("blocks", "bands", "storeys"):
        p = sub.add_parser(name)
        p.add_argument("--blocks", required=True, help="output directory of pipeline/coherence.py blocks")
        p.add_argument("--out", required=True)
        if name == "bands":
            p.add_argument("--fit", required=True, help="output of `blocks`")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print(f"{a.out} exists, nothing done")
        return
    {"blocks": cmd_blocks, "bands": cmd_bands, "storeys": cmd_storeys}[a.cmd](a)


if __name__ == "__main__":
    main()
