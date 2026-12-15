"""Figure B.2 (fig:ch5-loss): training and validation loss per epoch of DeepExtractor, phase 1
(simulated noise) left and phase 2 (recorded AMADEUS noise) right.

The curves are external inputs, the logs of the GPU trainings:
    phase 1   the training log, lines "epoch  12/60  train=0.03939  val=31.74328  lr=1.0e-05"
              (thesis: pylos_reference_mirror/condor_logs/amadeus_short_phase1.out, 5 Oct 2026, 31 epochs);
    phase 2   a loss table with columns epoch, train and val or val_new. The thesis shows the replay
              of 29 Nov 2026 (verlies.csv of notebook07_output_amadeus_short_p2_otf_val2_replay):
              the run of 7 Oct repeated with its learning-rate steps imposed and a corrected
              validation set (val_new), including epoch 0. It is NOT the 7 Oct training of the
              network in use, whose validation curve is unusable (155 of 2000 pieces with an offset).
``pipeline/train.py`` prints the same log lines and writes losses.csv (epoch, train, val), so its
output can be read as well.

Usage
    python figures/appendix/chB_training_loss.py PHASE1_LOG_OR_CSV PHASE2_LOG_OR_CSV
Output: <ACOUSTICS_FIGURES>/appendix/chB_training_loss.{png,pdf}
"""
import argparse
import re

import matplotlib.pyplot as plt
import pandas as pd

from acoustics import style

LINE = re.compile(r"^epoch\s+(\d+)/\d+\s+train=([0-9.eE+-]+)\s+val=([0-9.eE+-]+)\s+lr=([0-9.eE+-]+)")
COLOUR = {"train": style.SITE_COLOUR["amadeus"], "val": style.SITE_COLOUR["pylos"]}


def read_losses(path):
    """DataFrame (epoch, train, val) from a training log or a loss table."""
    if path.endswith(".csv"):
        c = pd.read_csv(path)
        return pd.DataFrame({"epoch": c.epoch, "train": c.train, "val": c["val_new"] if "val_new" in c else c.val})
    with open(path) as fh:
        rows = [LINE.match(line) for line in fh]
    return pd.DataFrame([[int(m[1]), float(m[2]), float(m[3])] for m in rows if m], columns=["epoch", "train", "val"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("phase1", help="training log or loss table of phase 1")
    ap.add_argument("phase2", help="training log or loss table of phase 2")
    a = ap.parse_args()

    style.setup()
    fig, axs = plt.subplots(1, 2, figsize=style.figsize("full", 0.42), sharey=True)
    for ax, path in zip(axs, (a.phase1, a.phase2)):
        d = read_losses(path)
        ax.plot(d.epoch, d.train, color=COLOUR["train"], label="training")
        ax.plot(d.epoch, d.val, color=COLOUR["val"], label="validation")
        ax.set_xlim(-1.0, d.epoch.max() + 1)
        ax.set_xlabel("epoch")
        print(f"{path}: {len(d)} epochs; best validation loss {d.val.min():.4f} at epoch {int(d.epoch[d.val.idxmin()])}")
    axs[0].set_ylim(0, None)
    axs[0].set_ylabel("loss (mean squared error)")
    axs[0].legend(loc="upper right")
    print("->", style.save(fig, "appendix/chB_training_loss"))


if __name__ == "__main__":
    main()
