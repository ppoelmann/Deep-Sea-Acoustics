"""Training of DeepExtractor, phase 1 (simulated noise) or phase 2 (real AMADEUS noise).

    python pipeline/train.py 1 --out output/train_phase1
    python pipeline/train.py 2 --phase1 output/train_phase1 --noise output/amadeus_backgrounds.npy \
        --out output/train_phase2

The data are made while training (on the fly); nothing but the model is written to disk. Every
epoch gets fresh training tiles with fresh injections; the validation tiles are fixed (their
seed depends on the index only), so that the validation loss, which steers the learning rate
and the early stop, compares like with like between epochs. See acoustics/training.py for the
data and docs/PORTING_NOTES.md for the run of the thesis.

Phase 1  U-Net from scratch on simulated tiles: LR 1e-4, 32,000 training and 4000 validation
         tiles per epoch, at most 300 epochs. Writes best_optimizer.pt besides the model.
Phase 2  fine-tuning of the best phase 1 model with a fresh Adam: LR 1e-5, 8000 training and
         2000 validation tiles, at most 60 epochs. Each data worker whitens a whole segment and
         keeps a buffer of BUFFER tiles from which it hands out tiles at random, so a batch mixes
         tiles of tens of segments while every segment is whitened once.
Both     batch 32, MSE loss, Adam, learning rate x0.1 after 4 epochs without a new minimum of the
         validation loss, early stop after 9 (phase 1) or 8 (phase 2) such epochs; AMP off (the
         remedy against a NaN loss with this model).

Output in --out: best_model.pt and scaler.pkl (what acoustics.deepextractor.load reads),
resume.pt (written every epoch; a job that stops on its time limit resumes from it),
losses.csv (training and validation loss per epoch), training_loss.png and DONE.

Training needs a GPU: about 6 h for phase 1 and 1 h for phase 2 on an NVIDIA L40S. On a CPU only
a smoke test is feasible (--epochs 1 --pieces-per-epoch 8 --val-pieces 8 --batch-size 4).
"""
import argparse
import csv
import gc
import os
import time

import joblib
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from deepextractor.models.architectures import UNET2D
from deepextractor.training.train_fn import train_fn
from deepextractor.utils.io import check_accuracy
from sklearn.preprocessing import StandardScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau

from acoustics import deepextractor as de
from acoustics import training as tr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class _NoAutocast:
    """deepextractor's train_fn runs the forward pass under torch.amp.autocast; mixed precision
    gave a NaN loss with this model, so autocast is replaced by a context that does nothing."""

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return None

    def __exit__(self, *e):
        return False


torch.amp.autocast = _NoAutocast

SETTINGS = {
    1: dict(lr=1e-4, pieces=32000, val_pieces=4000, epochs=300, stop_patience=9),
    2: dict(lr=1e-5, pieces=8000, val_pieces=2000, epochs=60, stop_patience=8),
}
LR_PATIENCE, LR_FACTOR = 4, 0.1
BATCH_SIZE = 32
NUM_WORKERS = 2
GEN_BATCH = 64            # phase 1: tiles a worker simulates at once (FFTs are cheaper in batch)
BUFFER = 2000             # phase 2: whitened tiles a worker keeps (about 65 segments)
SCALER_FIT = {1: 2000, 2: 40}   # tiles (phase 1) or segments (phase 2) the scaler is fitted on
SCALER_SEED = 7
VAL_SEED = {1: 2_000_000, 2: 1_000_000}

CFG = de.stft_config()


def spectrogram(x, scaler):
    """Scale with the (single-feature) StandardScaler, then magnitude and phase spectrogram."""
    xs = scaler.transform(x.reshape(-1, 1)).reshape(x.shape)
    return de.stft_mag_phase(xs, CFG, de.MODEL_BAND).numpy()


# --------------------------------------------------------------------------- phase 1 data

class Phase1Train(torch.utils.data.Dataset):
    """`n` fresh simulated tiles per epoch; each worker simulates GEN_BATCH at a time."""

    def __init__(self, scaler, n, f_psd, psd):
        self.scaler, self.n, self.f_psd, self.psd = scaler, n, f_psd, psd
        self._buf = None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if not self._buf:
            info = torch.utils.data.get_worker_info()
            seed = None if info is None else int(info.seed + i) % (2 ** 31)
            g, b = tr.phase1_pairs(GEN_BATCH, seed, self.f_psd, self.psd)
            self._buf = list(zip(spectrogram(g, self.scaler), spectrogram(b, self.scaler)))
        g, b = self._buf.pop()
        return torch.from_numpy(np.asarray(g)), torch.from_numpy(np.asarray(b))


class Phase1Val(torch.utils.data.Dataset):
    """Fixed validation tiles: block i // GEN_BATCH is simulated with seed VAL_SEED + block."""

    def __init__(self, scaler, n, f_psd, psd):
        self.scaler, self.n, self.f_psd, self.psd = scaler, n, f_psd, psd
        self._block, self._block_id = None, -1

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        block = i // GEN_BATCH
        if block != self._block_id:
            g, b = tr.phase1_pairs(GEN_BATCH, VAL_SEED[1] + block, self.f_psd, self.psd)
            self._block = (spectrogram(g, self.scaler), spectrogram(b, self.scaler))
            self._block_id = block
        k = i % GEN_BATCH
        return torch.from_numpy(self._block[0][k]), torch.from_numpy(self._block[1][k])


# --------------------------------------------------------------------------- phase 2 data

def phase2_pair(tile, scaler, seed):
    g, b = tr.inject_glitches(np.asarray([tile]), seed=seed)
    return torch.from_numpy(spectrogram(g, scaler)[0]), torch.from_numpy(spectrogram(b, scaler)[0])


class Phase2Train(torch.utils.data.Dataset):
    """`n` tiles per epoch from the training segments, fresh injections every time."""

    def __init__(self, scaler, n, noise_path, rows):
        self.scaler, self.n, self.noise_path, self.rows = scaler, n, noise_path, rows
        self._segments = None

    def __len__(self):
        return self.n

    def _start(self):
        if self._segments is not None:
            return
        self._segments = np.load(self.noise_path, mmap_mode="r")
        info = torch.utils.data.get_worker_info()
        self._rng = np.random.default_rng(0 if info is None else int(info.seed) % (2 ** 31))
        self._buf = []

    def __getitem__(self, i):
        self._start()
        if len(self._buf) < BATCH_SIZE:
            while len(self._buf) < BUFFER:
                j = int(self._rng.choice(self.rows))
                self._buf.extend(tr.whiten_segment(self._segments[j]))
        tile = self._buf.pop(int(self._rng.integers(0, len(self._buf))))
        return phase2_pair(tile, self.scaler, seed=None)


class Phase2Val(torch.utils.data.Dataset):
    """Fixed validation tiles: tile i is tile i % 31 of validation segment i // 31, with
    injection seed VAL_SEED + i. 2000 tiles take the first 65 validation segments."""

    def __init__(self, scaler, n, noise_path, rows):
        self.scaler, self.n, self.noise_path, self.rows = scaler, n, noise_path, rows
        self._segments, self._j, self._tiles = None, -1, None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self._segments is None:
            self._segments = np.load(self.noise_path, mmap_mode="r")
        per_seg = self._segments.shape[1] // tr.TILE_N
        j = self.rows[(i // per_seg) % len(self.rows)]
        if j != self._j:
            self._tiles, self._j = tr.whiten_segment(self._segments[int(j)]), j
        return phase2_pair(self._tiles[i % per_seg], self.scaler, seed=VAL_SEED[2] + i)


# --------------------------------------------------------------------------- training

def fit_scaler(phase, a):
    """StandardScaler on the input (with glitches) of a representative chunk, seed 7."""
    if phase == 1:
        f_psd, psd = tr.phase1_psd(a.psd)
        g, _ = tr.phase1_pairs(SCALER_FIT[1], SCALER_SEED, f_psd, psd)
    else:
        segs = np.load(a.noise, mmap_mode="r")
        train_rows, _ = tr.phase2_split(len(segs))
        tiles = []
        for j in train_rows[:SCALER_FIT[2]]:
            tiles.extend(tr.whiten_segment(segs[int(j)]))
        g, _ = tr.inject_glitches(np.asarray(tiles), seed=SCALER_SEED)
    scaler = StandardScaler().fit(g.reshape(-1, 1))
    del g
    gc.collect()
    return scaler


def loaders(phase, a, scaler):
    s = SETTINGS[phase]
    n_train = a.pieces_per_epoch or s["pieces"]
    n_val = a.val_pieces or s["val_pieces"]
    if phase == 1:
        f_psd, psd = tr.phase1_psd(a.psd)
        train = Phase1Train(scaler, n_train, f_psd, psd)
        val = Phase1Val(scaler, n_val, f_psd, psd)
    else:
        train_rows, val_rows = tr.phase2_split(len(np.load(a.noise, mmap_mode="r")))
        print(f"{len(train_rows)} training and {len(val_rows)} validation segments", flush=True)
        train = Phase2Train(scaler, n_train, a.noise, train_rows)
        val = Phase2Val(scaler, n_val, a.noise, val_rows)
    kw = dict(batch_size=a.batch_size, shuffle=False, num_workers=a.workers)
    if a.workers:
        kw.update(persistent_workers=True, prefetch_factor=2)
    return (torch.utils.data.DataLoader(train, drop_last=True, **kw),
            torch.utils.data.DataLoader(val, **kw))


def plot_losses(path, train_losses, val_losses):
    fig, ax = plt.subplots(figsize=(8, 4))
    ep = np.arange(1, len(train_losses) + 1)
    ax.plot(ep, train_losses, label="training", color="C0")
    ax.plot(ep, val_losses, label="validation", color="C1")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", type=int, choices=(1, 2))
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--psd", default=tr.PHASE1_PSD, help="phase 1: PSD of the simulated noise")
    p.add_argument("--noise", help="phase 2: pool of 2 s AMADEUS noise segments "
                                   "(pipeline/noise_segments.py merge, 33,119 rows)")
    p.add_argument("--phase1", help="phase 2: output directory of phase 1 (best_model.pt)")
    p.add_argument("--epochs", type=int)
    p.add_argument("--pieces-per-epoch", type=int)
    p.add_argument("--val-pieces", type=int)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--workers", type=int, default=NUM_WORKERS)
    a = p.parse_args()
    if a.phase == 2 and not (a.noise and a.phase1):
        p.error("phase 2 needs --noise and --phase1")

    s = SETTINGS[a.phase]
    epochs = a.epochs or s["epochs"]
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"phase {a.phase} on {device}, output {a.out}", flush=True)

    scaler_path = os.path.join(a.out, "scaler.pkl")
    if os.path.exists(scaler_path):       # resumed job: keep the scaler the model was trained with
        scaler = joblib.load(scaler_path)
    else:
        scaler = fit_scaler(a.phase, a)
        joblib.dump(scaler, scaler_path)
    print(f"scaler mean {scaler.mean_[0]!r}, scale {scaler.scale_[0]!r}", flush=True)
    train_loader, val_loader = loaders(a.phase, a, scaler)
    print(f"batches: {len(train_loader)} training, {len(val_loader)} validation", flush=True)

    model = UNET2D(in_channels=2, out_channels=2, features=de.FEATURES).to(device)
    if a.phase == 2:
        model.load_state_dict(torch.load(os.path.join(a.phase1, "best_model.pt"),
                                         map_location=device, weights_only=True))
    print(f"parameters: {sum(q.numel() for q in model.parameters()):,}", flush=True)
    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=s["lr"])

    start, best = 0, float("inf")
    resume = os.path.join(a.out, "resume.pt")
    if os.path.exists(resume):
        st = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        start, best = st["epoch"], st["best"]
        print(f"resumed at epoch {start}, best validation loss so far {best:.5f}", flush=True)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE)
    amp_scaler = torch.amp.GradScaler("cuda" if device == "cuda" else "cpu")

    loss_csv = os.path.join(a.out, "losses.csv")
    train_losses, val_losses = [], []
    if start and os.path.exists(loss_csv):
        with open(loss_csv) as fh:
            for r in csv.DictReader(fh):
                train_losses.append(float(r["train"]))
                val_losses.append(float(r["val"]))
    stall, t0 = 0, time.time()
    for epoch in range(start, epochs):
        te = time.time()
        tl, _, _ = train_fn(train_loader, model, "DeepExtractor_257", optimizer, loss_fn,
                            amp_scaler, device)
        vl, _, _ = check_accuracy(val_loader, model, "DeepExtractor_257", device=device)
        train_losses.append(tl)
        val_losses.append(vl)
        scheduler.step(vl)
        lr = optimizer.param_groups[0]["lr"]
        print(f"epoch {epoch + 1:>3}/{epochs}  train={tl:.5f}  val={vl:.5f}  lr={lr:.1e}  "
              f"({time.time() - te:.0f} s, {(time.time() - t0) / 3600:.2f} h)", flush=True)
        if vl < best:
            best, stall = vl, 0
            torch.save(model.state_dict(), os.path.join(a.out, "best_model.pt"))
            if a.phase == 1:
                torch.save(optimizer.state_dict(), os.path.join(a.out, "best_optimizer.pt"))
        else:
            stall += 1
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        epoch=epoch + 1, best=best), resume)
        with open(loss_csv, "w") as fh:
            fh.write("epoch,train,val\n")
            for k, (x, y) in enumerate(zip(train_losses, val_losses)):
                fh.write(f"{k + 1},{x!r},{y!r}\n")
        plot_losses(os.path.join(a.out, "training_loss.png"), train_losses, val_losses)
        if stall >= s["stop_patience"]:
            print(f"early stop at epoch {epoch + 1}", flush=True)
            break

    print(f"done in {(time.time() - t0) / 3600:.2f} h, best validation loss {best:.5f}", flush=True)
    with open(os.path.join(a.out, "DONE"), "w") as fh:
        fh.write(f"phase {a.phase}\nbest_val_loss {best}\nepochs {len(val_losses)}\non_the_fly True\n"
                 f"phase1_dir {a.phase1}\nnoise {a.noise}\n")


if __name__ == "__main__":
    main()
