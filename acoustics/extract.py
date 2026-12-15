"""Extract the AMADEUS hydrophone data of one run from an ANTARES ROOT file.

A run file holds the acoustic timeslices (``AWF/TimeSlice<AWF_Frame>``) as raw bytes. Each
timeslice holds frames, one per hydrophone; each frame holds items of 128 samples with a
time stamp. This module decodes those bytes, applies the gain from the slow-control word,
cuts the stream of every hydrophone into timeslices of 0.1048576 s and writes

    waveforms.npy   (n_sensors, n_timeslices, samples_per_ts)  float32, ADC counts / gain
    blocks.npy      (n_timeslices, 2)                          [t0 in s, n_samples]
    sensors.npy     (n_sensors,)                               sensor ids (LCM id * 10 + hydrophone)
    metadata.json   run number, fs, Vscale, sensitivity, rejected sensors

The decoding follows the AMADEUS reader ``analyse_awf.py`` of the collaboration, reduced to
timeslice data. No noise filtering is done here: the clean-timeslice mask is computed at
analysis time (:func:`acoustics.data.clean_mask`).

Command line::

    python -m acoustics.extract /path/Antares_030468.root /path/extracted [--lcms 1288 1593] [--n 0]
"""
import argparse
import collections
import datetime
import json
import os

import numpy as np

SENSITIVITY_DB = 145.0          # dB re 1 uPa/V, flat sensitivity of the AMADEUS hydrophones
TIMESLICE_S = 0.1048576         # length of one ANTARES timeslice

FS_ADC = 500e3                  # sampling rate of the ADC
ADC_RANGE_V = 2.010
VSCALE = ADC_RANGE_V / 32768    # volt per ADC count

# LCM id -> storey number. IL07: storeys 2, 3, 6; Line 12: storeys 21, 22, 23.
STOREYS = {1593: 2, 1254: 3, 1288: 6, 1294: 21, 1320: 22, 1598: 23}
SENSORS_PER_STOREY = 6
# Hydrophones mounted with inverted polarity.
INVERTED = (12945, 13200, 13201, 13203, 13205)

# Byte layout of the raw data.
T_REF = 1.0 / 20e6              # period of the clock of the time stamps
RTS_COUNTS = 8388608            # counts per RTS period
RTS_S = T_REF * RTS_COUNTS
SAMPLES_PER_ITEM = 128
BYTES_PER_ITEM = 2 * SAMPLES_PER_ITEM + 8
FRAME_PREAMBLE = 50
FIRST_FRAME = 50
MAX_ITEMS_PER_FRAME = 205       # a gap of more items than this starts a new block


def _int(b):
    """Big-endian unsigned integer from a sequence of bytes."""
    v = 0
    for x in b:
        v = v * 256 + int(x)
    return v


def _gain(sc):
    """Gain, downsampling factor and status from the slow-control word of a hydrophone."""
    fine = ((2 + 4) & sc) >> 1
    coarse = ((8 + 16) & sc) >> 3
    gain = {0: 1.0, 1: 1.78, 2: 3.16, 3: 5.62}.get(fine, 1.0)
    gain *= {0: 100.0, 1: 10.0, 2: 1.0}.get(coarse, 1.0)
    downsampling = {1: 1, 2: 2, 3: 4}.get(((32 + 64) & sc) >> 5, 0)
    return gain, downsampling


def _frame_header(b):
    """(sensor id, frame index, number of bytes) from the first 60 bytes of a frame."""
    if len(b) < FRAME_PREAMBLE + 10:
        return None, -1, -1
    frame_index = _int(b[34:38])
    sensor_id = _int(b[42:44]) * 10 + _int(b[44:46])
    n_bytes = _int(b[51:54])
    return sensor_id, frame_index, n_bytes


def _item(b):
    """(time stamp, 128 samples as int16, slow-control byte) of one item."""
    if len(b) != BYTES_PER_ITEM:
        return -1, None, -1
    if b[0] not in (36, 37):
        return -1, None, b[7]
    stamp = _int(b[2:5])
    raw = np.asarray(b[8:8 + 2 * SAMPLES_PER_ITEM], dtype=np.int64)
    samples = np.array(raw[0::2] * 256 + raw[1::2], dtype=np.int16)
    return stamp, samples, b[7]


def _item_time(frame_index, stamp):
    """Time of the first sample of an item in s since the start of the run.

    A frame index counts four frames per RTS period. A first item with a time stamp near
    the end of the RTS period still belongs to the previous period.
    """
    n_rts, in_rts = divmod(int(frame_index - 1), 4)
    if stamp > 8300000 and in_rts == 0:
        n_rts -= 1
    return stamp * T_REF + n_rts * RTS_S


class RunFile:
    """Timeslice data of one ROOT file."""

    def __init__(self, path):
        import uproot
        tree = uproot.open(path)["AWF/TimeSlice<AWF_Frame>"]
        self.entries = tree.array(
            interpretation=uproot.interpretation.jagged.AsJagged(
                uproot.interpretation.numerical.AsDtype("uint8")), library="np")
        self.run_number = _int(np.asarray(self.entries[0], dtype=np.int64)[36:40])
        self.gain, self.downsampling = {}, {}
        # The slow-control word of each hydrophone is read from the first item of its frame in
        # the second timeslice.
        for sensor, _, items in self._frames(np.asarray(self.entries[1], dtype=np.int64)):
            stamp, _, sc = _item(items[0]) if items else (-1, None, -1)
            if stamp > 0:
                g, ds = _gain(sc)
                self.gain[sensor] = -g if sensor in INVERTED else g
                self.downsampling[sensor] = ds

    @staticmethod
    def _frames(entry):
        """Yield (sensor id, frame index, list of item byte arrays) for every frame of a timeslice.

        The item addresses follow from the length of the frame, but every item is read from
        the timeslice as a whole, as in the original reader.
        """
        start = FIRST_FRAME
        for _ in range(entry[49]):
            sensor, frame_index, n_bytes = _frame_header(entry[start:start + FRAME_PREAMBLE + 10])
            body = start + FRAME_PREAMBLE
            n_body = len(entry[body:body + n_bytes + 4])
            items = [entry[body + a:body + a + BYTES_PER_ITEM] for a in range(10, n_body, BYTES_PER_ITEM)]
            yield sensor, frame_index, items
            start += n_bytes + 4 + FRAME_PREAMBLE

    def read(self, sensors, n_timeslices=0):
        """Continuous time and data arrays per hydrophone.

        Returns two dicts {sensor: array}: the time of every sample in s and the sample values
        in ADC counts divided by the gain. Frames of a hydrophone before its first slow-control
        record (unknown gain) are skipped.
        """
        n = len(self.entries) if n_timeslices == 0 else min(n_timeslices, len(self.entries))
        frames = {s: {} for s in sensors}
        for k in range(n):
            entry = np.asarray(self.entries[k], dtype=np.int64)
            for sensor, frame_index, items in self._frames(entry):
                if sensor not in frames or sensor not in self.gain:
                    continue
                data = np.full(len(items) * SAMPLES_PER_ITEM, np.nan)
                t_first = None
                for i, b in enumerate(items):
                    stamp, samples, _ = _item(b)
                    if stamp <= 0:
                        continue
                    if i == 0:
                        # numpy rounding (as the original reader), not Python's exact round
                        t_first = float(np.round(np.float64(_item_time(frame_index, stamp)), 6))
                    if t_first is not None:
                        data[i * SAMPLES_PER_ITEM:(i + 1) * SAMPLES_PER_ITEM] = samples / self.gain[sensor]
                if t_first is None:
                    continue
                valid = np.flatnonzero(~np.isnan(data))
                frames[sensor][t_first] = data[:valid[-1] + 1] if len(valid) else data

        t, d = {}, {}
        for sensor, by_time in frames.items():
            if not by_time:
                continue
            ts = (1.0 / FS_ADC) * self.downsampling.get(sensor, 1)
            keys = sorted(by_time)
            t[sensor] = np.concatenate([k + np.arange(len(by_time[k])) * ts for k in keys])
            d[sensor] = np.concatenate([by_time[k] for k in keys]).astype(np.float32)
        return t, d


def reject_bad_sensors(d, min_std=1.0, max_std_factor=3.0):
    """Hardware check: drop dead hydrophones and hydrophones far louder than the others."""
    std = {s: np.std(d[s]) for s in d}
    median = np.median(list(std.values()))
    kept, rejected = [], []
    for s, v in std.items():
        if v < min_std:
            rejected.append((s, f"std too low ({v:.2f})"))
        elif v > max_std_factor * median:
            rejected.append((s, f"std too high ({v:.2f} vs median {median:.2f})"))
        else:
            kept.append(s)
    return sorted(kept), rejected


def to_timeslices(t, d, sensors, samples_per_ts):
    """Cut the aligned streams into timeslices.

    The gaps in the data are taken from the first hydrophone; a step in time of more than ten
    times the median step starts a new block, and every block is cut into whole timeslices.
    """
    t_ref = t[sensors[0]]
    step = np.diff(t_ref)
    gaps = np.flatnonzero(step > 10 * np.median(step))
    starts = np.concatenate([[0], gaps + 1])
    ends = np.concatenate([gaps, [len(t_ref) - 1]])
    first = [s + i * samples_per_ts for s, e in zip(starts, ends)
             for i in range((e - s + 1) // samples_per_ts)]
    if not first:
        raise ValueError("no complete timeslice in the data")
    waveforms = np.empty((len(sensors), len(first), samples_per_ts), dtype=np.float32)
    for j, s in enumerate(sensors):
        for k, i0 in enumerate(first):
            waveforms[j, k] = d[s][i0:i0 + samples_per_ts]
    blocks = np.array([[t_ref[i0], samples_per_ts] for i0 in first], dtype=np.float64)
    return waveforms, blocks


def lcms_in_file(run):
    """LCMs present in the first three timeslices."""
    sensors = [lcm * 10 + h for lcm in STOREYS for h in range(SENSORS_PER_STOREY)]
    t, _ = run.read(sensors, n_timeslices=3)
    return sorted({s // 10 for s in t})


def extract_run(root_file, out_dir, lcms=None, n_timeslices=0, overwrite=False):
    """ROOT file -> waveforms.npy, blocks.npy, sensors.npy and metadata.json in out_dir."""
    if not overwrite and os.path.exists(os.path.join(out_dir, "metadata.json")):
        print(f"already extracted: {out_dir}")
        return None
    run = RunFile(root_file)
    lcms = lcms or lcms_in_file(run)
    sensors = [lcm * 10 + h for lcm in lcms for h in range(SENSORS_PER_STOREY)]
    t, d = run.read(sensors, n_timeslices)
    if not t:
        print(f"{root_file}: no data")
        return None

    kept, rejected = reject_bad_sensors(d)
    for s, why in rejected:
        print(f"  sensor {s} rejected: {why}")
    if not kept:
        return None

    # Common length for all hydrophones, mean removed.
    n = min(len(t[s]) for s in kept)
    t = {s: t[s][:n] for s in kept}
    d = {s: (d[s][:n] - np.mean(d[s][:n])).astype(np.float32) for s in kept}

    fs = FS_ADC / 2                     # the data are stored downsampled to 250 kHz
    samples_per_ts = int(TIMESLICE_S * fs)
    waveforms, blocks = to_timeslices(t, d, kept, samples_per_ts)

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "waveforms.npy"), waveforms)
    np.save(os.path.join(out_dir, "blocks.npy"), blocks)
    np.save(os.path.join(out_dir, "sensors.npy"), np.array(kept, dtype=np.int32))
    meta = {
        "runNumber": int(run.run_number),
        "fs": float(fs),
        "Ts": float(1.0 / fs),
        "Vscale": float(VSCALE),
        "hydrophone_sensitivity_dB": SENSITIVITY_DB,
        "samples_per_ts": samples_per_ts,
        "n_sensors": len(kept),
        "n_timeslices": int(waveforms.shape[1]),
        "sensors": [int(s) for s in kept],
        "sensors_rejected": [(int(s), why) for s, why in rejected],
        "source_file": os.path.basename(root_file),
        "extracted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "pipeline_version": "v2",
    }
    with open(os.path.join(out_dir, "metadata.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"{os.path.basename(root_file)}: {len(kept)} sensors, {waveforms.shape[1]} timeslices -> {out_dir}")
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root_file")
    ap.add_argument("out_base", help="parent directory; a subdirectory named after the run is made")
    ap.add_argument("--lcms", nargs="+", type=int, default=None, help="LCM ids, default: all in the file")
    ap.add_argument("--n", type=int, default=0, help="number of timeslices to read, 0 = all")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    name = os.path.splitext(os.path.basename(a.root_file))[0]
    extract_run(a.root_file, os.path.join(a.out_base, name), a.lcms, a.n, a.overwrite)


if __name__ == "__main__":
    main()
