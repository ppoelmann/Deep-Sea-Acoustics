# Transient catalogue

The list of all acoustic transients of the thesis, one row per transient. The transients are found
with DeepExtractor in the recordings of one AMADEUS hydrophone (ANTARES site) and of the recorder at
Pylos, as described in Section 5.1.4 (event detection); the catalogue itself is the subject of
Section 5.3, its division into groups of Section 5.4.4 (Tables 5.1 and 5.2) and the neutrino cluster
of Section 6.1 (Table 6.1). Section, table and equation numbers are those of the thesis build of
19 December 2026.

| File | Rows | Size | Content |
|---|---:|---:|---|
| `amadeus_events_snr5.csv.gz` | 338,188 | 23.6 MB | AMADEUS: every event with SNR_DE >= 5 on hydrophone 12880 |
| `amadeus_runs.csv` | 3,659 | 0.2 MB | AMADEUS: one row per run with live time and number of events |
| `amadeus_click_trains.csv` | 4,231 | 0.5 MB | AMADEUS: one row per click train |
| `pylos_events_snr5_part1of2.csv.gz` | 464,057 | 25.9 MB | Pylos: every event with SNR_DE >= 5, recordings of 29 Jan to 7 Feb 2018 |
| `pylos_events_snr5_part2of2.csv.gz` | 461,866 | 25.8 MB | Pylos: the same, recordings of 7 to 21 Feb 2018 |
| `pylos_recordings.csv` | 276 | 0.03 MB | Pylos: one row per recording (WAV file) with live time and number of events |

The Pylos events are split at a recording boundary to keep every file below 50 MB; the two parts
together are one table.

```python
import pandas as pd
amadeus = pd.read_csv("data/catalogue/amadeus_events_snr5.csv.gz", dtype={"series_id": "Int64", "series_size": "Int64", "train_id": "Int64"})
pylos = pd.concat([pd.read_csv(f"data/catalogue/pylos_events_snr5_part{k}of2.csv.gz") for k in (1, 2)], ignore_index=True)
```

## Totals

| | AMADEUS | Pylos |
|---|---:|---:|
| events with SNR_DE >= 5 (the catalogue of the thesis) | 338,188 | 925,923 |
| live time | 35.70 h | 551.18 h |
| events per hour with SNR_DE >= 5 | 9474 | 1680 |
| all events of the scan, without a cut on SNR_DE | 3,892,127 | 47,479,482 |
| events per hour with SNR_DE >= 1 / 2 / 12 / 20 / 50 | 41,294 / 25,870 / 2600 / 1123 / 267 | 11,814 / 6276 / 433 / 179 / 30 |
| runs or recordings with live time (with an event of SNR_DE >= 5) | 3659 (3400) | 276 (274) |
| events inside the neutrino cluster (per hour) | 11,869 (332) | 62,137 (113) |

These totals, the share, rate and medians of every group and the neutrino cluster reproduce the
captions and rows of Tables 5.1 and 5.2, the rows "All events" and "Neutrino cluster" of Table 6.1
and the numbers of Section 5.3. The check was made on the files as written here, against the
original tables of the thesis.

Which rate is which:

- 9474 per hour is hydrophone 12880 (hydrophone 1 of storey 6) alone, all 35.70 h. The abstract and
  the conclusion round it to 9500 (and 1680 to 1700).
- The six hydrophones of storey 6 were scanned separately. Their rates with SNR_DE >= 5 are 9474
  (12880) and 9582 to 11,552 (12881 to 12885) per hour; the median of the six is 10,573 (count
  figure of Section 5.3). Only the table of 12880 is exported here; the other five serve to count on
  how many hydrophones an event was recorded and to measure its direction.
- 325,083 of the events (34.65 h, 9383 per hour) lie in runs with a known start time. The figures
  against time of day and sea state use only these.
- Older builds of the catalogue gave 335,848 events (9409 per hour; AMADEUS, 1 Dec 2026, with a cut
  on the peak frequency) and 619,663 events (Pylos, scanned with a network trained on Pylos noise).
  Both were replaced before the final thesis and are not in this folder.

## Selection

- Network: the DeepExtractor network trained on AMADEUS noise, used at both sites (Section 5.1).
- Data: AMADEUS hydrophone 12880, runs 30505 to 45534 (7 Dec 2007 to 31 Dec 2009), resampled to
  144 kHz; runs 30468 to 30502 are left out (other state of the detector). Pylos: the whole
  deployment, 276 recordings of about 2 h between 29 Jan and 21 Feb 2018, sampled at 144 kHz.
- Scan: pieces of 8 s, each in seven segments of 2 s that overlap by 1 s; band 1 to 70 kHz. An event
  with its peak in the first 0.1 ms or the last 16 ms of a segment is dropped (it is found in the
  neighbouring segment). Live time is 8 s per scanned piece.
- Event finder: Teager-Kaiser envelope of the residual (Eq. 5.3); an event where the envelope
  exceeds its median by 8 standard deviations, with a search window down to 3 standard deviations
  that closes after 0.5 ms below it. Events less than 1 ms apart are joined.
- Doubles: of all events within 2 ms of each other only the strongest is kept.
- Threshold of the catalogue: SNR_DE >= 5 (Eq. 5.4). No cut on frequency, duration or shape. The
  detection thresholds from noise with random phases are 0.85 (AMADEUS) and 1.07 (Pylos)
  (Section 5.2.2); the scan itself has no floor in SNR_DE, so the columns `n_events` and `n_snr1`,
  `n_snr2` of the run tables also count events below these thresholds.
- Events below an SNR_DE of 5 are not listed one by one (3.9 million rows at AMADEUS, 47 million at
  Pylos). The run tables give their number per run and per recording above 1, 2, 5, 12, 20 and 50.

## Columns of the event tables

Seconds, hertz and pascal throughout. The last column gives the name in the tables of
`pipeline/catalogue.py`.

| Column | Unit | Definition | Pipeline |
|---|---|---|---|
| `run` (AMADEUS) | | ANTARES run number | `run` |
| `recording` (Pylos) | | name of the WAV file | `run` without the shard |
| `t_event_s` | s | time of the peak of the envelope; AMADEUS: on the time axis of the extracted run, Pylos: from the start of the WAV file | `t_event_s` |
| `time_utc` (AMADEUS) | UTC | start of the run (`data/run_utc.json`, resolution 1 s) plus `t_event_s`, cut to the whole second; empty for the 160 runs without a start time (13,105 events) | |
| `time_file_clock` (Pylos) | | time in the file name plus `t_event_s`, cut to the whole second. Clock of the recorder; its time zone is not confirmed (UTC or UTC+1), so it is not called UTC | |
| `hydrophone` (AMADEUS) | | sensor number, 12880 for every row | |
| `snr_de` | | SNR_DE, Eq. 5.4: highest value of the envelope of the residual over the rms of the estimated background in 50 ms around it | `snr_peak` |
| `peak_pa` | Pa | largest absolute value of the residual in the search window | `peak_pa` |
| `level_db` | dB re 1 µPa | 20 log10(`peak_pa` / 1 µPa), the level of Tables 5.1 and 5.2 | |
| `bg_rms` | Pa | rms of the estimated background of the segment of 2 s, band 1 to 70 kHz | `bg_rms` |
| `f_centroid` | Hz | centroid frequency f_c of the residual in the search window, Eq. 5.5 | `f_centroid` |
| `f_peak` | Hz | frequency of the highest point of the same spectrum | `f_peak` |
| `q` | | quality factor Q = f_c / rms bandwidth, Eq. 5.5 | `q` |
| `dur_10db` | s | duration tau: time in which the envelope stays within 10 dB of its peak (Section 5.1.4) | `dur_10db` |
| `n_cycles` | | number of cycles N = `dur_10db` x `f_centroid`, Eq. 5.5 | `cyc_10db` |
| `sigma_c` | s | rms duration: second moment of the energy in time over the search window | `sigma_c` |
| `dur_e95` | s | time that holds 95 % of the energy in the search window | `dur_e95` |
| `span_s` | s | length of the search window (Section 5.1.4) | `span_s` |
| `bw_3db`, `bw_10db` | Hz | width of the spectrum between its outermost points within 3 and 10 dB of the peak | same |
| `bw_rms` | Hz | rms bandwidth, the denominator of Q | `bw_rms` |
| `n_hydrophones` (AMADEUS) | | hydrophones of storey 6 on which the event was found, 1 to 6 (12880 included; partner within 1.5 ms, Section 5.4.1) | `npart` + 1 |
| `dt_12881_us` ... `dt_12885_us` (AMADEUS) | µs | arrival on that hydrophone minus arrival on 12880; empty without a partner there | `dt_<sensor>` |
| `elevation_deg` (AMADEUS) | degrees | elevation of arrival, positive from above: median over the vertical pairs (12880-12881, 12882-12883, 12884-12885) of arcsin(-c dt / d) with c = 1541.2 m/s and d = 0.857 m, limited to +-90; empty without a complete pair (Section 5.4.2) | `elev6` |
| `series_id`, `series_size` (AMADEUS) | | series of events from one direction: events whose delays agree within two samples (14.5 µs) with those of another event at most 3 s away; `series_size` 1 is an event alone in its direction; empty on fewer than three hydrophones | `track`, `n_track` |
| `train_id` (AMADEUS) | | click train of the event, row of `amadeus_click_trains.csv`; empty outside a train | `train` |
| `group` | | group of Table 5.1 (AMADEUS) or Table 5.2 (Pylos), see below | `group` |
| `instrument_kind` (AMADEUS) | | for the instrument tones: `positioning system`, `tones near 12 kHz` or `pinger near 27 kHz` | `kind` |
| `in_neutrino_cluster` | True/False | inside the neutrino cluster of the site (Section 6.1): the region of highest density that holds 85 % of the found simulated neutrino pulses in the plane of log10 Q and log10 N | |

Groups of AMADEUS (Section 5.4.4, `acoustics/transients/groups.py`), in the order in which they are assigned:
`instrument tones`, `fast click trains` (at least eight clicks from one direction at a regular
interval, median interval below 0.3 s), `slow click trains` (interval from 0.3 s and centroid below
15 kHz), `series of at least eight` (events from one direction without that rhythm),
`two to seven events`, `alone in its direction` and `no direction` (found on fewer than three
hydrophones). Groups of Pylos (one hydrophone, rhythm only): `fast click trains`,
`slow click trains below 15 kHz`, `slow click trains above 15 kHz` (rhythm chains whose intervals
vary by less than 10 %), `tones` (at least 20 cycles, 13 events) and `other events`.

`amadeus_click_trains.csv`: `train_id`, `run`, `t_start_s` (s), `duration_s` (s), `n_clicks`,
`interval_s` (median interval, s), `interval_cv` (spread of the intervals over their mean), `kind`
(`fast`, `slow`, or `other` for the 24 trains with a slow rhythm and a centroid above 15 kHz, whose
events are in the group `series of at least eight`), and the medians of the clicks: `f_centroid`,
`f_peak` (Hz), `dur_10db` (s), `q`, `snr_de`, `elevation_deg`, `series_size`.

## Columns of the run tables

`amadeus_runs.csv` has one row per run with live time, `pylos_recordings.csv` one per WAV file.

| Column | Unit | Definition |
|---|---|---|
| `run` / `recording` | | run number / WAV file |
| `start_utc` (AMADEUS) | UTC | start of the run from the ANTARES run list; empty for 160 runs |
| `start_file_clock` (Pylos) | | time in the file name (clock of the recorder, time zone not confirmed) |
| `live_time_s` | s | 8 s per scanned piece |
| `n_pieces` | | scanned pieces of 8 s, cut from the data without a gap (AMADEUS: from the data blocks of about 10 s); a remainder shorter than 8 s is not scanned |
| `n_events` | | all events of the scan, no cut |
| `n_snr1` ... `n_snr50` | | events with SNR_DE >= 1, 2, 5, 12, 20, 50; `n_snr5` equals the rows in the event table |
| `rate_snr5_per_hour` | 1/h | `n_snr5` / `live_time_s` x 3600 |

## Precision

The numbers are written with a fixed number of digits: `t_event_s` to 1 µs; frequencies to 0.1 Hz;
`level_db`, `elevation_deg` and the delays to 0.01; `snr_de`, the durations and `span_s` to six
significant digits; `n_cycles` to seven; the other columns to five. Every number of the thesis that
was checked comes out the same from these files. A count at a threshold that falls exactly on
stored values can still move by a few events (for example the number of events at exactly 2 cycles).

## Limitations

- The group names describe what the events of a group are consistent with (Section 5.4.4). They
  are not an identification of a source or a species, event by event or as a group. At Pylos a
  train is defined by its rhythm alone; unrelated events in a random order give about one ninth as
  many trains.
- 8745 Pylos events (0.94 %) have fewer than 0.3 cycles. A check of twelve such events in the
  recordings (drawn from an earlier build of the Pylos catalogue) showed short clicks with 0.4 to
  3.2 cycles around their peak: the low number is an artefact of the centroid frequency, which is
  measured over a search window of several milliseconds that is dominated by low frequencies.
- The shape of a weak event is uncertain: for an injected pulse with a peak signal-to-noise ratio
  SNR_P of 5 the median quality factor deviates by 20 to 25 % from its true value (Section 5.3.1).
  A search window much longer than the pulse can lower Q and draw the centroid frequency towards
  the middle of the band (Section 5.1.4).
- The levels use a constant sensitivity: -145 dB re 1 V/µPa for AMADEUS, which below 18 kHz reads
  2.9 dB lower than the calibration of Section 3.5.5, and the nominal sensitivity of the Pylos
  recorder, which reads 2.4 dB lower. The loudest AMADEUS events, among them tones of the
  positioning system, reach the largest value that the read-out can record, which limits their
  level.
- For 28.5 % of the AMADEUS events the recording was no longer on disk when the two rules on the
  length of a tone were applied (tones of the positioning system that saturate the recording, and
  tones near 12 kHz); these events keep the label of the other rules.
- `elevation_deg` comes from the vertical pairs only. Values at exactly +-90 are limited values;
  the elevation ranges of Table 5.1 leave them out. Pylos has one hydrophone and no direction.
- `time_utc` is as accurate as the start time of the run (1 s). The absolute time of the Pylos
  events depends on the unconfirmed time zone of the recorder.
- The tables are an export of the scan that the thesis used. `pipeline/scan_catalogue.py` reproduces
  that scan, but a new scan does not return every shape value to the last digit.

## Regenerating

```
PYTHONPATH=. python pipeline/export_catalogue.py --events output/events --efficiency output/efficiency --overwrite
```

`--events` is the output folder of `pipeline/catalogue.py` (steps `amadeus`, `directions`, `groups`
and `pylos`); `--efficiency` holds the neutrino injections of `pipeline/efficiency.py`, from which
the neutrino cluster is drawn (without it the column `in_neutrino_cluster` is left out). The Pylos
part needs about 7 GB of memory. The same input gives the same bytes.
