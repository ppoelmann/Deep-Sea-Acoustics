# Transient catalogue

Every transient found with DeepExtractor at an SNR_DE of at least 5, one row per transient. The catalogue is described in Section 5.3 of the thesis, its groups in Section 5.4.

| File | Rows | Content |
|---|---:|---|
| `amadeus_events_snr5.csv.gz` | 338,188 | events at AMADEUS, hydrophone 12880, in 35.7 h of data |
| `amadeus_click_trains.csv` | 4,231 | click trains at AMADEUS |
| `amadeus_runs.csv` | 3,659 | live time and number of events per run |
| `pylos_events_snr5_part1of2.csv.gz`, `..._part2of2.csv.gz` | 925,923 | events at Pylos in 551.2 h of data, split to keep the files small |
| `pylos_recordings.csv` | 276 | live time and number of events per recording |

```python
import pandas as pd
amadeus = pd.read_csv("data/catalogue/amadeus_events_snr5.csv.gz", low_memory=False)
pylos = pd.concat(pd.read_csv(f"data/catalogue/pylos_events_snr5_part{k}of2.csv.gz") for k in (1, 2))
```

## Columns of the events

| Column | Meaning |
|---|---|
| `run`, `recording` | run number (AMADEUS) or name of the WAV file (Pylos) |
| `t_event_s` | time of the peak in s from the start of the run or recording |
| `time_utc`, `time_file_clock` | absolute time; at Pylos this is the clock of the recorder, whose time zone is not confirmed |
| `hydrophone` | number of the hydrophone (AMADEUS) |
| `snr_de` | SNR_DE, the peak of the residual over the rms of the background |
| `peak_pa`, `level_db` | peak pressure in Pa and in dB re 1 µPa |
| `bg_rms` | rms of the background in Pa |
| `f_centroid`, `f_peak` | centroid and peak frequency in Hz |
| `q`, `n_cycles` | quality factor and number of cycles |
| `dur_10db`, `dur_e95`, `sigma_c`, `span_s` | duration in s: within 10 dB of the peak, 95 % of the energy, rms duration, length of the search window |
| `bw_3db`, `bw_10db`, `bw_rms` | bandwidth in Hz |
| `n_hydrophones` | number of hydrophones of storey 6 that recorded the event (AMADEUS) |
| `dt_12881_us` to `dt_12885_us` | delay to the other five hydrophones in µs (AMADEUS) |
| `elevation_deg` | elevation of arrival in degrees, positive from above (AMADEUS) |
| `series_id`, `series_size` | series of events from the same direction and its number of events (AMADEUS) |
| `train_id` | click train of the event, as in `amadeus_click_trains.csv` |
| `group` | group of Table 5.1 (AMADEUS) or Table 5.2 (Pylos) |
| `instrument_kind` | kind of instrument tone (AMADEUS) |
| `in_neutrino_cluster` | whether the event lies inside the neutrino cluster of Section 6.1 |

In the tables per run and per recording, `n_snr1` to `n_snr50` are the numbers of events above that SNR_DE.

## Keep in mind

- The groups are consistent with a source. They do not identify a species.
- Pylos has one hydrophone, which means that its events have no direction. Its click trains are found from their rhythm alone.
- The shape of weak events is uncertain. At an SNR_P of 5 the quality factor of an injected pulse is off by 20 to 25 %.
- The levels assume a constant sensitivity and lie 2 to 3 dB below the calibrated values.

The tables are written by `pipeline/export_catalogue.py`.
