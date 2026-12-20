# Data

Small tables that the code needs. The recordings are not included.

## Wind and sea state

The wind comes from the ERA5 reanalysis, at the grid point closest to each site. Speeds are in knots.

| File | Content |
|---|---|
| `run_wind.csv`, `run_wind_supplement.csv`, `run_wind_meta.csv` | Wind speed and sea state of every AMADEUS run. The three files hold different runs and are read together as one table. |
| `amadeus_site_wind.csv` | Wind speed and sea state at AMADEUS for every hour. Used to give every event of the catalogue a sea state. |
| `pylos_wind_era5.csv` | Wind speed and sea state at Pylos for every hour of the recordings. |

Columns that end in `capcepet` hold the wind at Cap Cépet on the coast, for comparison. They are not used in the analysis.

## Calibration

| File | Content |
|---|---|
| `hti_calibration_mean.csv` | Mean measured sensitivity of the HTI hydrophones of AMADEUS per frequency. Used to convert the spectra to pressure. |
| `pylos_calibration_tno2017.csv` | Response of the Pylos recorder compared with a reference, measured by TNO in 2017. Used to correct the spectra of Pylos. |

## Runs and recordings

| File | Content |
|---|---|
| `run_utc.json` | Start, end and size of every AMADEUS run. Gives the events of the catalogue their absolute time. |
| `amadeus_background_runs.txt` | The AMADEUS runs from which the noise segments for the training are taken. |
| `pylos_left_out_recordings.txt` | The 20 recordings of Pylos of 29 and 30 January 2018, which are left out of the noise segments. |
| `amadeus_tones.csv.gz` | Times and frequencies of the tones made by the instrument at AMADEUS. Used to separate these tones from the other transients. |
| `amadeus_psd_ss3_v3.csv` | Mean noise spectrum of AMADEUS at sea state 3. Gives the simulated noise of training phase 1 its shape. |

## Catalogue

The folder `catalogue/` holds the list of all transients at both sites. It has its own [README](catalogue/README.md).
