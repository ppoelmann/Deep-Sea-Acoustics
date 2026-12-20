# Pipeline

These scripts apply the code of `acoustics/` to all recordings. Most of them take one run or recording at a time and write their result to `output/`. Every script explains its arguments with `--help`.

## Ambient noise (Chapter 4)

| File | What it does |
|---|---|
| `psd.py` | Calculates the noise spectrum of every run at AMADEUS and of every data block at Pylos. Only clean time slices are used. |
| `psd_sea_state.py` | Takes the median of these spectra per sea state. Needs the output of `psd.py`. |
| `noise_model.py` | Fits the noise model, a noise floor plus wind noise, to the spectra of all runs. Gives the parameters of Table 4.1 with their uncertainties. |
| `coherence.py` | Calculates the coherence between the hydrophones of AMADEUS, per run or per data block. |
| `two_terms.py` | Describes the coherence of every data block as surface noise plus one plane wave. Gives the share of both and the elevation of the wave. |
| `interstorey.py` | Calculates the cross-correlation within and between storeys for every data block. Its peaks give the directions of the sound. |

## Transients (Chapter 5)

| File | What it does |
|---|---|
| `noise_segments.py` | Cuts segments of 2 s of noise from the recordings. They are used to train DeepExtractor and to inject pulses into. |
| `train.py` | Trains DeepExtractor, first on simulated noise (phase 1) and then on recorded noise of AMADEUS (phase 2). |
| `scan_catalogue.py` | Searches one run or recording for transients with DeepExtractor. Writes one row per event without any selection. |
| `catalogue.py` | Combines the events of all runs into the catalogue. Adds the direction of every event and the click trains. |
| `export_catalogue.py` | Writes the catalogue as the tables in `data/catalogue/`. |
| `efficiency.py` | Injects neutrino pulses and noise bursts of known strength into recorded noise. Gives the share that is found. |
| `mismatch.py` | Compares the shape of the residual with the shape of the injected signal. |

## Neutrino pulses (Chapter 6)

| File | What it does |
|---|---|
| `candidates.py` | Searches the catalogue for the transients that look most like a simulated neutrino pulse. |
| `mf_vs_de.py` | Compares the matched filter with DeepExtractor on the same noise. Both get a threshold with the same rate of false hits. |

## Order

`psd.py` comes before `psd_sea_state.py` and `noise_model.py`, `coherence.py` before `two_terms.py`.
For the catalogue the order is `noise_segments.py`, `train.py`, `scan_catalogue.py`, `catalogue.py`, `export_catalogue.py`.
