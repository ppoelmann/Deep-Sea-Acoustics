# Deep-Sea Acoustic Noise and Transients

Code of the MSc thesis *Deep-Sea Acoustic Noise and Transients: Background studies for acoustic neutrino detection in the Mediterranean Sea*, P. Poelmann, TU Delft and Nikhef, 2026.
It reads the recordings of the AMADEUS hydrophones of ANTARES and of a recorder near Pylos, describes the ambient noise and finds the transients with the neural network DeepExtractor.

Every topic has its own folder with the code and one notebook that shows how it works. Start with `acoustics/read_data.ipynb`.

## Files
```
acoustics/          the code, with one notebook per topic
  ambient/          ambient noise
  transients/       DeepExtractor and the transient catalogue
  neutrino/         neutrino pulses and the matched filter
pipeline/           scripts that apply the code to all data
data/               wind, sea state, calibration
  catalogue/        list of all transients
tests/              checks on synthetic data
```

## acoustics
Reading the data. `extract.py` turns an ANTARES ROOT file into sound per hydrophone. `data.py` opens these runs and the Pylos recordings, selects the clean time slices and applies the calibration.

- Notebook: `read_data.ipynb`, from a ROOT file to a noise spectrum

## acoustics/ambient
The ambient noise (Chapters 3 and 4): spectra and the noise model (`psd.py`, `spectra.py`), the coherence between hydrophones and the model with two terms (`directionality.py`), the cross-correlation between storeys (`interstorey.py`) and the noise fields (`theory.py`).

- Notebook: `ambient_noise.ipynb`, the noise of one run and the directions from which it arrives

## acoustics/transients
The transients (Chapter 5): splitting a recording into background and residual with DeepExtractor (`separation.py`), finding events (`events.py`), the catalogue and the directions (`catalogue.py`), click trains (`groups.py`), and the training and tests of the network (`training.py`, `backgrounds.py`, `injections.py`, `validation.py`).

- Notebook: `transients.ipynb`, from two seconds of sound to a click train and its direction

## acoustics/neutrino
The neutrino pulses, the matched filter (`neutrino.py`) and the search for transients that resemble a neutrino pulse (`candidates.py`), Chapters 2 and 6.

- Notebook: `neutrino_pulses.ipynb`, a simulated pulse hidden in recorded noise

## pipeline
Scripts that apply these methods to all data, such as the fit of the noise model (`noise_model.py`), the training of the network (`train.py`) and the search for transients (`scan_catalogue.py`, `catalogue.py`). Most of them take one run or recording at a time. Every script explains its arguments with `--help` and writes to `output/`.

## data
Small tables with the wind, the sea state and the calibration. The folder `data/catalogue` holds the list of all transients, 338,188 at AMADEUS and 925,923 at Pylos, with its own README. It can be used without the recordings.

## Installation
```bash
mamba env create -f environment.yml
mamba activate deep-sea-acoustics
pip install -e .
python tests/test_core.py      # optional check, needs no data
```

Not in this repository:
- **Recordings.** They belong to the ANTARES and KM3NeT collaborations.
- **Trained network.** Download `best_model.pt` and `scaler.pkl` from the [release](https://github.com/ppoelmann/Deep-Sea-Acoustics/releases/tag/v1.0) and put them in the folder `models/amadeus_short_phase2`.
- **Neutrino pulses.** The ACoRNE templates are in [Telescope_studies](https://github.com/ejbuis/Telescope_studies), folder `template_banks`.

The places of these files can be set with environment variables, listed at the top of `acoustics/data.py`.

## Credits
- DeepExtractor was developed by T. Dooney (MIT licence) and is installed as a dependency.
- The decoding of the ROOT files in `extract.py` follows `analyse_awf.py`, and the hydrophone positions come from `aTools.py`, both from the AMADEUS software of the ANTARES collaboration.
- The ACoRNE templates come from the repository of H. Baetsen.
