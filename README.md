# thesis-code

Analysis code behind the MSc thesis *(title)*, P. Poelmann, TU Delft / Nikhef, 2026.
The thesis studies the ambient noise and the transients in the deep sea at the
AMADEUS hydrophones of the ANTARES telescope and at the Pylos site, and what they
mean for the acoustic detection of ultra-high-energy neutrinos.

## Layout

| Folder | Contents |
|---|---|
| `acoustics/` | the package that all scripts import |
| `pipeline/` | the heavy processing steps, in the order of the table below |
| `condor/` | job files for the steps that run on the Stoomboot cluster |
| `figures/` | one script per figure or table of the thesis, per chapter |
| `docs/` | data locations and the list figure → script → data |

## Installation

```bash
mamba env create -f environment.yml
mamba activate thesis-code
```

DeepExtractor (T. Dooney, MIT licence) is installed as a dependency at the commit used in the thesis.
Install this repository into the environment with `pip install -e .`, or run the scripts from the
repository root with `PYTHONPATH=.`.

Check the installation with the synthetic tests (no data needed; `pytest tests` works too when
pytest is installed):

```bash
python tests/test_core.py
```

## Data

The recordings are not part of this repository. The scripts find them through environment
variables; the defaults are the locations on the Nikhef file systems.

| Variable | Contents |
|---|---|
| `ACOUSTICS_EXTRACTED` | AMADEUS runs extracted with `python -m acoustics.extract` |
| `ACOUSTICS_PYLOS_WAV` | Pylos recordings (WAV, 144 kHz) |
| `ACOUSTICS_NOISE_AMADEUS`, `ACOUSTICS_NOISE_PYLOS` | noise segments of 2 s for the injections |
| `ACOUSTICS_JASPER` | simulated neutrino pulses (JASPER tables, 144 kHz) |
| `ACOUSTICS_ACORNE` | ACoRNE templates of the matched filter |
| `ACOUSTICS_CHECKPOINT` | trained DeepExtractor network |
| `ACOUSTICS_DATA` | small tables shipped in `data/` (wind and sea state per run, calibrations, the run list of the noise pool, the PSD of the simulated training noise) |
| `ACOUSTICS_FIGURES` | where the figure scripts write (default `output/figures`) |

The AMADEUS noise segments of the injections are 2000 rows of the training pool of 33,119
segments (`pipeline/noise_segments.py`); the Pylos ones are in the units of the WAV files, not
in Pa. `docs/figures.md` lists the input of every figure.

## Running

Every step writes into `output/` and never overwrites a file that exists. Long steps run on
HTCondor through `condor/python.sh`, on CPU only, except the training (`condor/train.sub`, one
GPU). Submit one test job first and compare it with an earlier run.

| Step | Command | Thesis |
|---|---|---|
| extract AMADEUS runs from the ROOT files | `python -m acoustics.extract <run>` | Ch. 3 |
| AMADEUS spectra per run | `pipeline/psd.py amadeus`, `condor/psd.sub`; then `pipeline/psd.py amadeus-merge` (storey 22: `--sensors 13200-13205` into its own directory, merged into `output/psd_amadeus_st22_per_run.npz`) | Sec. 3.3, 4.1, App. A |
| Pylos spectra per 10 s segment | `pipeline/psd.py pylos-filters` (Condor), `pylos-clean`, `pylos-spectra` (Condor), `pylos-merge` | Sec. 4.1 |
| median spectrum per sea state, both sites | `pipeline/psd_sea_state.py amadeus`, `pipeline/psd_sea_state.py pylos` | Figs. 4.1, 4.2 |
| coherence of all hydrophone pairs per run | `pipeline/coherence.py pairs`, `condor/coherence.sub`; then `pipeline/coherence.py reduce` | Sec. 4.2-4.4, App. A |
| coherence of the vertical pairs per data block | `pipeline/coherence.py blocks`, `condor/coherence.sub MODE=blocks` | Sec. 4.5, 4.6 |
| two-term fits per block | `pipeline/two_terms.py blocks`, `bands`, `storeys` | Figs. 4.13-4.17 |
| cross-correlation per block between storeys | `pipeline/interstorey.py run`, `condor/interstorey.sub`; then `pipeline/interstorey.py table` | Sec. 4.4, Figs. 4.10, 4.12, 4.14 |
| noise segments of 2 s | `pipeline/noise_segments.py run`, `condor/noise_segments.sub`; then `merge`, `subset`; Pylos: `pipeline/noise_segments.py pylos` | Sec. 5.1, 5.2, Ch. 6 |
| DeepExtractor training | `pipeline/train.py 1`, then `pipeline/train.py 2`, `condor/train.sub` (GPU) | Sec. 5.1, App. B |
| transient catalogue | `pipeline/scan_catalogue.py`, `condor/scan_catalogue.sub` (one folder `h<sensor>` per hydrophone of storey 6; Pylos: one folder of shards) | Sec. 5.3 |
| catalogue tables, live time, blocks and sea state | `pipeline/catalogue.py amadeus`, `pipeline/catalogue.py pylos` (`condor/catalogue.sub`; Pylos needs a worker node) | Sec. 5.3, Figs. 5.11-5.14 |
| directions from the six hydrophones of storey 6 | `pipeline/catalogue.py directions` | Sec. 5.3, Figs. 5.15, 5.16 |
| click trains and groups | `pipeline/catalogue.py groups` (tone table `data/amadeus_tones.csv.gz` as input) | Sec. 5.4, Figs. 5.18-5.22 |
| injections at a peak SNR | `pipeline/efficiency.py`, `condor/efficiency.sub` | Sec. 5.2, Fig. 5.8, neutrino cluster of Sec. 6.1 |
| matched filter against DeepExtractor | `pipeline/mf_vs_de.py run`, `condor/mf_vs_de.sub`, then `pipeline/mf_vs_de.py analyse` | Sec. 6.2, Fig. 6.3 |
| figures | `python figures/<chapter>/<script>.py` (see `docs/figures.md`) | all |

Each script explains its arguments in its docstring (`--help`). Example, one test injection on
the login node:

```bash
python pipeline/efficiency.py amadeus neutrino --shard 0 --max-rows 2 --out output/test
```
