# Porting notes

Running log of what was ported into this repository from the research repository
(`/project/antares/ppoelman/`, "original" below), how the port was checked and what is open.
The earlier steps (extraction, catalogue scan, injections, matched filter against DeepExtractor)
were ported before this log was started; their checks are not repeated here.

Rule of the port: the implementation that ran for the thesis is the source of truth. Code is
cleaned (English names, no hard-coded paths, one module per topic) but the method, the
parameters and the data-quality filters are unchanged. Every equivalence test below compares
the output of this repository with the stored output of the original, on CPU. Test scripts are
kept outside the repository, in the scratch directory `codeport/` of the porting session
(`/tmp/claude-11789/-project-antares-ppoelman/653766ee-8266-4464-83ed-d99ae8c02534/scratchpad/codeport/`);
that directory can be wiped, the results are recorded here.

## 2026-12-16 (evening): Chapter 4 to the build of 16 Dec, 22:39 (82 figures)

New in the thesis since the build of 15:44: 4.6 fig:ch4-line-schematic, so the numbers from 4.6 on moved up by
one (the coherence figure is now 4.7, the last figure of the chapter 4.19); the other chapters are unchanged.
Every row of `docs/figures.md` checked against `report.aux` (82 labels, all equal). Test scripts and outputs in
scratch `codeport/1216b/` (`harness.py`, `compare.py`, `pixels.py` of `codeport/1216/`).

| Figure | Change | Check |
|---|---|---|
| 4.5 fig:ch4-pedestal-wind | ported: `ch4_crossover_wind_floor.py` (original `glitchlib/fig_omslag_wind_vloer_2026-12-16.py`), wind speed at which the wind term equals the floor per frequency, `acoustics.spectra.crossover_wind`. The fit inputs of 4.4 moved from the 4.4 script into `acoustics.psd.knudsen_fit_sites`, now used by both | 7 artists max rel. diff 0 against the original re-run; csv byte-identical to the thesis csv; pixels identical (0). 4.4 after the move: 31 artists max rel. diff 0 against the original dump of 16 Dec, pixels identical (0) |
| 4.6 fig:ch4-line-schematic | new, schematic: `ch4_line_schematic.py` (original `glitchlib/fig_lijn_schema_2026-12-16.py`); positions from `data.HYDROPHONE_POSITIONS` instead of aTools, storey heights 180/195/305 m as constants | 75 artists max rel. diff 3.5e-16; pixels identical (0) after laying out once for a PDF: drawn PNG-first (as `style.save` does) the constrained layout shifts by about a pixel (max grey diff 157, 4.2 % of the pixels) |
| 4.7 fig:ch4-coh-seastate, fig:ch4-coh-between | `ch4_coh_vs_frequency_seastate.py` now draws \|gamma\| (root per run of the clipped debiased \|gamma\|^2, median over the runs, y axis 0.01 to 1) as `glitchlib/fig_coh_mediaan_abs_2026-12-16.py`, and prints its band values; output `ch4_coh_abs_vs_frequency_seastate_median`. The \|gamma\|^2 version is no longer in the thesis and not kept | input `data/coherence_heranalyse_per_run_2026-11-24.npz`, key `klas` renamed `classes` (`adapt_coh_reduce.py`): 16 artists max rel. diff 0, 12 printed band lines identical, pixels identical (0) |

Figure numbers in the docstrings of the Chapter 4 scripts, `pipeline/interstorey.py`, `pipeline/two_terms.py`
and the README table moved up by one from 4.6 on; all numbered docstrings checked against `report.aux`.

`python tests/test_core.py`: 33 tests pass (new: the crossover wind speed gives equal terms).

## 2026-12-16: figures changed in the thesis since 15 Dec; `docs/figures.md` to the build of 16 Dec

The thesis build of 16 Dec (15:44) has 81 figures: new are 4.5 (fig:ch4-pedestal-wind), 5.3
(fig:ch5-unet-page) and A.7 (fig:appA-floorplan), so the numbers from 4.5 and from 5.3 on moved up by one.
Test scripts and outputs in scratch `codeport/1216/` (`harness.py` runs an original script with every write
redirected into scratch and dumps all plotted arrays; `compare.py`; `pixels.py` at 80 dpi).

| Figure | Change | Check |
|---|---|---|
| 4.2 fig:ch4-absorption | now all sea states with the Knudsen spectra minus the absorption dashed and no instrument noise (`fig_psd_twee_sites_knudsen.py`, `ABSORPTIE=1 EIGENRUIS=0`, thesis 15 Dec 17:12). Ported as `ch4_psd_two_sites.py --absorption`; the one-sea-state script `ch4_absorption_one_sea_state.py` is removed (its figure is no longer in the thesis) | 31 artists (28 lines) max rel. diff 0 against the original; pixels identical (0) to the thesis PDF; 4.1 without the option still pixel-identical |
| 4.4 fig:ch4-knudsen-abs | legend SS0-2 left column, SS3-6 right (empty fourth entry), as `fit_knudsen_absorptie.py` of 15 Dec | 31 artists max rel. diff 0 against the original re-run; fit parameters as before; pixels identical (0). Pylos input: the stored 105 ms spectra written in the `pylos-merge` format by a scratch adapter (`adapt_pylos_merge.py`, sea state and wind from `acoustics.data`) |
| 4.5 fig:ch4-pedestal-wind | new, still under revision: not ported. Candidates `glitchlib/fig_omslag_wind_vloer_2026-12-16.py` (in the thesis) and `fig_termen_tegen_wind_3freq_2026-12-16.py` | none |
| 5.3 fig:ch5-unet-page | `ch5_unet_feature_maps.py` already followed version E (`fig_unet_schema_2026-12-15_versieE.py`) | maps recomputed on CPU: all 16 arrays identical (0) to `featuremaps_meer_pulsen_v4.npz`; pixels identical (0) |
| A.7 fig:appA-floorplan, Table A.1 | `chA_floorplan_emitters.py` already drew the bare version of `fig_floorplan_emitters_kaal_2026-12-15.py` | csv byte-identical (shipped table and `--geometry`); pixels identical (0); Table A.1 equals the csv rounded |

The scripts of commit 62b3e62 (15 Dec) had no verification in the docs; checked now on the original
outputs, all against the thesis files: 5.7 (`pipeline/mismatch.py table` on the stored original runs:
911 rows, 8 columns identical to `ch5_mismatch_5ms.csv`; figure pixels 0), 6.1 (port catalogue tables and the
original injection parts: pixels 0), 6.2 (`pipeline/candidates.py join` on the 60 original shards identical
to `h6_nacht_alles_2026-12-10.csv`, 13,821 rows; `run` on 7 events within 8e-8 of the shard rows, snippets
1.2e-7; figure pixels 0), A.4 and A.5 (PNG identical, 0 level difference; A.5 on the v4 scan
`features_v4_p2otf_h12880` and `efficiency_proxy_p2otf_parts`). `pipeline/mismatch.py` exists since the first
commit; the old "not a pipeline step" in `docs/figures.md` was stale.

Figure numbers in the docstrings of the figure scripts were set from the labels in `report.aux`
(19 scripts), and the cross-references in docstrings, `pipeline/interstorey.py`, `pipeline/two_terms.py`,
`acoustics/validation.py`, `condor/efficiency.sub` and the README table were moved to the new numbers.
Section numbers in docstrings were not checked.

`python tests/test_core.py`: 32 tests pass.

## 2026-12-15: catalogue layer of Chapter 5 (tables, live time, directions, click trains, groups)

### What was ported

- `pipeline/scan_catalogue.py`: every scan now writes, next to its csv, a json record of its live time
  (label, pieces of 8 s, windows of 2 s, live time = 8/7 s per window, number of events, start of each
  piece); every row carries the window score `d` (`acoustics.events.window_statistics`,
  `window_score`: logistic model on log1p |crest|, |kurtosis|, |sparsity|, |snr_peak| with the
  coefficients of the original). Same rows as before otherwise.
- `acoustics/catalogue.py` (rewritten, merge unchanged): merge per folder (edge rule, 2 ms
  deduplication, excluded runs 30468-30502, f_peak >= 0; for 12881-12885 only windows with d >= -1);
  live time from the json records; block table (piece start, UTC from `data/run_utc.json`, ERA5 wind
  at the site from `data/amadeus_site_wind.csv`, sea state) and the block of every event; event
  rates per sea state and hour with the run bootstrap; the Pylos shard table (sea state and hour of
  the middle of the shard) with the file bootstrap; partner search on the five other hydrophones,
  coincidence table, plane-wave fit and elevation from the vertical pairs; the random-phase
  reference reader.
- `acoustics/groups.py` (new): tracks, click trains (rhythm chains), groups g6 and the instrument
  corrections g7/g8; rhythm trains for Pylos.
- `acoustics/neutrino.py`: `arrival_elevations`, the neutrino curve of fig:ch5-elevatie (copy of the
  original simulation, seed 2).
- `pipeline/catalogue.py` (new): modes `amadeus`, `directions`, `groups`, `pylos`; never overwrites.
  `condor/catalogue.sub` (one job per mode, 32 GB) and `condor/scan_catalogue_pylos.sub` (one job
  per Pylos shard of 30 min), checked with `condor_submit -dry-run` only.
- Data copied: `data/run_utc.json` (from `data/run_utc_2026-12-03.json`), `data/amadeus_site_wind.csv`
  (from `data/site_wind.csv`), `data/amadeus_tones.csv.gz` (run, t_event_s, L_ms, f_dom_khz of
  `data/toon_catalogus_2026-12-06.pkl`; read it with `float_precision="round_trip"`),
  `data/amadeus_emitters_storey6.csv` (the `*_emitters.csv` output of
  `fig_richting_ringen_2026-12-13_emitters.py`).
- Figure scripts (`figures/ch5/`): `ch5_centroid.py`, `ch5_shape_plane.py`, `ch5_rate_environment.py`,
  `ch5_scramble_counts.py`, `ch5_coincidence.py`, `ch5_elevation.py`, `ch5_click_trains.py`,
  `ch5_click_trains_per_hour.py`, `ch5_click_train_mean.py`, `ch5_catalogue_examples.py`,
  `ch5_direction_rings.py`, and the replots `ch5_time_elevation.py`, `ch5_band_level.py` (Section
  5.2.4). `ch5_chain.py` and `ch5_scramble_example.py` follow the thesis files of 13 Dec (axis label
  sigma_A; waveform row only).

### Adapters (scratch)

The original scan of 3 Dec 2026 (`/data/.../features_v5_alle_2026-12-03/h1288x/`) has no json
records. `adapt_records_amadeus.py` writes them with port code: windows per run from the scan logs
(`logs_h12880/*.out`, as `catalogus_sites.livetime_s`), piece starts from `blocks.npy` with the
stretch rule (7 x pieces = windows checked; 73 runs have 0 windows, sensor absent; 3985 runs).
`adapt_pylos.py` does the same for the 1104 Pylos shards from the scan logs and shard names.
`adapt_amadeus.py` writes `amadeus_12880.pkl` as `catalogus_sites.catalogus('amadeus')` (equal row
for row to the port merge, Appendix B.6 test of 13 Dec).

### Equivalence tests (CPU, scratch `codeport/`)

| Test | Against | Result |
|---|---|---|
| Pylos merge per shard | original per-shard cache, 3 shards | identical rows, 18 columns max rel. diff 0, NaN pattern equal; windows 1575/1568/1568 as the log |
| Pylos catalogue (adapters + port) | `2026-12-07_1104shards_samenvatting.txt` | 47,479,482 events, 551.18 h |
| AMADEUS live time | `catalogus_sites.livetime_s` | 128,504 s, equal |
| block table, block per event | `blokken_amadeus_12880_2026-12-03.pkl`, `bij_event` | 15,591 blocks; run, block, time, wind, hour, sea state identical; 3,763,440 of 3,892,127 events in a block, identical |
| tables 12881-12885 (`merge_folder`, d >= -1) | `v5_1288x.pkl` without the excluded runs | identical (2,944,258 / 2,862,501 / 2,953,604 / 2,701,641 / 3,147,495 rows, max diff 0, NaN equal) |
| directions (`six_hydrophone_directions`) | `richting_2026-12-03_merge2ms_fmin0/zes.pkl` | 3,892,127 rows; delays, partners, n_fit identical; c_fit 1.9e-9, rms 7.9e-10 us, elevation 1.7e-11 deg; azimuth differs for 5 events at exactly +-90 deg elevation (undefined there, not used) |
| trains (`six_hydrophone_trains`) | `treinen_zes_2026-12-03_merge2ms_fmin0.csv` | 4231 trains, all columns max abs diff <= 7e-12 |
| events, groups | INDELING (`catalogus_indeling_2026-12-03_merge2ms_fmin0.pkl`), G8 (`catalogus_g8_instrument_2026-12-06.pkl`) | 338,188 events, same index; elev6, npart, track size, g6, g8, kind identical |
| `pipeline/catalogue.py amadeus/directions/groups` on 4 runs (incl. excluded 30468) | the full tables | 30468 left out; 12880 rows equal to the full table of those runs; live time equal |
| `pipeline/catalogue.py groups` on the full port tables | the adapter result above | identical |
| figures 5.4, 5.7, 5.9-5.16, 5.18-5.22 | PDFs in `thesis/report/figures/ch5/` | pixels identical (0) for all; numbers as in `docs/figures.md` |
| scan step with the json record (`pipeline/scan_catalogue.py`, `test_scan1.py`), one piece of 8 s of Antares_033465, hydrophone 12881, CPU, 3.4 min | rows of that piece in `/data/.../features_v5_alle_2026-12-03/h12881/Antares_033465.csv` | 417 rows in both, same order; record 1 piece, 7 windows, 8.0 s, 417 events. Window time and `n_events_in_window` identical; event time 1.7e-6, `d` 1.2e-4, `snr_peak` 2.9e-4, `bg_rms` 1.8e-5, `peak_pa` 3.2e-4 (max rel. diff, all rows within 1 %). Shape columns: median rel. diff 0 to 9e-4, but 2 to 6 % of the rows differ by more than 1 % and 0.2 to 1.4 % by more than 10 % (`sigma_c`, `dur_e95`, `dur_10db`, `f_centroid`, `f_peak`, `bw_*`, `q`, `cyc_sigma`, `cyc_e95`; largest 40 % in `dur_e95`/`cyc_e95`). Cause not measured; the sizes fit small residual differences moving a threshold crossing (e95, -10 dB). The piece has no event at DE SNR >= 5, so the rows of the thesis selection are not tested here. Columns: the port writes `cyc_10db` and no `detected` (the original's per-window flag) |

`python tests/test_core.py`: 29 tests pass (new: merge rules, live-time record and blocks,
plane-wave fit, window score, neutrino elevations, click-train chains and tracks).

### Found in the original (reported, not changed)

1. The tables of 12881-12885 keep only windows with a score d >= -1; 12880 keeps every window.
   About 22 % fewer rows at low DE SNR, about 0.6 % above DE SNR 5. This enters the five thin
   lines of fig:ch5-scramble-counts and the partner search (coincidence, directions, groups).
   Probably left over from the earlier window selection.
2. The storey height above the sea floor in `acoustics.neutrino` (275 m, also the 5.4.2 text) has
   no source; the emitter geometry of fig:ch5-ringen uses about 300 m (aTools, z = -2175 m).
   Effect on the neutrino curve below one percentage point.
3. The partner search puts all runs on one time axis, run position x 1e5 s + event time. In
   float64 this rounds every delay by up to about 6e-8 s for the later runs, so near-ties flip (a
   partner at the 1.5 ms edge, the nearer of two partners, the join of a track). The thesis
   tables carry this rounding; the port reproduces it exactly. A run subset gives other labels
   for 3 % of the events in it. Measured on the full catalogue with the search done per run
   (scratch `measure_timekey.py`, repository unchanged): the group changes for 10,122 of 338,188
   events (3.0 %), group totals change by less than 1 % except the slow trains (833 -> 820),
   trains 4231 -> 4229.
4. The Pylos shard table must be read with `wav` as text (`catalogue.read_shards`): as a number it
   loses digits and the file bootstrap of fig:ch5-omgeving changes by up to 8.6 %.
5. `data/nacht_pylos_2026-12-07_logs/04_scramble.txt` gives the Pylos random-phase line of the
   earlier reference (1.14); the thesis figure 5.11 uses the amnet reference (1.074, job 203954).

### Not ported

- The random-phase calibration runs (`kalibreer_kruis_2026-12-01.py`); their hits are inputs of 5.11.
- The tone measurement on the raw recordings (`toon_catalogus_2026-12-06.py`); its table is an input.
- The injection run of Section 5.2.4 (`onzekerheid_catalogus_2026-12-11.py`); 5.9 and 5.10 only plot it.
- The figure script of 6.1 (its inputs are now ported) and 6.2.
- Fig. 5.20: only the two groups drawn; the table of the original (other groups, Gabor fits,
  neutrino comparison) is not made.

## 2026-12-13: Chapter 4 (ambient noise)

### What was ported

| New | Original | Notes |
|---|---|---|
| `acoustics/data.py: filter_flags`, `clean_mask(..., sensors=)` | `analysis.py: compute_clean_mask_v3`, `_hf_level_ts`, `_gauss_ratio_ts`; limits `global_filter_thresholds_fixed.npz` | `clean_mask` existed; the three tests are now exposed per hydrophone (needed for the rejection breakdown). Limits unchanged (already constants in `data.py`). |
| `acoustics/data.py: load_run(..., mmap=)` | `np.load(..., mmap_mode="r")` in `bronnen_per_blok.py` | memory map for the per-block cross-correlation |
| `acoustics/data.py: pylos_wind`, `pylos_sea_state`, `pylos_wind_speed`; `data/pylos_wind_era5.csv` | `Pylos_data/pylos_wind_era5_2026-11-19.csv` (from `scripts/fetch_era5_beide_sites_2026-11-19.py`), nearest-hour rule of `scripts/pylos_psd_alle_era5_2026-11-19.py`, wind interpolation of `glitchlib/fit_knudsen_absorptie.py` | table copied unchanged |
| `acoustics/psd.py` (AMADEUS part), `pipeline/psd.py amadeus`, `amadeus-merge` | `scripts/compute_filter_diagnostics_run_v4.py` (Condor `condor/filter_diag_v4.sub`; storey 22 with `PSD_SENSORS=13200-13205` via `condor/nieuwe_data/*/verwerk_run.sh`), `scripts/merge_filter_diag_v4.py` -> `psd_v4_per_run.npz` | Welch 2048 Hann, HTI mean calibration, median of dB and linear mean per category (clean, all rejected, per filter, unfiltered), counts. Dropped: the sea-state argument of the per-run job (stored but not read by any thesis script; the figures take `ss_blocks` from the run conditions) and the `utc_start` column of the merge (in `data.run_conditions()`); `psd_by_seastate_v4.npz` and `filter_diag_summary_v4.json` of the merge are not reproduced (not read by thesis scripts). |
| `acoustics/psd.py` (Pylos part), `pipeline/psd.py pylos-filters`, `pylos-clean`, `pylos-spectra`, `pylos-merge` | `condor/pylos_slices_105ms_2026-11-20/stap1_filters.py`, `stap1b_drempels.py`, `stap2_spectra.py`; segment time and sea state of `condor/pylos_psd_2026-11-16/psd_bestand.py` + `scripts/pylos_psd_alle_era5_2026-11-19.py` | slices of 15,099 samples, 3.3 kHz high-pass for the filters only, limits over all slices of all files, spectrum per 10 s segment = median over clean slices. The original took the sea state per segment from `pylos_psd_alle_era5_2026-11-19.npz`, a by-product of the older 10 s chain; the port computes it directly from the segment time (identical, see below), so the older chain is not needed. |
| `acoustics/directionality.py: run_all_pairs`, `pipeline/coherence.py pairs` | `scripts/coherence_final_run.py` (Condor `condor/coherence_final_batch.sub`; later months via `condor/nieuwe_data/`) -> `coherence_final_parts/` | 136 pairs of storeys 2, 3, 6 (12540 left out), windows 2048/8192/32768/131072, complex gamma at the two short windows, block mean of 16 bins at 131072, band means raw and debiased. Same file layout; the json gains the field `class`. |
| `acoustics/directionality.py: block_cross_spectra`, `pipeline/coherence.py blocks` | `scripts/coherentie_per_blok_2026-11-27.py`, `scripts/coherentie_per_blok_storeys_2026-11-27.py` (Condor `condor/coherentie_per_blok_2026-11-27/`, `..._storeys_2026-11-27/`) -> `coherentie_per_blok_parts{,_st2,_st22,_st23}/` | one job computes all four storeys (clean mask once); output `st6/`, `st2/`, `st22/`, `st23/`. Keys `G6`, `n6` renamed `G`, `n_pairs` (they hold the mean of the storey of the file, not always storey 6). |
| `acoustics/directionality.py: vertical_mean`, `class_spectra`, `CLASS_PAIRS`; `pipeline/coherence.py reduce` | `scripts/coherence_per_run_complex_2026-11-24.py` -> `data/coherence_per_run_complex_2026-11-24.npz`; `scripts/coherence_heranalyse_per_run_2026-11-24.py` -> `data/coherence_heranalyse_per_run_2026-11-24.npz`; pair choice of `scripts/coherence_heranalyse_2026-11-23.py` | the two reductions are one file now (keys G6, G8, n6, n8, GW, GB, run, ss, f2, f32). The pairs per class were chosen in the original from the first run with at least 130 pairs (six pairs evenly spread over the sorted keys); the resulting lists are written out as `CLASS_PAIRS` (read from `coherence_heranalyse_2026-11-23.npz`, key `paren`). |
| `acoustics/interstorey.py`, `pipeline/interstorey.py run`, `table` | `scripts/directionality/interstorey/bronnen_per_blok.py` (Condor `condor/interstorey_2026-11-13/`, `condor/interstorey_nieuw_2026-11-14/`), table of `scripts/directionality/interstorey/analyse_batch_2026-11-15.py` -> `data/interstorey_2026-11-13/blokken_2026-11-15_met_nieuw.csv` | keys translated: blok/block, duur_s/dur_s, vloer/floor, pieken/peaks, piek/peak, mediaan/median, kruis/cross, n_paren/n_pairs. The table has no `batch` column (old/new directory of the original). Hydrophone positions from `data.HYDROPHONE_POSITIONS` instead of `aTools.Get_hydpos_measured` (differences below 2e-16 m). |
| `condor/psd.sub`, `condor/coherence.sub`, `condor/interstorey.sub` | the Condor directories named above | one job per run or recording, `request_gpus = 0`. Checked with `condor_submit -dry-run`. |

### Equivalence tests (CPU, scratch `codeport/`)

| Test script | Compared with | Data | Result |
|---|---|---|---|
| `test_psd_amadeus.py` | `filter_diag_parts_v4/<run>.npz` (all fields) | Antares_035457, 031730, 043537 (storeys 6 and 2) | identical, max relative difference 0 |
| same | `filter_diag_parts_v4_st22/<run>.npz` | Antares_035865, `--sensors 13200-13205` | identical, 0 |
| `test_psd_merge.py` | rows of `psd_v4_per_run.npz` | the three runs above | identical |
| `test_pylos.py` part 1 | `/data/.../pylos_slices_105ms_2026-11-20/<file>.npz` | recording 201650198.180206105836 (read from dCache) | identical (segment, time, sigma, Gaussian ratio, HF level) |
| `test_pylos.py` part 2 | `data/pylos_105ms_drempels_2026-11-20.json`, `/data/.../pylos_slices_105ms_2026-11-20_clean.npz` | `pylos-clean` run on the 276 stored original slice files | thresholds equal to the last digit; clean flags, segment and file index identical (18,844,865 slices, 75.1 % clean) |
| `test_pylos.py` part 3 | `/data/.../pylos_spectra_105ms_2026-11-20/<file>.npz`; `ss_0h` of `pylos_psd_alle_era5_2026-11-19.npz` | same recording; sea state for all 198,367 segments | spectra, n_clean identical; segment time and sea state identical for all segments |
| `test_coherence_pairs.py` | `coherence_final_parts/<run>.{npz,json}` | Antares_043537 (78 pairs), Antares_035457 (136 pairs) | all 755 spectra identical; L, counts, band means identical; geometry (sep_m, angle_deg, transit_ms) max relative difference 8.9e-10 (positions: 1.4e-9 m instead of 0 in one coordinate) |
| `test_coherence_blocks.py` | `coherentie_per_blok_parts{,_st2,_st22}/<run>.npz` | Antares_035457 (storeys 6, 2, 22; 23 not in the run) | identical |
| `test_coherence_reduce.py` | `data/coherence_per_run_complex_2026-11-24.npz`, `data/coherence_heranalyse_per_run_2026-11-24.npz` | `reduce` run on the first 300 stored original parts | run list, sea state, G6, G8, n6, n8, GW, GB, frequency axes identical |
| `test_interstorey.py` | `interstorey_parts_v1/<run>.json`, rows of `blokken_2026-11-15_met_nieuw.csv` | Antares_035457 (2 blocks), Antares_043537 (0 blocks) | same structure; numbers max relative difference 7e-15 (json), 4e-16 (table) |

Run times on the login node: PSD 6-44 s per run, Pylos filters 110 s and spectra 47 s per
recording of 2 h, all pairs 26-84 s per run, blocks 8 s, interstorey 47 s per run.

### Tests in `tests/`

Three synthetic tests added (per-block sums equal the run coherence; the cross-correlation finds
a known delay; the Pylos rate-of-change filter rejects the slices around a loud slice and the
file-name time is read as UTC). `python tests/test_core.py`: 21 tests pass. `pytest` is not
installed in `thesis-env`, so `python -m pytest tests` does not run there; `environment.yml`
lists it.

### Fixed along the way

- The Condor files took their defaults from lines like `N = 12`, which override a value given
  on the command line (`condor_submit condor/efficiency.sub N=1` still queued 12 jobs). All
  `.sub` files now set defaults with `if ! defined ... endif`. `STEP` cannot be used as a macro
  name (it is HTCondor's built-in step number); the new files use `MODE`.

### Not ported here (local figure-level steps of Chapter 4)

- The two-term fits per block and per frequency band (`scripts/directionality/ruismodel/fit_twee_termen*.py`
  -> `data/twee_termen_per_blok*.npz`, `twee_termen_per_band_blok.npz`); see the figure notes in `docs/figures.md`.
- `scripts/pylos_spectra_105ms_per_zeegang_2026-11-22.py` (median Pylos spectrum per sea state, a csv read by figures 4.1 and 4.2).
- Global AMADEUS filter limits (`global_filter_thresholds_fixed.npz`): written on 2026-08-31 in an
  interactive session from `scripts/compute_global_filter_stats_run.py` + `merge_global_filter_stats.py`
  (Condor `global_filter_stats_batch.sub`) with a corrected rate-of-change width; no script reproduces the
  corrected file. The limits are constants in `acoustics/data.py`, so nothing depends on that file.

## 2026-12-13: noise segments (Sections 5.1, 5.2, Chapter 6)

### What was ported

| New | Original | Notes |
|---|---|---|
| `acoustics/backgrounds.py` (AMADEUS), `pipeline/noise_segments.py run`, `merge`, `condor/noise_segments.sub`, `data/amadeus_background_runs.txt` | `scripts/extract_real_amadeus_backgrounds_run.py` (Condor `condor/extract_real_amadeus_backgrounds_batch.sub`, 2779 runs), `scripts/merge_real_amadeus_backgrounds.py` -> `real_amadeus_backgrounds_v1.npz` + `_segments.npy` (33,119 x 288,000) | hydrophone 12880; clean mask with the rate-of-change limit of `global_filter_thresholds.npz` (4.4478e-3 V; the first global pass, NOT the corrected 3.158e-4 V of the spectra and the coherence: this is what the training noise was made with); tonal check (15 dB, 35 %); groups of 20 contiguous clean timeslices; flat 145 dB; 250 -> 144 kHz. Dropped: the per-segment sea state (from `data/run_to_seastate.json`, an older definition, not read by the training or the injections). The run list is shipped because the pool, and so the subset, depends on it. |
| `acoustics/backgrounds.py: subset_rows`, `pipeline/noise_segments.py subset` | no script in the original repo: `real_amadeus_backgrounds_subset2000.npy` + `_index.npy` were written in an interactive session on 13 Oct 2026 (`current_state.md`: "2000 segments, fixed seed 20261013, with _index.npy") | the rule was reconstructed and verified: `np.sort(np.random.default_rng(20261013).permutation(33119)[:2000])` gives the stored index exactly; other candidate rules (choice, RandomState) do not. |
| `acoustics/backgrounds.py` (Pylos), `pipeline/noise_segments.py pylos`, `data/pylos_left_out_recordings.txt` | `scripts/pylos/maak_pylos_bg_willekeurig_2026-12-02.py` (run on the login node; `condor/pylos_p2_willekeurig_2026-12-02/` only used the file) -> `/data/.../pylos_p2_willekeurig_2026-12-02/real_pylos_backgrounds_willekeurig1613{.npy,_index.csv}` | the 20 left-out recordings were the WAV files in `Pylos_data/`; their names are now listed in the repository. `--max-rows` stops the draw early (tests). |

### Equivalence tests (CPU, scratch `codeport/`)

| Test script | Compared with | Data | Result |
|---|---|---|---|
| `test_backgrounds_amadeus.py` | `real_amadeus_backgrounds_parts/<run>.npz`, `amadeus_contamination_parts/<run>.json` | Antares_035457 (7 segments), 031730 (9), 043537 (0) | segments and summaries identical |
| same | rows of `real_amadeus_backgrounds_v1_segments.npy` with the same `run_name` | merge of the three runs | identical |
| same | `real_amadeus_backgrounds_subset2000.npy`, `_index.npy` | `subset --max-rows 5` on the original pool; index rule for all 2000 rows | first 5 rows identical; index identical |
| `test_backgrounds_pylos.py` | `real_pylos_backgrounds_willekeurig1613.npy`, `_index.csv` | `pylos --max-rows 12` (19 s); the draw sequence of all 1613 rows simulated from the recording lengths | 12 segments and index rows identical; all 1613 (recording, start sample) identical, so no segment was drawn again |

### Fixed along the way

- `acoustics/data.py`: the comment on the noise files said all segments are in Pa; the Pylos
  segments are in WAV units (see `acoustics/backgrounds.py`).

## 2026-12-13: DeepExtractor training (Section 5.1, Appendix B)

### What was ported

| New | Original | Notes |
|---|---|---|
| `acoustics/training.py` | `deepextractor_pylos/noise_generation.py` (Timmer-Koenig), `whitening.py`, `data_generation_glitch.py` (five classes, `ringdown_band`), `pylos_reference_mirror/data_generation_glitch_short.py` (log-uniform 0.03-30 ms, 1-60 kHz, 1-3 per tile), `generate_timeseries_amadeus_short.py` | one module. Whitening and STFT reuse `acoustics/deepextractor.py` (identical functions). `whitened_snr_scaling` is copied in, with the `+ 1e-300` guard that the thesis environment carried as an uncommitted local patch of DeepExtractor; the port therefore works with the upstream commit in `environment.yml`. |
| `data/amadeus_psd_ss3_v3.csv` | `psd_by_seastate_v3.npz`, column `ss3` (379 runs, storey S6), mean over runs | 32 KB instead of 21 MB; the mean is stored with full precision (round trip exact). The producer of the v3 file (`scripts/compute_psd_run_v3.py`, `merge_psd_v3.py`) is not ported: the phase 1 noise is whitened against this same PSD, so its shape drops out (measured 30 Jul 2026, docstring of `generate_timeseries_amadeus_short.py`). |
| `pipeline/train.py 1` | `pylos_reference_mirror/train_amadeus_short_phase1_onthefly.py` | as asked, the on-the-fly script. See "phase 1" below. |
| `pipeline/train.py 2` | `pylos_reference_mirror/train_amadeus_short_phase2_onthefly.py` (run of 7 Oct 2026 -> `notebook07_output_amadeus_short_p2_otf/`, the network of the thesis) | defaults of that run: `--noise` = the pool of `pipeline/noise_segments.py merge` (`real_amadeus_backgrounds_v1_segments.npy`), `--phase1` = the phase 1 output, fresh Adam. |
| `condor/train.sub` | `submit_amadeus_short_phase1.sub`, `submit_amadeus_short_p2_otf.sub` + wrappers | `request_gpus = 1`, L40S, `+JobCategory = "long"`, `+UseOS = "el9"`, 16 GB, 4 CPUs (the 50 GB of phase 1 was for the disk cache that the on-the-fly version does not have). `condor/python.sh` now hides the GPU unless `ACOUSTICS_GPU=1`, which only `train.sub` sets; the `/.singularity.d/libs` path of the original wrapper is kept for that case. |

Left out, none used for the network of the thesis: the switches `CARRY_OPTIMIZER` (Adam state of
phase 1), `KURT_MAX`/`CREST_MAX` (cleanliness cut, off by default), `GLITCH_MIN_S`/`GLITCH_MAX_S`,
`SEGMENT_S`, `OUT_SUFFIX`/`OUT_DIR`/`REAL_BG` (replaced by arguments) and the sixth
"bipolar" class (`BIPOLAR_FRAC`, added 10-11 Oct; used by the Pylos phase 2 of 27 Oct, which is
not the network of the thesis). Added: `losses.csv` per epoch (the original only printed them),
`--epochs`, `--pieces-per-epoch`, `--val-pieces`, `--batch-size`, `--workers` for smoke tests; the
loss plot has no title.

The generator of 7 Oct. `data_generation_glitch_short.py` is not in git and was changed on 10 and
11 Oct: a sixth class, and one extra random number per injection to choose it. As found on 28 Nov
(evidence note `ch5.1_deepextractor.md`), `BIPOLAR_FRAC=0` alone does not give the generator of
7 Oct; leaving out the extra random number does (`train_amadeus_short_phase2_onthefly_val2.py`).
The port draws the five classes directly, which is that generator.

### Equivalence tests (CPU, `codeport/test_train.py`)

Compared with the original modules, with the generator of 7 Oct as above.

| Quantity | Max rel. diff. |
|---|---|
| phase 1 PSD (CSV against the mean of `ss3`) | 0 |
| Timmer-Koenig noise, 4 tiles, seed 3 | 0 |
| injections, 4 seeds x 50 tiles (input and target) | 0 |
| phase 1 validation block 0 (64 tiles, seed 2,000,000) = `maak_paar` | 0 |
| STFT 512/64/32 | 0 |
| phase 2 split (seed 42: 1290 training, 323 validation segments) | identical |
| whitening of a 2 s segment into 31 tiles | 0 |
| **phase 2 scaler against the stored `scaler.pkl` of the thesis network** (mean 18.917631334459415, scale 628.5235292310139) | **0** |
| phase 2 validation spectrograms, tiles 0, 5, 30, 31, 1999 | 0 |
| phase 1 validation spectrograms, tiles 0, 63, 64 | 0 |

Smoke runs on CPU (`--epochs 1 --pieces-per-epoch 8 --val-pieces 8 --batch-size 4`): phase 2
from the phase 1 checkpoint of the thesis, 61 s, 3.2 GB RAM; resumed from `resume.pt` for a
second epoch; phase 1 with two data workers, 49 s. The losses of these runs mean nothing (two
batches). Not run: any real training (GPU only).

### Phase 1: on-the-fly against the run of the thesis

The phase 1 network of the thesis (`notebook07_output_amadeus_short_phase1/`, 5 Oct, best val
0.0331 at epoch 22 of 31) was trained with `train_amadeus_short_phase1.py`, not with the
on-the-fly script ported here. The recipe is the same (generator, PSD, STFT, network, LR 1e-4,
patience 4 and 9, batch 32); the difference is how the data are presented: the run of 5 Oct
wrote 50,000 training and 10,000 validation tiles to disk once (unseeded) and trained on these
for every epoch, the on-the-fly script makes 32,000 fresh training tiles per epoch and 4000 fixed
validation tiles (seeded). Its scaler is therefore fitted on other tiles (port: mean 0.0321,
scale 631.83; thesis: mean -0.0630, scale 627.48, unseeded so not reproducible). No on-the-fly
phase 1 run with the defaults of 5 Oct exists (the `p1_otf_*` runs all changed the glitches).

## 2026-12-13: figure scripts and `docs/figures.md`

Ported in four groups (Chapters 2-3, Chapter 4 spectra, Chapter 4 coherence, Chapters 5-6 and
Appendix B); the full table with the verification of every figure is `docs/figures.md`. Method: each
original figure script was run in a scratch directory with all its writes redirected, the ported
script was run on inputs in the format of this repository's pipeline (built from the stored
original outputs by running the ported merge/reduce steps on the original parts or by a key-renaming
adapter), and every plotted array was compared; renders at 80 dpi were compared with the PDFs in the
thesis. Test scripts: scratch `codeport/figs_*`.

Result: 49 of the 76 figures have a script (`figures/ch2..ch6`, `figures/appendix`). All of them
reproduce the plotted data of the original exactly or to rounding (largest difference 2e-14
relative); most renders are pixel-identical to the thesis. Not ported:
- literature, own drawings, TikZ, placeholder: 2.1-2.5 (2.2 TikZ), 3.2, 3.4, 3.7, 3.12, 5.1, A.6;
- notebook cell / old figure: A.4 (nb18 cell 49, export not recorded), A.5 (v4 catalogue; its
  script was edited after the PNG);
- 5.6 (mismatch injection runs, condor 156682/186709, not a pipeline step);
- the catalogue figures 5.9-5.14, 5.16-5.20, 6.1, 6.2: they need the analysis chain after the
  catalogue merge (classification INDELING, six-hydrophone directions RICHTING and click trains,
  g7/G8 labels, live time per block, the Pylos catalogue, random-phase calibration hits, the night
  candidate search). The merge itself is ported (`acoustics/catalogue.py`; 3,892,127 rows identical to
  `catalogus_sites.catalogus('amadeus')`) and so is the neutrino cluster.

New modules and steps added with the figures: `acoustics/theory.py` (analytic noise-field models,
matched-filter illustration), `acoustics/catalogue.py`, `acoustics/validation.py` (the 12 noise bursts
of the mismatch test), functions in `acoustics/psd.py`, `directionality.py`, `interstorey.py`;
`pipeline/psd_sea_state.py` (the two CSVs of Figs. 4.1/4.2, byte-identical to the originals),
`pipeline/two_terms.py` (the two-term fits, identical to `data/twee_termen_per_{blok,band_blok,
blok_storeys}.npz`; this closes the "not ported" item of the Chapter 4 section above). Data copied:
`data/lahmann2012_temperature_digitised.csv` (hand-digitised, no script),
`data/pylos_recorder_noise_tank_2017.csv` (copy of `data/pylos_eigenruis_tank_2017.csv`).

The Pylos chain [PYL-ALL] (`pylos_psd_alle_era5_2026-11-19.npz`, 10 s chain `pylos_psd_2026-11-16`)
is not needed: Figures 4.1-4.4 take from it only the file list, segment times, sea state and wind,
and the ported `pylos-merge` output equals these for all 198,367 segments.

Points left as found:
- Fig. 4.14: the bootstrap of the "peak, 15 m" error bars draws table rows by position. With the
  original row order (old batch, then new) the port is identical; on the ported table (sorted by run
  and block) the medians are equal and the error-bar ends move by at most 0.0034.
- Fig. 4.17 fit: the storey separations of storeys 22/23 are constants (`STOREY_SEPARATION`, the mean
  `sep_m` the original computed), since those storeys are not in the `pairs` output.
- A.3 reads the `pairs` output directly instead of the cache `split_means_25000.npz` (nb18 prelude);
  maps differ by at most 3.4e-8 of their maximum (the cache summed in complex64). The constant 0.025
  subtracted above 8 kHz is kept; no documented reason found.
- Constants of runs that are not ported: the thresholds of Fig. 5.8 (0.85 AMADEUS, 1.07 Pylos =
  1.074 of job 203954 rounded) and the MF threshold 46.15 of Fig. 6.4.
- Fig. 6.3 was checked on the original analysis CSVs with renamed keys, not on the output of
  `pipeline/mf_vs_de.py analyse`.
- Fig. 5.5 no longer prints the pycbc mismatches quoted in its caption (pycbc is not a dependency).
- Fig. 5.15 takes the click train (run and times) as arguments; its choice
  (`fig_click_train_example.py`) is not ported. Fig. B.2 takes the two training logs as arguments; its
  right panel is the replay of 29 Nov, not the run of 7 Oct.
- Table `tab:ch4-knudsen-abs`: the 4.4 script fits storey 6 and Pylos only, not storeys 2 and 22 of
  the table; `ch4_slopes.csv` of `fig_niveau_wind.py` (cited in the ch4.1 evidence note) is not made.
- Lines kept because they are in the printed figures although the bare-figure rule forbids them:
  zero line 2.6, threshold 2.7, grids 3.1, 3.3, 3.9-3.11, 3.13, region letters 3.16, site names 3.14,
  dotted lines 4.9, sea-state titles 4.16. Figs. 2.6/2.7 now use the common style (tick labels 8 pt
  instead of 9 pt). Fig. 3.14 keeps its own layout and writes a PNG only (the PDF would be 17 MB).

## 2026-12-13: environment

`environment.yml` pins the minor versions of thesis-env for everything the code imports: numpy 1.26,
scipy 1.16, pandas 3.0, matplotlib 3.8, scikit-learn 1.9, joblib 1.5, soundfile 0.14, uproot 5.7
(awkward 2.9), cartopy 0.26 and shapely 2.2 (Fig. 3.14), torch 2.5.1, DeepExtractor at commit
40bdb1a. pytest is listed without a version: it is not installed in thesis-env. The local patch of
DeepExtractor (`whitened_snr_scaling`, `+ 1e-300`) is not needed: `acoustics/training.py` carries it.
