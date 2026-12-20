"""Checks of the core modules on synthetic data.

These tests need no recordings and no trained network. Run with ``pytest tests`` or with
``python tests/test_core.py``.
"""
import importlib.util
import os
import re

import numpy as np

from acoustics import data, extract
from acoustics.ambient import directionality, interstorey, psd, spectra
from acoustics.transients import backgrounds, catalogue, events, injections, training
from acoustics.neutrino import neutrino

RNG = np.random.default_rng(0)


# --- spectra ---------------------------------------------------------------------------------

def test_reference_curves():
    assert spectra.knudsen(1.0, 0) == 44.5
    assert np.isclose(spectra.knudsen(10.0, 0), 44.5 - 17.0)
    assert spectra.thermal(1.0) == -15.0
    assert np.isclose(spectra.thermal(10.0) - spectra.thermal(1.0), 20.0)


def test_surface_absorption():
    f = np.array([1.0, 5.0, 20.0, 50.0])
    a = spectra.surface_absorption(f, 2.2)
    assert np.all((a > 0) & (a <= 1))
    assert np.all(np.diff(a) < 0)                         # more absorption at higher frequency
    assert np.all(spectra.surface_absorption(f, 0.85) > a)   # less water above a shallower hydrophone


def test_noise_model_fit_recovers_parameters():
    f = np.linspace(5, 25, 40)
    wind = np.arange(1, 30, 2.0)
    true = (45.0, 1.5, 47.0, 2.3)
    levels = spectra.noise_model(true, f, wind, 2.2)
    p, rms, worst, _ = spectra.fit_noise_model(f, wind, levels, 2.2)
    assert np.allclose(p, true, atol=1e-4)
    assert rms < 1e-6


def test_bootstrap_draws_stay_in_step():
    """Skipping a data set in the bootstrap advances the generator by exactly the draws of that data set."""
    f = np.linspace(2, 30, 29)
    wind = np.repeat([4.0, 8.0, 12.0], 20)
    levels = spectra.noise_model((45.0, 1.5, 50.0, 1.7), f, wind, 2.0) + RNG.normal(0, 1, (60, 29))
    centres = np.array([4.0, 8.0, 12.0])
    one, two = np.random.default_rng(5), np.random.default_rng(5)
    spectra.bootstrap_noise_model(f, levels, wind, centres, 2.0, 3, one, fit=False)
    assert spectra.bootstrap_noise_model(f, levels, wind, centres, 2.0, 3, two, advance_only=True) == (None, None)
    params, spread = spectra.bootstrap_noise_model(f, levels, wind, centres, 2.0, 4, one)
    params2, spread2 = spectra.bootstrap_noise_model(f, levels, wind, centres, 2.0, 4, two)
    assert np.array_equal(params, params2) and np.array_equal(spread, spread2)
    assert params.shape == (4, 4) and spread.shape == (3, 29) and np.all(spread < 1.0)


def test_crossover_wind():
    f = np.linspace(5, 25, 9)
    p = (45.0, 1.5, 47.0, 2.3)
    v0 = spectra.crossover_wind(p, f, 2.2)
    for fk, v in zip(f, v0):                              # at v0 the two terms are equal: total = floor + 3 dB
        total, floor = spectra.noise_model(p, [fk], [v], 2.2, parts=True)
        assert np.isclose(total[0, 0] - floor[0], 10 * np.log10(2))
    assert np.isclose(v0[0], spectra.fit_noise_model(f, np.arange(1, 30, 2.0),
                                                     spectra.noise_model(p, f, np.arange(1, 30, 2.0), 2.2), 2.2)[3],
                      rtol=1e-4)


# --- directionality --------------------------------------------------------------------------

def test_field_limits():
    x = np.array([1e-3])
    assert np.isclose(directionality.surface_field(x).real[0], 1.0, atol=1e-5)
    assert np.isclose(directionality.surface_field(x).imag[0], 0.0, atol=1e-3)
    assert np.allclose(directionality.plane_wave(np.linspace(0.1, 5, 10), 0.0), 1.0)


def test_two_term_fit_recovers_parameters():
    f = np.linspace(0, 20000, 513)
    s, h = directionality.two_terms(f, 0.4, 0.3, 12.0)
    gamma = (s + h)[None, :]
    a_s, a_h, theta, left, _, _ = directionality.fit_two_terms(f, gamma)
    assert np.isclose(a_s[0], 0.4, atol=1e-6)
    assert np.isclose(a_h[0], 0.3, atol=1e-6)
    assert theta[0] == 12.0
    assert left[0] < 1e-6


def test_coherence_of_identical_and_independent_signals():
    x = [RNG.normal(size=(40, 4096))]
    g, n = directionality.coherence(x, x, 2048)
    assert n >= directionality.MIN_SEGMENTS
    assert np.allclose(np.abs(g[1:-1]), 1.0)
    y = [RNG.normal(size=(40, 4096))]
    g, n = directionality.coherence(x, y, 2048)
    assert np.mean(np.abs(g) ** 2) < 5.0 / n               # bias level of independent noise


def test_vertical_pairs_are_vertical():
    for storey, pairs in directionality.VERTICAL_PAIRS.items():
        for a, b in pairs:
            d = directionality.sensor_position(b) - directionality.sensor_position(a)
            assert 0.8 < d[2] < 0.9
            assert np.hypot(d[0], d[1]) < 0.05


# --- events ----------------------------------------------------------------------------------

def burst(fs, f0, n_cycles, amplitude):
    t = np.arange(int(n_cycles / f0 * fs)) / fs
    return amplitude * np.sin(2 * np.pi * f0 * t) * np.hanning(len(t))


def test_hysteresis_finds_a_burst():
    fs = 144000.0
    x = RNG.normal(size=int(0.5 * fs))
    b = burst(fs, 20000.0, 10, 20.0)
    i = int(0.25 * fs)
    x[i:i + len(b)] += b
    env = events.teager(x)
    found = events.hysteresis_events(env, fs)
    assert len(found) == 1
    i0, i1, ip = found[0]
    assert i0 <= i + len(b) // 2 <= i1
    sp = events.spectral(x, fs, i0, i1, band_hz=(1000.0, 70000.0))
    assert abs(sp["f_peak"] - 20000.0) < 1000.0
    assert abs(events.duration_db(events.hilbert_envelope(x), fs, i0, i1) - len(b) / fs) < len(b) / fs


def test_noise_alone_gives_no_event():
    fs = 144000.0
    env = events.teager(RNG.normal(size=int(0.5 * fs)))
    assert events.hysteresis_events(env, fs) == []


# --- neutrino --------------------------------------------------------------------------------

def test_matched_filter_reaches_rho_opt():
    n = int(0.2 * neutrino.FS)
    t = np.arange(400) / neutrino.FS
    template = np.sin(2 * np.pi * 8000 * t) * np.exp(-((t - t.mean()) / 2e-4) ** 2)
    noise = RNG.normal(size=n)
    S, fk = neutrino.noise_spectrum(noise, n)
    m = neutrino.band_mask(fk)
    x = noise.copy()
    i0 = n // 2
    x[i0:i0 + len(template)] += 20.0 / neutrino.rho_opt(template, n, S, m) * template
    bank = neutrino.TemplateBank({"t": template}, n)
    snr, arg = bank.snr(x, S, m)
    hits = bank.hits(snr, arg)
    best = neutrino.best_near(hits, i0 + int(np.argmax(np.abs(template))))
    assert 16.0 < best < 24.0


def test_scramble_keeps_the_spectrum():
    x = RNG.normal(size=4096)
    y = neutrino.scramble(x, 1)
    assert np.allclose(np.abs(np.fft.rfft(x)), np.abs(np.fft.rfft(y)))
    assert not np.allclose(x, y)


def test_cluster_holds_its_fraction():
    q = 10 ** RNG.normal(0.3, 0.1, 3000)
    cyc = 10 ** RNG.normal(0.0, 0.1, 3000)
    c = neutrino.NeutrinoCluster(q, cyc, fraction=0.85)
    assert abs(c.contains(q, cyc).mean() - 0.85) < 0.01
    assert not c.contains(np.array([-1.0, np.nan]), np.array([1.0, 1.0])).any()


# --- data and extraction ---------------------------------------------------------------------

def test_unit_conversions():
    assert np.isclose(data.volt_to_pa(1.0), 10 ** (145 / 20) * 1e-6)
    x = np.array([1.0, -1.0])
    assert np.allclose(data.wav_to_pa(x), x / data.PYLOS_V_PER_UPA * 1e-6)


def test_gain_word():
    # fine gain 3 (5.62), coarse gain 1 (x10), downsampling code 2 (factor 2)
    sc = (3 << 1) | (1 << 3) | (2 << 5)
    gain, ds = extract._gain(sc)
    assert np.isclose(gain, 56.2)
    assert ds == 2


def test_item_time_wraps_to_previous_rts():
    late = extract._item_time(5, 8350000)       # first frame of an RTS period, stamp near its end
    early = extract._item_time(5, 1000)
    assert late < early + extract.RTS_S


# --- injections ------------------------------------------------------------------------------

def test_inject_peak_snr_scales_to_the_teager_peak():
    from acoustics.transients import separation as de
    noise = RNG.standard_normal(288000)
    t = np.arange(400) / injections.FS
    pulse = np.sin(2 * np.pi * 20e3 * t) * np.exp(-((t - t.mean()) / 2e-4) ** 2)
    x, i_peak, scale = injections.inject_peak_snr(noise, pulse, 10.0, np.random.default_rng(1))
    added = de.band_limit(x - noise)
    sigma = np.sqrt(np.mean(de.band_limit(noise) ** 2))
    assert np.isclose(events.teager(added).max() / sigma, 10.0, rtol=0.02)
    assert 0.25 * len(noise) <= i_peak <= 0.75 * len(noise)


def test_noise_bursts_are_reproducible_and_cover_the_plane():
    a = injections.sample_bursts(10, np.random.default_rng(5))
    b = injections.sample_bursts(10, np.random.default_rng(5))
    assert list(a) == list(b) and all(np.array_equal(a[k]["g"], b[k]["g"]) for k in a)
    q = np.array([v["q_inj"] for v in a.values()])
    assert np.all(q > 0) and q.max() / q.min() > 2


def test_threshold_allows_the_set_rate():
    import importlib.util, os
    spec = importlib.util.spec_from_file_location(
        "mf_vs_de", os.path.join(os.path.dirname(__file__), "..", "pipeline", "mf_vs_de.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    stats = RNG.exponential(size=1000)
    thr = m.threshold(stats, live_s=100.0, rate_mhz=100.0)   # 10 hits allowed
    assert (stats >= thr).sum() == 10
    assert np.isclose(m.rho_50([1, 10, 100], [0.0, 0.5, 1.0]), 10.0)


def test_block_sums_give_the_run_coherence():
    """The per-block cross spectra summed over the blocks give the coherence of the whole run."""
    class FakeRun:
        fs, vscale, meta = 250000.0, 1.0, {"samples_per_ts": 4096}
        sensors = np.array([12880, 12881])
        def index(self, s):
            return list(self.sensors).index(s)
    run = FakeRun()
    common = RNG.normal(size=(20, 4096))
    run.waveforms = np.stack([common + RNG.normal(size=common.shape), common + RNG.normal(size=common.shape)])
    dt = 4096 / run.fs
    t0 = np.concatenate([np.arange(10) * dt, 30.0 + np.arange(10) * dt])   # two recordings
    run.blocks = np.c_[t0, np.full(20, 4096)]
    mask = {12880: np.ones(20, bool), 12881: np.ones(20, bool)}
    res = directionality.block_cross_spectra(run, ["12880_12881"], mask)
    assert len(res["t0"]) == 2
    st = directionality.clean_stretches(run.blocks, mask[12880], run.fs, 4096)
    g, n = directionality.coherence([run.waveforms[0][s] for s in st], [run.waveforms[1][s] for s in st], 2048)
    Sxy, Sxx, Syy = (res[k].astype(complex).sum(0)[0] for k in ("Sxy", "Sxx", "Syy"))
    assert res["L"].sum() == n
    assert np.allclose(np.conj(Sxy / np.sqrt(Sxx * Syy)), np.conj(g), atol=1e-5)
    assert directionality.pair_class([6, 6], 0.86, 85.0) == 0 and directionality.pair_class([2, 6], 125.0, 90.0) == 5


def test_xcorr_finds_the_delay():
    fs, delay = 250000.0, 37
    x = RNG.normal(size=2 ** 16)
    y = np.roll(x, delay)
    lags, c, n = interstorey.xcorr(x, y, 2 ** 13, fs)
    p = interstorey.peaks(lags, c, 1e-3)
    assert abs(p[0][1] - 1e3 * delay / fs) < 1e-3 and p[0][0] > 0.5


def test_pylos_filters_reject_a_loud_slice():
    s = np.ones(200)
    s[100] = 5.0
    part = dict(sigma=s, hf_level=np.zeros(200), gauss_ratio=np.ones(200))
    thr = dict(hf_mean=0.0, hf_sd=1.0, gauss_tol=0.1, roc1=0.5, roc2=0.5)
    hf_ok, gauss_ok, roc_ok = psd.pylos_flags(part, thr)
    assert hf_ok.all() and gauss_ok.all()
    assert set(np.flatnonzero(~roc_ok)) == {99, 100, 101, 102}
    assert psd.pylos_file_time("201650198.180206105836.wav") == 1517914716.0
    assert data.pylos_sea_state([1517914716.0])[0] in range(7)


def test_training_noise_and_injections():
    f = np.linspace(0, 72000, 100)
    p = 1e-6 * (1 + f / 1e4) ** -2
    x = training.noise_batch(f, p, 20, 9216, seed=1)
    w = training.de.whiten(x, f, p)
    assert abs(w.std() / np.sqrt(training.FS / 2) - 1) < 0.05     # white with PSD 1 after whitening
    inp, target = training.inject_glitches(w[:5], seed=3)
    assert np.array_equal(target, w[:5])
    assert np.all(np.abs(inp - target).max(axis=1) > 0)           # at least one glitch per tile
    tr_rows, val_rows = training.phase2_split(33119)
    assert (len(tr_rows), len(val_rows)) == (1290, 323) and not set(tr_rows) & set(val_rows)
    assert len(training.whiten_segment(np.random.default_rng(0).normal(size=288000))) == 31


def test_subset_rows_are_sorted_and_unique():
    rows = backgrounds.subset_rows(33119, 2000, seed=20261013)
    assert len(rows) == 2000 and np.all(np.diff(rows) > 0) and rows.max() < 33119


# --- catalogue -------------------------------------------------------------------------------

def test_catalogue_merge_rules():
    import pandas as pd
    fs = 144000.0
    # window centred at 10 s (covers 9 to 11 s); one event at the window start (edge), two doubles 1 ms apart,
    # one in the last 16 ms, one without a spectrum, one in an excluded run
    rows = pd.DataFrame(dict(
        run=["Antares_040000"] * 5 + ["Antares_030470"],
        t_event_s=[9.0, 9.5, 9.501, 11.0 - 10 / fs, 10.2, 9.5],
        t_window_s=[10.0] * 6, snr_peak=[9.0, 3.0, 4.0, 9.0, 9.0, 9.0], f_peak=[5e3, 5e3, 6e3, 5e3, np.nan, 5e3],
        d=[0.0, -2.0, 0.0, 0.0, 0.0, 0.0]))
    c = catalogue.merge(rows)
    assert len(c) == 1 and c.t_event_s.iloc[0] == 9.501 and c.snr_peak.iloc[0] == 4.0
    c = catalogue.merge(rows, min_score=-1.0)          # the row with score -2 is dropped first
    assert len(c) == 1 and c.snr_peak.iloc[0] == 4.0
    c = catalogue.merge(rows, site="pylos")            # no excluded runs at Pylos
    assert len(c) == 2


def test_live_time_record_and_blocks():
    import json, os, tempfile
    import pandas as pd
    with tempfile.TemporaryDirectory() as d, \
         tempfile.TemporaryDirectory() as e:
        catalogue.write_scan_record(os.path.join(d, "Antares_040000.csv"), "Antares_040000", [0.1, 8.1, 20.0], 5)
        catalogue.write_scan_record(os.path.join(d, "Antares_030470.csv"), "Antares_030470", [0.0], 1)
        assert abs(catalogue.live_time_s(d) - 24.0) < 1e-9          # 3 pieces x 7 windows x 8/7 s; excluded run left out
        with open(os.path.join(e, "utc.json"), "w") as fh:
            json.dump({"40000": {"utc_start": "2008-06-01T00:00:00+00:00"}}, fh)
        pd.DataFrame(dict(datetime_utc=["2008-06-01T00:00:00+00:00", "2008-06-01T01:00:00+00:00"],
                          wind_speed_kn=[2.0, 12.0])).to_csv(os.path.join(e, "wind.csv"), index=False)
        B = catalogue.blocks(d, run_utc=os.path.join(e, "utc.json"), wind=os.path.join(e, "wind.csv"))
        assert len(B) == 3 and list(B.ss) == [0, 0, 0] and B.hour_utc.eq(0).all()
        ev = catalogue.at_event(pd.DataFrame(dict(run=["Antares_040000"] * 3, t_event_s=[5.0, 19.0, 27.9])), B)
        assert list(ev.block_row) == [0, -1, 2]


def test_plane_wave_fit_finds_the_direction():
    pos = np.array(data.HYDROPHONE_POSITIONS[1288])
    u = np.array([0.3, -0.4, 0.5]); u /= np.linalg.norm(u)
    t = -(pos @ u) / catalogue.SOUND_SPEED
    DT = (t[1:] - t[0])[None, :]
    S, rms, n = catalogue.plane_wave_fit(DT, pos)
    assert n[0] == 5 and rms[0] < 1e-12
    assert np.allclose(S[0] / np.linalg.norm(S[0]), u) and abs(1 / np.linalg.norm(S[0]) - catalogue.SOUND_SPEED) < 1e-6


def test_window_score_is_higher_for_a_click():
    x = RNG.normal(0, 1, 288000)
    s0 = events.window_score(events.window_statistics(x, np.ones_like(x)))
    x[1000:1010] += 50
    s1 = events.window_score(events.window_statistics(x, 20 * np.ones_like(x)))
    assert s1 > s0 and events.window_statistics(np.zeros(10), np.zeros(10)) is None


def test_neutrino_elevations_lie_near_the_horizon():
    e = neutrino.arrival_elevations(n=400_000)
    assert len(e) > 1000 and np.abs(e).max() <= 90 and (np.abs(e) <= 30).mean() > 0.5


def test_click_train_chains_and_tracks():
    from acoustics.transients import groups
    # a regular train of 12 clicks at 0.1 s, then a jump in rhythm, then 5 clicks (too few for a train)
    t = np.r_[np.arange(12) * 0.1, 3.0 + np.arange(5) * 0.4]
    ch = groups.chains(t)
    assert len(ch) == 1 and list(ch[0]) == list(range(12))
    # two sources with different delays interleaved in time form two tracks
    D = np.array([[1e-4, 2e-4, np.nan, 3e-4, 1e-4], [-5e-4, 1e-4, 2e-4, np.nan, 0.0]])
    tt = np.arange(10) * 0.05
    nr = groups.tracks(tt, D[np.arange(10) % 2] + 1e-6)
    assert list(nr) == [0, 1] * 5


# --- mismatch and candidate search (Sections 5.2.1 and 6.1) ----------------------------------

def test_noise_weighted_mismatch():
    from acoustics.transients import validation
    rng = np.random.default_rng(3)
    fs, n = 144000.0, 720
    t = (np.arange(n) - n / 2) / fs
    g = np.exp(-0.5 * (t / 1e-4) ** 2) * np.sin(2 * np.pi * 12e3 * t)
    f_psd, psd = np.linspace(0, fs / 2, 65), np.ones(65)
    assert abs(validation.noise_weighted_mismatch(g, g, f_psd, psd)) < 1e-9
    assert abs(validation.noise_weighted_mismatch(3.0 * np.roll(g, 40), g, f_psd, psd)) < 1e-9   # scale and time shift
    assert abs(validation.noise_weighted_mismatch(-g, g, f_psd, psd)) < 1e-9                    # constant phase
    noisy = g + 0.2 * rng.standard_normal(n)
    m = validation.noise_weighted_mismatch(noisy, g, f_psd, psd)
    assert 0 < m < validation.noise_weighted_mismatch(rng.standard_normal(n), g, f_psd, psd) <= 100
    # a noise spectrum that is high where the disturbance sits takes it out of the mismatch
    tone = g + 0.5 * np.sin(2 * np.pi * 40e3 * t)
    weighted = np.where(np.abs(f_psd - 40e3) < 3e3, 1e6, 1.0)
    assert validation.noise_weighted_mismatch(tone, g, f_psd, weighted) < 0.1 * validation.noise_weighted_mismatch(tone, g, f_psd, psd)


def test_candidate_similarity_finds_template_sign_and_shift():
    from acoustics.neutrino import candidates
    rng = np.random.default_rng(4)
    H, hc = candidates.HALF_FULL, candidates.HALF_CORE
    t = (np.arange(2 * H) - H) / candidates.FS
    bipolar = -t * np.exp(-0.5 * (t / 4e-5) ** 2)
    ringing = np.exp(-0.5 * (t / 2e-4) ** 2) * np.sin(2 * np.pi * 30e3 * t)
    full = np.array([v / np.linalg.norm(v) for v in (bipolar, ringing)])
    core = np.array([v[H - hc:H + hc] / np.linalg.norm(v[H - hc:H + hc]) for v in (bipolar, ringing)])
    names = ["bipolar", "ringing"]
    rb = 1e-3 * rng.standard_normal(4000)
    ip, shift = 2000, 7
    rb[ip - H + shift:ip + H + shift] += bipolar / np.abs(bipolar).max()
    s = candidates.similarity(rb, ip, names, core, full)
    assert s["full_plus_template"] == "bipolar" and s["full_plus_lag"] == shift and s["full_plus"] > 0.99
    assert s["core_template"] == "bipolar" and s["core"] > 0.99 and s["full"] == s["full_plus"]
    s = candidates.similarity(-rb, ip, names, core, full)       # the inverted pulse: only the free sign finds it
    assert s["full_minus"] > 0.99 and s["full_plus"] < 0.9 and s["core"] > 0.99 and s["full"] == s["full_minus"]


def test_candidate_list_funnel_and_shards():
    import pandas as pd
    from acoustics.neutrino import candidates

    class Everything:
        def contains(self, q, cycles):
            return np.ones(len(q), bool)

    rows = [  # run, time, peak frequency, elevation, group
        ("A", 10.0, 10e3, 5.0, "alone"),          # no other event within 3 s: survives the funnel
        ("A", 20.0, 10e3, 5.0, "alone"),          # a second event 1 s later at the same frequency and elevation: a burst
        ("A", 21.0, 10.5e3, 6.0, "track 2-7"),
        ("A", 40.0, 10e3, 50.0, "alone"),         # alone and no burst, but 50 degrees above the horizontal
        ("B", 5.0, 40e3, 0.0, "alone"),           # peak frequency outside the band
        ("B", 9.0, 10e3, 2.0, "alone"),           # saturated recording: not in the list
        ("B", 30.0, 10e3, np.nan, "slow train"),
    ]
    g = pd.DataFrame(rows, columns=["run", "t_event_s", "f_peak", "elev6", "group"])
    g["snr_peak"], g["f_centroid"], g["q"], g["cyc10"] = 8.0, 10e3, 2.0, 2.0
    saturated = np.array([0, 0, 0, 0, 0, 1, 0.0])
    L = candidates.amadeus_list(g, saturated, Everything())
    c = L[L.kind == "cluster"].set_index("t_event_s")
    assert len(c) == 6 and 9.0 not in c.index
    assert list(c.index[c.funnel30.astype(bool)]) == [10.0]
    assert not c.burst_free[20.0] and c.burst_free[40.0] and not c.w30[40.0] and not c.band[5.0]
    assert c.funnel10[10.0] and len(L[L.kind == "control_slow"]) == 0      # the slow-train event is already in as cluster
    table = pd.DataFrame(dict(run=list("aaaaabbbccd")))
    shard = candidates.assign_shards(table, 2, offset=10)
    assert shard.groupby(table.run).nunique().max() == 1                   # a run is never split
    assert sorted(shard.value_counts().tolist()) == [5, 6] and set(shard) == {10, 11}


# --- figure scripts --------------------------------------------------------------------------


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")

