import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from maritime_ad.benchmarks import (
    inject_behavior_suite,
    inject_dark_ship_suite,
    inject_spoofing_suite,
)
from maritime_ad.config import CONTINUOUS_FEATURE_INDICES, FEATURES, RAW_COLUMNS, SEQ_LEN, TRACK_GAP_S
from maritime_ad.context import MaritimeContext
from maritime_ad.data import (
    AMBIGUOUS,
    ANOMALY_PATTERNS,
    FeatureScaler,
    block_bounds,
    clean_points,
    extract_gap_events,
    inject_anomalies,
    load_ais,
    make_windows,
    motion_features,
    normalize_vessel_type,
    sample_vessels,
    scale_windows,
    split_by_vessel,
    thin_tracks,
)
from maritime_ad.events import LiveEventGrouper, group_alert_events
from maritime_ad.scoring import (
    EmpiricalCalibrator,
    combine_behavior_rarities,
    dark_ship_score,
    max_physics_score,
    multi_hour_behavior_features,
    physics_score,
    spoofing_clean_step_mask,
    spoofing_step_scores,
)
from conftest import make_tracks, straight_track


def windows(df):
    return make_windows(motion_features(df))


def test_windows_never_cross_vessels():
    df = make_tracks([16, 12, 5])
    feats = motion_features(df)
    X, y = make_windows(feats)
    # Each vessel loses its first point: 15 -> 6 windows, 11 -> 2, 4 -> none
    assert X.shape == (8, SEQ_LEN, len(FEATURES))
    assert not y.any()
    assert feats.groupby("segment")["mmsi"].nunique().max() == 1


def test_long_silence_starts_a_new_segment():
    df = straight_track(30)
    df.loc[15:, "timestamp"] += pd.Timedelta(seconds=TRACK_GAP_S + 1)
    feats = motion_features(df)
    assert feats["segment"].nunique() == 2
    assert len(feats) == 28
    assert feats["log_dt"].max() < np.log1p(TRACK_GAP_S)


def test_straight_track_features_match_physics():
    feats = motion_features(straight_track(20, speed=6.0, course=90.0))
    np.testing.assert_allclose(feats["moved_speed"], 6.0, rtol=1e-3)
    np.testing.assert_allclose(feats["track_cos"], 1.0, atol=1e-6)
    np.testing.assert_allclose(feats["turn_cos"], 1.0, atol=1e-9)
    np.testing.assert_allclose(feats["d_speed"], 0.0, atol=1e-9)


def test_features_do_not_depend_on_where_or_which_way():
    baltic = motion_features(straight_track(20, lat=58.0, lon=20.0, course=30.0))
    indian = motion_features(straight_track(20, lat=8.0, lon=78.0, course=250.0))
    np.testing.assert_allclose(baltic[FEATURES], indian[FEATURES], atol=1e-3)


def test_track_across_the_date_line_moves_a_short_distance():
    df = straight_track(3, lat=0.0, lon=179.99, course=90.0, speed=6.0)
    df.loc[1:, "longitude"] -= 360
    np.testing.assert_allclose(motion_features(df)["moved_speed"], 6.0, rtol=1e-2)


def test_injected_anomalies_show_up_in_the_features():
    df = make_tracks([400] * 30)
    clean = motion_features(df)
    injected = motion_features(inject_anomalies(df, segments_per_1000=10))
    assert set(np.unique(injected["label"])) == {0, *range(1, len(ANOMALY_PATTERNS) + 1)}

    gap = np.abs(injected[["speed", "moved_speed"]].diff(axis=1)["moved_speed"])
    speed_spoof = injected["label"] == 1 + ANOMALY_PATTERNS.index("speed_spoof")
    assert gap[speed_spoof].median() > 4 * gap[injected["label"] == 0].median()
    jump = injected["label"] == 1 + ANOMALY_PATTERNS.index("position_jump")
    assert injected.loc[jump, "moved_speed"].median() > 3 * clean["moved_speed"].median()


def test_injected_labels_stay_inside_one_vessel_and_spare_normal_points():
    df = make_tracks([400] * 20)
    injected = inject_anomalies(df, segments_per_1000=5)
    for start, end in zip(*block_bounds(injected["mmsi"])):
        assert (injected["label"].iloc[start:end] > 0).sum() <= 2 * SEQ_LEN

    changed = ~np.isclose(injected[RAW_COLUMNS].to_numpy(), df[RAW_COLUMNS].to_numpy()).all(axis=1)
    assert not changed[injected["label"].to_numpy() == 0].any(), "unlabelled point was modified"

    _, y = windows(injected)
    assert 0 < (y > 0).mean() < 0.1 and (y == AMBIGUOUS).any()


def test_window_label_is_its_last_point_and_tails_are_ambiguous():
    df = inject_anomalies(make_tracks([200] * 5), segments_per_1000=20)
    feats = motion_features(df)
    X, y = make_windows(feats)
    starts = np.concatenate([np.arange(s, e - SEQ_LEN + 1) for s, e in zip(*block_bounds(feats["segment"]))])
    labels = feats["label"].to_numpy()
    last = labels[starts + SEQ_LEN - 1]
    np.testing.assert_array_equal(y[last > 0], last[last > 0])

    clean = np.array([not labels[max(s - 1, 0):s + SEQ_LEN].any() for s in starts])
    assert (y == AMBIGUOUS).any()
    np.testing.assert_array_equal(y[last == 0] == 0, clean[last == 0])


def test_load_ais_sorts_and_fills_unavailable_heading(tmp_path):
    df = make_tracks([30] * 5)
    df.loc[3, "heading"] = 511
    csv = tmp_path / "ais.csv"
    df.sample(frac=1.0, random_state=1).rename(columns={"latitude": "lat", "longitude": "lon"}).to_csv(csv, index=False)

    loaded = load_ais(csv)
    assert loaded["mmsi"].is_monotonic_increasing
    for _, track in loaded.groupby("mmsi"):
        assert track["timestamp"].is_monotonic_increasing
    row = loaded[(loaded["mmsi"] == df.loc[3, "mmsi"]) & (loaded["timestamp"] == df.loc[3, "timestamp"])]
    assert row["heading"].item() == row["course"].item()


def test_sample_vessels_keeps_whole_tracks():
    df = make_tracks([20] * 50)
    sampled = sample_vessels(df, 0.2)
    assert sampled["mmsi"].nunique() == 10
    assert (sampled.groupby("mmsi").size() == 20).all()
    assert sampled.equals(sample_vessels(df, 0.2)), "sampling must be repeatable"
    assert sample_vessels(df, 1.0) is df


def test_split_by_vessel_has_no_overlap():
    df = make_tracks([20] * 50)
    train, val, test = split_by_vessel(df)
    sets = [set(part["mmsi"]) for part in (train, val, test)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert sum(len(s) for s in sets) == 50
    assert (len(sets[1]), len(sets[2])) == (10, 10)


def test_scale_windows_matches_point_scaling():
    X, _ = windows(make_tracks([30, 30]))
    scaler = StandardScaler().fit(X.reshape(-1, X.shape[-1]))
    scaled = scale_windows(X, scaler)
    assert scaled.shape == X.shape and scaled.dtype == np.float32
    np.testing.assert_allclose(scaled[3], scaler.transform(X[3]), rtol=1e-5, atol=1e-5)


def test_max_physics_score_catches_interior_step_glitches():
    df = straight_track(25, speed=5.0)
    df.loc[12, "speed"] = 28.0  # interior glitch: enters every step 0..9 across 10 windows
    X, _ = windows(df)
    last_scores = physics_score(X)
    max_scores = max_physics_score(X)
    assert (last_scores >= 10.0).sum() == 1
    assert (max_scores >= 10.0).sum() == 10
    assert (max_scores >= last_scores).all()


def test_feature_scaler_keeps_angles_and_flags_unscaled():
    X, _ = windows(make_tracks([30, 30]))
    scaler = FeatureScaler().fit(X.reshape(-1, X.shape[-1]))
    scaled = scale_windows(X, scaler)
    for i in range(len(FEATURES)):
        if i not in CONTINUOUS_FEATURE_INDICES:
            np.testing.assert_allclose(scaled[..., i], X[..., i], atol=1e-6)


def test_moored_vessel_angles_are_gated_to_neutral():
    df = straight_track(15, speed=0.1, course=10.0)
    df["course"] = np.linspace(0, 350, 15)
    df["heading"] = (df["course"] + 90) % 360
    feats = motion_features(df)
    np.testing.assert_allclose(feats["turn_cos"], 1.0)
    np.testing.assert_allclose(feats["drift_cos"], 1.0)
    np.testing.assert_allclose(feats["track_cos"], 1.0)
    np.testing.assert_allclose(feats["is_moving"], 0.0)


def test_trapezoidal_spoofing_doubles_course_reversal_and_catches_gradual_drift():
    df = straight_track(25, speed=6.0, course=90.0, step_s=600)
    normal_feats = motion_features(df)
    assert spoofing_step_scores(normal_feats).max() < 0.2

    rev = df.copy()
    rev.loc[10:20, "course"] = 270.0
    rev.loc[10:20, "heading"] = 270.0
    rev_feats = motion_features(rev)
    # 180-deg reversal at 6 m/s gives ~12 m/s trapezoidal residual (2x speed!)
    assert rev_feats["trapezoidal_err"].iloc[11:19].median() > 10.0

    # Gradual 1.5 m/s GPS drift gets amplified by sustained drift window
    inj = inject_spoofing_suite(make_tracks([120] * 10, seed=3), segments_per_1000=15, seed=3)
    f_inj = motion_features(inj)
    sp = spoofing_step_scores(f_inj)
    assert np.median(sp[f_inj["label"] > 0]) > 4.0 * np.median(sp[f_inj["label"] == 0])


def test_behavior_suite_is_physics_consistent_and_shows_in_multi_hour_features():
    from conftest import _sail
    frames = [
        _sail(100 + i, np.full(80, 7.0), np.full(80, 60.0), 56.0 + i * 0.2, 18.0, 600)
        for i in range(12)
    ]
    base = pd.concat(frames, ignore_index=True)
    clean_mh = multi_hour_behavior_features(motion_features(base))
    inj = inject_behavior_suite(base, segments_per_1000=20, seq_len=12, seed=11)
    feats = motion_features(inj)
    anom = feats["label"] > 0
    assert anom.any()
    # Injected behavioral anomalies must remain physics-consistent (trapezoidal_err near 0!)
    assert feats.loc[anom, "trapezoidal_err"].median() < 0.3
    mh = multi_hour_behavior_features(feats)
    # Multi-hour features (turn energy / tortuosity / speed drop) separate behavior anomalies from straight cruising
    assert mh[anom].max(axis=1).mean() > 10.0 * (clean_mh.max(axis=1).mean() + 0.1)


def test_dark_ship_suite_and_context_hub_suppression():
    from conftest import _sail
    # Build underway tracks + a stationary port cluster at (10.0, 75.0)
    tracks = [_sail(200 + i, np.full(60, 8.0), np.full(60, 90.0), 12.0 + i * 0.3, 74.0, 600) for i in range(8)]
    port = [_sail(900 + i, np.full(15, 0.0), np.full(15, 0.0), 10.0, 75.0, 600) for i in range(3)]
    full = pd.concat(tracks + port, ignore_index=True)
    ctx = MaritimeContext.fit(full)
    assert ctx.is_near_hub([10.0], [75.0])[0]
    assert not ctx.is_near_hub([13.0], [76.0])[0]

    inj = inject_dark_ship_suite(pd.concat(tracks, ignore_index=True), gaps_per_vessel=1.0, seed=7)
    gaps = extract_gap_events(inj, context=ctx)
    assert len(gaps) > 0 and (gaps["label"] > 0).any()
    scores = dark_ship_score(gaps)
    assert scores[gaps["label"] > 0].min() > 0.5


def test_empirical_calibrator_and_event_grouper():
    rng = np.random.default_rng(0)
    ref = rng.exponential(scale=1.0, size=10_000)
    cal = EmpiricalCalibrator.fit(ref)
    rar_med = cal.rarity(np.median(ref))
    rar_tail = cal.rarity(np.quantile(ref, 0.995))
    assert rar_tail > rar_med + 1.5
    cal2 = EmpiricalCalibrator.from_dict(cal.to_dict())
    np.testing.assert_allclose(cal.rarity([0.5, 5.0, 20.0]), cal2.rarity([0.5, 5.0, 20.0]))

    ts = pd.date_range("2026-01-01", periods=5, freq="10min", tz="UTC")
    evs = group_alert_events([111] * 5, ts, [1.5, 2.0, 0.2, 1.8, 3.0], [True, True, False, True, True], merge_gap_s=3600)
    assert len(evs) == 1 and evs[0].peak_score == 3.0 and evs[0].n_alerts == 4

    lg = LiveEventGrouper(merge_gap_s=3600, cooldown_s=600)
    ev1, notify1 = lg.update(111, 1000.0, 2.0, ["spoofing"])
    ev2, notify2 = lg.update(111, 1100.0, 2.1, ["spoofing"])
    ev3, notify3 = lg.update(111, 1200.0, 2.1, ["behavior"])
    assert notify1 and not notify2 and notify3 and ev3.event_id == ev1.event_id


def test_thin_tracks_enforces_min_step():
    df = straight_track(40, speed=5.0, step_s=120)
    thinned = thin_tracks(df, min_step_s=600)
    dts = thinned["timestamp"].diff().dropna().dt.total_seconds()
    assert (dts >= 600).all() and len(thinned) == 8


def test_calibrator_handles_zero_inflated_and_constant_distributions():
    # 80% zeros + 20% positive values: zero must get p=1.0 (rarity=0.0), not masked!
    ref = np.concatenate([np.zeros(8000), np.linspace(0.1, 5.0, 2000)])
    cal = EmpiricalCalibrator.fit(ref)
    assert cal.p_value(0.0) == 1.0
    assert cal.rarity(0.0) == 0.0
    assert cal.rarity(4.9) > 2.0

    # All-zero constant distribution must not divide by 1e-6 or explode to rarity 12 on 0.0
    const_cal = EmpiricalCalibrator.fit(np.zeros(1000))
    assert const_cal.p_value(0.0) == 1.0
    assert const_cal.rarity(0.0) == 0.0
    assert 0.0 < const_cal.rarity(0.5) < 5.0


def test_spoofing_clean_step_mask_excludes_rolling_mean_glitch_shadow():
    df = straight_track(20, speed=5.0, step_s=600)
    df.loc[8, "speed"] = 28.0  # single glitch at step 8
    feats = motion_features(df)
    clean_mask = spoofing_clean_step_mask(feats, glitch_cap=6.0, drift_window=5)
    sp = spoofing_step_scores(feats, drift_window=5)
    # Clean steps must have zero bleed-over from step 8's rolling mean
    assert sp[clean_mask].max() < 1.0
    assert not clean_mask[7:12].any()


def test_adjacent_natural_gaps_are_not_mislabeled_as_injected_dark_ships():
    from conftest import _sail
    df = _sail(301, np.full(30, 8.0), np.full(30, 90.0), 12.0, 74.0, 600)
    # Create a natural 2h gap right before p0=10 and an injected gap from p0=10 to p1=18
    df.loc[10:, "timestamp"] += pd.Timedelta(hours=2)
    df["gap_start_label"] = np.int8(0)
    df["gap_end_label"] = np.int8(0)
    df.loc[10, "gap_start_label"] = 1
    df.loc[18, "gap_end_label"] = 1
    df = pd.concat([df.iloc[:11], df.iloc[18:]], ignore_index=True)
    gaps = extract_gap_events(df)
    # Exactly 2 gaps exist: the natural one (9->10) must be label 0, injected (10->18) must be label 1
    assert len(gaps) == 2
    assert gaps["label"].tolist() == [0, 1]


def test_normalize_vessel_type_and_int_heading_cleaning():
    assert normalize_vessel_type("T") == "tanker"
    assert normalize_vessel_type("PILOT VESSEL") == "service"
    assert normalize_vessel_type("TUGBOAT") == "service"
    assert normalize_vessel_type("FISHING BOAT") == "fishing"
    assert normalize_vessel_type("PLEASURE CRAFT") == "pleasure"
    assert normalize_vessel_type("HIGH SPEED CRAFT") == "passenger"

    # Integer heading=511 paired with fractional float course must not raise TypeError in pandas
    df = pd.DataFrame({
        "timestamp": ["2026-01-01T00:00:00Z", "2026-01-01T00:10:00Z"],
        "mmsi": [101, 101],
        "latitude": [10.0, 10.01],
        "longitude": [75.0, 75.01],
        "speed": [5.0, 5.2],
        "course": [45.5, 46.2],
        "heading": [511, 0],
    })
    cleaned = clean_points(df, clip_speed=True)
    assert cleaned["heading"].iloc[0] == 45.5 and cleaned["has_heading"].iloc[0] == 0.0
    assert cleaned["heading"].iloc[1] == 0.0 and cleaned["has_heading"].iloc[1] == 1.0


def test_suite3_dark_ship_labels_survive_600s_thinning():
    from conftest import _sail
    # 60 s raw tracks (12 h each) so thin_tracks(600) drops ~90% of p0 endpoints before injected gaps
    tracks = [_sail(400 + i, np.full(720, 8.0), np.full(720, 90.0), 12.0 + i * 0.2, 74.0, 60) for i in range(15)]
    raw = pd.concat(tracks, ignore_index=True)
    inj = inject_dark_ship_suite(raw, gaps_per_vessel=1.0, seed=42)
    n_injected = int((inj["gap_end_label"] > 0).sum())
    assert n_injected >= 8
    thinned = thin_tracks(inj, min_step_s=600.0)
    # Confirm thinning actually dropped some p0 start markers, yet all injected gaps keep their label
    assert int((thinned["gap_start_label"] > 0).sum()) < n_injected
    gaps = extract_gap_events(thinned)
    assert int((gaps["label"] > 0).sum()) == n_injected


def test_live_client_watchdog_feed_outage_and_step_spacing(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("live_client_mod", "app/live_client.py")
    lc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lc)

    def _reset():
        with lc.state_lock:
            lc.vessel_tracks.clear()
            lc.vessel_recent_raw.clear()
            lc.vessel_static.clear()
            lc.vessel_static_ts.clear()
            lc.vessel_last_seen.clear()
            lc.vessel_last_seen_wall.clear()
            lc.vessel_last_gui.clear()
            lc.vessel_last_gap_check.clear()
            lc.vessel_dark_alerted.clear()
            lc.feed_outage_intervals.clear()
            lc.last_feed_msg_ts = 0.0
            lc.last_reconnect_ts = 0.0
            lc.reconnect_grace_until = 0.0
        while not lc.work_queue.empty():
            lc.work_queue.get_nowait()

    _reset()

    # 1. Rapid 2-second normal pings must NOT trigger /predict/step jitter alerts (buffer needs >= 60 s spacing)
    t0 = 1_700_000_000.0
    for k in range(5):
        ts = pd.Timestamp(t0 + k * 2.0, unit="s", tz="UTC").isoformat()
        lc.process_vessel_data({
            "mmsi": 555001, "timestamp": ts, "latitude": 10.0 + k * 0.0001,
            "longitude": 75.0, "speed": 12.0, "course": 0.0, "heading": 0.0, "nav_status": 0,
        }, now=t0 + k * 2.0)
    assert lc.work_queue.qsize() == 0

    # After 65 s, step check IS queued
    ts65 = pd.Timestamp(t0 + 65.0, unit="s", tz="UTC").isoformat()
    lc.process_vessel_data({
        "mmsi": 555001, "timestamp": ts65, "latitude": 10.004,
        "longitude": 75.0, "speed": 12.0, "course": 0.0, "heading": 0.0, "nav_status": 0,
    }, now=t0 + 65.0)
    assert lc.work_queue.qsize() == 1
    lc.work_queue.get_nowait()

    # 2. Feed outage must NOT trigger dark-ship watchdog storm during outage
    with lc.state_lock:
        lc.last_reconnect_ts = t0 - 1000.0
        lc.last_feed_msg_ts = t0 + 65.0  # stale by 2 hours at sweep time!
    jobs_stale = lc.run_watchdog_sweep(now=t0 + 7200.0)
    assert jobs_stale == []

    # 3. Healthy feed with one silent 12-kn underway ship queues gap check AND re-checks later if not yet flagged
    with lc.state_lock:
        lc.last_feed_msg_ts = t0 + 7190.0  # feed is alive (other ships reporting)
    jobs_1 = lc.run_watchdog_sweep(now=t0 + 7200.0)
    assert len(jobs_1) == 1 and jobs_1[0]["kind"] == "gap"
    # Not marked alerted yet until API responds is_anomaly=True!
    assert 555001 not in lc.vessel_dark_alerted
    # Re-checked after GAP_RECHECK_S (15 min) while other ships keep the feed alive
    t_recheck = t0 + 7200.0 + lc.GAP_RECHECK_S + 10.0
    with lc.state_lock:
        lc.last_feed_msg_ts = t_recheck - 10.0
    jobs_2 = lc.run_watchdog_sweep(now=t_recheck)
    assert len(jobs_2) == 1
    # Once API flags it, it stops re-queueing
    lc._handle_prediction_result(555001, jobs_2[0]["point"], {"is_anomaly": True, "hybrid_score": 1.2, "reason": "Dark"}, 5.0, "gap")
    assert 555001 in lc.vessel_dark_alerted
    t_after = t_recheck + lc.GAP_RECHECK_S + 10.0
    with lc.state_lock:
        lc.last_feed_msg_ts = t_after - 10.0
    jobs_3 = lc.run_watchdog_sweep(now=t_after)
    assert jobs_3 == []

    # 4. 9-hour feed outage + resume (BOTH with reconnect AND silent stall resume without reconnect)
    # must NEVER cause a dark-ship alert storm via watchdog OR via /predict/step when all 50 ships reappear!
    for with_reconnect in (True, False):
        _reset()
        t_start = 1_700_100_000.0
        for i in range(50):
            ts = pd.Timestamp(t_start, unit="s", tz="UTC").isoformat()
            lc.process_vessel_data({
                "mmsi": 600000 + i, "timestamp": ts, "latitude": 10.0,
                "longitude": 75.0, "speed": 12.0, "course": 90.0, "heading": 90.0, "nav_status": 0,
            }, now=t_start)
        t_resume = t_start + 9 * 3600.0
        if with_reconnect:
            with lc.state_lock:
                lc.last_reconnect_ts = t_resume
                lc.reconnect_grace_until = t_resume + lc.RECONNECT_GRACE_S
        # First ship reports after 9 h outage
        lc.process_vessel_data({
            "mmsi": 600000,
            "timestamp": pd.Timestamp(t_resume, unit="s", tz="UTC").isoformat(),
            "latitude": 10.5, "longitude": 75.5, "speed": 12.0, "course": 90.0, "heading": 90.0, "nav_status": 0,
        }, now=t_resume)
        # Immediately after resume: grace period blocks watchdog AND 0 step jobs queued for outage gap
        assert lc.run_watchdog_sweep(now=t_resume + 10.0) == []
        assert lc.work_queue.qsize() == 0
        # After full 5 min grace expires (feed alive): outage excluded so watchdog queues 0/49
        t_post_grace = t_resume + lc.RECONNECT_GRACE_S + 20.0
        lc.process_vessel_data({
            "mmsi": 600000,
            "timestamp": pd.Timestamp(t_post_grace - 10.0, unit="s", tz="UTC").isoformat(),
            "latitude": 10.51, "longitude": 75.51, "speed": 12.0, "course": 90.0, "heading": 90.0, "nav_status": 0,
        }, now=t_post_grace - 10.0)
        # Drain the normal 5-min step check for ship 600000
        assert lc.work_queue.qsize() == 1
        lc.work_queue.get_nowait()
        assert lc.run_watchdog_sweep(now=t_post_grace) == []
        # All remaining 49 ships reappear over the next 20 minutes -> 0 outage-spanning step jobs queued!
        for i in range(1, 50):
            ti = t_post_grace + i * 20.0
            lc.process_vessel_data({
                "mmsi": 600000 + i,
                "timestamp": pd.Timestamp(ti, unit="s", tz="UTC").isoformat(),
                "latitude": 10.5, "longitude": 75.5, "speed": 12.0, "course": 90.0, "heading": 90.0, "nav_status": 0,
            }, now=ti)
        assert lc.work_queue.qsize() == 0

    # 4b. A ship silent for 2 h AFTER a 9 h outage (11 h total) DOES queue /predict/step with outage_s = 9 h
    _reset()
    t_a = 1_700_200_000.0
    for m in (700001, 700002):
        lc.process_vessel_data({
            "mmsi": m, "timestamp": pd.Timestamp(t_a, unit="s", tz="UTC").isoformat(),
            "latitude": 10.0, "longitude": 75.0, "speed": 12.0, "course": 90.0, "heading": 90.0, "nav_status": 0,
        }, now=t_a)
    t_b = t_a + 9 * 3600.0
    lc.process_vessel_data({
        "mmsi": 700001, "timestamp": pd.Timestamp(t_b, unit="s", tz="UTC").isoformat(),
        "latitude": 10.5, "longitude": 75.5, "speed": 12.0, "course": 90.0, "heading": 90.0, "nav_status": 0,
    }, now=t_b)
    # Keep feed alive while ship 700002 stays dark for 2 more hours
    for step_m in range(1, 120):
        tk = t_b + step_m * 60.0
        lc.process_vessel_data({
            "mmsi": 700001, "timestamp": pd.Timestamp(tk, unit="s", tz="UTC").isoformat(),
            "latitude": 10.5 + step_m * 0.001, "longitude": 75.5, "speed": 12.0, "course": 90.0, "heading": 90.0, "nav_status": 0,
        }, now=tk)
    while not lc.work_queue.empty():
        lc.work_queue.get_nowait()
    t_dark_reappear = t_b + 2 * 3600.0
    lc.process_vessel_data({
        "mmsi": 700002, "timestamp": pd.Timestamp(t_dark_reappear, unit="s", tz="UTC").isoformat(),
        "latitude": 11.0, "longitude": 76.0, "speed": 12.0, "course": 90.0, "heading": 90.0, "nav_status": 0,
    }, now=t_dark_reappear)
    assert lc.work_queue.qsize() == 1
    job_dark = lc.work_queue.get_nowait()
    assert job_dark["kind"] == "step" and abs(job_dark["outage_s"] - 9 * 3600.0) < 1.0

    # 4c. Cross-outage teleport (>30 m/s over a 2 h outage) IS still sent to /predict/step with outage_s=dt_raw
    _reset()
    t_tp0 = 1_700_300_000.0
    lc.process_vessel_data({
        "mmsi": 700003, "timestamp": pd.Timestamp(t_tp0, unit="s", tz="UTC").isoformat(),
        "latitude": 10.0, "longitude": 75.0, "speed": 12.0, "course": 0.0, "heading": 0.0, "nav_status": 0,
    }, now=t_tp0)
    t_tp1 = t_tp0 + 2 * 3600.0
    lc.process_vessel_data({
        "mmsi": 700003, "timestamp": pd.Timestamp(t_tp1, unit="s", tz="UTC").isoformat(),
        "latitude": 16.0, "longitude": 75.0, "speed": 12.0, "course": 0.0, "heading": 0.0, "nav_status": 0,  # ~93 m/s
    }, now=t_tp1)
    assert lc.work_queue.qsize() == 1
    job_tp = lc.work_queue.get_nowait()
    assert job_tp["kind"] == "step" and abs(job_tp["outage_s"] - 2 * 3600.0) < 1.0

    # 5. Static-only vessels must be evicted after VESSEL_TTL_S
    with lc.state_lock:
        lc.vessel_static[999999] = {"vessel_type": 70, "name": "STATIC ONLY"}
        lc.vessel_static_ts[999999] = t0
    lc.run_watchdog_sweep(now=t0 + lc.VESSEL_TTL_S + 100.0)
    assert 999999 not in lc.vessel_static and 999999 not in lc.vessel_static_ts


def test_replay_live_preserves_zero_heading_and_nav_status(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("replay_live_mod", "scripts/replay_live.py")
    rl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rl)

    p = tmp_path / "raw.jsonl"
    p.write_text(
        '{"type":"event","msg_type":"PositionReport","mmsi":12345,"time":"2026-12-22T13:00:52.456Z",'
        '"lat":10.1,"lon":75.2,"message":{"Sog":10.0,"Cog":0.0,"TrueHeading":0,"NavigationalStatus":0}}\n'
    )
    df = rl._load_jsonl(p)
    assert len(df) == 1
    assert df["heading"].iloc[0] == 0.0 and df["has_heading"].iloc[0] == 1.0
    assert df["nav_status"].iloc[0] == 0
    assert df["timestamp"].iloc[0].microsecond == 456000


def test_demo_html_per_channel_alerts_score_recompute_and_xss():
    import shutil
    import subprocess
    import pytest

    if not shutil.which("node"):
        pytest.skip("node not installed")

    js = r"""
const fs = require("fs"), vm = require("vm");
const html = fs.readFileSync("app/demo.html", "utf8");
const m = html.match(/<script>([\s\S]*?)<\/script>/);
if (!m) throw new Error("Missing <script> tag in app/demo.html");
const handlers = {}, markers = {};
const mkEl = () => ({
  textContent: "", className: "", children: [],
  prepend(c) { this.children.unshift(c); },
  removeChild(c) { const i = this.children.indexOf(c); if (i >= 0) this.children.splice(i, 1); },
  get lastChild() { return this.children[this.children.length - 1]; },
  appendChild(c) { this.children.push(c); },
});
const sandbox = {
  console,
  document: { getElementById: () => mkEl(), createElement: () => mkEl(), createTextNode: s => String(s) },
  L: {
    map: () => ({ setView() { return this; } }),
    tileLayer: () => ({ addTo() { return this; } }),
    circleMarker: (ll, opts) => {
      const mk = {
        _opts: { ...opts }, _popup: "",
        bindPopup(h) { this._popup = h; },
        getPopup() { return { setContent: h => { this._popup = h; } }; },
        setLatLng() { return this; },
        setStyle(s) { Object.assign(this._opts, s); return this; },
        addTo() { return this; },
      };
      markers.last = mk;
      return mk;
    },
    polyline: () => ({ addTo() { return this; }, setLatLngs() { return this; }, setStyle() { return this; } }),
  },
  io: () => ({ on(ev, fn) { handlers[ev] = fn; } }),
};
vm.runInNewContext(m[1], sandbox);

// 1. Initial position + XSS escaping in both position and update popups
handlers.vessel_position({ mmsi: "<img src=x onerror=alert(1)>", point: { latitude: 10, longitude: 75, speed: 10, course: 90 } });
if (markers.last._popup.includes("<img")) throw new Error("Unescaped XSS in position popup");
handlers.update({
  mmsi: "<img src=x onerror=alert(1)>",
  point: { latitude: 10.005, longitude: 75.005, speed: 10, course: 90 },
  is_anomaly: true, hybrid_score: 1.5,
  reason: "Spoofing: <script>alert(1)</script>",
  triggered_channels: ["spoofing"], checked_channels: ["spoofing", "dark_ship"],
  channels: { spoofing: { flagged: true, rarity: 4.05, threshold: 2.7 }, dark_ship: { flagged: false, rarity: 0.0, threshold: 2.7 } },
});
if (markers.last._popup.includes("<img") || markers.last._popup.includes("<script>")) {
  throw new Error("Unescaped XSS in update popup: " + markers.last._popup);
}

// 2. Full check flags BOTH spoofing (ratio 2.5) and behavior (ratio 1.2) -> red marker
handlers.update({
  mmsi: 111, point: { latitude: 10.01, longitude: 75.01, speed: 10, course: 90 },
  is_anomaly: true, hybrid_score: 2.5,
  reason: "Spoofing: Motion Disagrees (10.0 m/s off) | Behavior: Atypical Trajectory (rarity 3.24)",
  triggered_channels: ["spoofing", "behavior"], checked_channels: ["spoofing", "behavior", "dark_ship"],
  channels: {
    spoofing: { flagged: true, rarity: 6.75, threshold: 2.7 },
    behavior: { flagged: true, rarity: 3.24, threshold: 2.7 },
    dark_ship: { flagged: false, rarity: 0.0, threshold: 2.7 },
  },
});
if (markers.last._opts.color !== "#e74c3c") throw new Error("Expected red after multi-channel alert");

// 3. Position tick preserves red marker
handlers.vessel_position({ mmsi: 111, point: { latitude: 10.015, longitude: 75.015, speed: 10, course: 90 } });
if (markers.last._opts.color !== "#e74c3c") throw new Error("vessel_position wiped red marker");

// 4. Normal /predict/step clears spoofing -> marker stays red, old Spoofing reason dropped, score drops to 1.2
handlers.update({
  mmsi: 111, point: { latitude: 10.02, longitude: 75.02, speed: 10, course: 90 },
  is_anomaly: false, hybrid_score: 0.1, reason: "Normal",
  triggered_channels: [], checked_channels: ["spoofing", "dark_ship"],
  channels: {
    spoofing: { flagged: false, rarity: 0.1, threshold: 2.7 },
    dark_ship: { flagged: false, rarity: 0.0, threshold: 2.7 },
  },
});
if (markers.last._opts.color !== "#e74c3c") throw new Error("Normal step wiped behavior alert");
if (markers.last._popup.includes("Motion Disagrees")) throw new Error("Stale Spoofing reason remained");
if (!markers.last._popup.includes("Behavior: Atypical Trajectory")) throw new Error("Behavior reason lost");
if (!markers.last._popup.includes("Score: 1.2<br>")) throw new Error("Score not recomputed: " + markers.last._popup);

// 5. Normal /predict full check clears behavior -> marker turns blue
handlers.update({
  mmsi: 111, point: { latitude: 10.03, longitude: 75.03, speed: 10, course: 90 },
  is_anomaly: false, hybrid_score: 0.25, reason: "Normal",
  triggered_channels: [], checked_channels: ["spoofing", "behavior", "dark_ship"],
  channels: {
    spoofing: { flagged: false, rarity: 0.1, threshold: 2.7 },
    behavior: { flagged: false, rarity: 0.675, threshold: 2.7 },
    dark_ship: { flagged: false, rarity: 0.0, threshold: 2.7 },
  },
});
if (markers.last._opts.color !== "#3498db") throw new Error("Full normal check did not clear marker to blue");
if (!markers.last._popup.includes("Score: 0.25<br>")) throw new Error("Cleared score mismatch");
"""
    res = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, res.stdout + res.stderr


def test_behavior_blend_uses_turns_and_keeps_stops():
    quiet, turning, stopped, neural_only = combine_behavior_rarities(
        [0.2, 0.2, 0.2, 3.0], [0.2, 0.2, 3.0, 0.2], [0.2, 3.0, 0.0, 0.2]
    )
    assert turning > quiet + 2.5
    assert abs(stopped - 3.75) < 1e-9
    assert quiet < neural_only < turning
