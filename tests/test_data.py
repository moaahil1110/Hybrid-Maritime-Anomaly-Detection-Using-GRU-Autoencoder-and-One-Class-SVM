import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from maritime_ad.config import FEATURES, RAW_COLUMNS, SEQ_LEN, TRACK_GAP_S
from maritime_ad.data import (
    AMBIGUOUS,
    ANOMALY_PATTERNS,
    block_bounds,
    inject_anomalies,
    load_ais,
    make_windows,
    motion_features,
    sample_vessels,
    scale_windows,
    split_by_vessel,
)
from maritime_ad.scoring import max_physics_score, physics_score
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
