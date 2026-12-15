"""Data preparation shared by the training scripts and the API.

Pipeline: load_ais -> (inject_anomalies) -> motion_features -> make_windows.

Every function works on a DataFrame sorted by vessel (mmsi) and then by time,
with a fresh RangeIndex, which is what load_ais returns. Under that ordering
each vessel's track is one contiguous block of rows, so windows and injected
anomalies can be addressed by position without crossing vessels.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import FEATURES, MAX_SPEED_MS, RAW_COLUMNS, SEED, SEQ_LEN, TRACK_GAP_S

HEADING_NOT_AVAILABLE = 511
EARTH_RADIUS_M = 6_371_000
MIN_MOVE_M = 50
ANOMALY_PATTERNS = ("speed_spoof", "course_spoof", "position_jump")
AMBIGUOUS = -1


def clean_points(df):
    """Fill missing heading from course, drop unusable rows, sort by vessel then time."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    no_heading = df["heading"].isna() | (df["heading"] >= 360)
    df.loc[no_heading, "heading"] = df.loc[no_heading, "course"]
    valid = (
        df["latitude"].between(-90, 90) & df["longitude"].between(-180, 180)
        & df["speed"].between(0, MAX_SPEED_MS) & df["course"].between(0, 360, inclusive="left")
    )
    df = df[valid].dropna(subset=["timestamp", "mmsi"] + RAW_COLUMNS)
    df = df.drop_duplicates(subset=["mmsi", "timestamp"])
    return df.sort_values(["mmsi", "timestamp"], kind="stable").reset_index(drop=True)


def load_ais(csv_path):
    """Load the AIS CSV (columns timestamp, mmsi, lat, lon, speed in m/s, course, heading)."""
    df = pd.read_csv(csv_path, usecols=["timestamp", "mmsi", "lat", "lon", "speed", "course", "heading"],
                     low_memory=False)
    return clean_points(df.rename(columns={"lat": "latitude", "lon": "longitude"}))


def sample_vessels(df, fraction, seed=SEED):
    """Keep a random fraction of vessels (all of their rows), for quicker runs."""
    if fraction >= 1:
        return df
    vessels = df["mmsi"].unique()
    rng = np.random.default_rng(seed)
    keep = rng.choice(vessels, size=max(1, round(len(vessels) * fraction)), replace=False)
    return df[df["mmsi"].isin(keep)].reset_index(drop=True)


def split_by_vessel(df, val_size=0.2, test_size=0.2, seed=SEED):
    """Split into train/val/test DataFrames so each vessel lands in exactly one split."""
    vessels = df["mmsi"].unique()
    train_vessels, rest = train_test_split(vessels, test_size=val_size + test_size, random_state=seed)
    val_vessels, test_vessels = train_test_split(
        rest, test_size=test_size / (val_size + test_size), random_state=seed
    )

    def rows_for(selected):
        return df[df["mmsi"].isin(selected)].reset_index(drop=True)

    return rows_for(train_vessels), rows_for(val_vessels), rows_for(test_vessels)


def block_bounds(keys):
    """Start and end (exclusive) row positions of each run of equal keys."""
    keys = np.asarray(keys)
    if len(keys) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    change = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    return np.concatenate(([0], change)), np.concatenate((change, [len(keys)]))


def inject_anomalies(df, segments_per_1000=5, seq_len=SEQ_LEN, seed=SEED):
    """Return a copy of df with synthetic anomalies and a 'label' column.

    label is 0 for normal points and 1 + the index in ANOMALY_PATTERNS for
    altered ones. Each vessel with at least seq_len + 1 points gets about
    segments_per_1000 anomalies per 1,000 points (at least one):

    speed_spoof    reported speed raised by 8-15 m/s over seq_len points
    course_spoof   reported course and heading reversed over seq_len points while moving
    position_jump  one position moved 5-20 km; it and the point after it are labelled
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    lat = out["latitude"].to_numpy(dtype=float, copy=True)
    lon = out["longitude"].to_numpy(dtype=float, copy=True)
    speed = out["speed"].to_numpy(dtype=float, copy=True)
    course = out["course"].to_numpy(dtype=float, copy=True)
    heading = out["heading"].to_numpy(dtype=float, copy=True)
    label = np.zeros(len(out), dtype=np.int8)

    for start, end in zip(*block_bounds(out["mmsi"])):
        n_points = end - start
        if n_points < seq_len + 1:
            continue
        n_segments = max(1, round(n_points * segments_per_1000 / 1000))
        for seg_start in rng.integers(start + 1, end - seq_len + 1, size=n_segments):
            seg = slice(seg_start, seg_start + seq_len)
            if label[seg].any():
                continue
            pattern = rng.choice(ANOMALY_PATTERNS)
            if pattern == "speed_spoof":
                speed[seg] = np.minimum(speed[seg] + rng.uniform(8, 15), MAX_SPEED_MS)
            elif pattern == "course_spoof":
                if speed[seg].mean() < 2:
                    continue
                course[seg] = (course[seg] + 180) % 360
                heading[seg] = (heading[seg] + 180) % 360
            else:
                distance_m, bearing = rng.uniform(5_000, 20_000), rng.uniform(0, 2 * np.pi)
                lat[seg_start] += np.degrees(distance_m * np.cos(bearing) / EARTH_RADIUS_M)
                lon[seg_start] += np.degrees(distance_m * np.sin(bearing) / EARTH_RADIUS_M) / np.cos(
                    np.radians(lat[seg_start]))
                seg = slice(seg_start, min(seg_start + 2, end))
            label[seg] = 1 + ANOMALY_PATTERNS.index(pattern)

    out["latitude"], out["longitude"], out["speed"] = lat, lon, speed
    out["course"], out["heading"], out["label"] = course, heading, label
    return out


def motion_features(df):
    """Add the FEATURES columns and a 'segment' id; drop each segment's first point.

    A segment is a run of one vessel's points with no silence longer than
    TRACK_GAP_S. Each feature compares a point with the one before it, so the
    first point of a segment has nothing to compare with and is dropped.
    """
    out = df.reset_index(drop=True)
    mmsi = out["mmsi"].to_numpy()
    t = (out["timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy()
    dt = np.diff(t, prepend=np.nan)
    new_segment = np.r_[True, mmsi[1:] != mmsi[:-1]] | ~(dt <= TRACK_GAP_S)
    segment = np.cumsum(new_segment)

    lat = np.radians(out["latitude"].to_numpy(dtype=float))
    lon = np.radians(out["longitude"].to_numpy(dtype=float))
    d_north = np.diff(lat, prepend=np.nan) * EARTH_RADIUS_M
    d_east = (np.diff(lon, prepend=np.nan) + np.pi) % (2 * np.pi) - np.pi
    d_east *= np.cos(lat) * EARTH_RADIUS_M
    moved_m = np.hypot(d_north, d_east)

    speed = out["speed"].to_numpy(dtype=float)
    course = np.radians(out["course"].to_numpy(dtype=float))
    heading = np.radians(out["heading"].to_numpy(dtype=float))
    turn = np.diff(course, prepend=np.nan)
    drift = heading - course
    track = np.where(moved_m > MIN_MOVE_M, np.arctan2(d_east, d_north) - course, 0.0)

    out["segment"] = segment
    out["log_dt"] = np.log1p(np.maximum(dt, 0))
    out["speed"] = speed
    out["d_speed"] = np.diff(speed, prepend=np.nan)
    out["moved_speed"] = np.minimum(moved_m / np.maximum(dt, 1), MAX_SPEED_MS)
    out["speed_gap"] = speed - out["moved_speed"]
    out["turn_sin"], out["turn_cos"] = np.sin(turn), np.cos(turn)
    out["drift_sin"], out["drift_cos"] = np.sin(drift), np.cos(drift)
    out["track_sin"], out["track_cos"] = np.sin(track), np.cos(track)
    return out[~new_segment].reset_index(drop=True)


def make_windows(df, seq_len=SEQ_LEN, features=FEATURES):
    """Cut each segment of motion_features output into overlapping windows of seq_len points.

    Windows never span two segments. Returns (X, y): X is float32 with shape
    (n_windows, seq_len, n_features); y is the 'label' of each window's last
    point (all zeros if df has no 'label' column), which is the point the live
    API judges. A window whose last point is normal but which holds an
    injected point, or follows one, is neither normal nor anomalous: its y is
    AMBIGUOUS, and evaluation leaves it out.
    """
    data = df[features].to_numpy(dtype=np.float32)
    point_labels = df["label"].to_numpy() if "label" in df else np.zeros(len(df), dtype=np.int8)

    starts = [np.arange(s, e - seq_len + 1) for s, e in zip(*block_bounds(df["segment"])) if e - s >= seq_len]
    window_starts = np.concatenate(starts) if starts else np.empty(0, dtype=np.int64)
    idx = window_starts[:, None] + np.arange(seq_len)
    y = point_labels[idx[:, -1]].astype(np.int8)
    segment = df["segment"].to_numpy()
    # ponytail: misses an injected point dropped as a segment's first row (~0.007% of test points); mark it before motion_features drops it if that ever matters
    after_injected = np.r_[False, (point_labels[:-1] > 0) & (segment[1:] == segment[:-1])]
    touched = after_injected | (point_labels > 0)
    y[(y == 0) & touched[idx].any(axis=1)] = AMBIGUOUS
    return data[idx], y


def scale_windows(X, scaler):
    """Apply a scaler fitted on individual points (n_features columns) to 3-D windows."""
    n_windows, seq_len, n_features = X.shape
    return scaler.transform(X.reshape(-1, n_features)).reshape(n_windows, seq_len, n_features).astype(np.float32)
