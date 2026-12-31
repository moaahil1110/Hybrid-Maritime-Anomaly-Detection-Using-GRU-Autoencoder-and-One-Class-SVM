"""Data preparation shared by the training scripts, benchmarks, and live API.

Pipeline: load_ais -> (thin_tracks) -> (inject_anomalies) -> motion_features -> make_windows.

Every function works on a DataFrame sorted by vessel (mmsi) and then by time,
with a fresh RangeIndex, which is what load_ais returns. Under that ordering
each vessel's track is one contiguous block of rows, so windows and injected
anomalies can be addressed by position without crossing vessels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import (
    CONTINUOUS_FEATURE_INDICES,
    FEATURES,
    LIVE_MIN_STEP_S,
    MAX_SPEED_MS,
    MOVING_SPEED_MS,
    RAW_COLUMNS,
    SEED,
    SEQ_LEN,
    TRACK_GAP_S,
    UNDERWAY_GAP_SPEED_MS,
)

HEADING_NOT_AVAILABLE = 511
EARTH_RADIUS_M = 6_371_000
MIN_MOVE_M = 50
ANOMALY_PATTERNS = ("speed_spoof", "course_spoof", "position_jump")
AMBIGUOUS = -1

VESSEL_CLASSES = ("cargo", "tanker", "passenger", "fishing", "service", "pleasure", "unknown")
_EXACT_VESSEL_CODES = {
    "GC": "cargo",
    "CONT": "cargo",
    "RORO": "cargo",
    "T": "tanker",
    "PAS": "passenger",
    "HSC": "passenger",
    "SAR": "service",
    "TUG": "service",
}
_SUBSTRING_VESSEL_MAP = {
    "CARGO": "cargo",
    "BULK": "cargo",
    "CONTAINER": "cargo",
    "TANKER": "tanker",
    "PASSENGER": "passenger",
    "HIGH SPEED": "passenger",
    "FISHING": "fishing",
    "SERVICE": "service",
    "PILOT": "service",
    "TUG": "service",
    "LAW ENFORCEMENT": "service",
    "MILITARY": "service",
    "PLEASURE": "pleasure",
    "SAILING": "pleasure",
    "RECREATIONAL": "pleasure",
    "COMMERCIAL": "cargo",
}


def normalize_vessel_type(val) -> str:
    """Map Baltic text codes, AIS numeric ship types (0-99), or DTU labels to canonical vessel classes."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "unknown"
    if isinstance(val, (int, np.integer)) or (isinstance(val, float) and val.is_integer()):
        code = int(val)
        if code == 30:
            return "fishing"
        if 36 <= code <= 37:
            return "pleasure"
        if 50 <= code <= 59 or code in (31, 32, 33, 35):
            return "service"
        if 40 <= code <= 49 or 60 <= code <= 69:
            return "passenger"
        if 70 <= code <= 79:
            return "cargo"
        if 80 <= code <= 89:
            return "tanker"
        return "unknown"
    s = str(val).strip().upper()
    if not s or s in ("NAN", "NONE", "UNKNOWN", "OTHER", "UNDEFINED"):
        return "unknown"
    if s.isdigit():
        return normalize_vessel_type(int(s))
    if s in _EXACT_VESSEL_CODES:
        return _EXACT_VESSEL_CODES[s]
    if s in _SUBSTRING_VESSEL_MAP:
        return _SUBSTRING_VESSEL_MAP[s]
    for key, cls in _SUBSTRING_VESSEL_MAP.items():
        if key in s:
            return cls
    return "unknown"


def _safe_float_series(s: pd.Series) -> pd.Series:
    """Convert a Series to float64 safely, coercing huge ints (>float64 max), booleans, and bad strings to NaN."""
    if pd.api.types.is_bool_dtype(s):
        return pd.Series(np.nan, index=s.index, dtype=np.float64)
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(np.float64)
    try:
        out = pd.to_numeric(s, errors="coerce")
        if pd.api.types.is_bool_dtype(out):
            return pd.Series(np.nan, index=s.index, dtype=np.float64)
        return out.astype(np.float64)
    except (OverflowError, TypeError, ValueError):
        def _coerce_one(v):
            if isinstance(v, bool):
                return np.nan
            try:
                return float(v)
            except (TypeError, ValueError, OverflowError):
                return np.nan
        return pd.Series([_coerce_one(v) for v in s], index=s.index, dtype=np.float64)


def clean_points(df, clip_speed: bool = False):
    """Fill missing heading from course (recording has_heading), drop unusable rows, sort by vessel then time.

    When clip_speed=True (live API / spoofing eval), speeds above MAX_SPEED_MS are kept
    in raw_speed and clipped to MAX_SPEED_MS in speed so extreme spoofs are scored rather
    than dropped.
    """
    df = df.copy()
    ts = pd.to_datetime(df["timestamp"], format="ISO8601", errors="coerce", utc=True)
    if ts.isna().any():
        fallback = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        ts = ts.fillna(fallback)
    df["timestamp"] = ts
    for col in ("latitude", "longitude", "course", "heading"):
        df[col] = _safe_float_series(df[col])

    no_heading = df["heading"].isna() | (df["heading"] >= 360) | (df["heading"] < 0)
    df["has_heading"] = (~no_heading).astype(np.float32)
    df.loc[no_heading, "heading"] = df.loc[no_heading, "course"]

    raw_speed = _safe_float_series(df["speed"])
    df["raw_speed"] = raw_speed
    if clip_speed:
        # Cap at 1e6 m/s so float32 spoofing scores never overflow to JSON Infinity on fuzz inputs
        speed_valid = (raw_speed >= 0) & np.isfinite(raw_speed) & (raw_speed <= 1e6)
        df["speed"] = raw_speed.clip(upper=MAX_SPEED_MS)
    else:
        speed_valid = raw_speed.between(0, MAX_SPEED_MS)
        df["speed"] = raw_speed

    valid = (
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
        & speed_valid
        & df["course"].between(0, 360, inclusive="left")
    )
    df = df[valid].dropna(subset=["timestamp", "mmsi"] + RAW_COLUMNS)
    df = df.drop_duplicates(subset=["mmsi", "timestamp"])

    if "vessel_type" in df.columns:
        df["vessel_class"] = df["vessel_type"].map(normalize_vessel_type)
    elif "shiptype" in df.columns:
        df["vessel_class"] = df["shiptype"].map(normalize_vessel_type)
    elif "vessel_class" not in df.columns:
        df["vessel_class"] = "unknown"

    if "nav_status" in df.columns:
        nav_num = _safe_float_series(df["nav_status"])
        nav_ok = np.isfinite(nav_num) & (nav_num >= -1) & (nav_num <= 15)
        df["nav_status"] = np.where(nav_ok, nav_num, -1).astype(np.int16)
    else:
        df["nav_status"] = np.int16(-1)

    return df.sort_values(["mmsi", "timestamp"], kind="stable").reset_index(drop=True)


def load_ais(csv_path, clip_speed: bool = False):
    """Load an AIS CSV (timestamp, mmsi, lat, lon, speed in m/s, course, heading, plus optional metadata)."""
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    base = ["timestamp", "mmsi", "lat", "lon", "speed", "course", "heading"]
    optional = [c for c in ("vessel_type", "shiptype", "vessel_class", "nav_status") if c in header]
    df = pd.read_csv(csv_path, usecols=base + optional, low_memory=False)
    return clean_points(df.rename(columns={"lat": "latitude", "lon": "longitude"}), clip_speed=clip_speed)


def thin_tracks(df, min_step_s: float = LIVE_MIN_STEP_S):
    """Keep points at least min_step_s apart per vessel, matching app/live_client.py spacing.

    Preserves the first point of each vessel and each point whose time since the last
    kept point is >= min_step_s (restarting cleanly if a gap exceeds TRACK_GAP_S).
    """
    if len(df) == 0 or min_step_s <= 0:
        return df.reset_index(drop=True)

    out = df.reset_index(drop=True)
    mmsi = out["mmsi"].to_numpy()
    t = (out["timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)
    keep = np.zeros(len(out), dtype=bool)

    for start, end in zip(*block_bounds(mmsi)):
        last_t = -np.inf
        for i in range(start, end):
            dt = t[i] - last_t
            if i == start or dt >= min_step_s:
                keep[i] = True
                last_t = t[i]
    return out[keep].reset_index(drop=True)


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
    """Return a copy of df with synthetic spoofing anomalies and a 'label' column.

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
                    np.radians(lat[seg_start])
                )
                seg = slice(seg_start, min(seg_start + 2, end))
            label[seg] = 1 + ANOMALY_PATTERNS.index(pattern)

    out["latitude"], out["longitude"], out["speed"] = lat, lon, speed
    out["raw_speed"] = speed
    out["course"], out["heading"], out["label"] = course, heading, label
    return out


def _wrap_rad(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def motion_features(df):
    """Add the FEATURES columns, trapezoidal physics residual, and a 'segment' id; drop each segment's first point.

    Key fixes over v1:
      - Midpoint latitude cos(0.5 * (lat_prev + lat_curr)) for easting displacement.
      - Rate-normalized d_speed (per 10 min) so step-size jitter doesn't distort acceleration.
      - Speed-gated angles (turn, drift, track) when speed < MOVING_SPEED_MS so anchored/moored
        vessels do not generate extreme GPS-noise z-scores.
      - Explicit has_heading and is_moving flags (conditioning inputs only).
      - Trapezoidal vector dead-reckoning residual (trapezoidal_err) and uncapped hard_physics_err
        computed per step for the independent Spoofing channel.
    """
    out = df.reset_index(drop=True).copy()
    if len(out) == 0:
        for col in (
            "segment", "dt_s", "d_north", "d_east", "moved_m", "raw_moved_speed",
            "trapezoidal_err", "hard_physics_err", "turn_speed_step", *FEATURES,
        ):
            out[col] = np.empty(0, dtype=np.float32)
        return out

    mmsi = out["mmsi"].to_numpy()
    t = (out["timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)
    dt = np.diff(t, prepend=np.nan)
    new_segment = np.r_[True, mmsi[1:] != mmsi[:-1]] | ~(dt <= TRACK_GAP_S)
    segment = np.cumsum(new_segment)

    lat = np.radians(out["latitude"].to_numpy(dtype=np.float64))
    lon = np.radians(out["longitude"].to_numpy(dtype=np.float64))
    lat_prev = np.r_[np.nan, lat[:-1]]
    mid_lat = 0.5 * (lat + lat_prev)
    d_north = np.diff(lat, prepend=np.nan) * EARTH_RADIUS_M
    d_east = ((np.diff(lon, prepend=np.nan) + np.pi) % (2 * np.pi) - np.pi) * np.cos(mid_lat) * EARTH_RADIUS_M
    moved_m = np.hypot(d_north, d_east)

    speed = out["speed"].to_numpy(dtype=np.float64)
    speed_prev = np.r_[np.nan, speed[:-1]]
    raw_speed = (
        out["raw_speed"].to_numpy(dtype=np.float64)
        if "raw_speed" in out.columns
        else speed.copy()
    )
    course = np.radians(out["course"].to_numpy(dtype=np.float64))
    course_prev = np.r_[np.nan, course[:-1]]
    heading = np.radians(out["heading"].to_numpy(dtype=np.float64))

    has_heading = (
        out["has_heading"].to_numpy(dtype=np.float32)
        if "has_heading" in out.columns
        else np.ones(len(out), dtype=np.float32)
    )

    dt_safe = np.maximum(dt, 1.0)
    raw_moved_speed = moved_m / dt_safe
    moved_speed = np.minimum(raw_moved_speed, MAX_SPEED_MS)

    # Trapezoidal dead-reckoning vector residual: ||Δp - 0.5*(v_{t-1} + v_t)*dt|| / dt
    v_n_prev = speed_prev * np.cos(course_prev)
    v_e_prev = speed_prev * np.sin(course_prev)
    v_n_curr = speed * np.cos(course)
    v_e_curr = speed * np.sin(course)
    exp_n = 0.5 * (v_n_prev + v_n_curr) * dt_safe
    exp_e = 0.5 * (v_e_prev + v_e_curr) * dt_safe
    trapezoidal_err = np.hypot(d_north - exp_n, d_east - exp_e) / dt_safe

    # Uncapped hard physics violations (impossible teleports / extreme speeds / moored-while-moving)
    hard_err = np.maximum(0.0, raw_moved_speed - MAX_SPEED_MS) + np.maximum(0.0, raw_speed - MAX_SPEED_MS)
    if "nav_status" in out.columns:
        nav = out["nav_status"].to_numpy()
        moored_or_anchored = np.isin(nav, [1, 5])
        hard_err = hard_err + np.where(moored_or_anchored & (moved_speed > 2.5), moved_speed, 0.0)

    # Speed-gated angles to suppress anchored/stationary GPS noise
    is_moving = speed >= MOVING_SPEED_MS
    both_moving = is_moving & (speed_prev >= MOVING_SPEED_MS)
    avg_speed = 0.5 * (speed + speed_prev)

    raw_turn = _wrap_rad(course - course_prev)
    turn = np.where(both_moving, raw_turn, 0.0)
    drift = np.where(is_moving & (has_heading > 0.5), _wrap_rad(heading - course), 0.0)

    # Compare displacement bearing against average course over the step (midpoint velocity direction)
    avg_course = np.arctan2(
        np.sin(course_prev) + np.sin(course),
        np.cos(course_prev) + np.cos(course),
    )
    moved_bearing = np.arctan2(d_east, d_north)
    track = np.where(
        (moved_m > MIN_MOVE_M) & (avg_speed >= MOVING_SPEED_MS),
        _wrap_rad(moved_bearing - avg_course),
        0.0,
    )

    # Rate-normalized speed change (m/s per 10-min step, clipped for stability)
    d_speed_raw = np.diff(speed, prepend=np.nan)
    d_speed_rate = np.clip(d_speed_raw * (LIVE_MIN_STEP_S / np.maximum(dt, 60.0)), -MAX_SPEED_MS, MAX_SPEED_MS)

    out["segment"] = segment
    out["dt_s"] = dt
    out["d_north"] = d_north
    out["d_east"] = d_east
    out["moved_m"] = moved_m
    out["raw_moved_speed"] = raw_moved_speed
    out["trapezoidal_err"] = trapezoidal_err
    out["hard_physics_err"] = hard_err
    out["turn_speed_step"] = np.abs(turn) * avg_speed

    out["log_dt"] = np.log1p(np.maximum(dt, 0.0))
    out["speed"] = speed
    out["d_speed"] = d_speed_rate
    out["moved_speed"] = moved_speed
    out["turn_sin"], out["turn_cos"] = np.sin(turn), np.cos(turn)
    out["drift_sin"], out["drift_cos"] = np.sin(drift), np.cos(drift)
    out["track_sin"], out["track_cos"] = np.sin(track), np.cos(track)
    out["has_heading"] = has_heading
    out["is_moving"] = is_moving.astype(np.float32)

    return out[~new_segment].reset_index(drop=True)


def extract_gap_events(
    df,
    gap_threshold_s: float = TRACK_GAP_S,
    context=None,
    bbox: tuple[float, float, float, float] | None = None,
    edge_margin_deg: float = 0.25,
) -> pd.DataFrame:
    """Extract all inter-point silences longer than gap_threshold_s per vessel for dark-ship scoring.

    Each returned row represents one AIS silence between consecutive observations of
    the same vessel, with dead-reckoning offset, speed/course change across the gap,
    and optional port/anchorage or bounding-box-edge context.
    """
    cols = [
        "mmsi", "start_time", "end_time", "gap_s", "gap_hours",
        "speed_before", "speed_after", "course_before", "course_after",
        "lat_before", "lon_before", "lat_after", "lon_after",
        "actual_dist_m", "dr_offset_m", "implied_gap_speed_ms",
        "course_change_deg", "speed_change_ms", "was_underway",
        "nav_status_before", "vessel_class", "near_hub", "near_edge",
        "coverage_density", "label",
    ]
    if len(df) < 2:
        return pd.DataFrame(columns=cols)

    out = df.reset_index(drop=True)
    mmsi = out["mmsi"].to_numpy()
    t = (out["timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)
    dt = np.diff(t)
    same_vessel = mmsi[1:] == mmsi[:-1]
    gap_idx = np.flatnonzero(same_vessel & (dt > gap_threshold_s))
    if len(gap_idx) == 0:
        return pd.DataFrame(columns=cols)

    i0 = gap_idx
    i1 = gap_idx + 1
    gap_s = dt[gap_idx]
    gap_h = gap_s / 3600.0

    lat0 = out["latitude"].to_numpy(dtype=np.float64)[i0]
    lon0 = out["longitude"].to_numpy(dtype=np.float64)[i0]
    lat1 = out["latitude"].to_numpy(dtype=np.float64)[i1]
    lon1 = out["longitude"].to_numpy(dtype=np.float64)[i1]
    spd0 = out["speed"].to_numpy(dtype=np.float64)[i0]
    spd1 = out["speed"].to_numpy(dtype=np.float64)[i1]
    cog0 = out["course"].to_numpy(dtype=np.float64)[i0]
    cog1 = out["course"].to_numpy(dtype=np.float64)[i1]

    mid_lat = np.radians(0.5 * (lat0 + lat1))
    d_n = np.radians(lat1 - lat0) * EARTH_RADIUS_M
    d_e = ((np.radians(lon1 - lon0) + np.pi) % (2 * np.pi) - np.pi) * np.cos(mid_lat) * EARTH_RADIUS_M
    actual_dist = np.hypot(d_n, d_e)
    implied_spd = actual_dist / np.maximum(gap_s, 1.0)

    # Dead-reckoned expected position assuming constant velocity from last known point
    exp_n = spd0 * np.cos(np.radians(cog0)) * gap_s
    exp_e = spd0 * np.sin(np.radians(cog0)) * gap_s
    dr_offset = np.hypot(d_n - exp_n, d_e - exp_e)

    cog_diff = np.abs(((cog1 - cog0 + 180.0) % 360.0) - 180.0)
    spd_diff = np.abs(spd1 - spd0)

    nav0 = out["nav_status"].to_numpy()[i0] if "nav_status" in out.columns else np.full(len(i0), -1, dtype=np.int16)
    vcls = out["vessel_class"].to_numpy()[i0] if "vessel_class" in out.columns else np.full(len(i0), "unknown")
    was_underway = (spd0 >= UNDERWAY_GAP_SPEED_MS) & (~np.isin(nav0, [1, 5]))

    if context is not None:
        near_hub = context.is_near_hub(lat0, lon0) | context.is_near_hub(lat1, lon1)
        cov_density = np.minimum(
            context.corridor_log_density(lat0, lon0),
            context.corridor_log_density(lat1, lon1),
        )
    else:
        near_hub = np.zeros(len(i0), dtype=bool)
        cov_density = np.full(len(i0), 3.0, dtype=np.float32)

    if bbox is not None:
        min_lat, min_lon, max_lat, max_lon = bbox
        near_edge = (
            (lat0 - min_lat < edge_margin_deg) | (max_lat - lat0 < edge_margin_deg)
            | (lon0 - min_lon < edge_margin_deg) | (max_lon - lon0 < edge_margin_deg)
        )
    else:
        near_edge = np.zeros(len(i0), dtype=bool)

    if "gap_end_label" in out.columns:
        # Label by gap_end_label on the reappearance point (i1) so pre-gap thinning that drops p0
        # preserves the true injected dark-gap label while adjacent natural gaps stay 0.
        lbl = out["gap_end_label"].to_numpy()[i1].astype(np.int8)
    elif "gap_label" in out.columns:
        g_lbl = out["gap_label"].to_numpy()
        lbl = np.where((g_lbl[i0] > 0) & (g_lbl[i0] == g_lbl[i1]), g_lbl[i0], 0).astype(np.int8)
    else:
        lbl = np.zeros(len(i0), dtype=np.int8)

    return pd.DataFrame({
        "mmsi": mmsi[i0],
        "start_time": out["timestamp"].iloc[i0].to_numpy(),
        "end_time": out["timestamp"].iloc[i1].to_numpy(),
        "gap_s": gap_s,
        "gap_hours": gap_h,
        "speed_before": spd0,
        "speed_after": spd1,
        "course_before": cog0,
        "course_after": cog1,
        "lat_before": lat0,
        "lon_before": lon0,
        "lat_after": lat1,
        "lon_after": lon1,
        "actual_dist_m": actual_dist,
        "dr_offset_m": dr_offset,
        "implied_gap_speed_ms": implied_spd,
        "course_change_deg": cog_diff,
        "speed_change_ms": spd_diff,
        "was_underway": was_underway,
        "nav_status_before": nav0,
        "vessel_class": vcls,
        "near_hub": near_hub,
        "near_edge": near_edge,
        "coverage_density": cov_density,
        "label": lbl,
    })


def make_windows(df, seq_len=SEQ_LEN, features=FEATURES, return_end_indices: bool = False):
    """Cut each segment of motion_features output into overlapping windows of seq_len points.

    Windows never span two segments. Returns (X, y) (or (X, y, end_idx) when
    return_end_indices=True): X is float32 with shape (n_windows, seq_len, n_features);
    y is the 'label' of each window's last point (all zeros if df has no 'label' column).
    A window whose last point is normal but which holds an injected point, or follows one,
    is marked AMBIGUOUS so evaluation leaves it out.
    """
    data = df[features].to_numpy(dtype=np.float32)
    point_labels = df["label"].to_numpy() if "label" in df else np.zeros(len(df), dtype=np.int8)

    starts = [np.arange(s, e - seq_len + 1) for s, e in zip(*block_bounds(df["segment"])) if e - s >= seq_len]
    window_starts = np.concatenate(starts) if starts else np.empty(0, dtype=np.int64)
    if len(window_starts) == 0:
        empty_X = np.empty((0, seq_len, len(features)), dtype=np.float32)
        empty_y = np.empty(0, dtype=np.int8)
        if return_end_indices:
            return empty_X, empty_y, np.empty(0, dtype=np.int64)
        return empty_X, empty_y

    idx = window_starts[:, None] + np.arange(seq_len)
    y = point_labels[idx[:, -1]].astype(np.int8)
    segment = df["segment"].to_numpy()
    after_injected = np.r_[False, (point_labels[:-1] > 0) & (segment[1:] == segment[:-1])]
    touched = after_injected | (point_labels > 0)
    y[(y == 0) & touched[idx].any(axis=1)] = AMBIGUOUS
    if return_end_indices:
        return data[idx], y, idx[:, -1]
    return data[idx], y


class FeatureScaler:
    """Pure-NumPy scaler: standardize continuous kinematic columns only; keep angles in [-1, 1] and flags in [0, 1].

    Avoids cross-version scikit-learn pickle fragility between Colab and local Python environments.
    """

    def __init__(self, continuous_indices=CONTINUOUS_FEATURE_INDICES):
        self.continuous_indices = tuple(int(i) for i in continuous_indices)
        self.mean_ = None
        self.scale_ = None
        self.n_features_in_ = None

    def fit(self, X):
        X_arr = np.asarray(X)
        self.n_features_in_ = X_arr.shape[1]
        self.mean_ = np.zeros(self.n_features_in_, dtype=np.float64)
        self.scale_ = np.ones(self.n_features_in_, dtype=np.float64)
        for col in self.continuous_indices:
            values = X_arr[:, col].astype(np.float64)  # one column at a time: a full float64 copy is ~5 GB
            mu = float(np.mean(values))
            sd = float(np.std(values))
            self.mean_[col] = mu
            self.scale_[col] = sd if sd > 1e-8 else 1.0
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=np.float32)
        out = X_arr.copy()
        for col in self.continuous_indices:
            out[:, col] = (X_arr[:, col] - np.float32(self.mean_[col])) / np.float32(self.scale_[col])
        return out


def scale_windows(X, scaler):
    """Apply a scaler fitted on individual points (n_features columns) to 3-D windows."""
    if len(X) == 0:
        return X.astype(np.float32)
    n_windows, seq_len, n_features = X.shape
    return scaler.transform(X.reshape(-1, n_features)).reshape(n_windows, seq_len, n_features).astype(np.float32)
