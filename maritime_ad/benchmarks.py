"""Frozen benchmark suite: 3 separated synthetic suites, real dataset loaders, and operational metrics.

Separates synthetic anomalies cleanly into three suites (injected BEFORE track thinning
so live-style resampling sees realistic anomalies, and never averaged together):
  1. Spoofing suite (reporting faults): speed spoofs (subtle + strong), course spoofs
     (subtle + 180-deg reversal), position jumps (subtle + large), and gradual GPS drift.
  2. Behavior suite (100% physics-consistent): sudden mid-voyage stop/drift, loitering &
     circling, erratic SAR/evasive maneuvers, and smooth U-turns. Positions are physically
     integrated from speed and course so trapezoidal physics error stays near zero.
  3. Dark-ship suite (AIS-off gaps): drops 1.5-5 h of points from underway segments and
     optionally shifts reappearance off dead-reckoned course.

Operational metrics avoid prevalence-dependent F1:
  - PR-AUC and ROC-AUC (with vessel-bootstrap 95% confidence intervals)
  - Recall at fixed operational FAR (0.1%, 0.5%, 1.0%, 5.0%)
  - Event-level recall, median time-to-detect (minutes), and false alarms per vessel-day
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import MAX_SPEED_MS, SEED, SEQ_LEN, TRACK_GAP_S
from .data import EARTH_RADIUS_M, block_bounds, clean_points, normalize_vessel_type
from .events import group_alert_events

SPOOFING_PATTERNS = (
    "speed_spoof_subtle",
    "speed_spoof_strong",
    "course_spoof_subtle",
    "course_spoof_reverse",
    "position_jump_subtle",
    "position_jump_large",
    "gradual_drift",
)

BEHAVIOR_PATTERNS = (
    "sudden_stop_drift",
    "loitering_circling",
    "erratic_maneuver",
    "smooth_uturn",
)

DARK_SHIP_PATTERNS = ("underway_dark_gap", "dark_gap_with_shift")


# ---------------------------------------------------------------------------
# Suite 1: Spoofing / Reporting Faults (injected before thinning)
# ---------------------------------------------------------------------------

def inject_spoofing_suite(df: pd.DataFrame, segments_per_1000: float = 4.0, seq_len: int = SEQ_LEN, seed: int = SEED):
    """Inject reporting faults of varying strengths (subtle + strong + gradual GPS drift)."""
    rng = np.random.default_rng(seed)
    out = df.copy().reset_index(drop=True)
    lat = out["latitude"].to_numpy(dtype=np.float64, copy=True)
    lon = out["longitude"].to_numpy(dtype=np.float64, copy=True)
    speed = out["speed"].to_numpy(dtype=np.float64, copy=True)
    raw_speed = (
        out["raw_speed"].to_numpy(dtype=np.float64, copy=True)
        if "raw_speed" in out.columns
        else speed.copy()
    )
    course = out["course"].to_numpy(dtype=np.float64, copy=True)
    heading = out["heading"].to_numpy(dtype=np.float64, copy=True)
    t = (out["timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)
    label = np.zeros(len(out), dtype=np.int8)

    for start, end in zip(*block_bounds(out["mmsi"])):
        n_points = end - start
        if n_points < seq_len + 4:
            continue
        n_seg = max(1, round(n_points * segments_per_1000 / 1000.0))
        for seg_start in rng.integers(start + 2, end - seq_len, size=n_seg):
            seg = slice(seg_start, seg_start + seq_len)
            if label[seg].any():
                continue
            # Require contiguous segment (no natural >1h gap inside)
            if np.any(np.diff(t[seg_start - 1 : seg_start + seq_len]) > TRACK_GAP_S):
                continue

            pattern = rng.choice(SPOOFING_PATTERNS)
            pat_id = 1 + SPOOFING_PATTERNS.index(pattern)

            if pattern == "speed_spoof_subtle":
                delta = rng.uniform(4.0, 7.0)
                raw_speed[seg] = raw_speed[seg] + delta
                speed[seg] = np.minimum(raw_speed[seg], MAX_SPEED_MS)
            elif pattern == "speed_spoof_strong":
                delta = rng.uniform(8.0, 15.0)
                raw_speed[seg] = raw_speed[seg] + delta
                speed[seg] = np.minimum(raw_speed[seg], MAX_SPEED_MS)
            elif pattern == "course_spoof_subtle":
                if speed[seg].mean() < 2.5:
                    continue
                offset = rng.choice([-1.0, 1.0]) * rng.uniform(45.0, 90.0)
                course[seg] = (course[seg] + offset) % 360.0
                heading[seg] = (heading[seg] + offset) % 360.0
            elif pattern == "course_spoof_reverse":
                if speed[seg].mean() < 2.0:
                    continue
                course[seg] = (course[seg] + 180.0) % 360.0
                heading[seg] = (heading[seg] + 180.0) % 360.0
            elif pattern == "position_jump_subtle":
                dist, brg = rng.uniform(1_500.0, 3_500.0), rng.uniform(0, 2 * np.pi)
                lat[seg_start] += np.degrees(dist * np.cos(brg) / EARTH_RADIUS_M)
                lon[seg_start] += np.degrees(dist * np.sin(brg) / EARTH_RADIUS_M) / np.cos(np.radians(lat[seg_start]))
                seg = slice(seg_start, min(seg_start + 2, end))
            elif pattern == "position_jump_large":
                dist, brg = rng.uniform(5_000.0, 20_000.0), rng.uniform(0, 2 * np.pi)
                lat[seg_start] += np.degrees(dist * np.cos(brg) / EARTH_RADIUS_M)
                lon[seg_start] += np.degrees(dist * np.sin(brg) / EARTH_RADIUS_M) / np.cos(np.radians(lat[seg_start]))
                seg = slice(seg_start, min(seg_start + 2, end))
            elif pattern == "gradual_drift":
                # Smooth cumulative position drift at 1.2-2.5 m/s over seq_len steps
                drift_speed = rng.uniform(1.2, 2.5)
                brg = rng.uniform(0, 2 * np.pi)
                elapsed = t[seg] - t[seg_start - 1]
                cum_d = drift_speed * elapsed
                lat[seg] += np.degrees(cum_d * np.cos(brg) / EARTH_RADIUS_M)
                lon[seg] += np.degrees(cum_d * np.sin(brg) / EARTH_RADIUS_M) / np.cos(np.radians(lat[seg]))

            label[seg] = pat_id

    out["latitude"], out["longitude"] = lat, lon
    out["speed"], out["raw_speed"] = speed, raw_speed
    out["course"], out["heading"] = course, heading
    out["label"] = label
    return out


# ---------------------------------------------------------------------------
# Suite 2: 100% Physics-Consistent Behavioral Anomalies
# ---------------------------------------------------------------------------

def _reintegrate_segment(lat, lon, speed, course, t, seg_start, seg_end, vessel_end):
    """Integrate (lat, lon) physically over [seg_start, seg_end) and shift tail seamlessly so physics stays ~0."""
    orig_end_lat = lat[seg_end - 1]
    orig_end_lon = lon[seg_end - 1]

    for i in range(seg_start, seg_end):
        dt = max(t[i] - t[i - 1], 1.0)
        vn = 0.5 * (speed[i - 1] * np.cos(np.radians(course[i - 1])) + speed[i] * np.cos(np.radians(course[i])))
        ve = 0.5 * (speed[i - 1] * np.sin(np.radians(course[i - 1])) + speed[i] * np.sin(np.radians(course[i])))
        d_lat = np.degrees(vn * dt / EARTH_RADIUS_M)
        mid_lat = np.radians(lat[i - 1] + 0.5 * d_lat)
        d_lon = np.degrees(ve * dt / (EARTH_RADIUS_M * max(np.cos(mid_lat), 0.1)))
        lat[i] = np.clip(lat[i - 1] + d_lat, -89.5, 89.5)
        lon[i] = ((lon[i - 1] + d_lon + 180.0) % 360.0) - 180.0

    # Shift remainder of the track by the final offset so there is no artificial teleport at seg_end!
    shift_lat = lat[seg_end - 1] - orig_end_lat
    shift_lon = lon[seg_end - 1] - orig_end_lon
    if seg_end < vessel_end:
        lat[seg_end:vessel_end] = np.clip(lat[seg_end:vessel_end] + shift_lat, -89.5, 89.5)
        lon[seg_end:vessel_end] = ((lon[seg_end:vessel_end] + shift_lon + 180.0) % 360.0) - 180.0


def inject_behavior_suite(df: pd.DataFrame, segments_per_1000: float = 3.0, seq_len: int = 12, seed: int = SEED):
    """Inject 100% physics-consistent behavioral anomalies (trapezoidal physics error ≈ 0).

    Patterns:
      - sudden_stop_drift: underway vessel drops from >= 4 m/s to 0.1-0.6 m/s mid-voyage.
      - loitering_circling: underway vessel slows and loops repeatedly (high tortuosity + turn).
      - erratic_maneuver: sharp repeated 50-110 deg zig-zags with speed surges.
      - smooth_uturn: smooth 180-deg reversal and backtracking.
    """
    rng = np.random.default_rng(seed)
    out = df.copy().reset_index(drop=True)
    lat = out["latitude"].to_numpy(dtype=np.float64, copy=True)
    lon = out["longitude"].to_numpy(dtype=np.float64, copy=True)
    speed = out["speed"].to_numpy(dtype=np.float64, copy=True)
    course = out["course"].to_numpy(dtype=np.float64, copy=True)
    heading = out["heading"].to_numpy(dtype=np.float64, copy=True)
    has_heading = (
        out["has_heading"].to_numpy(dtype=np.float32)
        if "has_heading" in out.columns
        else np.ones(len(out), dtype=np.float32)
    )
    t = (out["timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)
    label = np.zeros(len(out), dtype=np.int8)

    for start, end in zip(*block_bounds(out["mmsi"])):
        n_points = end - start
        if n_points < seq_len + 12:
            continue
        # Only inject into vessels that are actually underway somewhere
        n_seg = max(1, round(n_points * segments_per_1000 / 1000.0))
        for seg_start in rng.integers(start + 8, end - seq_len - 2, size=n_seg):
            seg_end = seg_start + seq_len
            if label[max(start, seg_start - 4) : min(end, seg_end + 4)].any():
                continue
            if np.any(np.diff(t[seg_start - 6 : seg_end + 1]) > TRACK_GAP_S):
                continue
            # Require underway context immediately before the behavioral event
            prev_speed = float(speed[seg_start - 6 : seg_start].mean())
            if prev_speed < 4.0:
                continue

            pattern = rng.choice(BEHAVIOR_PATTERNS)
            pat_id = 1 + BEHAVIOR_PATTERNS.index(pattern)
            k = np.arange(seq_len)

            if pattern == "sudden_stop_drift":
                # Drop rapidly to drifting speed 0.1-0.6 m/s and drift gently
                drift_spd = rng.uniform(0.1, 0.6)
                speed[seg_start:seg_end] = np.clip(
                    np.linspace(prev_speed * 0.4, drift_spd, seq_len), 0.1, MAX_SPEED_MS
                )
                speed[seg_start + 2 : seg_end] = rng.uniform(0.1, 0.6, size=seq_len - 2)
                course[seg_start:seg_end] = (course[seg_start - 1] + np.cumsum(rng.normal(0, 15, seq_len))) % 360.0
            elif pattern == "loitering_circling":
                # Slow to 1.8-3.5 m/s and complete ~1.5-2.5 tight loops
                loop_spd = rng.uniform(1.8, 3.5)
                speed[seg_start:seg_end] = loop_spd + rng.normal(0, 0.2, seq_len)
                turn_per_step = rng.choice([-1.0, 1.0]) * rng.uniform(45.0, 75.0)
                course[seg_start:seg_end] = (course[seg_start - 1] + turn_per_step * (k + 1)) % 360.0
            elif pattern == "erratic_maneuver":
                # Sharp alternating turns + speed surges (SAR / evasive)
                base_spd = np.clip(prev_speed * rng.uniform(0.8, 1.3), 4.0, 16.0)
                surges = rng.uniform(-2.5, 3.5, seq_len)
                speed[seg_start:seg_end] = np.clip(base_spd + surges, 2.0, 20.0)
                signs = np.where(k % 2 == 0, 1.0, -1.0)
                turns = signs * rng.uniform(55.0, 115.0, seq_len)
                course[seg_start:seg_end] = (course[seg_start - 1] + np.cumsum(turns)) % 360.0
            elif pattern == "smooth_uturn":
                # Smooth 180-deg turn over 3 steps, then sail back
                turn_sign = rng.choice([-1.0, 1.0])
                delta_c = np.minimum(180.0, (k + 1) * 60.0) * turn_sign
                course[seg_start:seg_end] = (course[seg_start - 1] + delta_c) % 360.0
                speed[seg_start:seg_end] = np.clip(prev_speed * rng.uniform(0.8, 1.1), 3.0, 18.0)

            speed[seg_start:seg_end] = np.clip(speed[seg_start:seg_end], 0.0, MAX_SPEED_MS)
            heading[seg_start:seg_end] = np.where(
                has_heading[seg_start:seg_end] > 0.5,
                (course[seg_start:seg_end] + rng.normal(0, 1.5, seq_len)) % 360.0,
                course[seg_start:seg_end],
            )
            _reintegrate_segment(lat, lon, speed, course, t, seg_start, seg_end, end)
            label[seg_start:seg_end] = pat_id

    out["latitude"], out["longitude"] = lat, lon
    out["speed"], out["raw_speed"] = speed, speed
    out["course"], out["heading"] = course, heading
    out["label"] = label
    return out


# ---------------------------------------------------------------------------
# Suite 3: Dark Ships (AIS-off gaps while underway)
# ---------------------------------------------------------------------------

def inject_dark_ship_suite(
    df: pd.DataFrame,
    gaps_per_vessel: float = 0.5,
    min_gap_h: float = 1.5,
    max_gap_h: float = 5.0,
    seed: int = SEED,
) -> pd.DataFrame:
    """Drop 1.5-5 h of points from underway segments to simulate deliberate AIS shutoffs.

    Half the injected dark gaps keep the original reappearance track (pure underway silence);
    the other half also shift the reappearance off dead-reckoned course (dark rendezvous /
    unreported detour). Marks gap_label > 0 on the two points bracketing each injected gap.
    """
    rng = np.random.default_rng(seed)
    out = df.copy().reset_index(drop=True)
    t = (out["timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)
    speed = out["speed"].to_numpy(dtype=np.float64)
    lat = out["latitude"].to_numpy(dtype=np.float64, copy=True)
    lon = out["longitude"].to_numpy(dtype=np.float64, copy=True)
    keep = np.ones(len(out), dtype=bool)
    gap_start_label = np.zeros(len(out), dtype=np.int8)
    gap_end_label = np.zeros(len(out), dtype=np.int8)

    for start, end in zip(*block_bounds(out["mmsi"])):
        if end - start < 20:
            continue
        if rng.random() > gaps_per_vessel:
            continue
        ts = t[start:end]
        if ts[-1] - ts[0] < (min_gap_h + 1.0) * 3600.0:
            continue
        underway_rel = np.flatnonzero(speed[start : end - 5] >= 3.5)
        if len(underway_rel) < 5:
            continue
        pick_rel = int(rng.choice(underway_rel[2:-2] if len(underway_rel) > 4 else underway_rel))
        p0 = start + pick_rel
        gap_s = rng.uniform(min_gap_h, max_gap_h) * 3600.0
        target_t = t[p0] + gap_s
        p1_rel = int(np.searchsorted(ts, target_t, side="left"))
        p1 = start + p1_rel
        if p1 <= p0 + 1 or p1 >= end:
            continue
        if t[p1] - t[p0] > (max_gap_h + 2.0) * 3600.0:
            continue

        keep[p0 + 1 : p1] = False
        with_shift = bool(rng.random() < 0.5)
        if with_shift:
            shift_m = rng.uniform(10_000.0, 35_000.0)
            brg = rng.uniform(0, 2 * np.pi)
            d_lat = np.degrees(shift_m * np.cos(brg) / EARTH_RADIUS_M)
            d_lon = np.degrees(shift_m * np.sin(brg) / (EARTH_RADIUS_M * max(np.cos(np.radians(lat[p1])), 0.1)))
            lat[p1:end] = np.clip(lat[p1:end] + d_lat, -89.5, 89.5)
            lon[p1:end] = ((lon[p1:end] + d_lon + 180.0) % 360.0) - 180.0
            gap_start_label[p0] = 2
            gap_end_label[p1] = 2
        else:
            gap_start_label[p0] = 1
            gap_end_label[p1] = 1

    out["latitude"], out["longitude"] = lat, lon
    out["gap_start_label"] = gap_start_label
    out["gap_end_label"] = gap_end_label
    return out[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Real Public Benchmark Loaders (DTU Danish Waters & DTU Svalbard)
# ---------------------------------------------------------------------------

def load_dtu_danish(pkl_path: Path | str, info_path: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load DTU Danish Waters pickle dataset (raw or 600s interpolated).

    Returns:
      points_df: clean AIS DataFrame with unique track_id as mmsi, real_mmsi, vessel_class,
                 and is_service_vessel flag (AIS shiptypes 50-59, e.g. SAR / law enforcement).
      tracks_df: per-track metadata with track_id, real_mmsi, shiptype, is_service_vessel, is_abnormal.
    """
    with open(info_path, "rb") as f:
        info = pickle.load(f)

    indices = info["indicies"]
    labels = np.asarray(info["outlierLabels"], dtype=np.int8)
    frames = []
    meta_rows = []

    with open(pkl_path, "rb") as f:
        for tid, (off, lbl) in enumerate(zip(indices, labels)):
            f.seek(off)
            tr = pickle.load(f)
            shiptype = int(tr.get("shiptype", -1))
            is_service = 50 <= shiptype <= 59
            meta_rows.append({
                "track_id": tid,
                "real_mmsi": int(tr["mmsi"]),
                "shiptype": shiptype,
                "vessel_class": normalize_vessel_type(shiptype),
                "is_service_vessel": is_service,
                "is_abnormal": int(lbl > 0),
                "n_raw_points": len(tr["lat"]),
            })
            n = len(tr["lat"])
            frames.append(pd.DataFrame({
                "timestamp": pd.to_datetime(tr["timestamp"], unit="s", utc=True),
                "mmsi": np.full(n, tid, dtype=np.int64),  # track_id keeps distinct tracks separate
                "real_mmsi": np.full(n, int(tr["mmsi"]), dtype=np.int64),
                "latitude": tr["lat"],
                "longitude": tr["lon"],
                "speed": tr["speed"],     # verified m/s (median moved_ms / speed == 0.997)
                "course": tr["course"],
                "heading": np.full(n, 511.0, dtype=np.float64),  # DTU has no heading
                "shiptype": np.full(n, shiptype, dtype=np.int32),
            }))

    points_df = clean_points(pd.concat(frames, ignore_index=True), clip_speed=True)
    tracks_df = pd.DataFrame(meta_rows)
    return points_df, tracks_df


def load_dtu_svalbard(
    pkl_path: Path | str,
    ships_json_path: Path | str | None = None,
    max_normal_tracks: int | None = None,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load DTU Svalbard cable-breach dataset (SEAuAIS, DOI 10.11583/dtu.28553462).

    Handles the formatted_trajectories.pkl structure cleanly and attaches vessel types
    from df_ships.json when provided.
    """
    ship_type_map: dict[int, str] = {}
    if ships_json_path and Path(ships_json_path).exists():
        with open(ships_json_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ship_type_map[int(rec["mmsi"])] = str(rec.get("General Type", "unknown"))

    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)

    # Support dict of trajectory dicts (SEAuAIS format), list of dicts, or DataFrame
    if isinstance(raw, dict):
        records = list(raw.values())
    elif isinstance(raw, pd.DataFrame):
        records = raw.to_dict(orient="records")
    elif isinstance(raw, list):
        records = raw
    else:
        raise ValueError(f"Unsupported Svalbard pickle container: {type(raw)}")

    # Identify abnormal records (SEAuAIS labels MELKART-5 / YAGRY cable-breach trajectories)
    def _is_abn(rec) -> int:
        for key in ("anomaly_label", "anomaly", "abnormal", "label", "is_anomaly", "outlier", "is_abnormal"):
            if key in rec and rec[key] is not None:
                val = rec[key]
                if isinstance(val, (bool, np.bool_)):
                    return int(val)
                if isinstance(val, (int, float, np.integer, np.floating)):
                    return int(val > 0)
                if isinstance(val, str):
                    return int(val.lower() in ("1", "true", "abnormal", "anomaly", "yes"))
        return 0

    abn_indices = [i for i, r in enumerate(records) if _is_abn(r) > 0]
    norm_indices = [i for i, r in enumerate(records) if _is_abn(r) == 0]
    if max_normal_tracks is not None and len(norm_indices) > max_normal_tracks:
        rng = np.random.default_rng(seed)
        norm_indices = sorted(rng.choice(norm_indices, size=max_normal_tracks, replace=False).tolist())
    keep_indices = sorted(abn_indices + norm_indices)

    frames = []
    meta_rows = []
    for tid, idx in enumerate(keep_indices):
        rec = records[idx]
        mmsi = int(rec.get("mmsi", rec.get("MMSI", tid)))
        vtype = ship_type_map.get(mmsi, str(rec.get("shiptype", rec.get("ship_type", "unknown"))))
        abn = _is_abn(rec)

        lat = rec.get("lat", rec.get("latitude"))
        lon = rec.get("lon", rec.get("longitude"))
        spd = rec.get("speed", rec.get("sog", rec.get("SOG")))
        cog = rec.get("course", rec.get("cog", rec.get("COG")))
        ts = rec.get("timestamp", rec.get("timestamps", rec.get("time")))
        if lat is None or lon is None or ts is None:
            continue
        n = len(lat)
        if n < 2:
            continue

        # Detect timestamp unit (seconds vs ms vs ISO strings)
        ts_arr = np.asarray(ts)
        if np.issubdtype(ts_arr.dtype, np.number):
            unit = "ms" if np.nanmedian(ts_arr) > 1e12 else "s"
            ts_dt = pd.to_datetime(ts_arr, unit=unit, utc=True)
        else:
            ts_dt = pd.to_datetime(ts_arr, utc=True)

        spd_arr = np.asarray(spd, dtype=np.float64) if spd is not None else np.zeros(n, dtype=np.float64)
        # Convert knots -> m/s only if median implied/reported ratio matches knots (~0.514)
        meta_rows.append({
            "track_id": tid,
            "real_mmsi": mmsi,
            "vessel_class": normalize_vessel_type(vtype),
            "raw_type": vtype,
            "is_abnormal": abn,
            "n_raw_points": n,
        })
        frames.append(pd.DataFrame({
            "timestamp": ts_dt,
            "mmsi": np.full(n, tid, dtype=np.int64),
            "real_mmsi": np.full(n, mmsi, dtype=np.int64),
            "latitude": np.asarray(lat, dtype=np.float64),
            "longitude": np.asarray(lon, dtype=np.float64),
            "speed": spd_arr,
            "course": np.asarray(cog, dtype=np.float64) if cog is not None else np.zeros(n, dtype=np.float64),
            "heading": np.full(n, 511.0, dtype=np.float64),
            "vessel_type": np.full(n, vtype),
        }))

    if not frames:
        return pd.DataFrame(), pd.DataFrame(meta_rows)

    full = pd.concat(frames, ignore_index=True)
    # Auto-detect whether Svalbard speeds are in knots vs m/s
    sample_df = full.iloc[: min(len(full), 20_000)]
    lat_r = np.radians(sample_df["latitude"].to_numpy())
    lon_r = np.radians(sample_df["longitude"].to_numpy())
    t_s = (sample_df["timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy()
    same = (sample_df["mmsi"].to_numpy()[1:] == sample_df["mmsi"].to_numpy()[:-1]) & (np.diff(t_s) > 10) & (np.diff(t_s) <= 3600)
    if same.any():
        dn = np.diff(lat_r)[same] * EARTH_RADIUS_M
        de = np.diff(lon_r)[same] * np.cos(0.5 * (lat_r[:-1][same] + lat_r[1:][same])) * EARTH_RADIUS_M
        moved = np.hypot(dn, de) / np.diff(t_s)[same]
        rep = sample_df["speed"].to_numpy()[1:][same]
        # Auto-detect whether Svalbard speeds are in knots vs m/s (ignoring >=100 sentinel/aircraft speeds)
        ok = (rep > 2.0) & (rep < 50.0) & (moved > 1.0) & (moved < 30.0)
        if ok.sum() >= 20 and 0.40 <= float(np.median(moved[ok] / rep[ok])) <= 0.65:
            full["speed"] = full["speed"] * 0.514444

    return clean_points(full, clip_speed=True), pd.DataFrame(meta_rows)


# ---------------------------------------------------------------------------
# Operational Metrics (Recall@FAR, Vessel Bootstrap CI, Event Recall, TTD, FA/VD)
# ---------------------------------------------------------------------------

def recall_at_far(y_true: np.ndarray, scores: np.ndarray, far: float) -> dict:
    """Compute recall and threshold strictly at a fixed false-alarm rate on normal examples."""
    is_pos = np.asarray(y_true, dtype=bool)
    sc = np.asarray(scores, dtype=np.float64)
    neg_scores = sc[~is_pos]
    pos_scores = sc[is_pos]
    if len(neg_scores) == 0 or len(pos_scores) == 0:
        return {"threshold": None, "recall": None, "actual_far": None}
    thr = float(np.quantile(neg_scores, 1.0 - far))
    return {
        "threshold": thr,
        "recall": float((pos_scores >= thr).mean()),
        "actual_far": float((neg_scores >= thr).mean()),
    }


def vessel_bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    vessel_ids: np.ndarray,
    n_boot: int = 300,
    seed: int = SEED,
) -> dict:
    """95% bootstrap confidence interval for PR-AUC and ROC-AUC by resampling VESSELS, not windows."""
    is_pos = np.asarray(y_true, dtype=bool)
    sc = np.asarray(scores, dtype=np.float64)
    vids = np.asarray(vessel_ids)
    uniq = np.unique(vids)
    if len(uniq) < 5 or not is_pos.any() or not (~is_pos).any():
        return {"pr_auc_ci95": None, "roc_auc_ci95": None}

    by_vessel = [np.flatnonzero(vids == v) for v in uniq]
    rng = np.random.default_rng(seed)
    pr_vals, roc_vals = [], []
    for _ in range(n_boot):
        draw = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([by_vessel[d] for d in draw])
        yb = is_pos[idx]
        if not yb.any() or not (~yb).any():
            continue
        sb = sc[idx]
        pr_vals.append(float(average_precision_score(yb, sb)))
        roc_vals.append(float(roc_auc_score(yb, sb)))

    if len(pr_vals) < 10:
        return {"pr_auc_ci95": None, "roc_auc_ci95": None}
    return {
        "pr_auc_ci95": [float(np.percentile(pr_vals, 2.5)), float(np.percentile(pr_vals, 97.5))],
        "roc_auc_ci95": [float(np.percentile(roc_vals, 2.5)), float(np.percentile(roc_vals, 97.5))],
    }


def evaluate_binary_scores(
    y_true,
    scores,
    pattern_names: tuple[str, ...] | None = None,
    vessel_ids=None,
    timestamps=None,
    far_targets: tuple[float, ...] = (0.001, 0.005, 0.01, 0.05),
    n_boot: int = 200,
) -> dict:
    """Comprehensive operational evaluation report for any anomaly scorer."""
    y = np.asarray(y_true)
    is_pos = y > 0
    sc = np.asarray(scores, dtype=np.float64)
    both = bool(is_pos.any() and (~is_pos).any())

    report: dict = {
        "n_samples": int(len(y)),
        "n_positive": int(is_pos.sum()),
        "positive_rate": float(is_pos.mean()) if len(y) else 0.0,
        "pr_auc": float(average_precision_score(is_pos, sc)) if both else None,
        "roc_auc": float(roc_auc_score(is_pos, sc)) if both else None,
        "recall_at_far": {},
    }

    for far in far_targets:
        key = f"{far * 100:.1f}%"
        r = recall_at_far(is_pos, sc, far)
        if pattern_names and r["threshold"] is not None:
            r["recall_by_pattern"] = {
                p: float((sc[y == i + 1] >= r["threshold"]).mean())
                for i, p in enumerate(pattern_names)
                if (y == i + 1).any()
            }
        report["recall_at_far"][key] = r

    if vessel_ids is not None and both and n_boot > 0:
        report.update(vessel_bootstrap_ci(is_pos, sc, vessel_ids, n_boot=n_boot))

    # Event-level metrics (Event Recall, Median Time-to-Detect, False Alarms per Vessel-Day) at 0.5% FAR
    if vessel_ids is not None and timestamps is not None and both:
        r05 = report["recall_at_far"].get("0.5%")
        if r05 and r05["threshold"] is not None:
            report["events_at_0.5%_far"] = compute_event_metrics(
                vessel_ids, timestamps, y, sc, r05["threshold"]
            )

    return report


def compute_event_metrics(
    vessel_ids,
    timestamps,
    y_true,
    scores,
    threshold: float,
    merge_gap_s: float = 3600.0,
) -> dict:
    """Compute Event Recall, Median Time-to-Detect (min), and False Alarms per Vessel-Day."""
    vids = np.asarray(vessel_ids)
    y = np.asarray(y_true) > 0
    sc = np.asarray(scores, dtype=np.float64)
    ts_dt = pd.Series(pd.to_datetime(timestamps, utc=True))
    ts_s = (ts_dt - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)

    # Group ground-truth positive events
    gt_events = group_alert_events(vids, ts_s, np.ones(len(y)), y, merge_gap_s=merge_gap_s)
    pred_events = group_alert_events(vids, ts_s, sc, sc >= threshold, merge_gap_s=merge_gap_s)

    caught = 0
    ttds_min = []
    for g in gt_events:
        # Check if any predicted alert falls inside [g.start_ts, g.end_ts + 600s] on the same vessel
        hits = [
            p for p in pred_events
            if p.mmsi == g.mmsi and p.end_ts >= g.start_ts and p.start_ts <= g.end_ts + 600.0
        ]
        if hits:
            caught += 1
            first_hit = min(max(p.start_ts, g.start_ts) for p in hits)
            ttds_min.append(max(0.0, (first_hit - g.start_ts) / 60.0))

    # False alarm events: predicted events that overlap NO ground-truth event
    false_events = 0
    for p in pred_events:
        overlaps = any(
            g.mmsi == p.mmsi and p.end_ts >= g.start_ts and p.start_ts <= g.end_ts + 600.0
            for g in gt_events
        )
        if not overlaps:
            false_events += 1

    # Total observed normal vessel-days
    vessel_days = 0.0
    for v in np.unique(vids):
        vt = ts_s[vids == v]
        if len(vt) >= 2:
            vessel_days += max(0.0, float(vt.max() - vt.min())) / 86400.0

    return {
        "gt_events": len(gt_events),
        "pred_events": len(pred_events),
        "event_recall": float(caught / len(gt_events)) if gt_events else None,
        "median_ttd_min": float(np.median(ttds_min)) if ttds_min else None,
        "false_alarm_events": int(false_events),
        "vessel_days": round(vessel_days, 2),
        "false_alarms_per_vessel_day": float(false_events / vessel_days) if vessel_days > 0 else None,
    }
