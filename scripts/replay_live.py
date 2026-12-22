"""Chronological shadow-replay and live-vs-offline parity verification script.

Replays a recorded CSV (or raw Open Waters JSONL log) through the exact same
3-channel logic as app/api.py, groups alerts into discrete events, computes
operational metrics (False Alarms per Vessel-Day, channel breakdown, underway
vs moored flag rates), and dumps the Top-K highest-scoring alerts for manual
Precision@K human audit.

Usage:  python scripts/replay_live.py data/indian_ocean.csv [--model-dir models/latest-model] [--region indian-ocean]
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from maritime_ad import config
from maritime_ad.data import (
    clean_points,
    extract_gap_events,
    load_ais,
    make_windows,
    motion_features,
    scale_windows,
    thin_tracks,
)
from maritime_ad.events import group_alert_events
from maritime_ad.scoring import (
    EmpiricalCalibrator,
    all_step_reconstruction_score,
    channel_rarity_thresholds,
    combine_behavior_rarities,
    dark_ship_score,
    multi_hour_behavior_features,
    spoofing_step_scores,
    turn_energy_baseline,
)


def _load_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    static_types = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            if ev.get("type") != "event":
                continue
            mmsi = ev.get("mmsi")
            rep = ev.get("message") or {}
            if ev.get("msg_type") in ("ShipStaticData", "StaticDataReport") and mmsi:
                vt = rep.get("Type") or rep.get("ShipType")
                if vt is not None:
                    static_types[mmsi] = vt
                continue
            if ev.get("msg_type") not in ("PositionReport", "StandardClassBPositionReport"):
                continue
            sog, cog = rep.get("Sog"), rep.get("Cog")
            if sog is None or cog is None or sog >= 102.3 or cog >= 360:
                continue
            heading_val = rep.get("TrueHeading", 511)
            nav_val = rep.get("NavigationalStatus", -1)
            raw_t = str(ev["time"]).replace("Z", "+00:00")
            dt = datetime.fromisoformat(raw_t)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            ts_iso = dt.astimezone(timezone.utc).isoformat()
            rows.append({
                "timestamp": ts_iso,
                "mmsi": mmsi,
                "latitude": float(ev["lat"]),
                "longitude": float(ev["lon"]),
                "speed": float(sog) * config.KNOTS_TO_MS,
                "course": float(cog),
                "heading": float(511 if heading_val is None else heading_val),
                "nav_status": int(-1 if nav_val is None else nav_val),
                "vessel_type": static_types.get(mmsi),
            })
    return clean_points(pd.DataFrame(rows), clip_speed=True) if rows else pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description="Shadow-replay AIS traffic and inspect top alerts.")
    parser.add_argument("input", type=Path, help="AIS CSV or recorded raw Open Waters JSONL file")
    parser.add_argument("--model-dir", type=Path, default=config.MODEL_DIR)
    parser.add_argument("--region", type=str, default=None, help="optional calibrated region name")
    parser.add_argument("--bbox", type=str, default=None, help="optional minLat,minLon,maxLat,maxLon for edge suppression")
    parser.add_argument("--top-k", type=int, default=30, help="number of top alerts to save for human audit")
    parser.add_argument("--out-json", type=Path, default=config.RESULTS_DIR / "live_replay.json")
    args = parser.parse_args()

    bbox = tuple(float(v) for v in args.bbox.split(",")) if args.bbox else None
    df = _load_jsonl(args.input) if args.input.suffix == ".jsonl" else load_ais(args.input, clip_speed=True)
    if len(df) == 0:
        sys.exit(f"No valid AIS points in {args.input}")

    scaler = joblib.load(args.model_dir / config.SCALER_FILE)
    autoencoder = tf.keras.models.load_model(args.model_dir / config.AUTOENCODER_FILE)
    detector = json.loads((args.model_dir / config.DETECTOR_CONFIG_FILE).read_text())
    beh_path = args.model_dir / config.BEHAVIOR_MODEL_FILE
    behavior_model = joblib.load(beh_path) if beh_path.exists() else None

    reg_cfg = detector.get("regions", {}).get(args.region) if args.region else None
    context_model = None
    if reg_cfg and reg_cfg.get("context_file") and (args.model_dir / reg_cfg["context_file"]).exists():
        context_model = joblib.load(args.model_dir / reg_cfg["context_file"])
    elif (args.model_dir / config.CONTEXT_MODEL_FILE).exists():
        context_model = joblib.load(args.model_dir / config.CONTEXT_MODEL_FILE)

    cal_src = (reg_cfg.get("calibrators") if reg_cfg else None) or detector["calibrators"]
    ch_thr = (reg_cfg.get("channel_rarity_thresholds") if reg_cfg else None) or detector.get("channel_rarity_thresholds") or channel_rarity_thresholds()

    cal_spoof = EmpiricalCalibrator.from_dict(cal_src["spoofing"])
    cal_ae = EmpiricalCalibrator.from_dict(cal_src["behavior_ae"])
    cal_mh = EmpiricalCalibrator.from_dict(cal_src["behavior_mh"]) if cal_src.get("behavior_mh") else None
    cal_turn = EmpiricalCalibrator.from_dict(cal_src["behavior_turn"]) if cal_mh is not None else None
    cal_beh = EmpiricalCalibrator.from_dict(cal_src["behavior"])
    cal_dark = EmpiricalCalibrator.from_dict(cal_src["dark_ship"])

    # Compute total vessel-days
    ts_all = (df["timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds()
    vessel_days = float(
        df.assign(_t=ts_all).groupby("mmsi")["_t"].agg(lambda s: max(0.0, float(s.max() - s.min())) / 86400.0).sum()
    )

    # Channel 1 & 2 on live-thinned 10-min points
    df_th = thin_tracks(df, config.LIVE_MIN_STEP_S)
    feats = motion_features(df_th)
    X, _, end_idx = make_windows(feats, return_end_indices=True)

    spoof_raw = spoofing_step_scores(feats)[end_idx] if len(X) else np.empty(0)
    spoof_rar = cal_spoof.rarity(spoof_raw) if len(X) else np.empty(0)
    spoof_flag = spoof_rar >= ch_thr["spoofing"]

    if len(X):
        S = scale_windows(X, scaler)
        ae_all = all_step_reconstruction_score(autoencoder, S)
        ae_rar = cal_ae.rarity(ae_all)
        if behavior_model is not None and cal_mh is not None:
            mh_raw = behavior_model.score(multi_hour_behavior_features(feats, context=context_model)[end_idx])
            beh_comb = combine_behavior_rarities(
                ae_rar, cal_mh.rarity(mh_raw), cal_turn.rarity(turn_energy_baseline(X))
            )
        else:
            mh_raw = np.zeros(len(X))
            beh_comb = ae_rar
        beh_rar = cal_beh.rarity(beh_comb)
        beh_flag = beh_rar >= ch_thr["behavior"]
    else:
        beh_rar = np.empty(0)
        beh_flag = np.empty(0, dtype=bool)

    # Channel 3: dark-ship gaps
    gaps = extract_gap_events(df, context=context_model, bbox=bbox)
    dark_raw = dark_ship_score(gaps) if len(gaps) else np.empty(0)
    dark_rar = cal_dark.rarity(dark_raw) if len(gaps) else np.empty(0)
    dark_flag = (dark_raw > 0) & (dark_rar >= ch_thr["dark_ship"])

    # Combine alerts & group into events
    win_mmsis = feats["mmsi"].to_numpy()[end_idx] if len(X) else np.empty(0)
    win_ts = feats["timestamp"].to_numpy()[end_idx] if len(X) else np.empty(0)
    win_scores = np.maximum(
        spoof_rar / max(ch_thr["spoofing"], 1e-6),
        beh_rar / max(ch_thr["behavior"], 1e-6),
    ) if len(X) else np.empty(0)
    win_flagged = spoof_flag | beh_flag
    win_channels = [
        (["spoofing"] if s else []) + (["behavior"] if b else [])
        for s, b in zip(spoof_flag, beh_flag)
    ]

    all_mmsis = np.concatenate([win_mmsis, gaps["mmsi"].to_numpy()]) if len(gaps) else win_mmsis
    all_ts = np.concatenate([win_ts, gaps["end_time"].to_numpy()]) if len(gaps) else win_ts
    all_scores = np.concatenate([win_scores, dark_rar / max(ch_thr["dark_ship"], 1e-6)]) if len(gaps) else win_scores
    all_flagged = np.concatenate([win_flagged, dark_flag]) if len(gaps) else win_flagged
    all_channels = win_channels + ([["dark_ship"] if f else [] for f in dark_flag] if len(gaps) else [])

    events = group_alert_events(all_mmsis, all_ts, all_scores, all_flagged, channels=all_channels)
    events_sorted = sorted(events, key=lambda e: e.peak_score, reverse=True)

    is_moving = feats["is_moving"].to_numpy()[end_idx] > 0.5 if len(X) else np.empty(0, dtype=bool)
    summary = {
        "input": str(args.input),
        "region": args.region or "base",
        "vessels": int(df["mmsi"].nunique()),
        "raw_points": int(len(df)),
        "scored_windows": int(len(X)),
        "gap_events_checked": int(len(gaps)),
        "vessel_days": round(vessel_days, 2),
        "window_flag_rates": {
            "spoofing": float(spoof_flag.mean()) if len(X) else 0.0,
            "behavior": float(beh_flag.mean()) if len(X) else 0.0,
            "any_window": float(win_flagged.mean()) if len(X) else 0.0,
            "underway": float(win_flagged[is_moving].mean()) if is_moving.any() else 0.0,
            "moored_or_slow": float(win_flagged[~is_moving].mean()) if (~is_moving).any() else 0.0,
        },
        "dark_ship_flagged_gaps": int(dark_flag.sum()),
        "total_alert_events": len(events),
        "false_alarms_or_alerts_per_vessel_day": round(len(events) / vessel_days, 4) if vessel_days > 0 else None,
        "top_events": [e.to_dict() for e in events_sorted[: args.top_k]],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "top_events"}, indent=2))
    print(f"Saved {len(summary['top_events'])} top events for audit to {args.out_json}")


if __name__ == "__main__":
    main()
