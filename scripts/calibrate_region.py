"""Calibrate regional 3-channel rarity tables and unsupervised spatial context from local AIS traffic.

Fixes the v1 regional calibration bug (where ~1.2% raw AIS glitches pushed a single
coupled quantile threshold to 3.3-3.8 and collapsed course-spoof recall to 0%):
  1. Filters hard physics glitches (>= glitch_cap m/s) BEFORE fitting clean regional
     EmpiricalCalibrator tables for Spoofing, Behavior (AE + multi-hour + turn energy), and Dark Ship.
  2. Calibrates each channel independently with equal 1/3 share of the target FAR budget.
  3. Fits a regional MaritimeContext (local ports/anchorages and shipping corridors) and
     saves it to context_<region>.pkl inside MARITIME_MODEL_DIR.

Usage:  python scripts/calibrate_region.py NAME CSV [--flag-rate 0.006] [--split val]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

parser = argparse.ArgumentParser(description="Calibrate regional 3-channel thresholds and context from local traffic.")
parser.add_argument("name", help="region name, the value of MARITIME_REGION")
parser.add_argument("csv", type=Path, help="local AIS points in the training CSV format")
parser.add_argument("--flag-rate", type=float,
                    help="total target false-alarm rate split equally across the 3 channels (default: detector total_far)")
parser.add_argument("--split", choices=("all", "val"), default="all",
                    help="use 'val' when CSV was also used for fine-tuning, to calibrate on held-out validation vessels")
parser.add_argument("--seed", type=int,
                    help="split_by_vessel seed when --split val (default: training_config finetune.local_seed or config.SEED)")
parser.add_argument("--glitch-cap", type=float, default=None,
                    help="filter calibration windows with max trapezoidal+hard error >= cap m/s (default: detector glitch_cap)")
args = parser.parse_args()

import joblib
import numpy as np
import tensorflow as tf

from maritime_ad import config
from maritime_ad.context import MaritimeContext
from maritime_ad.data import (
    extract_gap_events,
    load_ais,
    make_windows,
    motion_features,
    scale_windows,
    split_by_vessel,
    thin_tracks,
)
from maritime_ad.scoring import (
    EmpiricalCalibrator,
    active_dark_ship_scores_from_gaps,
    all_step_reconstruction_score,
    channel_rarity_thresholds,
    combine_behavior_rarities,
    dark_ship_score,
    hybrid_score,
    max_spoofing_in_windows,
    multi_hour_behavior_features,
    physics_score,
    reconstruction_score,
    spoofing_clean_step_mask,
    spoofing_step_scores,
    turn_energy_baseline,
)

config_path = config.MODEL_DIR / config.DETECTOR_CONFIG_FILE
detector = json.loads(config_path.read_text())
train_cfg_path = config.MODEL_DIR / config.TRAINING_CONFIG_FILE
train_cfg = json.loads(train_cfg_path.read_text()) if train_cfg_path.exists() else {}
ft_meta = train_cfg.get("finetune") or {}
seed = args.seed if args.seed is not None else ft_meta.get("local_seed", config.SEED)
thin_step_s = float(train_cfg.get("thin_step_s", 0.0))
glitch_cap = args.glitch_cap if args.glitch_cap is not None else float(detector.get("glitch_cap", 6.0))

points = load_ais(args.csv)
if thin_step_s > 0:
    points = thin_tracks(points, thin_step_s)

if args.split == "val":
    tr_points, points, te_points = split_by_vessel(points, seed=seed)
    if (
        not ft_meta.get("local_train_mmsis")
        and ft_meta
        and args.csv.name == ft_meta.get("local_csv")
        and (
            (ft_meta.get("local_seed") is not None and seed != ft_meta["local_seed"])
            or tr_points["mmsi"].nunique() != ft_meta.get("local_train_vessels")
            or points["mmsi"].nunique() != ft_meta.get("local_val_vessels")
            or te_points["mmsi"].nunique() != ft_meta.get("local_test_vessels")
        )
    ):
        sys.exit(
            f"Split seed or vessel counts for {args.csv.name} do not match training_config.json; "
            "refusing to calibrate on a drifted split."
        )

trained_mmsis = set(ft_meta.get("local_train_mmsis") or [])
if trained_mmsis:
    overlap = set(points["mmsi"].unique()) & trained_mmsis
    if overlap:
        if args.split == "val":
            sys.exit(
                f"Leakage detected: {len(overlap)} validation vessels were used to fine-tune {config.MODEL_DIR}. "
                "Check --seed, whether you passed a different CSV, or whether the CSV changed after fine-tuning."
            )
        points = points[~points["mmsi"].isin(trained_mmsis)].reset_index(drop=True)
        print(f"Excluded {len(overlap)} vessels that were used for fine-tuning.", flush=True)
if len(points) == 0:
    sys.exit(f"No non-training vessels remain in {args.csv}; record more traffic first")

feats = motion_features(points)
windows, _, end_idx = make_windows(feats, return_end_indices=True)
if len(windows) < 100:
    sys.exit(f"Only {len(windows)} windows in {args.csv}; record more traffic first")

autoencoder = tf.keras.models.load_model(config.MODEL_DIR / config.AUTOENCODER_FILE)
scaler = joblib.load(config.MODEL_DIR / config.SCALER_FILE)

# Fit regional spatial context (ports/anchorages + corridors) on local calibration traffic
reg_context = MaritimeContext.fit(points)
reg_context_file = f"context_{args.name}.pkl"
joblib.dump(reg_context, config.MODEL_DIR / reg_context_file)

# Clean glitch filter (excluding 5-step rolling-mean bleed-over) before computing regional rarity tables
win_max_err = max_spoofing_in_windows(feats, end_idx)
clean_steps = spoofing_clean_step_mask(feats, glitch_cap)
clean_wins = (win_max_err < glitch_cap) if glitch_cap > 0 else np.ones(len(windows), dtype=bool)
if clean_steps.sum() < 50:
    clean_steps = np.ones(len(feats), dtype=bool)
if clean_wins.sum() < 50:
    clean_wins = np.ones(len(windows), dtype=bool)

dropped_wins = int((~clean_wins).sum())
spoof_step = spoofing_step_scores(feats)
cal_spoofing = EmpiricalCalibrator.fit(spoof_step[clean_steps])

scaled = scale_windows(windows, scaler)
ae_all = all_step_reconstruction_score(autoencoder, scaled)
cal_ae = EmpiricalCalibrator.fit(ae_all[clean_wins])

beh_model_path = config.MODEL_DIR / config.BEHAVIOR_MODEL_FILE
if beh_model_path.exists():
    beh_model = joblib.load(beh_model_path)
    mh_raw = beh_model.score(multi_hour_behavior_features(feats, context=reg_context)[end_idx])
    cal_mh = EmpiricalCalibrator.fit(mh_raw[clean_wins])
    turn = turn_energy_baseline(windows)
    cal_turn = EmpiricalCalibrator.fit(turn[clean_wins])
    beh_comb = combine_behavior_rarities(
        cal_ae.rarity(ae_all[clean_wins]), cal_mh.rarity(mh_raw[clean_wins]), cal_turn.rarity(turn[clean_wins])
    )
else:
    cal_mh = cal_turn = None
    beh_comb = cal_ae.rarity(ae_all[clean_wins])
cal_behavior = EmpiricalCalibrator.fit(beh_comb)

MIN_REGIONAL_GAPS = 500
gaps = extract_gap_events(points, context=reg_context)
n_regional_gaps = int(len(gaps))
base_cals = detector.get("calibrators") or {}
if n_regional_gaps >= MIN_REGIONAL_GAPS or not base_cals.get("dark_ship"):
    gap_scores = dark_ship_score(gaps)
    active_gap_scores = active_dark_ship_scores_from_gaps(gaps)
    if len(gap_scores) < 100:
        pad = np.zeros(max(100, len(windows) // 10), dtype=np.float32)
        gap_scores = np.concatenate([gap_scores, pad])
        active_gap_scores = np.concatenate([active_gap_scores, pad])
    cal_dark_ship_dict = EmpiricalCalibrator.fit(gap_scores).to_dict()
    cal_dark_active_dict = EmpiricalCalibrator.fit(active_gap_scores).to_dict()
    dark_ship_fallback = None
else:
    # Regions with < 500 gaps cannot reach rarity >= 2.70 without extreme tail extrapolation;
    # fall back to the well-sampled base (Baltic) dark-ship calibrators.
    cal_dark_ship_dict = base_cals["dark_ship"]
    cal_dark_active_dict = base_cals.get("dark_ship_active") or base_cals["dark_ship"]
    dark_ship_fallback = "base"

flag_rate = args.flag_rate or detector.get("total_far", detector["validation"]["false_alarm_rate"])
ch_thresholds = channel_rarity_thresholds(total_far=flag_rate)

# Legacy hybrid threshold kept for backwards compatibility (also computed on glitch-filtered windows!)
legacy_scores = hybrid_score(
    reconstruction_score(autoencoder, scaled),
    physics_score(windows),
    detector["reconstruction_threshold"],
    detector["physics_threshold"],
)
legacy_threshold = float(np.quantile(legacy_scores[clean_wins], 1.0 - flag_rate))
baltic_rate = float(np.mean(legacy_scores >= detector["hybrid_threshold"]))

reg_entry = {
    "hybrid_threshold": legacy_threshold,
    "flag_rate": float(flag_rate),
    "source": args.csv.name,
    "vessels": int(points["mmsi"].nunique()),
    "windows": int(len(windows)),
    "regional_gap_count": n_regional_gaps,
    "dark_ship_fallback": dark_ship_fallback,
    "dropped_glitches_for_cal": dropped_wins,
    "glitch_cap": float(glitch_cap),
    "baltic_threshold_flag_rate": baltic_rate,
    "context_file": reg_context_file,
    "channel_rarity_thresholds": ch_thresholds,
    "calibrators": {
        "spoofing": cal_spoofing.to_dict(),
        "behavior_ae": cal_ae.to_dict(),
        "behavior_mh": cal_mh.to_dict() if cal_mh is not None else None,
        "behavior_turn": cal_turn.to_dict() if cal_turn is not None else None,
        "behavior": cal_behavior.to_dict(),
        "dark_ship": cal_dark_ship_dict,
        "dark_ship_active": cal_dark_active_dict,
    },
}
detector.setdefault("regions", {})[args.name] = reg_entry
config_path.write_text(json.dumps(detector, indent=2))
print(f"{args.name}: {len(windows)} windows ({dropped_wins} glitches excluded from calibration) "
      f"from {points['mmsi'].nunique()} vessels. "
      f"3-channel FAR={flag_rate:.2%} (thresholds: "
      + ", ".join(f"{k}={v:.2f}" for k, v in ch_thresholds.items()) + ").")
