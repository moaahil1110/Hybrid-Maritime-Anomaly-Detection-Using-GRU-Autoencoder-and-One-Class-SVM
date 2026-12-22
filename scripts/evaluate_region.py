"""Evaluate a detector on held-out vessels from a regional AIS CSV.

Uses the same vessel split (split_by_vessel) as scripts/finetune_autoencoder.py
so test vessels are completely unseen during fine-tuning and calibration. Reports:
  1. Clean normal traffic stats (v2 3-channel flag rates using glitch-filtered
     regional calibration + legacy hybrid stats for comparison).
  2. Separated v2 synthetic suites (Spoofing, Physics-valid Behavior, Dark Ship)
     AND legacy 3-pattern synthetic metrics on held-out test vessels.

Usage:  python scripts/evaluate_region.py data/indian_ocean.csv [--model-dir models/latest-model]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from maritime_ad import config

parser = argparse.ArgumentParser(description="Evaluate a detector on held-out regional traffic.")
parser.add_argument("csv", type=Path, help="regional AIS CSV in the training format")
parser.add_argument("--model-dir", type=Path, default=config.MODEL_DIR)
parser.add_argument("--seed", type=int, default=None,
                    help="split_by_vessel seed (default: training_config finetune.local_seed or config.SEED)")
parser.add_argument("--segments-per-1000", type=float, default=5.0,
                    help="injected synthetic anomalies per 1,000 points")
parser.add_argument("--eval-samples", type=int, default=150_000, help="maximum scored test windows")
parser.add_argument("--all-vessels", action="store_true",
                    help="score all vessels in CSV instead of taking the 20%% test split")
parser.add_argument("--exclude-csv", type=Path,
                    help="optional CSV whose train/val MMSIs (under --seed) should be excluded from val and test")
parser.add_argument("--out-json", type=Path, help="optional path to write JSON metrics")
args = parser.parse_args()

import joblib
import numpy as np
import tensorflow as tf
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from maritime_ad.benchmarks import (
    BEHAVIOR_PATTERNS,
    DARK_SHIP_PATTERNS,
    SPOOFING_PATTERNS,
    evaluate_binary_scores,
    inject_behavior_suite,
    inject_dark_ship_suite,
    inject_spoofing_suite,
)
from maritime_ad.context import MaritimeContext
from maritime_ad.data import (
    AMBIGUOUS,
    ANOMALY_PATTERNS,
    extract_gap_events,
    inject_anomalies,
    load_ais,
    make_windows,
    motion_features,
    scale_windows,
    split_by_vessel,
    thin_tracks,
)
from maritime_ad.scoring import (
    EmpiricalCalibrator,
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

scaler = joblib.load(args.model_dir / config.SCALER_FILE)
autoencoder = tf.keras.models.load_model(args.model_dir / config.AUTOENCODER_FILE)
detector = json.loads((args.model_dir / config.DETECTOR_CONFIG_FILE).read_text())
beh_path = args.model_dir / config.BEHAVIOR_MODEL_FILE
behavior_model = joblib.load(beh_path) if beh_path.exists() else None
train_cfg_path = args.model_dir / config.TRAINING_CONFIG_FILE
train_cfg = json.loads(train_cfg_path.read_text()) if train_cfg_path.exists() else {}
ft_meta = train_cfg.get("finetune") or {}
seed = args.seed if args.seed is not None else ft_meta.get("local_seed", config.SEED)
thin_step_s = float(train_cfg.get("thin_step_s", 0.0))
glitch_cap = float(detector.get("glitch_cap", 6.0))

df_raw = load_ais(args.csv)
if args.all_vessels:
    df_val_raw, df_test_raw = None, df_raw
else:
    df_train_raw, df_val_raw, df_test_raw = split_by_vessel(df_raw, seed=seed)

if args.exclude_csv:
    ex_df = load_ais(args.exclude_csv)
    ex_train, ex_val, _ = split_by_vessel(ex_df, seed=seed)
    excluded = set(ex_train["mmsi"].unique()) | set(ex_val["mmsi"].unique())
    df_test_raw = df_test_raw[~df_test_raw["mmsi"].isin(excluded)].reset_index(drop=True)
    if df_val_raw is not None:
        df_val_raw = df_val_raw[~df_val_raw["mmsi"].isin(excluded)].reset_index(drop=True)

df_train = thin_tracks(df_train_raw, thin_step_s) if (not args.all_vessels and thin_step_s > 0) else (None if args.all_vessels else df_train_raw)
df_val = thin_tracks(df_val_raw, thin_step_s) if (df_val_raw is not None and thin_step_s > 0) else df_val_raw
df_test = thin_tracks(df_test_raw, thin_step_s) if thin_step_s > 0 else df_test_raw

# Guard against silent train/val leakage
trained_mmsis = set(ft_meta.get("local_train_mmsis") or [])
val_mmsis = set(ft_meta.get("local_val_mmsis") or [])
if trained_mmsis:
    test_leak = set(df_test["mmsi"].unique()) & trained_mmsis
    if test_leak:
        sys.exit(f"Leakage detected: {len(test_leak)} test vessels were used to fine-tune {args.model_dir}.")
    if df_val is not None:
        val_leak = set(df_val["mmsi"].unique()) & trained_mmsis
        if val_leak:
            sys.exit(f"Leakage detected: {len(val_leak)} validation vessels were used to fine-tune {args.model_dir}.")
if val_mmsis and not args.all_vessels and args.csv.name == ft_meta.get("local_csv"):
    test_val_leak = set(df_test["mmsi"].unique()) & val_mmsis
    if test_val_leak:
        sys.exit(f"Split mismatch: {len(test_val_leak)} test vessels were in fine-tune validation for {args.model_dir}.")
elif (
    not trained_mmsis
    and not args.all_vessels
    and ft_meta
    and args.csv.name == ft_meta.get("local_csv")
    and (
        (ft_meta.get("local_seed") is not None and seed != ft_meta["local_seed"])
        or df_train["mmsi"].nunique() != ft_meta.get("local_train_vessels")
        or df_val["mmsi"].nunique() != ft_meta.get("local_val_vessels")
        or df_test["mmsi"].nunique() != ft_meta.get("local_test_vessels")
    )
):
    sys.exit(f"Split seed or vessel counts for {args.csv.name} do not match training_config.json in {args.model_dir}.")

if len(df_test) == 0:
    sys.exit(f"No held-out test vessels left in {args.csv}")
te_feats = motion_features(df_test)
X_clean, _, te_end = make_windows(te_feats, return_end_indices=True)
if len(X_clean) == 0:
    sys.exit(f"No held-out test windows in {args.csv}")

rec_t = detector["reconstruction_threshold"]
phys_t = detector["physics_threshold"]
hyb_t = detector["hybrid_threshold"]
target_far = detector.get("total_far", detector["validation"]["false_alarm_rate"])

# Fit regional calibrators strictly on glitch-filtered validation vessels (when available)
reg_t = None
reg_context = None
cal_spoof = EmpiricalCalibrator.from_dict(detector["calibrators"]["spoofing"]) if "calibrators" in detector else None
cal_ae = EmpiricalCalibrator.from_dict(detector["calibrators"]["behavior_ae"]) if "calibrators" in detector else None
cal_mh = (
    EmpiricalCalibrator.from_dict(detector["calibrators"]["behavior_mh"])
    if "calibrators" in detector and detector["calibrators"].get("behavior_mh")
    else None
)
cal_turn = EmpiricalCalibrator.from_dict(detector["calibrators"]["behavior_turn"]) if cal_mh is not None else None
cal_beh = EmpiricalCalibrator.from_dict(detector["calibrators"]["behavior"]) if "calibrators" in detector else None
cal_dark = EmpiricalCalibrator.from_dict(detector["calibrators"]["dark_ship"]) if "calibrators" in detector else None

if df_val is not None and len(df_val) > 0:
    va_feats = motion_features(df_val)
    X_val, _, va_end = make_windows(va_feats, return_end_indices=True)
    if len(X_val) > 0:
        reg_context = MaritimeContext.fit(df_val)
        va_clean_w = (max_spoofing_in_windows(va_feats, va_end) < glitch_cap) if glitch_cap > 0 else np.ones(len(X_val), dtype=bool)
        if va_clean_w.sum() < 20:
            va_clean_w = np.ones(len(X_val), dtype=bool)
        va_clean_s = spoofing_clean_step_mask(va_feats, glitch_cap)
        if va_clean_s.sum() < 20:
            va_clean_s = np.ones(len(va_feats), dtype=bool)

        S_val = scale_windows(X_val, scaler)
        val_rec = reconstruction_score(autoencoder, S_val)
        val_hyb = hybrid_score(val_rec, physics_score(X_val), rec_t, phys_t)
        reg_t = float(np.quantile(val_hyb[va_clean_w], 1.0 - target_far))

        cal_spoof = EmpiricalCalibrator.fit(spoofing_step_scores(va_feats)[va_clean_s])
        va_ae_all = all_step_reconstruction_score(autoencoder, S_val)
        cal_ae = EmpiricalCalibrator.fit(va_ae_all[va_clean_w])
        if behavior_model is not None:
            va_mh = behavior_model.score(multi_hour_behavior_features(va_feats, context=reg_context)[va_end])
            cal_mh = EmpiricalCalibrator.fit(va_mh[va_clean_w])
            va_turn = turn_energy_baseline(X_val)
            cal_turn = EmpiricalCalibrator.fit(va_turn[va_clean_w])
            cal_beh = EmpiricalCalibrator.fit(combine_behavior_rarities(
                cal_ae.rarity(va_ae_all[va_clean_w]), cal_mh.rarity(va_mh[va_clean_w]), cal_turn.rarity(va_turn[va_clean_w])
            ))
        else:
            cal_beh = EmpiricalCalibrator.fit(cal_ae.rarity(va_ae_all[va_clean_w]))
        va_gaps = extract_gap_events(df_val, context=reg_context)
        if len(va_gaps) >= 500 or cal_dark is None:
            va_gap_sc = dark_ship_score(va_gaps)
            if len(va_gap_sc) < 50:
                va_gap_sc = np.concatenate([va_gap_sc, np.zeros(max(50, len(X_val) // 10), dtype=np.float32)])
            cal_dark = EmpiricalCalibrator.fit(va_gap_sc)

S_clean = scale_windows(X_clean, scaler)
clean_rec = reconstruction_score(autoencoder, S_clean)
clean_phys = physics_score(X_clean)
clean_hyb = hybrid_score(clean_rec, clean_phys, rec_t, phys_t)

normal_stats = {
    "vessels": int(df_test["mmsi"].nunique()),
    "windows": int(len(X_clean)),
    "reconstruction_median": float(np.median(clean_rec)),
    "reconstruction_p95": float(np.percentile(clean_rec, 95)),
    "reconstruction_p99": float(np.percentile(clean_rec, 99)),
    "reconstruction_flag_rate": float((clean_rec >= rec_t).mean()),
    "physics_flag_rate": float((clean_phys >= phys_t).mean()),
    "hybrid_baltic_threshold": float(hyb_t),
    "hybrid_baltic_flag_rate": float((clean_hyb >= hyb_t).mean()),
}
if reg_t is not None:
    normal_stats["regional_threshold_from_val"] = reg_t
    normal_stats["hybrid_regional_flag_rate"] = float((clean_hyb >= reg_t).mean())

if cal_spoof is not None and cal_beh is not None:
    ch_thr = channel_rarity_thresholds(total_far=target_far)
    te_spoof_rar = cal_spoof.rarity(spoofing_step_scores(te_feats)[te_end])
    te_ae_all = all_step_reconstruction_score(autoencoder, S_clean)
    if behavior_model is not None and cal_mh is not None:
        te_mh = behavior_model.score(multi_hour_behavior_features(te_feats, context=reg_context)[te_end])
        te_beh_rar = cal_beh.rarity(combine_behavior_rarities(
            cal_ae.rarity(te_ae_all), cal_mh.rarity(te_mh), cal_turn.rarity(turn_energy_baseline(X_clean))
        ))
    else:
        te_beh_rar = cal_beh.rarity(cal_ae.rarity(te_ae_all))
    normal_stats["v2_spoofing_flag_rate"] = float((te_spoof_rar >= ch_thr["spoofing"]).mean())
    normal_stats["v2_behavior_flag_rate"] = float((te_beh_rar >= ch_thr["behavior"]).mean())

# Legacy synthetic anomaly check (kept for backwards compatibility)
X_inj, y_inj = make_windows(motion_features(inject_anomalies(df_test, args.segments_per_1000, seed=seed + 2)))
keep = y_inj != AMBIGUOUS
X_inj, y_inj = X_inj[keep], y_inj[keep]
rng = np.random.default_rng(seed)
if len(X_inj) > args.eval_samples:
    idx = rng.choice(len(X_inj), size=args.eval_samples, replace=False)
    X_inj, y_inj = X_inj[idx], y_inj[idx]


def score_report(y, score, threshold):
    is_anom = y > 0
    flagged = score >= threshold
    both_classes = is_anom.any() and (~is_anom).any()
    return {
        "pr_auc": float(average_precision_score(is_anom, score)) if both_classes else None,
        "roc_auc": float(roc_auc_score(is_anom, score)) if both_classes else None,
        "threshold": float(threshold),
        "precision": float(precision_score(is_anom, flagged, zero_division=0)),
        "recall": float(recall_score(is_anom, flagged, zero_division=0)),
        "f1": float(f1_score(is_anom, flagged, zero_division=0)),
        "false_alarm_rate": float(flagged[~is_anom].mean()) if (~is_anom).any() else None,
        "recall_by_pattern": {
            p: float(flagged[y == i + 1].mean())
            for i, p in enumerate(ANOMALY_PATTERNS) if (y == i + 1).any()
        },
    }


if len(X_inj) == 0:
    synthetic = {"windows": 0, "anomaly_share": 0.0}
else:
    inj_rec = reconstruction_score(autoencoder, scale_windows(X_inj, scaler))
    inj_phys = physics_score(X_inj)
    inj_hyb = hybrid_score(inj_rec, inj_phys, rec_t, phys_t)
    synthetic = {
        "windows": int(len(y_inj)),
        "anomaly_share": float((y_inj > 0).mean()),
        "reconstruction": score_report(y_inj, inj_rec, rec_t),
        "physics_rule": score_report(y_inj, inj_phys, phys_t),
        "hybrid_baltic": score_report(y_inj, inj_hyb, hyb_t),
    }
    if reg_t is not None:
        synthetic["hybrid_regional"] = score_report(y_inj, inj_hyb, reg_t)

# V2 separated suites on held-out test vessels (injected BEFORE thinning)
v2_suites = {}
if cal_spoof is not None and cal_beh is not None:
    s1_raw = inject_spoofing_suite(df_test_raw, args.segments_per_1000, seed=seed + 10)
    s1_feats = motion_features(thin_tracks(s1_raw, thin_step_s) if thin_step_s > 0 else s1_raw)
    X1, y1, e1 = make_windows(s1_feats, return_end_indices=True)
    k1 = y1 != AMBIGUOUS
    if k1.any():
        v2_suites["suite1_spoofing"] = evaluate_binary_scores(
            y1[k1], cal_spoof.rarity(spoofing_step_scores(s1_feats)[e1[k1]]), SPOOFING_PATTERNS, n_boot=0
        )

    s2_raw = inject_behavior_suite(df_test_raw, max(2.0, args.segments_per_1000 * 0.6), seed=seed + 20)
    s2_feats = motion_features(thin_tracks(s2_raw, thin_step_s) if thin_step_s > 0 else s2_raw)
    X2, y2, e2 = make_windows(s2_feats, return_end_indices=True)
    k2 = y2 != AMBIGUOUS
    if k2.any():
        ae2 = all_step_reconstruction_score(autoencoder, scale_windows(X2[k2], scaler))
        if behavior_model is not None and cal_mh is not None:
            mh2 = behavior_model.score(multi_hour_behavior_features(s2_feats, context=reg_context)[e2[k2]])
            b2 = cal_beh.rarity(combine_behavior_rarities(
                cal_ae.rarity(ae2), cal_mh.rarity(mh2), cal_turn.rarity(turn_energy_baseline(X2[k2]))
            ))
        else:
            b2 = cal_beh.rarity(cal_ae.rarity(ae2))
        v2_suites["suite2_behavior"] = evaluate_binary_scores(y2[k2], b2, BEHAVIOR_PATTERNS, n_boot=0)

    s3_raw = inject_dark_ship_suite(df_test_raw, gaps_per_vessel=0.6, seed=seed + 30)
    s3_gaps = extract_gap_events(thin_tracks(s3_raw, thin_step_s) if thin_step_s > 0 else s3_raw, context=reg_context)
    if len(s3_gaps) > 0 and cal_dark is not None:
        v2_suites["suite3_dark_ship"] = evaluate_binary_scores(
            s3_gaps["label"].to_numpy(), cal_dark.rarity(dark_ship_score(s3_gaps)), DARK_SHIP_PATTERNS, n_boot=0
        )

summary = {
    "csv": args.csv.name,
    "model_dir": str(args.model_dir),
    "normal": normal_stats,
    "synthetic_anomalies": synthetic,
    "v2_suites": v2_suites,
}
print(json.dumps(summary, indent=2))
if args.out_json:
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2))
