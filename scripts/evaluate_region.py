"""Evaluate a detector on held-out vessels from a regional AIS CSV.

Uses the same vessel split (split_by_vessel) as scripts/finetune_autoencoder.py
so test vessels are completely unseen during fine-tuning and calibration. Reports:
  1. Clean normal traffic stats (reconstruction error quantiles and flag rates at
     both the Baltic threshold and a validation-calibrated regional threshold).
  2. Synthetic anomaly detection (PR-AUC, ROC-AUC, precision, recall, F1, and
     per-pattern recall) injected into the held-out test vessels, confirming that
     lower false alarms did not come at the expense of catching anomalies.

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
parser.add_argument("--eval-samples", type=int, default=200_000, help="maximum scored test windows")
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

from maritime_ad.data import (
    AMBIGUOUS,
    ANOMALY_PATTERNS,
    inject_anomalies,
    load_ais,
    make_windows,
    motion_features,
    scale_windows,
    split_by_vessel,
)
from maritime_ad.scoring import hybrid_score, physics_score, reconstruction_score

scaler = joblib.load(args.model_dir / config.SCALER_FILE)
autoencoder = tf.keras.models.load_model(args.model_dir / config.AUTOENCODER_FILE)
detector = json.loads((args.model_dir / config.DETECTOR_CONFIG_FILE).read_text())
train_cfg_path = args.model_dir / config.TRAINING_CONFIG_FILE
train_cfg = json.loads(train_cfg_path.read_text()) if train_cfg_path.exists() else {}
ft_meta = train_cfg.get("finetune") or {}
seed = args.seed if args.seed is not None else ft_meta.get("local_seed", config.SEED)

df = load_ais(args.csv)
if args.all_vessels:
    df_val, df_test = None, df
else:
    df_train, df_val, df_test = split_by_vessel(df, seed=seed)

if args.exclude_csv:
    ex_train, ex_val, _ = split_by_vessel(load_ais(args.exclude_csv), seed=seed)
    excluded = set(ex_train["mmsi"].unique()) | set(ex_val["mmsi"].unique())
    df_test = df_test[~df_test["mmsi"].isin(excluded)].reset_index(drop=True)
    if df_val is not None:
        df_val = df_val[~df_val["mmsi"].isin(excluded)].reset_index(drop=True)

# Guard against silent train/val leakage when CSV or seed drifted after fine-tuning
trained_mmsis = set(ft_meta.get("local_train_mmsis") or [])
val_mmsis = set(ft_meta.get("local_val_mmsis") or [])
if trained_mmsis:
    test_leak = set(df_test["mmsi"].unique()) & trained_mmsis
    if test_leak:
        sys.exit(
            f"Leakage detected: {len(test_leak)} test vessels were used to fine-tune {args.model_dir}. "
            "Check --seed, --exclude-csv, or whether the CSV changed after fine-tuning."
        )
    if df_val is not None:
        val_leak = set(df_val["mmsi"].unique()) & trained_mmsis
        if val_leak:
            sys.exit(
                f"Leakage detected: {len(val_leak)} validation vessels were used to fine-tune {args.model_dir}. "
                "Check --seed or whether the CSV changed after fine-tuning."
            )
if val_mmsis and not args.all_vessels and args.csv.name == ft_meta.get("local_csv"):
    test_val_leak = set(df_test["mmsi"].unique()) & val_mmsis
    if test_val_leak:
        sys.exit(
            f"Split mismatch: {len(test_val_leak)} test vessels were in fine-tune validation for {args.model_dir}. "
            "Check --seed or whether the CSV changed after fine-tuning."
        )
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
    sys.exit(
        f"Split seed or vessel counts for {args.csv.name} do not match training_config.json in {args.model_dir}; "
        "refusing to evaluate a drifted split."
    )

if len(df_test) == 0:
    sys.exit(f"No held-out test vessels left in {args.csv}")
X_clean, _ = make_windows(motion_features(df_test))
if len(X_clean) == 0:
    sys.exit(f"No held-out test windows in {args.csv}")

rec_t = detector["reconstruction_threshold"]
phys_t = detector["physics_threshold"]
hyb_t = detector["hybrid_threshold"]
target_far = detector["validation"]["false_alarm_rate"]

# Calibrate regional threshold strictly on held-out val vessels (when available)
reg_t = None
if df_val is not None and len(df_val) > 0:
    X_val, _ = make_windows(motion_features(df_val))
    if len(X_val) > 0:
        val_rec = reconstruction_score(autoencoder, scale_windows(X_val, scaler))
        val_hyb = hybrid_score(val_rec, physics_score(X_val), rec_t, phys_t)
        reg_t = float(np.quantile(val_hyb, 1 - target_far))

clean_rec = reconstruction_score(autoencoder, scale_windows(X_clean, scaler))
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

# Synthetic anomaly check on held-out test vessels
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

summary = {
    "csv": args.csv.name,
    "model_dir": str(args.model_dir),
    "normal": normal_stats,
    "synthetic_anomalies": synthetic,
}
print(json.dumps(summary, indent=2))
if args.out_json:
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2))
