"""Fit the 3-channel anomaly detector (Spoofing, Behavior, Dark Ship) and evaluate on unseen test vessels.

Upgrades over v1:
  - Replaces coupled max(rec/rec_t, phys/phys_t) with 3 independent, probability-calibrated
    channels sharing an equal false-alarm budget (1/3 each by default):
      1. Spoofing: trapezoidal dead-reckoning residual + uncapped hard-physics + sustained drift
      2. Behavior: all-step GRU autoencoder MSE (on kinematic targets only) + directed
         pure-NumPy multi-hour behavioral scorer (1h/3h/6h turn energy, tortuosity, speed drops) + 10-step turn energy
      3. Dark Ship: underway AIS-off silence (>1 h) + dead-reckoning reappearance offset
  - Fits unsupervised MaritimeContext (learned port/anchorage hubs & shipping corridors) on
    clean training tracks so mid-sea stops and dark gaps are distinguished from normal docking.
  - Calibrates empirical rarity tables (-log10(p)) on glitch-filtered validation data so
    real AIS glitches never push thresholds into the sky.
  - Evaluates all 3 separated synthetic suites (Spoofing, Physics-valid Behavior, Dark Ships)
    plus legacy scores and optional One-Class SVM benchmark on unseen test vessels.

Input (from train_autoencoder.py, in MARITIME_MODEL_DIR):
  final_data_scaler.pkl, final_autoencoder_model.keras, gru_encoder.keras, training_config.json
Output:
  behavior_model.pkl, context_model.pkl, detector_config.json in MARITIME_MODEL_DIR
  detector_metrics.json and detector_evaluation.png in MARITIME_RESULTS_DIR

Usage:  python scripts/train_detector.py [--total-far 0.006] [--svm-train-samples N]
"""

# %% Setup
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if not (ROOT / "maritime_ad").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

INTERACTIVE = "ipykernel" in sys.modules

parser = argparse.ArgumentParser(description="Fit and evaluate the 3-channel maritime anomaly detector.")
parser.add_argument("--svm-train-samples", type=int, default=20_000,
                    help="samples for the legacy One-Class SVM benchmark (0 skips SVM)")
parser.add_argument("--eval-samples", type=int, default=150_000, help="max windows sampled per synthetic suite")
parser.add_argument("--segments-per-1000", type=float, default=5.0, help="injected anomalies per 1,000 points")
parser.add_argument("--total-far", type=float, default=0.006,
                    help="total operational false-alarm budget split equally across the 3 channels (default: 0.006)")
parser.add_argument("--glitch-cap", type=float, default=6.0,
                    help="filter validation windows with trapezoidal+hard error >= cap m/s before calibration")
args = parser.parse_args([] if INTERACTIVE else None)

import joblib
import matplotlib
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.svm import OneClassSVM

from maritime_ad import config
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
    sample_vessels,
    scale_windows,
    split_by_vessel,
    thin_tracks,
)
from maritime_ad.scoring import (
    EmpiricalCalibrator,
    MultiHourBehaviorModel,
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

config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
NU = 0.05

training_config = json.loads((config.MODEL_DIR / config.TRAINING_CONFIG_FILE).read_text())
SEED = int(training_config["seed"])
THIN_STEP_S = float(training_config.get("thin_step_s", 0.0))

# %% Load the exact same vessel split as train_autoencoder.py (base + any pooled extra CSVs)
def _load_split(csv_path, sample_frac):
    df = sample_vessels(load_ais(csv_path), sample_frac, seed=SEED)
    return split_by_vessel(df, seed=SEED)


tr_parts, va_parts, te_parts = [], [], []
b_tr, b_va, b_te = _load_split(config.DATA_CSV, training_config["sample_vessels"])
tr_parts.append(b_tr)
va_parts.append(b_va)
te_parts.append(b_te)

for extra in training_config.get("extra_csvs", []):
    ep = Path(extra)
    if ep.exists():
        e_tr, e_va, e_te = _load_split(ep, 1.0)
        tr_parts.append(e_tr)
        va_parts.append(e_va)
        te_parts.append(e_te)

df_train_raw = pd.concat(tr_parts, ignore_index=True)
df_val_raw = pd.concat(va_parts, ignore_index=True)
df_test_raw = pd.concat(te_parts, ignore_index=True)
del tr_parts, va_parts, te_parts, b_tr, b_va, b_te

df_train = thin_tracks(df_train_raw, THIN_STEP_S) if THIN_STEP_S > 0 else df_train_raw
df_val = thin_tracks(df_val_raw, THIN_STEP_S) if THIN_STEP_S > 0 else df_val_raw
df_test = thin_tracks(df_test_raw, THIN_STEP_S) if THIN_STEP_S > 0 else df_test_raw
del df_train_raw, df_val_raw  # the full Baltic data only just fits in 16 GB, so drop what is no longer needed

# %% Fit unsupervised spatial context (ports/anchorages & corridors) + multi-hour behavior model on training tracks
context_model = MaritimeContext.fit(df_train)
joblib.dump(context_model, config.MODEL_DIR / config.CONTEXT_MODEL_FILE)
print(f"Context model: {len(context_model.hub_coords_rad)} stationary hubs, "
      f"{len(context_model.corridor_coords_rad)} corridor cells")

tr_feats = motion_features(df_train)
# Keep only window end positions: the full window array is ~2.6 GB and only the SVM benchmark needs a few of them
tr_end_clean = make_windows(tr_feats, return_end_indices=True)[2]
if args.glitch_cap > 0 and len(tr_end_clean) > 0:
    tr_end_clean = tr_end_clean[max_spoofing_in_windows(tr_feats, tr_end_clean) < args.glitch_cap]

mh_tr_all = multi_hour_behavior_features(tr_feats, context=context_model)
behavior_model = MultiHourBehaviorModel(seed=SEED).fit(mh_tr_all[tr_end_clean], seed=SEED)
joblib.dump(behavior_model, config.MODEL_DIR / config.BEHAVIOR_MODEL_FILE)
print("Multi-hour behavior model saved to", config.MODEL_DIR / config.BEHAVIOR_MODEL_FILE)
tr_points = tr_feats[config.FEATURES].to_numpy(dtype=np.float32)
del tr_feats, mh_tr_all

# %% Load trained autoencoder, encoder, and FeatureScaler
scaler = joblib.load(config.MODEL_DIR / config.SCALER_FILE)
autoencoder = tf.keras.models.load_model(config.MODEL_DIR / config.AUTOENCODER_FILE)
encoder = tf.keras.models.load_model(config.MODEL_DIR / config.ENCODER_FILE)

# %% Calibrate 3 independent channels on CLEAN, glitch-filtered validation tracks
va_feats = motion_features(df_val)
X_val_clean, _, va_end = make_windows(va_feats, return_end_indices=True)
S_val_clean = scale_windows(X_val_clean, scaler)

va_spoof_step = spoofing_step_scores(va_feats)
va_spoof_win = va_spoof_step[va_end]
va_win_max_err = max_spoofing_in_windows(va_feats, va_end)
clean_va_mask = (va_win_max_err < args.glitch_cap) if args.glitch_cap > 0 else np.ones(len(va_end), dtype=bool)
if clean_va_mask.sum() < 50:
    clean_va_mask = np.ones(len(va_end), dtype=bool)

va_ae_all = all_step_reconstruction_score(autoencoder, S_val_clean)
va_mh_feats = multi_hour_behavior_features(va_feats, context=context_model)
va_mh_raw = behavior_model.score(va_mh_feats[va_end])

# Channel 1 calibrator (exclude any step whose trailing 5-step window had a glitch >= glitch_cap)
step_clean_mask = spoofing_clean_step_mask(va_feats, args.glitch_cap)
if step_clean_mask.sum() < 50:
    step_clean_mask = np.ones(len(va_feats), dtype=bool)
cal_spoofing = EmpiricalCalibrator.fit(va_spoof_step[step_clean_mask])

# Channel 2 calibrators (short-window AE + directed multi-hour + turn energy -> combined behavior rarity)
cal_ae = EmpiricalCalibrator.fit(va_ae_all[clean_va_mask])
cal_mh = EmpiricalCalibrator.fit(va_mh_raw[clean_va_mask])
va_turn = turn_energy_baseline(X_val_clean)
cal_turn = EmpiricalCalibrator.fit(va_turn[clean_va_mask])
va_beh_combined = combine_behavior_rarities(
    cal_ae.rarity(va_ae_all[clean_va_mask]),
    cal_mh.rarity(va_mh_raw[clean_va_mask]),
    cal_turn.rarity(va_turn[clean_va_mask]),
)
cal_behavior = EmpiricalCalibrator.fit(va_beh_combined)

# Channel 3 calibrators: separate calibrators for reappearance gaps and active live silences
va_gaps = extract_gap_events(df_val, context=context_model)
tr_gaps = extract_gap_events(df_train, context=context_model)
all_cal_gaps = pd.concat([va_gaps, tr_gaps], ignore_index=True) if len(va_gaps) < 200 else va_gaps
gap_ref_scores = dark_ship_score(all_cal_gaps)
active_gap_ref_scores = active_dark_ship_scores_from_gaps(all_cal_gaps)
if len(gap_ref_scores) < 100:
    pad = np.zeros(max(100, len(va_end) // 10), dtype=np.float32)
    gap_ref_scores = np.concatenate([gap_ref_scores, pad])
    active_gap_ref_scores = np.concatenate([active_gap_ref_scores, pad])
cal_dark_ship = EmpiricalCalibrator.fit(gap_ref_scores)
cal_dark_active = EmpiricalCalibrator.fit(active_gap_ref_scores)

channel_thresholds = channel_rarity_thresholds(total_far=args.total_far)
print("Channel rarity thresholds (-log10 p, equal 1/3 FAR budget):",
      {k: round(v, 3) for k, v in channel_thresholds.items()})

# %% Legacy v1 validation thresholds & OCSVM benchmark (kept for apples-to-apples comparison)
rng = np.random.default_rng(SEED)


def _subsample(arrs, n):
    m = len(arrs[0])
    if m <= n:
        return arrs
    keep = rng.choice(m, size=n, replace=False)
    return tuple(a[keep] for a in arrs)


# Inject legacy 3-pattern anomalies for backwards-compatible detector_metrics.json fields
df_val_leg = inject_anomalies(df_val, args.segments_per_1000, seed=SEED + 1)
df_test_leg = inject_anomalies(df_test, args.segments_per_1000, seed=SEED + 2)
X_val_leg, y_val_leg = make_windows(motion_features(df_val_leg))
X_test_leg, y_test_leg = make_windows(motion_features(df_test_leg))
X_val_leg, y_val_leg = _subsample((X_val_leg[y_val_leg != AMBIGUOUS], y_val_leg[y_val_leg != AMBIGUOUS]), args.eval_samples)
X_test_leg, y_test_leg = _subsample((X_test_leg[y_test_leg != AMBIGUOUS], y_test_leg[y_test_leg != AMBIGUOUS]), args.eval_samples)

S_val_leg = scale_windows(X_val_leg, scaler)
S_test_leg = scale_windows(X_test_leg, scaler)

svm = None
if args.svm_train_samples > 0 and len(tr_end_clean) > 0:
    (svm_end,) = _subsample((tr_end_clean,), args.svm_train_samples)
    X_svm_tr = tr_points[svm_end[:, None] + np.arange(-config.SEQ_LEN + 1, 1)]
    S_svm_tr = scale_windows(X_svm_tr, scaler)
    svm = OneClassSVM(kernel="rbf", gamma="scale", nu=NU).fit(encoder.predict(S_svm_tr, batch_size=4096, verbose=0))


def _legacy_scores(X, S):
    out = {
        "reconstruction": reconstruction_score(autoencoder, S),
        "physics_rule": physics_score(X),
    }
    if svm is not None:
        out["one_class_svm"] = -svm.decision_function(encoder.predict(S, batch_size=4096, verbose=0))
    return out


def _best_f1_threshold(y_true, score):
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def _legacy_report(y, score, threshold):
    flagged = score >= threshold
    is_anomaly = y > 0
    return {
        "pr_auc": float(average_precision_score(is_anomaly, score)),
        "threshold": float(threshold),
        "precision": float(precision_score(is_anomaly, flagged, zero_division=0)),
        "recall": float(recall_score(is_anomaly, flagged, zero_division=0)),
        "f1": float(f1_score(is_anomaly, flagged, zero_division=0)),
        "false_alarm_rate": float(flagged[~is_anomaly].mean()),
        "recall_by_pattern": {
            p: float(flagged[y == i + 1].mean())
            for i, p in enumerate(ANOMALY_PATTERNS) if (y == i + 1).any()
        },
    }


val_leg_scores = _legacy_scores(X_val_leg, S_val_leg)
test_leg_scores = _legacy_scores(X_test_leg, S_test_leg)
leg_thresholds = {name: _best_f1_threshold(y_val_leg > 0, s) for name, s in val_leg_scores.items()}
val_leg_scores["hybrid"] = hybrid_score(
    val_leg_scores["reconstruction"], val_leg_scores["physics_rule"],
    leg_thresholds["reconstruction"], leg_thresholds["physics_rule"],
)
test_leg_scores["hybrid"] = hybrid_score(
    test_leg_scores["reconstruction"], test_leg_scores["physics_rule"],
    leg_thresholds["reconstruction"], leg_thresholds["physics_rule"],
)
leg_thresholds["hybrid"] = _best_f1_threshold(y_val_leg > 0, val_leg_scores["hybrid"])
val_leg_rep = {name: _legacy_report(y_val_leg, s, leg_thresholds[name]) for name, s in val_leg_scores.items()}

# %% Write detector_config.json (v2 3-channel calibrators + backwards-compatible legacy fields)
detector_config = {
    "version": 2,
    "total_far": float(args.total_far),
    "channel_budgets": config.DEFAULT_CHANNEL_BUDGETS,
    "channel_rarity_thresholds": channel_thresholds,
    "glitch_cap": float(args.glitch_cap),
    "calibrators": {
        "spoofing": cal_spoofing.to_dict(),
        "behavior_ae": cal_ae.to_dict(),
        "behavior_mh": cal_mh.to_dict(),
        "behavior_turn": cal_turn.to_dict(),
        "behavior": cal_behavior.to_dict(),
        "dark_ship": cal_dark_ship.to_dict(),
        "dark_ship_active": cal_dark_active.to_dict(),
    },
    # Legacy fields kept so existing tools and /health stay compatible
    "reconstruction_threshold": leg_thresholds["reconstruction"],
    "physics_threshold": leg_thresholds["physics_rule"],
    "hybrid_threshold": leg_thresholds["hybrid"],
    "validation": val_leg_rep["hybrid"],
}
(config.MODEL_DIR / config.DETECTOR_CONFIG_FILE).write_text(json.dumps(detector_config, indent=2))
print("Detector config saved to", config.MODEL_DIR / config.DETECTOR_CONFIG_FILE)

# %% Evaluate all 3 separated synthetic suites on UNSEEN test vessels (injected BEFORE thinning)
def _sample_whole_vessels(df_raw, max_windows_budget, seed_offset):
    """Subsample whole vessels so event metrics (FA/vessel-day, TTD) stay exact without missing windows."""
    vessels = df_raw["mmsi"].unique()
    # Estimate ~1 window per row; keep whole vessels whose total rows fit the budget
    if len(df_raw) <= max_windows_budget or len(vessels) <= 10:
        return df_raw
    vrng = np.random.default_rng(SEED + seed_offset)
    order = vrng.permutation(vessels)
    counts = df_raw.groupby("mmsi").size()
    chosen, total = [], 0
    for v in order:
        c = int(counts[v])
        if chosen and total + c > max_windows_budget * 1.15:
            break
        chosen.append(v)
        total += c
    return df_raw[df_raw["mmsi"].isin(chosen)].reset_index(drop=True)


def _eval_spoofing_suite():
    sub_raw = _sample_whole_vessels(df_test_raw, args.eval_samples, seed_offset=100)
    inj = inject_spoofing_suite(sub_raw, segments_per_1000=args.segments_per_1000, seed=SEED + 10)
    if THIN_STEP_S > 0:
        inj = thin_tracks(inj, THIN_STEP_S)
    feats = motion_features(inj)
    X, y, end_idx = make_windows(feats, return_end_indices=True)
    keep = y != AMBIGUOUS
    X, y, end_idx = X[keep], y[keep], end_idx[keep]
    vids = feats["mmsi"].to_numpy()[end_idx]
    ts = feats["timestamp"].to_numpy()[end_idx]
    spoof_raw = spoofing_step_scores(feats)[end_idx]
    spoof_rar = cal_spoofing.rarity(spoof_raw)
    phys_leg = physics_score(X)
    return {
        "spoofing_v2": evaluate_binary_scores(y, spoof_rar, SPOOFING_PATTERNS, vids, ts, n_boot=50),
        "physics_legacy": evaluate_binary_scores(y, phys_leg, SPOOFING_PATTERNS, vids, ts, n_boot=50),
    }


def _eval_behavior_suite():
    sub_raw = _sample_whole_vessels(df_test_raw, args.eval_samples, seed_offset=200)
    inj = inject_behavior_suite(sub_raw, segments_per_1000=max(2.0, args.segments_per_1000 * 0.6), seed=SEED + 20)
    if THIN_STEP_S > 0:
        inj = thin_tracks(inj, THIN_STEP_S)
    feats = motion_features(inj)
    X, y, end_idx = make_windows(feats, return_end_indices=True)
    keep = y != AMBIGUOUS
    X, y, end_idx = X[keep], y[keep], end_idx[keep]
    vids = feats["mmsi"].to_numpy()[end_idx]
    ts = feats["timestamp"].to_numpy()[end_idx]
    S = scale_windows(X, scaler)
    ae_all = all_step_reconstruction_score(autoencoder, S)
    mh_all = behavior_model.score(multi_hour_behavior_features(feats, context=context_model)[end_idx])
    turn_base = turn_energy_baseline(X)
    beh_comb = combine_behavior_rarities(cal_ae.rarity(ae_all), cal_mh.rarity(mh_all), cal_turn.rarity(turn_base))
    beh_rar = cal_behavior.rarity(beh_comb)
    phys_leg = physics_score(X)
    return {
        "behavior_v2": evaluate_binary_scores(y, beh_rar, BEHAVIOR_PATTERNS, vids, ts, n_boot=50),
        "ae_all_step": evaluate_binary_scores(y, ae_all, BEHAVIOR_PATTERNS, vids, ts, n_boot=50),
        "multi_hour_directed": evaluate_binary_scores(y, mh_all, BEHAVIOR_PATTERNS, vids, ts, n_boot=50),
        "turn_energy_baseline": evaluate_binary_scores(y, turn_base, BEHAVIOR_PATTERNS, vids, ts, n_boot=50),
        "physics_legacy": evaluate_binary_scores(y, phys_leg, BEHAVIOR_PATTERNS, vids, ts, n_boot=50),
    }


def _eval_dark_ship_suite():
    # Inject dark-ship gaps BEFORE thinning so Suite 3 matches Suite 1 & Suite 2
    inj = inject_dark_ship_suite(df_test_raw, gaps_per_vessel=0.6, seed=SEED + 30)
    if THIN_STEP_S > 0:
        inj = thin_tracks(inj, THIN_STEP_S)
    gaps = extract_gap_events(inj, context=context_model)
    if len(gaps) == 0:
        return {"n_gaps": 0}
    sc = dark_ship_score(gaps)
    rar = cal_dark_ship.rarity(sc)
    y = gaps["label"].to_numpy()
    return {
        "dark_ship_v2": evaluate_binary_scores(
            y, rar, DARK_SHIP_PATTERNS, gaps["mmsi"].to_numpy(), gaps["end_time"].to_numpy(), n_boot=50
        )
    }


suite_results = {
    "suite1_spoofing": _eval_spoofing_suite(),
    "suite2_behavior_physics_valid": _eval_behavior_suite(),
    "suite3_dark_ship": _eval_dark_ship_suite(),
}

results = {
    "test": {name: _legacy_report(y_test_leg, s, leg_thresholds[name]) for name, s in test_leg_scores.items()},
    "validation": val_leg_rep,
    "test_windows": int(len(y_test_leg)),
    "test_anomaly_share": float((y_test_leg > 0).mean()),
    "v2_suites": suite_results,
}
print("V2 Suite 1 (Spoofing) PR-AUC:",
      round(suite_results["suite1_spoofing"]["spoofing_v2"]["pr_auc"] or 0.0, 4),
      "vs legacy physics:", round(suite_results["suite1_spoofing"]["physics_legacy"]["pr_auc"] or 0.0, 4))
print("V2 Suite 2 (Physics-Valid Behavior) PR-AUC:",
      round(suite_results["suite2_behavior_physics_valid"]["behavior_v2"]["pr_auc"] or 0.0, 4),
      "vs legacy physics:", round(suite_results["suite2_behavior_physics_valid"]["physics_legacy"]["pr_auc"] or 0.0, 4))
if "dark_ship_v2" in suite_results["suite3_dark_ship"]:
    print("V2 Suite 3 (Dark Ship) PR-AUC:",
          round(suite_results["suite3_dark_ship"]["dark_ship_v2"]["pr_auc"] or 0.0, 4))

(config.RESULTS_DIR / "detector_metrics.json").write_text(json.dumps(results, indent=2))
print("Metrics saved to", config.RESULTS_DIR / "detector_metrics.json")

# %% Plots: precision-recall curves for legacy comparison + v2 suites
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, s in test_leg_scores.items():
    precision, recall, _ = precision_recall_curve(y_test_leg > 0, s)
    axes[0].plot(recall, precision, label=f"{name} (PR-AUC {results['test'][name]['pr_auc']:.3f})")
axes[0].set(title="Legacy 3-pattern test PR curve", xlabel="Recall", ylabel="Precision")
axes[0].legend()

# Bar chart comparing v2 channels vs legacy physics across the 3 separated suites
suite_labels = ["Spoofing\n(Suite 1)", "Behavior\n(Suite 2)", "Dark Ship\n(Suite 3)"]
v2_prs = [
    suite_results["suite1_spoofing"]["spoofing_v2"]["pr_auc"] or 0.0,
    suite_results["suite2_behavior_physics_valid"]["behavior_v2"]["pr_auc"] or 0.0,
    suite_results["suite3_dark_ship"].get("dark_ship_v2", {}).get("pr_auc") or 0.0,
]
leg_prs = [
    suite_results["suite1_spoofing"]["physics_legacy"]["pr_auc"] or 0.0,
    suite_results["suite2_behavior_physics_valid"]["physics_legacy"]["pr_auc"] or 0.0,
    0.0,
]
x = np.arange(len(suite_labels))
axes[1].bar(x - 0.18, leg_prs, 0.35, label="Legacy physics rule")
axes[1].bar(x + 0.18, v2_prs, 0.35, label="v2 3-channel detector")
axes[1].set_xticks(x)
axes[1].set_xticklabels(suite_labels)
axes[1].set_ylim(0, 1.05)
axes[1].set_ylabel("PR-AUC")
axes[1].set_title("Separated v2 suites (unseen test vessels)")
axes[1].legend()

plt.tight_layout()
plt.savefig(config.RESULTS_DIR / "detector_evaluation.png", bbox_inches="tight")
if INTERACTIVE:
    plt.show()
plt.close()
print("Plot saved to", config.RESULTS_DIR / "detector_evaluation.png")
