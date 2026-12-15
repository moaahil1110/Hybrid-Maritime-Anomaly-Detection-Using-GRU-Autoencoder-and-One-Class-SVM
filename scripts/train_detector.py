"""Pick the anomaly score and its threshold, then evaluate it on unseen vessels.

Compares two scores from the autoencoder trained by train_autoencoder.py:
  reconstruction  how badly the autoencoder rebuilds a window's last point
  one_class_svm   a One-Class SVM fitted on encoder latent vectors of clean training windows
and keeps the one with the higher PR-AUC on the validation vessels. Its
threshold is the one with the best validation F1. A physics rule (reported
speed and course against the movement between positions) is scored alongside
as the baseline. The hybrid score, which app/api.py uses, is the larger of the
model score and the physics rule, each divided by its own threshold; its
threshold is also the one with the best validation F1.

Synthetic anomalies (data.ANOMALY_PATTERNS) are injected only into the
validation and test vessels. A window's label is its last point's label.

Input (from train_autoencoder.py, in MARITIME_MODEL_DIR):
  final_data_scaler.pkl, final_autoencoder_model.keras, gru_encoder.keras, training_config.json
Output:
  final_anomaly_detector.pkl and detector_config.json in MARITIME_MODEL_DIR
  detector_metrics.json and detector_evaluation.png in MARITIME_RESULTS_DIR

Usage:  python scripts/train_detector.py [--svm-train-samples N] [--eval-samples N]
The "# %%" markers let editors such as VS Code run each section as an interactive cell.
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

parser = argparse.ArgumentParser(description="Choose and evaluate the anomaly detector.")
parser.add_argument("--svm-train-samples", type=int, default=20_000,
                    help="a One-Class SVM scales roughly quadratically with training size")
parser.add_argument("--eval-samples", type=int, default=200_000, help="windows sampled from each of val and test")
parser.add_argument("--segments-per-1000", type=float, default=5,
                    help="injected anomalies per 1,000 points")
args = parser.parse_args([] if INTERACTIVE else None)

import joblib
import matplotlib
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.svm import OneClassSVM

from maritime_ad import config
from maritime_ad.data import (
    ANOMALY_PATTERNS,
    inject_anomalies,
    load_ais,
    make_windows,
    motion_features,
    sample_vessels,
    scale_windows,
    split_by_vessel,
)
from maritime_ad.scoring import physics_score, reconstruction_score

config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
NU = 0.05

training_config = json.loads((config.MODEL_DIR / config.TRAINING_CONFIG_FILE).read_text())

# %% Same vessel split as train_autoencoder.py (same sample and seed); anomalies only in val and test
df = sample_vessels(load_ais(config.DATA_CSV), training_config["sample_vessels"], seed=training_config["seed"])
df_train, df_val, df_test = split_by_vessel(df, seed=training_config["seed"])
del df

X_train, _ = make_windows(motion_features(df_train))
X_val, y_val = make_windows(motion_features(inject_anomalies(df_val, args.segments_per_1000, seed=config.SEED + 1)))
X_test, y_test = make_windows(motion_features(inject_anomalies(df_test, args.segments_per_1000, seed=config.SEED + 2)))

rng = np.random.default_rng(config.SEED)


def sample(X, y, n):
    keep = rng.choice(len(X), size=min(n, len(X)), replace=False)
    return X[keep], (None if y is None else y[keep])


X_train, _ = sample(X_train, None, args.svm_train_samples)
X_val, y_val = sample(X_val, y_val, args.eval_samples)
X_test, y_test = sample(X_test, y_test, args.eval_samples)
for name, y in [("val", y_val), ("test", y_test)]:
    print(f"{name}: {len(y)} windows, {(y > 0).mean():.1%} anomalous")

# %% Scores: reconstruction error, One-Class SVM on latent vectors, physics rule
scaler = joblib.load(config.MODEL_DIR / config.SCALER_FILE)
autoencoder = tf.keras.models.load_model(config.MODEL_DIR / config.AUTOENCODER_FILE)
encoder = tf.keras.models.load_model(config.MODEL_DIR / config.ENCODER_FILE)

S_train, S_val, S_test = (scale_windows(X, scaler) for X in (X_train, X_val, X_test))
svm = OneClassSVM(kernel="rbf", gamma="scale", nu=NU).fit(encoder.predict(S_train, batch_size=4096, verbose=0))


def all_scores(X, S):
    return {
        "reconstruction": reconstruction_score(autoencoder, S),
        "one_class_svm": -svm.decision_function(encoder.predict(S, batch_size=4096, verbose=0)),
        "physics_rule": physics_score(X),
    }


val_scores, test_scores = all_scores(X_val, S_val), all_scores(X_test, S_test)


# %% Choose the model score by validation PR-AUC and its threshold by validation F1
def best_f1_threshold(y_true, score):
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def report(y, score, threshold):
    flagged = score >= threshold
    is_anomaly = y > 0
    return {
        "pr_auc": float(average_precision_score(is_anomaly, score)),
        "threshold": threshold,
        "precision": float(precision_score(is_anomaly, flagged, zero_division=0)),
        "recall": float(recall_score(is_anomaly, flagged, zero_division=0)),
        "f1": float(f1_score(is_anomaly, flagged, zero_division=0)),
        "false_alarm_rate": float(flagged[~is_anomaly].mean()),
        "recall_by_pattern": {p: float(flagged[y == i + 1].mean()) for i, p in enumerate(ANOMALY_PATTERNS)
                              if (y == i + 1).any()},
    }


thresholds = {name: best_f1_threshold(y_val > 0, s) for name, s in val_scores.items()}
method = max(("reconstruction", "one_class_svm"),
             key=lambda m: average_precision_score(y_val > 0, val_scores[m]))


def add_hybrid(scores):
    scores["hybrid"] = np.maximum(scores[method] / thresholds[method],
                                  scores["physics_rule"] / thresholds["physics_rule"])


add_hybrid(val_scores)
add_hybrid(test_scores)
thresholds["hybrid"] = best_f1_threshold(y_val > 0, val_scores["hybrid"])
val = {name: report(y_val, s, thresholds[name]) for name, s in val_scores.items()}
print({m: round(v["pr_auc"], 4) for m, v in val.items()}, "-> model score:", method)

joblib.dump(svm, config.MODEL_DIR / config.DETECTOR_FILE)
detector_config = {"method": method, "threshold": thresholds[method],
                   "physics_threshold": thresholds["physics_rule"], "hybrid_threshold": thresholds["hybrid"],
                   "validation": val["hybrid"]}
(config.MODEL_DIR / config.DETECTOR_CONFIG_FILE).write_text(json.dumps(detector_config, indent=2))

# %% Final evaluation on the test vessels, which played no part in any choice above
results = {
    "chosen": method,
    "test": {name: report(y_test, s, thresholds[name]) for name, s in test_scores.items()},
    "validation": val,
    "test_windows": int(len(y_test)),
    "test_anomaly_share": float((y_test > 0).mean()),
}
print(json.dumps(results["test"], indent=2))
(config.RESULTS_DIR / "detector_metrics.json").write_text(json.dumps(results, indent=2))
print("Metrics saved to", config.RESULTS_DIR / "detector_metrics.json")

# %% Plots: test precision-recall curves, chosen score by label
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, s in test_scores.items():
    precision, recall, _ = precision_recall_curve(y_test > 0, s)
    axes[0].plot(recall, precision, label=f"{name} (PR-AUC {results['test'][name]['pr_auc']:.3f})")
axes[0].set(title="Test precision-recall", xlabel="Recall", ylabel="Precision")
axes[0].legend()

hybrid = test_scores["hybrid"]
bins = np.linspace(np.percentile(hybrid, 0.5), np.percentile(hybrid, 99.9), 80)
axes[1].hist(hybrid[y_test == 0], bins=bins, alpha=0.5, density=True, label="normal")
for i, p in enumerate(ANOMALY_PATTERNS):
    if (y_test == i + 1).any():
        axes[1].hist(hybrid[y_test == i + 1], bins=bins, alpha=0.5, density=True, label=p)
axes[1].axvline(thresholds["hybrid"], color="grey", linestyle="--", label="threshold")
axes[1].set(title=f"Test hybrid score ({method} + physics rule)", xlabel="score", ylabel="density")
axes[1].legend()

plt.tight_layout()
plt.savefig(config.RESULTS_DIR / "detector_evaluation.png", bbox_inches="tight")
if INTERACTIVE:
    plt.show()
plt.close()
print("Plot saved to", config.RESULTS_DIR / "detector_evaluation.png")
