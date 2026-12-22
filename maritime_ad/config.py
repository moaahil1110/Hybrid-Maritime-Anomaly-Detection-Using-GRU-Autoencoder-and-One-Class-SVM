"""Settings shared by the training scripts, benchmark suite, and live API.

Paths default to folders inside the repository and can be overridden with
environment variables, so nothing depends on one machine's directory layout.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Baltic Sea AIS training data (see README "Dataset")
DATA_CSV = Path(os.environ.get("MARITIME_DATA_CSV", REPO_ROOT / "data" / "training_set.csv"))
# Trained artifacts; app/api.py loads from the same folder
MODEL_DIR = Path(os.environ.get("MARITIME_MODEL_DIR", REPO_ROOT / "models" / "latest-model"))
# Plots and metrics written by the training scripts
RESULTS_DIR = Path(os.environ.get("MARITIME_RESULTS_DIR", REPO_ROOT / "results"))

SEQ_LEN = 10
SEED = 42

# Raw AIS columns every track needs; speed is in m/s (the training CSV's unit)
RAW_COLUMNS = ["latitude", "longitude", "speed", "course", "heading"]

# Motion features computed from each point and the one before it (see data.motion_features).
# None of them depend on where the vessel is or which way it points, so they carry over to other seas.
# log_dt, has_heading, and is_moving are conditioning inputs only (excluded from ML reconstruction score).
FEATURES = [
    "log_dt",        # log(1 + seconds since previous point) — conditioning input only
    "speed",         # reported speed over ground, m/s (clipped to MAX_SPEED_MS)
    "d_speed",       # rate-normalized change in reported speed (m/s per 10 min)
    "moved_speed",   # chord speed between consecutive positions, m/s (clipped to MAX_SPEED_MS)
    "turn_sin", "turn_cos",    # change in course (gated to 0,1 when moored/stationary)
    "drift_sin", "drift_cos",  # heading minus course (gated to 0,1 when stationary or no heading)
    "track_sin", "track_cos",  # moved bearing minus midpoint course (gated to 0,1 when stationary/small move)
    "has_heading",   # 1.0 if real heading present, 0.0 if missing/511 — conditioning input only
    "is_moving",     # 1.0 if speed >= MOVING_SPEED_MS, else 0.0 — conditioning input only
]

# Only continuous unbounded/kinematic columns are mean/std standardized;
# sin/cos angles stay in [-1, 1] and binary flags stay in [0, 1].
CONTINUOUS_FEATURES = ("log_dt", "speed", "d_speed", "moved_speed")

# Features included in the autoencoder reconstruction anomaly score (excludes timing/flag nuisance inputs).
SCORE_FEATURES = (
    "speed",
    "d_speed",
    "moved_speed",
    "turn_sin", "turn_cos",
    "drift_sin", "drift_cos",
    "track_sin", "track_cos",
)
SCORE_FEATURE_INDICES = tuple(FEATURES.index(f) for f in SCORE_FEATURES)
CONTINUOUS_FEATURE_INDICES = tuple(FEATURES.index(f) for f in CONTINUOUS_FEATURES)

KNOTS_TO_MS = 0.514444      # live AIS reports speed in knots; the model uses m/s
TRACK_GAP_S = 3600          # a longer silence starts a new track segment & triggers dark-ship gap scoring
LIVE_MIN_STEP_S = 600       # live window spacing (10 min; matches training thinning)
MAX_SPEED_MS = 30.0         # cap for ML speed inputs (~58 knots); uncapped values checked by hard physics
MOVING_SPEED_MS = 0.5       # below ~1 knot a ship is stationary/moored (angles are GPS noise)
UNDERWAY_GAP_SPEED_MS = 2.0 # minimum speed before silence to flag a dark-ship gap (~4 knots)

# Three independent anomaly channels with equal false-alarm budget by default
CHANNEL_NAMES = ("spoofing", "behavior", "dark_ship")
DEFAULT_CHANNEL_BUDGETS = {
    "spoofing": 1.0 / 3.0,
    "behavior": 1.0 / 3.0,
    "dark_ship": 1.0 / 3.0,
}
DEFAULT_TOTAL_FAR = 0.006   # 0.6% total window FAR -> 0.2% per channel by default

# Artifact file names (app/api.py reads all of them)
AUTOENCODER_FILE = "final_autoencoder_model.keras"
ENCODER_FILE = "gru_encoder.keras"
SCALER_FILE = "final_data_scaler.pkl"
BEHAVIOR_MODEL_FILE = "behavior_model.pkl"
CONTEXT_MODEL_FILE = "context_model.pkl"
# Thresholds & empirical rarity tables the API uses, set by scripts/train_detector.py
DETECTOR_CONFIG_FILE = "detector_config.json"
# Written by scripts/train_autoencoder.py; scripts/train_detector.py reuses its vessel sample
TRAINING_CONFIG_FILE = "training_config.json"
