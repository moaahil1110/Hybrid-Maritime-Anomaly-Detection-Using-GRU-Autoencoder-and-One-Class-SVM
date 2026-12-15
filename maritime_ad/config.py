"""Settings shared by the training scripts and the API.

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
FEATURES = [
    "log_dt",       # log(1 + seconds since the previous point)
    "speed",        # reported speed over ground, m/s
    "d_speed",      # change in reported speed, m/s
    "moved_speed",  # distance between the two positions divided by the time, m/s
    "speed_gap",    # reported speed minus moved_speed, m/s
    "turn_sin", "turn_cos",    # change in course since the previous point
    "drift_sin", "drift_cos",  # heading minus course
    "track_sin", "track_cos",  # direction actually moved minus reported course
]

KNOTS_TO_MS = 0.514444    # live AIS reports speed in knots; the model uses m/s
TRACK_GAP_S = 3600        # a longer silence starts a new track segment
LIVE_MIN_STEP_S = 300     # live points closer than this are skipped (training points are 5-12 min apart)
MAX_SPEED_MS = 30.0       # cap for reported and moved speed (about 58 knots)

# Artifact file names (app/api.py reads all of them)
AUTOENCODER_FILE = "final_autoencoder_model.keras"
ENCODER_FILE = "gru_encoder.keras"
SCALER_FILE = "final_data_scaler.pkl"
DETECTOR_FILE = "final_anomaly_detector.pkl"
# Which score the API uses (reconstruction error or One-Class SVM) and its threshold
DETECTOR_CONFIG_FILE = "detector_config.json"
# Written by scripts/train_autoencoder.py; scripts/train_detector.py reuses its vessel sample
TRAINING_CONFIG_FILE = "training_config.json"
