"""Set the hybrid threshold for one sea area from recorded local traffic.

The Baltic threshold flags too much elsewhere: 5.7% of live windows off south
India, and 14.8% of normal tracks in the DTU Danish set. This script scores
every window of local traffic and puts the threshold where the target share of
windows is flagged, assuming nearly all local traffic is normal. The model and
the two score thresholds stay as trained; only the hybrid threshold changes.

Input:  an AIS CSV in the training format (timestamp, mmsi, lat, lon, speed in
        m/s, course, heading), such as the output of scripts/fetch_openwaters.py
Output: detector_config.json gains regions.<name>; start app/api.py with
        MARITIME_REGION=<name> to use it

Usage:  python scripts/calibrate_region.py NAME CSV [--flag-rate 0.005]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

parser = argparse.ArgumentParser(description="Set a regional hybrid threshold from local traffic.")
parser.add_argument("name", help="region name, the value of MARITIME_REGION")
parser.add_argument("csv", type=Path, help="local AIS points in the training CSV format")
parser.add_argument("--flag-rate", type=float,
                    help="share of local windows to flag; default: the Baltic validation false-alarm rate")
parser.add_argument("--split", choices=("all", "val"), default="all",
                    help="use 'val' when CSV was also used for fine-tuning, to calibrate on unseen validation vessels")
parser.add_argument("--seed", type=int, help="split_by_vessel seed when --split val (default: config.SEED)")
args = parser.parse_args()

import joblib
import numpy as np
import tensorflow as tf

from maritime_ad import config
from maritime_ad.data import load_ais, make_windows, motion_features, scale_windows, split_by_vessel
from maritime_ad.scoring import hybrid_score, physics_score, reconstruction_score

config_path = config.MODEL_DIR / config.DETECTOR_CONFIG_FILE
detector = json.loads(config_path.read_text())
points = load_ais(args.csv)
if args.split == "val":
    _, points, _ = split_by_vessel(points, seed=config.SEED if args.seed is None else args.seed)
windows, _ = make_windows(motion_features(points))
if len(windows) < 100:
    sys.exit(f"Only {len(windows)} windows in {args.csv}; record more traffic first")

autoencoder = tf.keras.models.load_model(config.MODEL_DIR / config.AUTOENCODER_FILE)
scaler = joblib.load(config.MODEL_DIR / config.SCALER_FILE)
scores = hybrid_score(reconstruction_score(autoencoder, scale_windows(windows, scaler)), physics_score(windows),
                      detector["reconstruction_threshold"], detector["physics_threshold"])

flag_rate = args.flag_rate or detector["validation"]["false_alarm_rate"]
threshold = float(np.quantile(scores, 1 - flag_rate))
baltic_rate = float(np.mean(scores >= detector["hybrid_threshold"]))
detector.setdefault("regions", {})[args.name] = {
    "hybrid_threshold": threshold, "flag_rate": flag_rate, "source": args.csv.name,
    "vessels": int(points["mmsi"].nunique()), "windows": len(windows),
    "baltic_threshold_flag_rate": baltic_rate,
}
config_path.write_text(json.dumps(detector, indent=2))
print(f"{args.name}: {len(windows)} windows from {points['mmsi'].nunique()} vessels. "
      f"Baltic threshold {detector['hybrid_threshold']:.3f} flags {baltic_rate:.1%}; "
      f"regional threshold {threshold:.3f} flags {flag_rate:.1%}.")
