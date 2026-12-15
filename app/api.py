# api.py - Maritime Anomaly Detection API: hybrid of GRU-autoencoder reconstruction error and a physics rule
import json
import os
import sys
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # must be set before TensorFlow is imported
import time
import traceback
import logging
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from flask import Flask, request, jsonify

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from maritime_ad import config
from maritime_ad.data import clean_points, motion_features, scale_windows
from maritime_ad.scoring import hybrid_score, physics_score, reconstruction_score

# --- Bootstrap ---
app = Flask(__name__)
tf.get_logger().setLevel('ERROR')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - API - %(levelname)s - %(message)s')

# --- Model Configuration ---
# Produced by scripts/train_autoencoder.py and scripts/train_detector.py
MODEL_PATH_DIR = config.MODEL_DIR
SEQ_LEN = config.SEQ_LEN
POINTS_NEEDED = SEQ_LEN + 1  # each motion feature compares a point with the one before it
POINT_FIELDS = {'timestamp', *config.RAW_COLUMNS}

# --- Load ML Models ---
try:
    logging.info("Loading GRU autoencoder...")
    autoencoder = tf.keras.models.load_model(MODEL_PATH_DIR / config.AUTOENCODER_FILE)
    scaler = joblib.load(MODEL_PATH_DIR / config.SCALER_FILE)
    detector_config = json.loads((MODEL_PATH_DIR / config.DETECTOR_CONFIG_FILE).read_text())
    REGION = os.environ.get("MARITIME_REGION")
    FLAG_AT = detector_config['regions'][REGION]['hybrid_threshold'] if REGION else detector_config['hybrid_threshold']
    logging.info("✅ All models loaded successfully.")
except Exception as e:
    logging.error(f"FATAL: Could not load models from {MODEL_PATH_DIR}. Run the scripts in scripts/ "
                  f"or set MARITIME_MODEL_DIR. Error: {e}")
    exit(1)


def score_window(window):
    """The hybrid score train_detector.py evaluates; the window is flagged at FLAG_AT"""
    ml = float(reconstruction_score(autoencoder, scale_windows(window, scaler))[0])
    physics = float(physics_score(window)[0])
    ml_ratio = ml / detector_config['reconstruction_threshold']
    physics_ratio = physics / detector_config['physics_threshold']
    hybrid = float(hybrid_score(ml, physics, detector_config['reconstruction_threshold'],
                                detector_config['physics_threshold']))
    return ml, physics, ml_ratio, physics_ratio, hybrid


def explain(ml_ratio, physics, physics_ratio):
    reasons = []
    if ml_ratio >= FLAG_AT:
        reasons.append(f"ML: Atypical Movement ({ml_ratio / FLAG_AT:.1f}x threshold)")
    if physics_ratio >= FLAG_AT:
        reasons.append(f"Physics: Reported Motion Disagrees With Positions ({physics:.1f} m/s off)")
    return " | ".join(reasons) or "Normal"


# --- Health Check Endpoint ---
@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': time.time(),
        'model_loaded': autoencoder is not None,
        'region': REGION or 'baltic',
        'hybrid_threshold': FLAG_AT,
    })

# --- Main Prediction Endpoint ---
@app.route('/predict', methods=['POST'])
def predict():
    try:
        start_time = time.time()

        # Extract and validate input data: time-ordered AIS points, speed in knots
        body = request.get_json(silent=True)
        body = body if isinstance(body, dict) else {}
        vessel_mmsi = body.get('mmsi', 'Unknown')
        points = body.get('points')
        if (not isinstance(points, list) or len(points) < POINTS_NEEDED
                or not all(isinstance(p, dict) and POINT_FIELDS <= p.keys() for p in points)):
            return jsonify({'error': f'Expected at least {POINTS_NEEDED} points, each with '
                                     f'{", ".join(sorted(POINT_FIELDS))} (speed in knots)'}), 400

        # Convert to the model's m/s; cap rather than drop speeds above MAX_SPEED_MS, so a wild spoof is scored
        sequence_df = pd.DataFrame(points).assign(mmsi=vessel_mmsi)
        speed_ms = (sequence_df['speed'] * config.KNOTS_TO_MS).clip(upper=config.MAX_SPEED_MS)
        features = motion_features(clean_points(sequence_df.assign(speed=speed_ms)))
        features = features[features['segment'] == features['segment'].iloc[-1]] if len(features) else features
        if len(features) < SEQ_LEN:
            return jsonify({'error': f'Need {POINTS_NEEDED} valid points with no gap over '
                                     f'{config.TRACK_GAP_S} s'}), 422

        window = features[config.FEATURES].tail(SEQ_LEN).to_numpy(dtype=np.float32)[None]
        ml, physics, ml_ratio, physics_ratio, score = score_window(window)
        is_anomaly = score >= FLAG_AT
        reason = explain(ml_ratio, physics, physics_ratio)

        # Performance timing
        processing_time = (time.time() - start_time) * 1000  # Convert to ms

        # Log prediction results
        if is_anomaly:
            logging.warning(f"ANOMALY DETECTED - MMSI: {vessel_mmsi} | Score: {score:.3f} | Reason: {reason}")
        else:
            logging.info(f"Normal vessel behavior - MMSI: {vessel_mmsi} | Score: {score:.3f}")

        # Return comprehensive prediction results
        return jsonify({
            'is_anomaly': bool(is_anomaly),
            'hybrid_score': round(score, 3),
            'reason': reason,
            'scoring_breakdown': {
                'reconstruction_error': round(ml, 4),
                'reconstruction_ratio': round(ml_ratio, 3),
                'physics_score': round(physics, 3),
                'physics_ratio': round(physics_ratio, 3),
                'threshold': round(FLAG_AT, 3),
            },
            'performance': {
                'processing_time_ms': round(processing_time, 2)
            }
        })

    except Exception as e:
        logging.error(f"Prediction Error: {e}\n{traceback.format_exc()}")
        return jsonify({'error': 'Internal server error during prediction'}), 500

if __name__ == '__main__':
    logging.info("🚢 Starting Maritime Anomaly Detection API Server")
    logging.info(f"🎯 Hybrid threshold: {FLAG_AT:.3f} ({REGION or 'baltic'})")
    app.run(host='0.0.0.0', port=5002, debug=False)
