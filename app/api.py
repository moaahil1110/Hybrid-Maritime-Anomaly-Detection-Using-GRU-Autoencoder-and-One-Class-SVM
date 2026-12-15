# api.py - Enhanced Maritime Anomaly Detection API with 70/30 Hybrid Scoring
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
from shapely.geometry import Point, Polygon

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from maritime_ad import config
from maritime_ad.data import clean_points, motion_features, scale_windows
from maritime_ad.scoring import physics_score, reconstruction_score

# --- Bootstrap ---
app = Flask(__name__)
tf.get_logger().setLevel('ERROR')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - API - %(levelname)s - %(message)s')

# --- Hybrid Scoring Configuration ---
ML_WEIGHT = 0.7      # 70% ML contribution
RULE_WEIGHT = 0.3    # 30% Rule-based contribution
HYBRID_THRESHOLD = 0.30  # Anomaly threshold for hybrid score

# --- Model Configuration ---
# Produced by scripts/train_autoencoder.py and scripts/train_detector.py
MODEL_PATH_DIR = config.MODEL_DIR
SEQ_LEN = config.SEQ_LEN
POINTS_NEEDED = SEQ_LEN + 1  # each motion feature compares a point with the one before it
IMPOSSIBLE_SPEED_MS = 25.0  # about 49 knots between two reported positions

# --- Define Geofenced Zones ---
NORWEGIAN_EEZ = Polygon([(-0.4907, 56.086), (36.4763, 56.086), (36.4763, 74.5048), (-0.4907, 74.5048)])
SWEDISH_EEZ_BALTIC = Polygon([(10.03, 54.9624), (24.1897, 54.9624), (24.1897, 67.0806), (10.03, 67.0806)])
MARINE_PROTECTED_AREA = Polygon([(14.0, 68.5), (15.5, 68.5), (15.5, 69.0), (14.0, 69.0)])
PORT_OF_ROGNAN = Polygon([(15.35, 67.08), (15.45, 67.08), (15.45, 67.12), (15.35, 67.12)])
SAFE_ZONES = [PORT_OF_ROGNAN]

# --- Load ML Models ---
try:
    logging.info("Loading Enhanced-GRU-AE models...")
    autoencoder = tf.keras.models.load_model(MODEL_PATH_DIR / config.AUTOENCODER_FILE)
    encoder = tf.keras.models.load_model(MODEL_PATH_DIR / config.ENCODER_FILE)
    detector = joblib.load(MODEL_PATH_DIR / config.DETECTOR_FILE)
    scaler = joblib.load(MODEL_PATH_DIR / config.SCALER_FILE)
    detector_config = json.loads((MODEL_PATH_DIR / config.DETECTOR_CONFIG_FILE).read_text())
    logging.info("✅ All models loaded successfully.")
except Exception as e:
    logging.error(f"FATAL: Could not load models from {MODEL_PATH_DIR}. Run the scripts in scripts/ "
                  f"or set MARITIME_MODEL_DIR. Error: {e}")
    exit(1)

# --- Scoring Normalization ---
def ml_anomaly_score(window):
    """Score from the detector train_detector.py chose; higher = more anomalous"""
    scaled = scale_windows(window, scaler)
    if detector_config['method'] == 'reconstruction':
        return float(reconstruction_score(autoencoder, scaled)[0])
    return float(-detector.decision_function(encoder.predict(scaled, verbose=0))[0])

def normalize_ml_score(ml_score):
    """Map the ML score to [0,1] so that the trained threshold alone reaches HYBRID_THRESHOLD"""
    ml_flag_at = detector_config['threshold'] * detector_config['hybrid_threshold']
    return max(0.0, min(1.0, ml_score / ml_flag_at * HYBRID_THRESHOLD / ML_WEIGHT))

def calculate_rule_score(sequence_df, moved_speed_ms):
    """
    Calculate rule-based anomaly score and return violations
    Returns: (normalized_score, list_of_rule_violations)
    """
    last_point = sequence_df.iloc[-1]
    current_position = Point(last_point['longitude'], last_point['latitude'])
    
    # Skip scoring if in safe zones
    for safe_zone in SAFE_ZONES:
        if safe_zone.contains(current_position):
            return 0.0, []
    
    rule_score = 0.0
    violations = []
    
    # R1: Impossible position jump detection
    if moved_speed_ms > IMPOSSIBLE_SPEED_MS:
        violations.append(f'Impossible Jump ({moved_speed_ms / config.KNOTS_TO_MS:.0f} knots implied)')
        rule_score += 0.40
    
    # R2: Suspected illegal fishing in MPA
    if last_point['speed'] < 3 and MARINE_PROTECTED_AREA.contains(current_position):
        violations.append('Suspected Illegal Fishing')
        rule_score += 0.35
    
    # R3: EEZ border loitering detection
    for zone, zone_name in [(NORWEGIAN_EEZ, 'Norwegian'), (SWEDISH_EEZ_BALTIC, 'Baltic')]:
        if not zone.contains(current_position):
            distance_to_border = zone.distance(current_position) * 111  # Convert to km
            if distance_to_border < 20:  # Within 20km of border
                violations.append(f'Loitering on {zone_name} EEZ Border')
                rule_score += 0.25
    
    # R4: Erratic speed behavior
    if len(sequence_df) > 2:
        recent_speeds = sequence_df['speed'].tail(3).values
        speed_variance = np.var(recent_speeds)
        if speed_variance > 25:  # High speed variance
            violations.append('Erratic Speed Pattern')
            rule_score += 0.20
    
    # R5: Sharp course changes
    if len(sequence_df) > 2:
        recent_courses = sequence_df['course'].tail(3).values
        course_diffs = np.diff(recent_courses) % 360
        max_turn = max(np.minimum(course_diffs, 360 - course_diffs))
        if max_turn > 45:  # Sharp turn threshold
            violations.append('Sharp Course Change')
            rule_score += 0.15
    
    return min(1.0, rule_score), violations

def calculate_hybrid_score(ml_score, rule_score, rule_violations):
    """
    Calculate hybrid anomaly score using 70% ML + 30% Rules
    Returns: (is_anomaly, hybrid_score, reason_string)
    """
    # Normalize ML score to [0,1]
    ml_score_normalized = normalize_ml_score(ml_score)
    
    # Calculate weighted hybrid score
    hybrid_score = (ML_WEIGHT * ml_score_normalized) + (RULE_WEIGHT * rule_score)
    
    # Determine anomaly status
    is_anomaly = hybrid_score > HYBRID_THRESHOLD
    
    # Generate human-readable reason
    reason_parts = []
    
    # Add ML component if significant
    if ml_score_normalized > 0.40:
        reason_parts.append(f"ML: Atypical Behavior (score: {ml_score_normalized:.2f})")
    
    # Add rule violations
    for violation in rule_violations:
        reason_parts.append(f"Rule: {violation}")
    
    # Final reason string
    if not reason_parts:
        reason = "Normal"
    else:
        reason = " | ".join(reason_parts)
    
    return is_anomaly, hybrid_score, reason

# --- Health Check Endpoint ---
@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': time.time(),
        'model_loaded': encoder is not None,
        'hybrid_weights': {'ml': ML_WEIGHT, 'rules': RULE_WEIGHT}
    })

# --- Main Prediction Endpoint ---
@app.route('/predict', methods=['POST'])
def predict():
    try:
        start_time = time.time()
        
        # Extract and validate input data: time-ordered AIS points, speed in knots
        body = request.json or {}
        vessel_mmsi = body.get('mmsi', 'Unknown')
        points = body.get('points')
        if not points or len(points) < POINTS_NEEDED:
            return jsonify({'error': f'Expected at least {POINTS_NEEDED} points with timestamp, latitude, '
                                     'longitude, speed (knots), course and heading'}), 400

        sequence_df = pd.DataFrame(points).assign(mmsi=vessel_mmsi)
        model_points = clean_points(sequence_df.assign(speed=sequence_df['speed'] * config.KNOTS_TO_MS))
        features = motion_features(model_points)
        features = features[features['segment'] == features['segment'].iloc[-1]] if len(features) else features
        if len(features) < SEQ_LEN:
            return jsonify({'error': f'Need {POINTS_NEEDED} valid points with no gap over '
                                     f'{config.TRACK_GAP_S} s'}), 422

        # ML Processing Pipeline
        window = features[config.FEATURES].tail(SEQ_LEN).to_numpy(dtype=np.float32)[None]
        ml_score = ml_anomaly_score(window)

        # Rule-based Processing Pipeline
        rule_score, rule_violations = calculate_rule_score(sequence_df, float(features['moved_speed'].iloc[-1]))

        # Physics check: reported speed and course against the movement between positions
        physics = float(physics_score(window)[0])
        physics_flag_at = detector_config['physics_threshold'] * detector_config['hybrid_threshold']
        if physics >= physics_flag_at:
            rule_violations.append(f'Reported Motion Disagrees With Positions ({physics:.1f} m/s off)')

        # Hybrid Score Calculation; the physics check alone is enough to flag, as in train_detector.py
        is_anomaly, hybrid_score, reason = calculate_hybrid_score(ml_score, rule_score, rule_violations)
        is_anomaly = is_anomaly or physics >= physics_flag_at
        
        # Performance timing
        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Log prediction results
        if is_anomaly:
            logging.warning(f"ANOMALY DETECTED - MMSI: {vessel_mmsi} | Score: {hybrid_score:.3f} | Reason: {reason}")
        else:
            logging.info(f"Normal vessel behavior - MMSI: {vessel_mmsi} | Score: {hybrid_score:.3f}")
        
        # Return comprehensive prediction results
        return jsonify({
            'is_anomaly': bool(is_anomaly),
            'hybrid_score': round(hybrid_score, 3),
            'reason': reason,
            'scoring_breakdown': {
                'ml_method': detector_config['method'],
                'ml_score': round(ml_score, 4),
                'ml_threshold': round(detector_config['threshold'], 4),
                'ml_score_normalized': round(normalize_ml_score(ml_score), 3),
                'ml_weight': ML_WEIGHT,
                'rule_score': round(rule_score, 3),
                'rule_weight': RULE_WEIGHT,
                'rule_violations': rule_violations,
                'physics_score': round(physics, 3),
                'physics_threshold': round(physics_flag_at, 3),
                'threshold': HYBRID_THRESHOLD
            },
            'performance': {
                'processing_time_ms': round(processing_time, 2)
            }
        })
        
    except Exception as e:
        logging.error(f"Prediction Error: {e}\n{traceback.format_exc()}")
        return jsonify({'error': 'Internal server error during prediction'}), 500

if __name__ == '__main__':
    logging.info("🚢 Starting Enhanced Maritime Anomaly Detection API Server")
    logging.info(f"📊 Hybrid Scoring: {ML_WEIGHT*100}% ML + {RULE_WEIGHT*100}% Rules")
    logging.info(f"🎯 Anomaly Threshold: {HYBRID_THRESHOLD}")
    app.run(host='0.0.0.0', port=5002, debug=False)