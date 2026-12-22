# api.py - Maritime Anomaly Detection API: 3-channel detector (Spoofing, Behavior, Dark Ship)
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
from maritime_ad.data import _safe_float_series, clean_points, extract_gap_events, motion_features, scale_windows
from maritime_ad.scoring import (
    EmpiricalCalibrator,
    active_dark_ship_score,
    all_step_reconstruction_score,
    channel_rarity_thresholds,
    combine_behavior_rarities,
    dark_ship_score,
    hybrid_score,
    multi_hour_behavior_features,
    physics_score,
    reconstruction_score,
    spoofing_step_scores,
    turn_energy_baseline,
)

# --- Bootstrap ---
app = Flask(__name__)
tf.get_logger().setLevel('ERROR')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - API - %(levelname)s - %(message)s')

# --- Model Configuration ---
MODEL_PATH_DIR = config.MODEL_DIR
SEQ_LEN = config.SEQ_LEN
POINTS_NEEDED = SEQ_LEN + 1
POINT_FIELDS = {'timestamp', *config.RAW_COLUMNS}

# --- Load ML Models & Calibrators ---
try:
    logging.info("Loading maritime anomaly models...")
    autoencoder = tf.keras.models.load_model(MODEL_PATH_DIR / config.AUTOENCODER_FILE)
    scaler = joblib.load(MODEL_PATH_DIR / config.SCALER_FILE)
    detector_config = json.loads((MODEL_PATH_DIR / config.DETECTOR_CONFIG_FILE).read_text())

    beh_path = MODEL_PATH_DIR / config.BEHAVIOR_MODEL_FILE
    behavior_model = joblib.load(beh_path) if beh_path.exists() else None

    REGION = os.environ.get("MARITIME_REGION")
    reg_cfg = detector_config.get('regions', {}).get(REGION) if REGION else None
    if REGION and reg_cfg is None:
        raise KeyError(f"Region '{REGION}' not found in detector_config.json")

    FLAG_AT = reg_cfg['hybrid_threshold'] if reg_cfg else detector_config['hybrid_threshold']

    # Load spatial context (regional context preferred if calibrated, else base context)
    context_model = None
    if reg_cfg and reg_cfg.get('context_file') and (MODEL_PATH_DIR / reg_cfg['context_file']).exists():
        context_model = joblib.load(MODEL_PATH_DIR / reg_cfg['context_file'])
    elif (MODEL_PATH_DIR / config.CONTEXT_MODEL_FILE).exists():
        context_model = joblib.load(MODEL_PATH_DIR / config.CONTEXT_MODEL_FILE)

    # Load v2 per-channel calibrators (falls back cleanly to legacy v1 scoring if absent)
    cal_src = (reg_cfg.get('calibrators') if reg_cfg else None) or detector_config.get('calibrators')
    if cal_src:
        CAL_SPOOF = EmpiricalCalibrator.from_dict(cal_src['spoofing'])
        CAL_AE = EmpiricalCalibrator.from_dict(cal_src['behavior_ae'])
        CAL_MH = EmpiricalCalibrator.from_dict(cal_src['behavior_mh']) if cal_src.get('behavior_mh') else None
        CAL_TURN = EmpiricalCalibrator.from_dict(cal_src['behavior_turn']) if CAL_MH is not None else None
        CAL_BEH = EmpiricalCalibrator.from_dict(cal_src['behavior'])
        CAL_DARK = EmpiricalCalibrator.from_dict(cal_src['dark_ship'])
        CAL_DARK_ACTIVE = (
            EmpiricalCalibrator.from_dict(cal_src['dark_ship_active'])
            if cal_src.get('dark_ship_active')
            else CAL_DARK
        )
        CH_THRESHOLDS = (
            (reg_cfg.get('channel_rarity_thresholds') if reg_cfg else None)
            or detector_config.get('channel_rarity_thresholds')
            or channel_rarity_thresholds()
        )
        V2_ENABLED = True
    else:
        CAL_SPOOF = CAL_AE = CAL_MH = CAL_TURN = CAL_BEH = CAL_DARK = CAL_DARK_ACTIVE = None
        CH_THRESHOLDS = None
        V2_ENABLED = False

    # Warm up TF graph once on startup so first live request is fast
    _dummy = np.zeros((1, SEQ_LEN, len(config.FEATURES)), dtype=np.float32)
    _ = autoencoder(_dummy, training=False)
    logging.info("✅ All models loaded successfully (mode=%s, region=%s).", "v2-3channel" if V2_ENABLED else "v1-legacy", REGION or "baltic")
except Exception as e:
    logging.error(f"FATAL: Could not load models from {MODEL_PATH_DIR}. Run the scripts in scripts/ "
                  f"or set MARITIME_MODEL_DIR. Error: {e}")
    exit(1)


def _prepare_points_df(points: list[dict], vessel_mmsi) -> pd.DataFrame:
    """Convert raw incoming AIS points (speed in knots) to clean DataFrame in m/s (keeping uncapped raw_speed)."""
    df = pd.DataFrame(points).assign(mmsi=vessel_mmsi)
    df['speed'] = _safe_float_series(df['speed']) * config.KNOTS_TO_MS
    return clean_points(df, clip_speed=True)


def _parse_finite_float(val, name: str) -> tuple[float | None, str | None]:
    if isinstance(val, bool):
        return None, f'{name} must be numeric'
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        return None, f'{name} must be numeric'
    if not np.isfinite(out):
        return None, f'{name} must be a finite number'
    return out, None


def _parse_strict_int(val, name: str) -> tuple[int | None, str | None]:
    if isinstance(val, bool) or isinstance(val, float):
        return None, f'{name} must be an integer'
    try:
        return int(val), None
    except (TypeError, ValueError):
        return None, f'{name} must be an integer'


def _parse_bbox(raw_bbox):
    """Validate optional 4-element numeric bbox; returns (tuple_or_None, error_msg_or_None)."""
    if raw_bbox is None:
        return None, None
    if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
        return None, 'bbox must be a 4-element numeric list [min_lat, min_lon, max_lat, max_lon]'
    vals = []
    for v in raw_bbox:
        num, err = _parse_finite_float(v, 'bbox values')
        if err:
            return None, err
        vals.append(num)
    return tuple(vals), None


def _score_spoofing_raw(raw: float) -> dict:
    if V2_ENABLED:
        rar = float(CAL_SPOOF.rarity(raw)) if raw > 0 else 0.0
        thr = float(CH_THRESHOLDS['spoofing'])
        return {'raw': round(raw, 4), 'rarity': round(rar, 3), 'threshold': round(thr, 3), 'flagged': bool(raw > 0 and rar >= thr)}
    thr = float(detector_config['physics_threshold'] * FLAG_AT)
    return {'raw': round(raw, 4), 'rarity': round(raw / max(thr, 1e-6), 3), 'threshold': 1.0, 'flagged': bool(raw >= thr)}


def _score_spoofing_channel(feats: pd.DataFrame) -> dict:
    return _score_spoofing_raw(float(spoofing_step_scores(feats)[-1]))


def _score_post_gap_spoofing(clean_df: pd.DataFrame, latest_gaps: pd.DataFrame) -> dict:
    """Score an isolated reappearance point after a >1 h gap without re-scoring stale pre-gap steps.

    Catches cross-gap teleport jumps (implied_gap_speed_ms > MAX_SPEED_MS), impossible reported
    speeds (> MAX_SPEED_MS), and moored/anchored-while-moving contradictions on the newest point.
    """
    last = clean_df.iloc[-1]
    raw_speed = float(last['raw_speed']) if 'raw_speed' in clean_df.columns else float(last['speed'])
    spd = float(last['speed'])
    nav = int(last['nav_status']) if 'nav_status' in clean_df.columns else -1
    hard_err = max(0.0, raw_speed - config.MAX_SPEED_MS)
    if nav in (1, 5) and spd > 2.5:
        hard_err += spd
    if len(latest_gaps) > 0:
        imp_max = float(latest_gaps['implied_gap_speed_ms'].max())
        if imp_max > config.MAX_SPEED_MS:
            # Score full implied teleport speed (>30 m/s) so 30.5-34 m/s cross-gap teleports never fall in a blind band
            hard_err += imp_max
    return _score_spoofing_raw(hard_err)


def _score_behavior_channel(feats: pd.DataFrame, window: np.ndarray) -> dict:
    scaled = scale_windows(window, scaler)
    ae_all = float(all_step_reconstruction_score(autoencoder, scaled)[0])
    mh_raw = None
    if behavior_model is not None:
        mh_feats = multi_hour_behavior_features(feats, context=context_model)
        mh_raw = float(behavior_model.score(mh_feats[-1:])[0])
    if V2_ENABLED:
        ae_rar = float(CAL_AE.rarity(ae_all))
        if mh_raw is not None and CAL_MH is not None:
            mh_rar = float(CAL_MH.rarity(mh_raw))
            turn_rar = float(CAL_TURN.rarity(turn_energy_baseline(window)[0]))
            comb = float(combine_behavior_rarities(ae_rar, mh_rar, turn_rar))
        else:
            mh_rar = None
            comb = ae_rar
        rar = float(CAL_BEH.rarity(comb))
        thr = float(CH_THRESHOLDS['behavior'])
        return {
            'ae_raw': round(ae_all, 4),
            'mh_raw': round(mh_raw, 4) if mh_raw is not None else None,
            'rarity': round(rar, 3),
            'threshold': round(thr, 3),
            'flagged': bool(rar >= thr),
        }
    thr = float(detector_config['reconstruction_threshold'] * FLAG_AT)
    return {'ae_raw': round(ae_all, 4), 'mh_raw': None, 'rarity': round(ae_all / max(thr, 1e-6), 3), 'threshold': 1.0, 'flagged': bool(ae_all >= thr)}


def _parse_outage_s(raw_val) -> tuple[float, str | None]:
    if raw_val is None:
        return 0.0, None
    val, err = _parse_finite_float(raw_val, 'outage_s')
    if err:
        return 0.0, err
    if val < 0.0:
        return 0.0, 'outage_s must be a non-negative finite number'
    return val, None


def _score_dark_ship_channel(clean_df: pd.DataFrame, bbox=None, outage_s: float = 0.0) -> tuple[dict, pd.DataFrame]:
    """Score only a dark-ship gap ending at the newest point so old gaps never re-alert for hours.

    Returns (channel_dict, raw_latest_gaps) where raw_latest_gaps keeps unadjusted implied_gap_speed_ms
    for cross-gap teleport detection while dark_ship_score excludes any known feed outage_s.
    """
    gaps = extract_gap_events(clean_df, context=context_model, bbox=bbox)
    if len(gaps) > 0:
        latest_ts = clean_df["timestamp"].iloc[-1]
        gaps = gaps[gaps["end_time"] == latest_ts].copy()
    score_gaps = gaps
    if len(score_gaps) > 0 and outage_s > 0.0:
        raw_gap_s = score_gaps["gap_s"].to_numpy(dtype=np.float64)
        eff_gap_s = np.maximum(0.0, raw_gap_s - outage_s)
        scale = eff_gap_s / np.maximum(raw_gap_s, 1.0)
        score_gaps = score_gaps.copy()
        score_gaps["gap_s"] = eff_gap_s
        score_gaps["gap_hours"] = eff_gap_s / 3600.0
        # Proportionally scale DR offset and course/speed deltas so maneuvers during a feed outage
        # do not inflate the shorter post-outage silence score.
        score_gaps["dr_offset_m"] = score_gaps["dr_offset_m"].to_numpy(dtype=np.float64) * scale
        score_gaps["course_change_deg"] = score_gaps["course_change_deg"].to_numpy(dtype=np.float64) * scale
        score_gaps["speed_change_ms"] = score_gaps["speed_change_ms"].to_numpy(dtype=np.float64) * scale
        score_gaps = score_gaps[score_gaps["gap_s"] > config.TRACK_GAP_S]
    raw = float(dark_ship_score(score_gaps).max()) if len(score_gaps) > 0 else 0.0
    if V2_ENABLED:
        rar = float(CAL_DARK.rarity(raw)) if raw > 0 else 0.0
        thr = float(CH_THRESHOLDS['dark_ship'])
        return {'raw': round(raw, 4), 'rarity': round(rar, 3), 'threshold': round(thr, 3), 'flagged': bool(raw > 0 and rar >= thr)}, gaps
    return {'raw': round(raw, 4), 'rarity': round(raw, 3), 'threshold': 2.0, 'flagged': bool(raw >= 2.0)}, gaps


def _build_reason(channels: dict) -> str:
    reasons = []
    sp = channels.get('spoofing')
    if sp and sp['flagged']:
        reasons.append(f"Spoofing: Motion Disagrees With Positions ({sp['raw']:.1f} m/s off)")
    bh = channels.get('behavior')
    if bh and bh['flagged']:
        reasons.append(f"Behavior: Atypical Trajectory (rarity {bh['rarity']:.2f})")
    dk = channels.get('dark_ship')
    if dk and dk['flagged']:
        reasons.append(f"Dark Ship: Underway AIS Silence (score {dk['raw']:.2f})")
    return " | ".join(reasons) or "Normal"


# --- Health Check Endpoint ---
@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': time.time(),
        'model_loaded': autoencoder is not None,
        'mode': 'v2-3channel' if V2_ENABLED else 'v1-legacy',
        'region': REGION or 'baltic',
        'hybrid_threshold': FLAG_AT,
        'channel_rarity_thresholds': CH_THRESHOLDS,
    })


# --- Fast 2-Point Spoofing & Reappearance Dark-Ship Endpoint (Zero 100-min Cold Start!) ---
@app.route('/predict/step', methods=['POST'])
def predict_step():
    """Instant check on 2+ points: runs Spoofing & Dark-Ship channels immediately without waiting 100 min."""
    try:
        start_time = time.time()
        body = request.get_json(silent=True)
        body = body if isinstance(body, dict) else {}
        vessel_mmsi = body.get('mmsi', 'Unknown')
        points = body.get('points')
        bbox, bbox_err = _parse_bbox(body.get('bbox'))
        if bbox_err:
            return jsonify({'error': bbox_err}), 400
        outage_s, outage_err = _parse_outage_s(body.get('outage_s'))
        if outage_err:
            return jsonify({'error': outage_err}), 400

        if (not isinstance(points, list) or len(points) < 2
                or not all(isinstance(p, dict) and POINT_FIELDS <= p.keys() for p in points)):
            return jsonify({'error': f'Expected at least 2 points, each with {", ".join(sorted(POINT_FIELDS))}'}), 400

        clean_df = _prepare_points_df(points, vessel_mmsi)
        if len(clean_df) < 2:
            return jsonify({'error': 'Need at least 2 valid points'}), 422

        latest_ts = clean_df["timestamp"].iloc[-1]
        dark_ch, latest_gaps = _score_dark_ship_channel(clean_df, bbox=bbox, outage_s=outage_s)
        feats = motion_features(clean_df)
        if len(feats) > 0 and feats["timestamp"].iloc[-1] == latest_ts:
            feats_last_seg = feats[feats['segment'] == feats['segment'].iloc[-1]]
            spoof_ch = _score_spoofing_channel(feats_last_seg)
        else:
            # Newest point is isolated after a >1 h gap: never re-score stale pre-gap features
            spoof_ch = _score_post_gap_spoofing(clean_df, latest_gaps)

        channels = {'spoofing': spoof_ch, 'dark_ship': dark_ch}
        ratios = [ch['rarity'] / max(ch['threshold'], 1e-6) for ch in channels.values()]
        combined = float(max(ratios)) if ratios else 0.0
        is_anomaly = any(ch['flagged'] for ch in channels.values())
        triggered = [k for k, ch in channels.items() if ch['flagged']]

        return jsonify({
            'is_anomaly': bool(is_anomaly),
            'hybrid_score': round(combined, 3),
            'reason': _build_reason(channels),
            'triggered_channels': triggered,
            'channels': channels,
            'performance': {'processing_time_ms': round((time.time() - start_time) * 1000, 2)},
        })
    except Exception as e:
        logging.error(f"Step Prediction Error: {e}\n{traceback.format_exc()}")
        return jsonify({'error': 'Internal server error during step prediction'}), 500


# --- Active Dark-Ship Silence Watchdog Endpoint ---
@app.route('/predict/gap', methods=['POST'])
def predict_gap():
    """Score a vessel that is currently silent in live streaming (before it reappears)."""
    try:
        body = request.get_json(silent=True)
        required = {'gap_s', 'speed_knots', 'latitude', 'longitude'}
        if not isinstance(body, dict) or not (required <= body.keys()):
            return jsonify({'error': f'Expected JSON object with {", ".join(sorted(required))}'}), 400
        gap_s, err = _parse_finite_float(body['gap_s'], 'gap_s')
        if err:
            return jsonify({'error': err}), 400
        speed_knots, err = _parse_finite_float(body['speed_knots'], 'speed_knots')
        if err:
            return jsonify({'error': err}), 400
        lat, err = _parse_finite_float(body['latitude'], 'latitude')
        if err:
            return jsonify({'error': err}), 400
        lon, err = _parse_finite_float(body['longitude'], 'longitude')
        if err:
            return jsonify({'error': err}), 400
        nav_status, err = _parse_strict_int(body.get('nav_status', -1), 'nav_status')
        if err:
            return jsonify({'error': err}), 400
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0 and gap_s >= 0.0 and speed_knots >= 0.0):
            return jsonify({'error': 'Out-of-range coordinates, gap_s, or speed_knots'}), 400

        raw_near_edge = body.get('near_edge', False)
        if not isinstance(raw_near_edge, bool):
            return jsonify({'error': 'near_edge must be a boolean'}), 400
        near_edge = raw_near_edge
        near_hub = bool(context_model.is_near_hub([lat], [lon])[0]) if context_model is not None else False

        raw = active_dark_ship_score(
            gap_s=gap_s,
            speed_before=speed_knots * config.KNOTS_TO_MS,
            nav_status_before=nav_status,
            near_hub=near_hub,
            near_edge=near_edge,
        )
        if V2_ENABLED:
            rar = float(CAL_DARK_ACTIVE.rarity(raw)) if raw > 0 else 0.0
            thr = float(CH_THRESHOLDS['dark_ship'])
            flagged = bool(raw > 0 and rar >= thr)
        else:
            rar, thr, flagged = raw, 2.0, bool(raw >= 2.0)

        ch = {'raw': round(raw, 4), 'rarity': round(rar, 3), 'threshold': round(thr, 3), 'flagged': flagged, 'near_hub': near_hub}
        return jsonify({
            'is_anomaly': flagged,
            'hybrid_score': round(rar / max(thr, 1e-6), 3),
            'reason': f"Dark Ship: Silent {gap_s/3600:.1f}h While Underway" if flagged else "Normal",
            'triggered_channels': ['dark_ship'] if flagged else [],
            'channels': {'dark_ship': ch},
        })
    except Exception as e:
        logging.error(f"Gap Prediction Error: {e}\n{traceback.format_exc()}")
        return jsonify({'error': 'Internal server error during gap prediction'}), 500


# --- Full 3-Channel Prediction Endpoint ---
@app.route('/predict', methods=['POST'])
def predict():
    try:
        start_time = time.time()
        body = request.get_json(silent=True)
        body = body if isinstance(body, dict) else {}
        vessel_mmsi = body.get('mmsi', 'Unknown')
        points = body.get('points')
        bbox, bbox_err = _parse_bbox(body.get('bbox'))
        if bbox_err:
            return jsonify({'error': bbox_err}), 400
        outage_s, outage_err = _parse_outage_s(body.get('outage_s'))
        if outage_err:
            return jsonify({'error': outage_err}), 400

        if (not isinstance(points, list) or len(points) < POINTS_NEEDED
                or not all(isinstance(p, dict) and POINT_FIELDS <= p.keys() for p in points)):
            return jsonify({'error': f'Expected at least {POINTS_NEEDED} points, each with '
                                     f'{", ".join(sorted(POINT_FIELDS))} (speed in knots)'}), 400

        clean_df = _prepare_points_df(points, vessel_mmsi)
        if len(clean_df) < POINTS_NEEDED:
            return jsonify({'error': f'Need {POINTS_NEEDED} valid points'}), 422
        latest_ts = clean_df["timestamp"].iloc[-1]
        dark_ch, _ = _score_dark_ship_channel(clean_df, bbox=bbox, outage_s=outage_s)
        features = motion_features(clean_df)
        features = features[features['segment'] == features['segment'].iloc[-1]] if len(features) else features
        if len(features) < SEQ_LEN or features['timestamp'].iloc[-1] != latest_ts:
            return jsonify({'error': f'Need {POINTS_NEEDED} valid points with no gap over '
                                     f'{config.TRACK_GAP_S} s'}), 422

        window = features[config.FEATURES].tail(SEQ_LEN).to_numpy(dtype=np.float32)[None]
        spoof_ch = _score_spoofing_channel(features)
        beh_ch = _score_behavior_channel(features, window)
        channels = {'spoofing': spoof_ch, 'behavior': beh_ch, 'dark_ship': dark_ch}

        # Backwards-compatible legacy breakdown alongside v2 3-channel breakdown
        ml_legacy = float(reconstruction_score(autoencoder, scale_windows(window, scaler))[0])
        phys_legacy = float(physics_score(window)[0])
        ml_ratio = ml_legacy / detector_config['reconstruction_threshold']
        phys_ratio = phys_legacy / detector_config['physics_threshold']

        if V2_ENABLED:
            ratios = [ch['rarity'] / max(ch['threshold'], 1e-6) for ch in channels.values()]
            score = float(max(ratios))
            is_anomaly = any(ch['flagged'] for ch in channels.values())
        else:
            score = float(hybrid_score(ml_legacy, phys_legacy, detector_config['reconstruction_threshold'],
                                       detector_config['physics_threshold']))
            is_anomaly = score >= FLAG_AT

        reason = _build_reason(channels)
        triggered = [k for k, ch in channels.items() if ch['flagged']]
        processing_time = (time.time() - start_time) * 1000

        if is_anomaly:
            logging.warning(f"ANOMALY DETECTED - MMSI: {vessel_mmsi} | Score: {score:.3f} | Reason: {reason}")
        else:
            logging.info(f"Normal vessel behavior - MMSI: {vessel_mmsi} | Score: {score:.3f}")

        return jsonify({
            'is_anomaly': bool(is_anomaly),
            'hybrid_score': round(score, 3),
            'reason': reason,
            'triggered_channels': triggered,
            'channels': channels,
            'scoring_breakdown': {
                'reconstruction_error': round(ml_legacy, 4),
                'reconstruction_ratio': round(ml_ratio, 3),
                'physics_score': round(spoof_ch['raw'], 3),
                'physics_ratio': round(phys_ratio, 3),
                'threshold': round(1.0 if V2_ENABLED else FLAG_AT, 3),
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
    logging.info(f"🎯 Mode: {'v2-3channel' if V2_ENABLED else 'v1-legacy'} ({REGION or 'baltic'})")
    app.run(host='0.0.0.0', port=5002, debug=False)
