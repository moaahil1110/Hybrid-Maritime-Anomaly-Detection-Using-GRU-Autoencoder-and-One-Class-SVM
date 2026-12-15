# live_client.py - Enhanced AIS Data Streaming with Hybrid Scoring Integration
import os
import sys
import websocket
import json
import time
import requests
import logging
import threading
from flask import Flask
from flask_socketio import SocketIO
from flask_cors import CORS
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from maritime_ad.config import LIVE_MIN_STEP_S, SEQ_LEN, TRACK_GAP_S

# --- Enhanced Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - Client - %(levelname)s - %(message)s')
# Suppress verbose framework logs for cleaner output
logging.getLogger('socketio').setLevel(logging.ERROR)
logging.getLogger('engineio').setLevel(logging.ERROR)
logging.getLogger('werkzeug').setLevel(logging.ERROR)

# --- Configuration ---
# Open Waters AIS (https://openwaters.io/api/ais/) replaces aisstream.io, which shuts down on 31 Dec 2026.
# Reading needs no token; a free personal token (OPENWATERS_TOKEN) raises the limits.
OPENWATERS_URL = "wss://ais.openwaters.io/v1/stream"
OPENWATERS_TOKEN = os.environ.get("OPENWATERS_TOKEN")  # set in your shell; never commit the token
USER_AGENT = os.environ.get(
    "MARITIME_USER_AGENT",
    "maritime-anomaly-detector/2.0 (+https://github.com/moaahil1110/"
    "Hybrid-Maritime-Anomaly-Detection-Using-GRU-Autoencoder-and-One-Class-SVM)",
)
MODEL_API_URL = "http://127.0.0.1:5002/predict"
HEALTH_CHECK_URL = "http://127.0.0.1:5002/health"
POINTS_PER_PREDICTION = SEQ_LEN + 1
# [minLat, minLon, maxLat, maxLon]; anonymous access allows 100 square degrees. Default: south India and Sri Lanka
BBOX = [float(v) for v in os.environ.get("MARITIME_BBOX", "5,72,15,82").split(",")]
POSITION_MESSAGES = {'PositionReport', 'StandardClassBPositionReport'}
SPEED_NOT_AVAILABLE = 102.3
HEADING_NOT_AVAILABLE = 511

# --- Setup Flask-SocketIO Server for GUI Communication ---
app = Flask(__name__)
CORS(app)  # Enable CORS for frontend connections
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# --- Global State Tracking ---
vessel_tracks = {}
active_connections = 0
prediction_stats = {
    'total_predictions': 0,
    'anomalies_detected': 0,
    'vessels_tracked': 0,
    'api_errors': 0
}

# --- SocketIO Event Handlers ---
@socketio.on('connect')
def handle_gui_connect():
    global active_connections
    active_connections += 1
    logging.info(f"🖥️  GUI Client connected. Active connections: {active_connections}")

@socketio.on('disconnect')
def handle_gui_disconnect():
    global active_connections
    active_connections -= 1
    logging.info(f"🖥️  GUI Client disconnected. Active connections: {active_connections}")

def check_api_health():
    """Verify that the prediction API is running"""
    try:
        response = requests.get(HEALTH_CHECK_URL, timeout=5)
        if response.status_code == 200:
            logging.info("✅ Prediction API health check passed")
            return True
    except:
        pass
    logging.warning("⚠️  Prediction API health check failed")
    return False

def process_vessel_data(ais_point):
    """
    Process incoming AIS data point and handle prediction pipeline
    """
    mmsi = ais_point.get('mmsi')
    if not mmsi:
        return
    
    # Initialize vessel tracking if new
    if mmsi not in vessel_tracks:
        vessel_tracks[mmsi] = []
        prediction_stats['vessels_tracked'] += 1
        logging.info(f"📡 New vessel tracked: MMSI {mmsi}")
    
    # Keep points at least LIVE_MIN_STEP_S apart, like the training data; restart after a long silence
    track = vessel_tracks[mmsi]
    if track:
        step_s = (datetime.fromisoformat(ais_point['timestamp']) -
                  datetime.fromisoformat(track[-1]['timestamp'])).total_seconds()
        if step_s < LIVE_MIN_STEP_S:
            return
        if step_s > TRACK_GAP_S:
            track.clear()
    track.append(ais_point)

    # Maintain sliding window of POINTS_PER_PREDICTION points
    if len(track) > POINTS_PER_PREDICTION:
        track.pop(0)
    
    # Emit immediate position update for GUI responsiveness
    socketio.emit('vessel_position', {
        'mmsi': mmsi,
        'point': ais_point,
        'track_length': len(vessel_tracks[mmsi]),
        'timestamp': time.time()
    })
    
    # Process prediction when we have enough data points
    if len(track) == POINTS_PER_PREDICTION:
        try:
            # Call hybrid prediction API
            start_time = time.time()
            response = requests.post(
                MODEL_API_URL,
                json={'mmsi': mmsi, 'points': track},
                timeout=10
            )
            api_time = (time.time() - start_time) * 1000
            
            if response.status_code == 200:
                prediction_result = response.json()
                prediction_stats['total_predictions'] += 1
                
                # Track anomaly statistics
                if prediction_result.get('is_anomaly', False):
                    prediction_stats['anomalies_detected'] += 1
                    logging.warning(
                        f"🚨 ANOMALY DETECTED - MMSI {mmsi} | "
                        f"Score: {prediction_result.get('hybrid_score', 0):.3f} | "
                        f"Reason: {prediction_result.get('reason', 'Unknown')}"
                    )
                else:
                    logging.info(f"✅ Normal behavior - MMSI {mmsi} | Score: {prediction_result.get('hybrid_score', 0):.3f}")
                
                # Broadcast comprehensive update to GUI
                socketio.emit('update', {
                    'mmsi': mmsi,
                    'point': ais_point,
                    'is_anomaly': prediction_result.get('is_anomaly', False),
                    'hybrid_score': prediction_result.get('hybrid_score', 0),
                    'reason': prediction_result.get('reason', 'Processing...'),
                    'scoring_breakdown': prediction_result.get('scoring_breakdown', {}),
                    'performance': {
                        'api_response_time_ms': round(api_time, 2)
                    },
                    'timestamp': time.time()
                })
                
            else:
                prediction_stats['api_errors'] += 1
                logging.error(f"❌ API Error for MMSI {mmsi}: HTTP {response.status_code}")
                
                # Send error notification to GUI
                socketio.emit('prediction_error', {
                    'mmsi': mmsi,
                    'error': f'API returned status {response.status_code}',
                    'timestamp': time.time()
                })
                
        except requests.exceptions.ConnectionError:
            prediction_stats['api_errors'] += 1
            logging.error("❌ Cannot connect to prediction API. Ensure app/api.py is running on port 5002")
            
        except requests.exceptions.Timeout:
            prediction_stats['api_errors'] += 1
            logging.error(f"⏱️  API timeout for MMSI {mmsi}")
            
        except Exception as e:
            prediction_stats['api_errors'] += 1
            logging.error(f"❌ Prediction processing error for MMSI {mmsi}: {e}")

# --- Open Waters AIS WebSocket Event Handlers ---
def on_ais_message(ws, message):
    """Handle incoming events from the Open Waters AIS stream"""
    try:
        event = json.loads(message)
        if event.get('type') != 'event':
            if event.get('type') == 'error':
                logging.error(f"🌐 AIS feed error: {event}")
            return
        if event.get('msg_type') not in POSITION_MESSAGES:
            return

        report = event['message']
        sog, cog, heading = report.get('Sog'), report.get('Cog'), report.get('TrueHeading', HEADING_NOT_AVAILABLE)
        # Skip AIS "not available" speed and course codes
        if sog is None or cog is None or sog >= SPEED_NOT_AVAILABLE or cog >= 360:
            return

        vessel_point = {
            'mmsi': event.get('mmsi'),
            'timestamp': event['time'][:19] + '+00:00',  # receive time, UTC, whole seconds
            'latitude': float(event['lat']),
            'longitude': float(event['lon']),
            'speed': float(sog),  # knots; the API converts to the model's m/s
            'course': float(cog),
            'heading': float(cog if heading is None or heading == HEADING_NOT_AVAILABLE else heading),
        }

        # Validate data quality
        if (vessel_point['mmsi'] and
            -90 <= vessel_point['latitude'] <= 90 and
            -180 <= vessel_point['longitude'] <= 180):

            process_vessel_data(vessel_point)
        else:
            logging.debug(f"⚠️  Invalid AIS data: {vessel_point}")

    except json.JSONDecodeError:
        logging.error("❌ Invalid JSON in AIS message")
    except Exception as e:
        logging.error(f"❌ AIS message processing error: {e}")

def on_ais_error(ws, error):
    """Handle AIS WebSocket errors"""
    if not isinstance(error, websocket.WebSocketConnectionClosedException):
        logging.error(f"🌐 AIS WebSocket Error: {error}")

def on_ais_close(ws, close_status_code, close_msg):
    """Handle AIS connection closure"""
    logging.warning(f"🌐 AIS connection closed - Code: {close_status_code}, Message: {close_msg}")

def on_ais_open(ws):
    """Subscribe to the configured region once connected"""
    logging.info("🌐 Open Waters AIS WebSocket connection established")
    ws.send(json.dumps({"type": "subscribe", "bbox": [BBOX]}))
    logging.info(f"📡 Subscribed to AIS data for region: {BBOX}")

def run_ais_client():
    """Main AIS client loop with reconnection logic"""
    reconnect_delay = 10
    max_reconnect_delay = 300  # 5 minutes max
    url = f"{OPENWATERS_URL}?key={OPENWATERS_TOKEN}" if OPENWATERS_TOKEN else OPENWATERS_URL

    while True:
        try:
            logging.info("🔄 Connecting to Open Waters AIS...")

            websocket_app = websocket.WebSocketApp(
                url,
                header=[f"User-Agent: {USER_AGENT}"],
                on_open=on_ais_open,
                on_message=on_ais_message,
                on_error=on_ais_error,
                on_close=on_ais_close
            )

            websocket_app.run_forever()

        except Exception as e:
            logging.error(f"❌ AIS client error: {e}")

        logging.info(f"⏱️  Reconnecting to AIS feed in {reconnect_delay} seconds...")
        time.sleep(reconnect_delay)

        # Exponential backoff for reconnection delay
        reconnect_delay = min(reconnect_delay * 1.5, max_reconnect_delay)

# --- Status Endpoint for Monitoring ---
@app.route('/status', methods=['GET'])
def get_status():
    """Provide system status information"""
    return {
        'active_gui_connections': active_connections,
        'vessels_being_tracked': len(vessel_tracks),
        'prediction_statistics': prediction_stats,
        'api_health': check_api_health(),
        'timestamp': time.time()
    }

# --- Main Application Entry Point ---
if __name__ == "__main__":
    logging.info("🚢 Starting Enhanced Maritime Anomaly Detection Streaming Server")
    logging.info(f"📊 Target API: {MODEL_API_URL}")
    logging.info(f"🌐 AIS Data Region: {BBOX}")
    
    # Verify API connectivity before starting
    if not check_api_health():
        logging.warning("⚠️  Warning: Prediction API not responding. Ensure app/api.py is running.")
    
    # Start AIS client in background thread
    ais_thread = threading.Thread(target=run_ais_client, daemon=True)
    ais_thread.start()
    logging.info("🚀 AIS client thread started")
    
    # Start Flask-SocketIO server for GUI communication
    try:
        logging.info("🖥️  Starting GUI streaming server on http://127.0.0.1:5003")
        socketio.run(app, host='0.0.0.0', port=5003, debug=False, allow_unsafe_werkzeug=True)
    except Exception as e:
        logging.error(f"❌ Failed to start GUI server: {e}")
        exit(1)
