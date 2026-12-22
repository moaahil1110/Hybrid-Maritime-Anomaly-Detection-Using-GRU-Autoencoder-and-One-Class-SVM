# live_client.py - Non-blocking 3-Channel AIS Streaming Client with Instant Spoofing, Dark-Ship Watchdog & Logging
import os
import sys
import math
import queue
import websocket
import json
import time
import requests
import logging
import threading
from pathlib import Path
from flask import Flask
from flask_socketio import SocketIO
from flask_cors import CORS
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from maritime_ad.config import (
    KNOTS_TO_MS, LIVE_MIN_STEP_S, MAX_SPEED_MS, SEQ_LEN, TRACK_GAP_S, UNDERWAY_GAP_SPEED_MS,
)
from maritime_ad.data import EARTH_RADIUS_M
from maritime_ad.events import LiveEventGrouper

# --- Enhanced Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - Client - %(levelname)s - %(message)s')
logging.getLogger('socketio').setLevel(logging.ERROR)
logging.getLogger('engineio').setLevel(logging.ERROR)
logging.getLogger('werkzeug').setLevel(logging.ERROR)

# --- Configuration ---
OPENWATERS_URL = "wss://ais.openwaters.io/v1/stream"
OPENWATERS_TOKEN = os.environ.get("OPENWATERS_TOKEN")
USER_AGENT = os.environ.get(
    "MARITIME_USER_AGENT",
    "maritime-anomaly-detector/2.0 (+https://github.com/moaahil1110/"
    "Hybrid-Maritime-Anomaly-Detection-Using-GRU-Autoencoder-and-One-Class-SVM)",
)
API_BASE = os.environ.get("MARITIME_API_URL", "http://127.0.0.1:5002").rstrip("/")
MODEL_API_URL = f"{API_BASE}/predict"
STEP_API_URL = f"{API_BASE}/predict/step"
GAP_API_URL = f"{API_BASE}/predict/gap"
HEALTH_CHECK_URL = f"{API_BASE}/health"

POINTS_PER_PREDICTION = SEQ_LEN + 1
HISTORY_KEEP_POINTS = 48  # keep up to ~8 hours of 10-min points for multi-hour behavioral scoring
BBOX = [float(v) for v in os.environ.get("MARITIME_BBOX", "5,72,15,82").split(",")]
POSITION_MESSAGES = {'PositionReport', 'StandardClassBPositionReport'}
STATIC_MESSAGES = {'ShipStaticData', 'StaticDataReport'}
SPEED_NOT_AVAILABLE = 102.3
HEADING_NOT_AVAILABLE = 511
VESSEL_TTL_S = 25 * 3600        # evict silent vessels after 25 h (covers full 1-24 h tactical dark reappearances)
GUI_POS_THROTTLE_S = 10.0       # smooth map updates without flooding browser
STEP_MIN_DELTA_S = 60.0         # minimum spacing between points in fast spoofing buffer (avoids 1-2 s GPS jitter)
GAP_RECHECK_S = 900.0           # re-check silent underway ships every 15 min until flagged or reappeared
FEED_STALE_S = 180.0            # pause dark-ship watchdog if whole AIS feed stalls > 3 min
RECONNECT_GRACE_S = 300.0       # pause watchdog for 5 min after reconnect so buffered ships catch up
RAW_LOG_PATH = os.environ.get("MARITIME_LIVE_LOG")      # optional JSONL path to record raw AIS for replay
ALERT_LOG_PATH = os.environ.get("MARITIME_ALERT_LOG")   # optional JSONL path to record alerts for human audit

# --- Setup Flask-SocketIO Server ---
app = Flask(__name__)
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# --- Thread-Safe Global State ---
state_lock = threading.Lock()
vessel_tracks = {}           # mmsi -> list of 10-min thinned points (up to HISTORY_KEEP_POINTS)
vessel_recent_raw = {}       # mmsi -> last 6 >=60s-spaced points for fast spoofing checks
vessel_static = {}           # mmsi -> {'vessel_type': ..., 'name': ...}
vessel_static_ts = {}        # mmsi -> wallclock time of last static metadata message (for TTL eviction)
vessel_last_seen = {}        # mmsi -> (epoch_s, last_point)
vessel_last_seen_wall = {}   # mmsi -> wallclock time when vessel's last position arrived
vessel_last_gui = {}         # mmsi -> last wallclock time vessel_position emitted
vessel_last_gap_check = {}   # mmsi -> last wallclock time /predict/gap was queued
vessel_dark_alerted = set()  # mmsi set that ALREADY produced a flagged dark-ship alert while silent
last_feed_msg_ts = 0.0       # wallclock time of most recent AIS event across the whole feed
last_reconnect_ts = 0.0      # wallclock time of most recent WebSocket open
reconnect_grace_until = 0.0  # wallclock time until which watchdog waits after reconnect or feed resume
feed_outage_intervals = []   # list of (outage_start_wall, outage_end_wall) excluded from vessel gap_s

event_grouper = LiveEventGrouper(merge_gap_s=TRACK_GAP_S, cooldown_s=600.0)
work_queue: queue.Queue = queue.Queue(maxsize=2000)
worker_http = requests.Session()
log_lock = threading.Lock()

active_connections = 0
prediction_stats = {
    'total_predictions': 0,
    'step_checks': 0,
    'dark_checks': 0,
    'anomalies_detected': 0,
    'events_created': 0,
    'vessels_tracked': 0,
    'api_errors': 0,
    'queue_drops': 0,
}


def _append_jsonl(path_str: str | None, record: dict) -> None:
    if not path_str:
        return
    p = Path(path_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    with log_lock:
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


def _parse_utc_iso(raw_ts: str) -> str:
    """Parse full fractional ISO timestamp and normalize to UTC without truncating sub-seconds."""
    s = str(raw_ts).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _parse_ts(ts_str: str) -> float:
    return datetime.fromisoformat(ts_str).timestamp()


def _implied_speed_ms(p0: dict, p1: dict, dt_s: float) -> float:
    if dt_s <= 0.0:
        return 0.0
    lat0, lon0 = math.radians(float(p0['latitude'])), math.radians(float(p0['longitude']))
    lat1, lon1 = math.radians(float(p1['latitude'])), math.radians(float(p1['longitude']))
    d_n = (lat1 - lat0) * EARTH_RADIUS_M
    d_lon = ((lon1 - lon0 + math.pi) % (2.0 * math.pi)) - math.pi
    d_e = d_lon * math.cos(0.5 * (lat0 + lat1)) * EARTH_RADIUS_M
    return math.hypot(d_n, d_e) / dt_s


def _near_bbox_edge(lat: float, lon: float, margin_deg: float = 0.25) -> bool:
    min_lat, min_lon, max_lat, max_lon = BBOX
    return (
        (lat - min_lat < margin_deg) or (max_lat - lat < margin_deg)
        or (lon - min_lon < margin_deg) or (max_lon - lon < margin_deg)
    )


@socketio.on('connect')
def handle_gui_connect():
    global active_connections
    with state_lock:
        active_connections += 1
        cnt = active_connections
    logging.info(f"🖥️  GUI Client connected. Active connections: {cnt}")


@socketio.on('disconnect')
def handle_gui_disconnect():
    global active_connections
    with state_lock:
        active_connections = max(0, active_connections - 1)
        cnt = active_connections
    logging.info(f"🖥️  GUI Client disconnected. Active connections: {cnt}")


def check_api_health():
    try:
        response = requests.get(HEALTH_CHECK_URL, timeout=5)
        if response.status_code == 200:
            logging.info("✅ Prediction API health check passed")
            return True
    except Exception:
        pass
    logging.warning("⚠️  Prediction API health check failed")
    return False


def _enqueue(job: dict) -> None:
    try:
        work_queue.put_nowait(job)
    except queue.Full:
        with state_lock:
            prediction_stats['queue_drops'] += 1


def _record_feed_activity(now: float) -> None:
    """Update feed heartbeat; record any stall/outage > FEED_STALE_S and start resume grace."""
    global last_feed_msg_ts, reconnect_grace_until
    if last_feed_msg_ts > 0.0 and (now - last_feed_msg_ts) > FEED_STALE_S:
        feed_outage_intervals.append((last_feed_msg_ts, now))
        cutoff = now - 48 * 3600
        feed_outage_intervals[:] = [(a, b) for a, b in feed_outage_intervals if b >= cutoff]
        reconnect_grace_until = max(reconnect_grace_until, now + RECONNECT_GRACE_S)
    if now > last_feed_msg_ts:
        last_feed_msg_ts = now


def _outage_overlap_s(t0: float, t1: float) -> float:
    """Total wallclock seconds within [t0, t1] during which the AIS feed itself was down/stalled."""
    if t1 <= t0 or not feed_outage_intervals:
        return 0.0
    total = 0.0
    for a, b in feed_outage_intervals:
        lo = max(t0, a)
        hi = min(t1, b)
        if hi > lo:
            total += hi - lo
    return total


def _handle_prediction_result(mmsi, point: dict, result: dict, api_time_ms: float, kind: str) -> None:
    is_anom = bool(result.get('is_anomaly', False))
    score = float(result.get('hybrid_score', 0.0))
    reason = result.get('reason', 'Normal')
    channels_dict = result.get('channels') or {}
    checked_channels = list(channels_dict.keys())
    triggered = result.get('triggered_channels') or ([kind] if is_anom else [])
    ts = _parse_ts(point['timestamp'])

    event_dict = None
    should_notify = (not is_anom) and (kind != 'gap')
    if is_anom:
        with state_lock:
            prediction_stats['anomalies_detected'] += 1
            if kind == 'gap':
                # Mark alerted ONLY once /predict/gap actually flags the silence!
                vessel_dark_alerted.add(mmsi)
            ev, should_notify = event_grouper.update(mmsi, ts, score, triggered)
            if ev.n_alerts == 1:
                prediction_stats['events_created'] += 1
            event_dict = ev.to_dict()
        _append_jsonl(ALERT_LOG_PATH, {
            'logged_at': time.time(), 'kind': kind, 'mmsi': mmsi, 'point': point,
            'score': score, 'reason': reason, 'channels': channels_dict, 'event': event_dict,
        })
        if should_notify:
            logging.warning(f"🚨 ANOMALY ({kind}) - MMSI {mmsi} | Score: {score:.3f} | {reason}")
    elif kind == 'full':
        logging.info(f"✅ Normal behavior - MMSI {mmsi} | Score: {score:.3f}")

    if should_notify or kind == 'full':
        socketio.emit('update', {
            'kind': kind,
            'mmsi': mmsi,
            'point': point,
            'is_anomaly': is_anom,
            'hybrid_score': score,
            'reason': reason,
            'triggered_channels': triggered,
            'checked_channels': checked_channels,
            'channels': channels_dict,
            'event': event_dict,
            'scoring_breakdown': result.get('scoring_breakdown', {}),
            'performance': {'api_response_time_ms': round(api_time_ms, 2)},
            'timestamp': time.time(),
        })


def api_worker():
    """Dedicated background worker so HTTP scoring calls never stall the WebSocket stream."""
    while True:
        job = work_queue.get()
        try:
            kind = job['kind']
            mmsi = job['mmsi']
            t0 = time.time()
            if kind == 'full':
                resp = worker_http.post(
                    MODEL_API_URL,
                    json={'mmsi': mmsi, 'points': job['points'], 'bbox': BBOX},
                    timeout=10,
                )
                with state_lock:
                    prediction_stats['total_predictions'] += 1
            elif kind == 'step':
                resp = worker_http.post(
                    STEP_API_URL,
                    json={
                        'mmsi': mmsi,
                        'points': job['points'],
                        'bbox': BBOX,
                        'outage_s': float(job.get('outage_s', 0.0)),
                    },
                    timeout=5,
                )
                with state_lock:
                    prediction_stats['step_checks'] += 1
            elif kind == 'gap':
                resp = worker_http.post(GAP_API_URL, json=job['payload'], timeout=5)
                with state_lock:
                    prediction_stats['dark_checks'] += 1
            else:
                continue

            api_ms = (time.time() - t0) * 1000
            if resp.status_code == 200:
                _handle_prediction_result(mmsi, job['point'], resp.json(), api_ms, kind)
            else:
                with state_lock:
                    prediction_stats['api_errors'] += 1
                logging.error(f"❌ API Error ({kind}) for MMSI {mmsi}: HTTP {resp.status_code}")
        except Exception as e:
            with state_lock:
                prediction_stats['api_errors'] += 1
            logging.error(f"❌ Worker error for MMSI {job.get('mmsi')}: {e}")
        finally:
            work_queue.task_done()


def run_watchdog_sweep(now: float | None = None) -> list[dict]:
    """Single sweep of the dark-ship & TTL watchdog (extracted for deterministic unit testing).

    Skips queueing dark-ship gap checks if the whole AIS feed is stale (> FEED_STALE_S)
    or within RECONNECT_GRACE_S of a WebSocket reconnect so feed outages never cause
    false-alarm storms. Re-checks silent underway ships every GAP_RECHECK_S until flagged.
    """
    now = time.time() if now is None else float(now)
    queued_jobs = []
    with state_lock:
        feed_healthy = (
            last_feed_msg_ts > 0.0
            and (now - last_feed_msg_ts) <= FEED_STALE_S
            and (now - last_reconnect_ts) >= RECONNECT_GRACE_S
            and now >= reconnect_grace_until
        )
        stale_mmsis = []
        for mmsi, (last_t, pt) in list(vessel_last_seen.items()):
            wall_t = vessel_last_seen_wall.get(mmsi, last_t)
            raw_gap_s = now - last_t
            if raw_gap_s > VESSEL_TTL_S:
                stale_mmsis.append(mmsi)
                continue
            if not feed_healthy:
                continue
            # Exclude whole-feed outage/stall intervals from vessel silence duration
            effective_gap_s = max(0.0, raw_gap_s - _outage_overlap_s(wall_t, now))
            if (
                TRACK_GAP_S < effective_gap_s <= 24 * 3600
                and mmsi not in vessel_dark_alerted
                and (now - vessel_last_gap_check.get(mmsi, 0.0)) >= GAP_RECHECK_S
            ):
                spd_ms = float(pt.get('speed', 0.0)) * KNOTS_TO_MS
                nav_st = int(pt.get('nav_status', -1))
                if spd_ms >= UNDERWAY_GAP_SPEED_MS and nav_st not in (1, 5):
                    vessel_last_gap_check[mmsi] = now
                    queued_jobs.append({
                        'kind': 'gap',
                        'mmsi': mmsi,
                        'point': pt,
                        'payload': {
                            'mmsi': mmsi,
                            'gap_s': effective_gap_s,
                            'speed_knots': pt['speed'],
                            'latitude': pt['latitude'],
                            'longitude': pt['longitude'],
                            'nav_status': nav_st,
                            'near_edge': _near_bbox_edge(pt['latitude'], pt['longitude']),
                        },
                    })

        for mmsi in stale_mmsis:
            vessel_tracks.pop(mmsi, None)
            vessel_recent_raw.pop(mmsi, None)
            vessel_static.pop(mmsi, None)
            vessel_static_ts.pop(mmsi, None)
            vessel_last_seen.pop(mmsi, None)
            vessel_last_seen_wall.pop(mmsi, None)
            vessel_last_gui.pop(mmsi, None)
            vessel_last_gap_check.pop(mmsi, None)
            vessel_dark_alerted.discard(mmsi)
        # Also evict static-only vessels that never sent a position message
        for mmsi in list(vessel_static.keys()):
            if mmsi not in vessel_last_seen and (now - vessel_static_ts.get(mmsi, 0.0)) > VESSEL_TTL_S:
                vessel_static.pop(mmsi, None)
                vessel_static_ts.pop(mmsi, None)
        event_grouper.evict_older_than(now - VESSEL_TTL_S)

    for job in queued_jobs:
        _enqueue(job)
    return queued_jobs


def dark_ship_and_ttl_watchdog():
    """Periodically sweep for underway dark ships and evict stale vessels."""
    while True:
        time.sleep(60)
        run_watchdog_sweep()


def process_vessel_data(ais_point: dict, now: float | None = None):
    """Ingest one validated AIS point: smooth map update + 60 s-spaced spoofing check + 10-min window tracking."""
    global last_feed_msg_ts
    mmsi = ais_point.get('mmsi')
    if not mmsi:
        return

    pt_ts = _parse_ts(ais_point['timestamp'])
    now = time.time() if now is None else float(now)

    with state_lock:
        _record_feed_activity(now)
        meta = vessel_static.get(mmsi)
        if meta and 'vessel_type' in meta:
            ais_point['vessel_type'] = meta['vessel_type']

        if mmsi not in vessel_tracks:
            vessel_tracks[mmsi] = []
            vessel_recent_raw[mmsi] = []
            prediction_stats['vessels_tracked'] += 1
            logging.info(f"📡 New vessel tracked: MMSI {mmsi}")

        # Ignore out-of-order or duplicate timestamps from upstream feed
        prev_seen = vessel_last_seen.get(mmsi)
        if prev_seen is not None and pt_ts <= prev_seen[0]:
            return
        prev_wall_t = vessel_last_seen_wall.get(mmsi, prev_seen[0] if prev_seen is not None else now)

        vessel_dark_alerted.discard(mmsi)
        vessel_last_gap_check.pop(mmsi, None)
        vessel_last_seen[mmsi] = (pt_ts, ais_point)
        vessel_last_seen_wall[mmsi] = now

        # 1. Fast spoofing / reappearance check with >= STEP_MIN_DELTA_S (60 s) spacing to avoid 1-2 s GPS jitter,
        #    while still checking immediate hard-physics violations (impossible speed / moored-moving / post-gap).
        #    Exclude whole-feed outage overlap so resuming after an AIS outage never fires false dark-ship storms.
        raw_buf = vessel_recent_raw[mmsi]
        spd_ms = float(ais_point.get('speed', 0.0)) * KNOTS_TO_MS
        nav_st = int(ais_point.get('nav_status', -1))
        hard_trigger = (spd_ms > MAX_SPEED_MS) or (nav_st in (1, 5) and spd_ms > 2.5)

        step_snapshot = None
        step_outage_s = 0.0
        if not raw_buf:
            raw_buf.append(ais_point)
        else:
            dt_raw = pt_ts - _parse_ts(raw_buf[-1]['timestamp'])
            outage_overlap = _outage_overlap_s(prev_wall_t, now)
            effective_dt = max(0.0, dt_raw - outage_overlap)
            reappeared_after_gap = dt_raw > TRACK_GAP_S
            if reappeared_after_gap and effective_dt <= TRACK_GAP_S:
                # Gap was caused by a feed outage, not ship silence: reset buffer so we never
                # send an outage-spanning pair as a fake dark transit, while still catching teleports.
                prev_pt = raw_buf[-1]
                raw_buf[:] = [ais_point]
                cross_outage_teleport = _implied_speed_ms(prev_pt, ais_point, dt_raw) > MAX_SPEED_MS
                if hard_trigger or cross_outage_teleport:
                    step_snapshot = [prev_pt, ais_point]
                    step_outage_s = dt_raw
            elif dt_raw >= STEP_MIN_DELTA_S or reappeared_after_gap:
                raw_buf.append(ais_point)
                if len(raw_buf) > 6:
                    raw_buf.pop(0)
                step_snapshot = list(raw_buf)
                if reappeared_after_gap:
                    step_outage_s = outage_overlap
            elif hard_trigger:
                # Score immediate hard-physics contradiction without polluting the 60 s spacing buffer
                step_snapshot = list(raw_buf) + [ais_point]

        # 2. Smooth GUI position emit (every ~10s, not frozen for 10 min)
        emit_gui = (now - vessel_last_gui.get(mmsi, 0.0)) >= GUI_POS_THROTTLE_S
        if emit_gui:
            vessel_last_gui[mmsi] = now

        # 3. 10-min thinned track buffer for full GRU + multi-hour behavioral scoring
        track = vessel_tracks[mmsi]
        add_to_track = (not track) or ((pt_ts - _parse_ts(track[-1]['timestamp'])) >= LIVE_MIN_STEP_S)

        full_snapshot = None
        if add_to_track:
            track.append(ais_point)
            if len(track) > HISTORY_KEEP_POINTS:
                track.pop(0)
            contig = 1
            for i in range(len(track) - 1, 0, -1):
                if (_parse_ts(track[i]['timestamp']) - _parse_ts(track[i - 1]['timestamp'])) <= TRACK_GAP_S:
                    contig += 1
                else:
                    break
            if contig >= POINTS_PER_PREDICTION:
                full_snapshot = list(track)

        track_len = len(track)

    if emit_gui:
        socketio.emit('vessel_position', {
            'mmsi': mmsi, 'point': ais_point, 'track_length': track_len, 'timestamp': now,
        })

    if step_snapshot is not None:
        _enqueue({'kind': 'step', 'mmsi': mmsi, 'point': ais_point, 'points': step_snapshot, 'outage_s': step_outage_s})
    if full_snapshot is not None:
        _enqueue({'kind': 'full', 'mmsi': mmsi, 'point': ais_point, 'points': full_snapshot})


def on_ais_message(ws, message):
    try:
        event = json.loads(message)
        if event.get('type') != 'event':
            if event.get('type') == 'error':
                logging.error(f"🌐 AIS feed error: {event}")
            return

        _append_jsonl(RAW_LOG_PATH, event)
        msg_type = event.get('msg_type')
        mmsi = event.get('mmsi')
        report = event.get('message') or {}

        # Capture free ShipStaticData (vessel type, name) for vessel-class awareness
        if msg_type in STATIC_MESSAGES and mmsi:
            vtype = report.get('Type') or report.get('ShipType') or event.get('ship_type')
            name = report.get('Name') or event.get('name')
            now = time.time()
            with state_lock:
                _record_feed_activity(now)
                rec = vessel_static.setdefault(mmsi, {})
                if vtype is not None:
                    rec['vessel_type'] = vtype
                if name:
                    rec['name'] = str(name).strip()
                vessel_static_ts[mmsi] = now
            return

        if msg_type not in POSITION_MESSAGES:
            return

        sog, cog = report.get('Sog'), report.get('Cog')
        heading = report.get('TrueHeading', HEADING_NOT_AVAILABLE)
        nav_status = report.get('NavigationalStatus', -1)
        if sog is None or cog is None or sog >= SPEED_NOT_AVAILABLE or cog >= 360:
            return

        vessel_point = {
            'mmsi': mmsi,
            'timestamp': _parse_utc_iso(event['time']),
            'latitude': float(event['lat']),
            'longitude': float(event['lon']),
            'speed': float(sog),
            'course': float(cog),
            'heading': float(HEADING_NOT_AVAILABLE if heading is None else heading),
            'nav_status': int(nav_status) if nav_status is not None else -1,
        }

        if (vessel_point['mmsi']
                and -90 <= vessel_point['latitude'] <= 90
                and -180 <= vessel_point['longitude'] <= 180):
            process_vessel_data(vessel_point)

    except json.JSONDecodeError:
        logging.error("❌ Invalid JSON in AIS message")
    except Exception as e:
        logging.error(f"❌ AIS message processing error: {e}")


def on_ais_error(ws, error):
    if not isinstance(error, websocket.WebSocketConnectionClosedException):
        logging.error(f"🌐 AIS WebSocket Error: {error}")


def on_ais_close(ws, close_status_code, close_msg):
    logging.warning(f"🌐 AIS connection closed - Code: {close_status_code}, Message: {close_msg}")


def on_ais_open(ws):
    global last_reconnect_ts, reconnect_grace_until
    now = time.time()
    with state_lock:
        last_reconnect_ts = now
        reconnect_grace_until = max(reconnect_grace_until, now + RECONNECT_GRACE_S)
    logging.info("🌐 Open Waters AIS WebSocket connection established")
    ws.send(json.dumps({"type": "subscribe", "bbox": [BBOX]}))
    logging.info(f"📡 Subscribed to AIS data for region: {BBOX}")


def run_ais_client():
    reconnect_delay = 10
    max_reconnect_delay = 300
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
                on_close=on_ais_close,
            )
            websocket_app.run_forever()
        except Exception as e:
            logging.error(f"❌ AIS client error: {e}")
        logging.info(f"⏱️  Reconnecting to AIS feed in {reconnect_delay} seconds...")
        time.sleep(reconnect_delay)
        reconnect_delay = min(reconnect_delay * 1.5, max_reconnect_delay)


@app.route('/status', methods=['GET'])
def get_status():
    with state_lock:
        n_tracked = len(vessel_tracks)
        stats_copy = dict(prediction_stats)
        conns = active_connections
    return {
        'active_gui_connections': conns,
        'vessels_being_tracked': n_tracked,
        'queue_depth': work_queue.qsize(),
        'prediction_statistics': stats_copy,
        'api_health': check_api_health(),
        'timestamp': time.time(),
    }


if __name__ == "__main__":
    logging.info("🚢 Starting 3-Channel Maritime Anomaly Detection Streaming Server")
    logging.info(f"📊 Target API: {API_BASE} | Region BBOX: {BBOX}")
    if RAW_LOG_PATH:
        logging.info(f"📝 Recording raw AIS stream to {RAW_LOG_PATH}")
    if ALERT_LOG_PATH:
        logging.info(f"📝 Recording alerts to {ALERT_LOG_PATH}")

    check_api_health()
    threading.Thread(target=api_worker, daemon=True).start()
    threading.Thread(target=dark_ship_and_ttl_watchdog, daemon=True).start()
    threading.Thread(target=run_ais_client, daemon=True).start()

    try:
        logging.info("🖥️  Starting GUI streaming server on http://127.0.0.1:5003")
        socketio.run(app, host='0.0.0.0', port=5003, debug=False, allow_unsafe_werkzeug=True)
    except Exception as e:
        logging.error(f"❌ Failed to start GUI server: {e}")
        exit(1)
