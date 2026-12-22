"""End-to-end run of both training scripts on a tiny synthetic dataset (about a minute)."""
import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from conftest import make_tracks
from maritime_ad.data import load_ais, split_by_vessel

ROOT = Path(__file__).resolve().parent.parent


def run(script, env, *args, expect_ok=True):
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args],
                            env=env, capture_output=True, text=True, timeout=600)
    if expect_ok:
        assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    else:
        assert result.returncode != 0, "expected script to fail but it exited 0"
    return result


def test_training_scripts_produce_api_artifacts(tmp_path):
    csv = tmp_path / "training_set.csv"
    tracks = make_tracks([200] * 30).rename(columns={"latitude": "lat", "longitude": "lon"})
    tracks.sample(frac=1.0, random_state=0).to_csv(csv, index=False)

    models, results = tmp_path / "models", tmp_path / "results"
    env = {**os.environ, "MARITIME_DATA_CSV": str(csv), "MARITIME_MODEL_DIR": str(models),
           "MARITIME_RESULTS_DIR": str(results), "TF_CPP_MIN_LOG_LEVEL": "3"}

    run("train_autoencoder.py", env, "--epochs", "1", "--sample-vessels", "0.8")
    run("train_detector.py", env, "--svm-train-samples", "500", "--eval-samples", "1000")

    for name in ("gru_encoder.keras", "final_data_scaler.pkl", "behavior_model.pkl", "context_model.pkl",
                 "final_autoencoder_model.keras", "training_config.json", "detector_config.json"):
        assert (models / name).exists(), name
    assert json.loads((models / "training_config.json").read_text())["sample_vessels"] == 0.8

    detector = json.loads((models / "detector_config.json").read_text())
    assert detector["version"] == 2
    assert set(detector["calibrators"]) >= {"spoofing", "behavior_ae", "behavior_mh", "behavior_turn", "behavior", "dark_ship", "dark_ship_active"}
    assert detector["hybrid_threshold"] > 0 and detector["reconstruction_threshold"] > 0
    metrics = json.loads((results / "detector_metrics.json").read_text())
    assert 0 < metrics["test_anomaly_share"] < 0.3
    assert set(metrics["test"]) == {"reconstruction", "one_class_svm", "physics_rule", "hybrid"}
    assert set(metrics["v2_suites"]) == {"suite1_spoofing", "suite2_behavior_physics_valid", "suite3_dark_ship"}
    assert (results / "detector_evaluation.png").exists()
    assert (results / "autoencoder_loss.png").exists()

    api_check = """
import json, sys
sys.path.insert(0, 'app')
from api import app
from conftest import straight_track
points = straight_track(11, speed=5.0)
points['speed'] = points['speed'] / 0.514444
points['timestamp'] = points['timestamp'].astype(str)
body = {'mmsi': 123, 'points': points.drop(columns='mmsi').to_dict(orient='records')}
client = app.test_client()
ok = client.post('/predict', json=body)
assert ok.status_code == 200, ok.get_json()
ok_json = ok.get_json()
assert set(ok_json['channels']) == {'spoofing', 'behavior', 'dark_ship'}
print(json.dumps(ok_json))
assert client.post('/predict', json={'points': body['points'][:5]}).status_code == 400
assert client.post('/predict', json={'points': [{'latitude': 1}] * 11}).status_code == 400
assert client.post('/predict', data='not json', content_type='application/json').status_code == 400
spoofed = dict(body, points=[dict(p, speed=p['speed'] + 25) for p in body['points']])
print(json.dumps(client.post('/predict', json=spoofed).get_json()))
too_fast = dict(body, points=body['points'][:-1] + [dict(body['points'][-1], speed=90.0)])
response = client.post('/predict', json=too_fast)
assert response.status_code == 200, response.get_json()
print(json.dumps(response.get_json()))
# Instant 2-point /predict/step check (no 100-minute cold start!)
step_spoof = {'mmsi': 123, 'points': [body['points'][0], dict(body['points'][1], speed=80.0)]}
step_res = client.post('/predict/step', json=step_spoof)
assert step_res.status_code == 200 and step_res.get_json()['channels']['spoofing']['flagged'], step_res.get_json()
# Active dark-ship /predict/gap check + malformed payload validation (400, not 500 or 200)
gap_res = client.post('/predict/gap', json={'mmsi': 123, 'gap_s': 14400, 'speed_knots': 12.0, 'latitude': 59.0, 'longitude': 21.0})
assert gap_res.status_code == 200 and gap_res.get_json()['channels']['dark_ship']['raw'] > 1.0, gap_res.get_json()
assert client.post('/predict/gap', json=[]).status_code == 400
assert client.post('/predict/gap', json={}).status_code == 400
assert client.post('/predict/gap', json={'gap_s': 'bad', 'speed_knots': 10, 'latitude': 10, 'longitude': 75}).status_code == 400
# Old gap earlier in buffer must NOT re-alert on later normal points (12 pts: 1 old pt + 11 normal pts)
old_pt = dict(body['points'][0], timestamp='2017-12-31T18:00:00+00:00')
pts_with_old_gap = [old_pt] + [dict(p) for p in body['points']]
old_gap_res = client.post('/predict', json={'mmsi': 123, 'points': pts_with_old_gap})
assert old_gap_res.status_code == 200 and not old_gap_res.get_json()['channels']['dark_ship']['flagged'], old_gap_res.get_json()
# Stale pre-gap spoofing must NOT re-fire when a clean point arrives 3 hours later
reappear_pt = dict(body['points'][1], timestamp='2018-01-01T03:10:00+00:00', speed=10.0)
stale_step = client.post('/predict/step', json={'mmsi': 123, 'points': [body['points'][0], dict(body['points'][1], speed=80.0), reappear_pt]})
assert stale_step.status_code == 200 and not stale_step.get_json()['channels']['spoofing']['flagged'], stale_step.get_json()
# Cross-gap teleport (> 30 m/s implied speed across >1 h gap, including 31 m/s just above 30) MUST flag spoofing
teleport_pt = dict(reappear_pt, latitude=reappear_pt['latitude'] + 3.02)  # ~335 km in 3 h = ~31 m/s
tp_res = client.post('/predict/step', json={'mmsi': 123, 'points': [body['points'][0], body['points'][1], teleport_pt]})
assert tp_res.status_code == 200 and tp_res.get_json()['channels']['spoofing']['flagged'], tp_res.get_json()
# outage_s excludes feed outage duration from dark-ship scoring (and scales DR offset proportionally for >1 h remaining silence)
outage_pt = dict(body['points'][1], timestamp='2018-01-01T09:10:00+00:00', latitude=body['points'][1]['latitude'] + 1.8)
out_res = client.post('/predict/step', json={'mmsi': 123, 'points': [body['points'][1], outage_pt], 'outage_s': 32400})
assert out_res.status_code == 200 and out_res.get_json()['channels']['dark_ship']['raw'] == 0.0, out_res.get_json()
# 10.1 h gap with 9 h outage (1.1 h real silence): verify course_change & speed_change contributions scale by ~0.11
base_10h = dict(body['points'][1], timestamp='2018-01-01T10:16:00+00:00', latitude=body['points'][1]['latitude'] + 1.5, longitude=body['points'][1]['longitude'] + 0.6)
turn_10h = dict(base_10h, course=(body['points'][1]['course'] + 75.0) % 360.0)
spd_10h = dict(base_10h, speed=body['points'][1]['speed'] + 20.0)
raw_base_0 = client.post('/predict/step', json={'mmsi': 123, 'points': [body['points'][1], base_10h], 'outage_s': 0}).get_json()['channels']['dark_ship']['raw']
raw_turn_0 = client.post('/predict/step', json={'mmsi': 123, 'points': [body['points'][1], turn_10h], 'outage_s': 0}).get_json()['channels']['dark_ship']['raw']
raw_spd_0 = client.post('/predict/step', json={'mmsi': 123, 'points': [body['points'][1], spd_10h], 'outage_s': 0}).get_json()['channels']['dark_ship']['raw']
raw_base_out = client.post('/predict/step', json={'mmsi': 123, 'points': [body['points'][1], base_10h], 'outage_s': 32400}).get_json()['channels']['dark_ship']['raw']
res_turn_out = client.post('/predict/step', json={'mmsi': 123, 'points': [body['points'][1], turn_10h], 'outage_s': 32400}).get_json()
raw_turn_out = res_turn_out['channels']['dark_ship']['raw']
raw_spd_out = client.post('/predict/step', json={'mmsi': 123, 'points': [body['points'][1], spd_10h], 'outage_s': 32400}).get_json()['channels']['dark_ship']['raw']
assert (raw_turn_0 - raw_base_0) > 0.05 and (raw_turn_out - raw_base_out) < 0.2 * (raw_turn_0 - raw_base_0), (raw_turn_0 - raw_base_0, raw_turn_out - raw_base_out)
assert (raw_spd_0 - raw_base_0) > 0.05 and (raw_spd_out - raw_base_out) < 0.2 * (raw_spd_0 - raw_base_0), (raw_spd_0 - raw_base_0, raw_spd_out - raw_base_out)
assert raw_turn_out < raw_turn_0 and not res_turn_out['channels']['dark_ship']['flagged'], res_turn_out
assert client.post('/predict/step', json={'mmsi': 123, 'points': body['points'][:2], 'outage_s': -10}).status_code == 400
assert client.post('/predict/step', json={'mmsi': 123, 'points': body['points'][:2], 'outage_s': 'bad'}).status_code == 400
assert client.post('/predict/step', json={'mmsi': 123, 'points': body['points'][:2], 'outage_s': True}).status_code == 400
assert client.post('/predict/step', json={'mmsi': 123, 'points': body['points'][:2], 'outage_s': 10**400}).status_code == 400
# Infinite / overflow speeds and huge ints / bad nav_status inside points must never 500 or emit JSON Infinity
for bad_pt in (
    dict(body['points'][1], speed='inf'),
    dict(body['points'][1], speed=1e308),
    dict(body['points'][1], speed=10**400),
    dict(body['points'][1], latitude=10**400),
):
    assert client.post('/predict/step', json={'mmsi': 123, 'points': [body['points'][0], bad_pt]}).status_code == 422
assert client.post('/predict/step', json={'mmsi': 123, 'points': [body['points'][0], dict(body['points'][1], nav_status='inf')]}).status_code == 200
assert client.post('/predict/step', json={'mmsi': 123, 'points': [body['points'][0], dict(body['points'][1], nav_status=10**400)]}).status_code == 200
# Booleans, non-finite numbers, 400-digit ints, and non-bool near_edge must return 400 across /predict/gap and bbox
assert client.post('/predict/gap', json={'gap_s': True, 'speed_knots': 10, 'latitude': 10, 'longitude': 75}).status_code == 400
assert client.post('/predict/gap', json={'gap_s': 7200, 'speed_knots': False, 'latitude': 10, 'longitude': 75}).status_code == 400
assert client.post('/predict/gap', json={'gap_s': 7200, 'speed_knots': 10, 'latitude': 10, 'longitude': 75, 'nav_status': True}).status_code == 400
assert client.post('/predict/gap', json={'gap_s': 'inf', 'speed_knots': 10, 'latitude': 10, 'longitude': 75}).status_code == 400
assert client.post('/predict/gap', json={'gap_s': 10**400, 'speed_knots': 10, 'latitude': 10, 'longitude': 75}).status_code == 400
assert client.post('/predict/gap', json={'gap_s': 7200, 'speed_knots': 10, 'latitude': 10, 'longitude': 75, 'near_edge': 'false'}).status_code == 400
assert client.post('/predict/step', json={'mmsi': 123, 'points': body['points'][:2], 'bbox': [True, 1, 2, 3]}).status_code == 400
# 11 pre-gap points + 1 isolated post-gap point must return 422 on /predict (never re-score stale pre-gap window)
stale_full = client.post('/predict', json={'mmsi': 123, 'points': list(body['points']) + [dict(body['points'][-1], timestamp='2018-01-01T06:00:00+00:00')]})
assert stale_full.status_code == 422, stale_full.get_json()
# Non-numeric bbox must return 400 (not 500)
assert client.post('/predict/step', json={'mmsi': 123, 'points': body['points'][:2], 'bbox': ['a', 1, 2, 3]}).status_code == 400
assert client.post('/predict', json={'mmsi': 123, 'points': body['points'], 'bbox': [1, 2, 'bad', 4]}).status_code == 400
"""
    result = subprocess.run([sys.executable, "-c", api_check], env={**env, "PYTHONPATH": str(ROOT / "tests")},
                            cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    normal, spoofed, too_fast = (json.loads(line) for line in result.stdout.strip().splitlines()[-3:])
    assert normal["scoring_breakdown"]["physics_score"] < 0.5, "knots were not converted to m/s"
    assert spoofed["is_anomaly"]
    assert too_fast["is_anomaly"], "a 90-knot report must be scored, not dropped"

    local = tmp_path / "local.csv"
    make_tracks([60] * 10, seed=1).rename(columns={"latitude": "lat", "longitude": "lon"}).to_csv(local, index=False)
    run("calibrate_region.py", env, "testsea", str(local), "--flag-rate", "0.05")
    region = json.loads((models / "detector_config.json").read_text())["regions"]["testsea"]
    assert region["windows"] == 10 * (60 - 1 - 9) and region["flag_rate"] == 0.05
    assert region["dark_ship_fallback"] == "base"

    health_check = "import sys; sys.path.insert(0, 'app'); from api import app; print(app.test_client().get('/health').get_json()['hybrid_threshold'])"
    result = subprocess.run([sys.executable, "-c", health_check], env={**env, "MARITIME_REGION": "testsea"},
                            cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    assert float(result.stdout.strip().splitlines()[-1]) == region["hybrid_threshold"], "MARITIME_REGION was ignored"

    # Fine-tuning with Baltic replay, physics-glitch filtering, validation-only calibration, and regional evaluation
    local_ft = tmp_path / "local_ft.csv"
    local_tracks = make_tracks([80] * 15, seed=7).rename(columns={"latitude": "lat", "longitude": "lon"})
    # Plant one wild speed glitch per vessel to verify training-side physics filtering
    local_tracks.loc[local_tracks.groupby("mmsi").cumcount() == 20, "speed"] = 29.0
    local_tracks.to_csv(local_ft, index=False)

    ft_models = tmp_path / "models_ft"
    ft_env = {**env, "MARITIME_MODEL_DIR": str(ft_models)}
    # Refuses accidental in-place overwrite of base model without --overwrite-base
    run("finetune_autoencoder.py", env, str(local_ft),
        "--base-model-dir", str(models), "--out-model-dir", str(models),
        "--epochs", "1", expect_ok=False)

    run("finetune_autoencoder.py", ft_env, str(local_ft),
        "--base-model-dir", str(models), "--out-model-dir", str(ft_models),
        "--epochs", "2", "--batch-size", "64", "--seed", "19")
    ft_cfg_noreplay = json.loads((ft_models / "training_config.json").read_text())
    assert ft_cfg_noreplay["finetune"]["replay_windows"] == 0
    assert ft_cfg_noreplay["finetune"]["local_seed"] == 19

    run("finetune_autoencoder.py", ft_env, str(local_ft),
        "--base-model-dir", str(models), "--out-model-dir", str(ft_models),
        "--epochs", "2", "--batch-size", "64", "--replay-ratio", "1.0", "--seed", "19")

    for name in ("gru_encoder.keras", "final_data_scaler.pkl",
                 "final_autoencoder_model.keras", "training_config.json"):
        assert (ft_models / name).exists(), name
    assert (results / "finetune_loss.png").exists()

    ft_cfg = json.loads((ft_models / "training_config.json").read_text())
    assert ft_cfg["sample_vessels"] == 0.8
    assert ft_cfg["finetune"]["local_train_vessels"] == 9
    assert ft_cfg["finetune"]["local_val_vessels"] == 3
    assert ft_cfg["finetune"]["local_test_vessels"] == 3
    assert len(ft_cfg["finetune"]["local_train_mmsis"]) == 9
    assert len(ft_cfg["finetune"]["local_val_mmsis"]) == 3
    assert not (set(ft_cfg["finetune"]["local_train_mmsis"]) & set(ft_cfg["finetune"]["local_val_mmsis"]))
    assert ft_cfg["finetune"]["replay_windows"] > 0
    assert ft_cfg["finetune"]["physics_filter_scope"] == "all_steps"
    # Each of the 9 training vessels has 1 interior glitch that touches 10 windows
    assert ft_cfg["finetune"]["dropped_physics_glitches"] >= 9 * 10

    consistency_check = f"""
import joblib, numpy as np, tensorflow as tf
base_s = joblib.load({str(models / 'final_data_scaler.pkl')!r})
ft_s = joblib.load({str(ft_models / 'final_data_scaler.pkl')!r})
np.testing.assert_allclose(base_s.mean_, ft_s.mean_)
np.testing.assert_allclose(base_s.scale_, ft_s.scale_)
base_ae = tf.keras.models.load_model({str(models / 'final_autoencoder_model.keras')!r})
ae = tf.keras.models.load_model({str(ft_models / 'final_autoencoder_model.keras')!r})
assert any(not np.allclose(a, b) for a, b in zip(base_ae.get_weights(), ae.get_weights())), "weights did not change"
enc = tf.keras.models.load_model({str(ft_models / 'gru_encoder.keras')!r})
from maritime_ad import config
x = np.zeros((4, config.SEQ_LEN, len(config.FEATURES)), dtype=np.float32)
enc_from_ae = tf.keras.Model(ae.input, ae.get_layer('encoder').output)
np.testing.assert_allclose(enc.predict(x, verbose=0), enc_from_ae.predict(x, verbose=0), atol=1e-5)
"""
    result = subprocess.run([sys.executable, "-c", consistency_check], env=ft_env,
                            cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]

    run("train_detector.py", ft_env, "--svm-train-samples", "500", "--eval-samples", "1000")
    # Infers local_seed=19 automatically from training_config.json
    run("calibrate_region.py", ft_env, "testocean", str(local_ft), "--split", "val", "--flag-rate", "0.05")
    ft_region = json.loads((ft_models / "detector_config.json").read_text())["regions"]["testocean"]
    assert ft_region["vessels"] == 3 and ft_region["windows"] == 3 * (80 - 1 - 9)

    # Leakage guards: wrong seed or appended vessels must fail loudly
    run("calibrate_region.py", ft_env, "badseed", str(local_ft), "--split", "val", "--seed", "99", expect_ok=False)
    run("evaluate_region.py", ft_env, str(local_ft), "--model-dir", str(ft_models), "--seed", "99", expect_ok=False)
    drifted_csv = tmp_path / "local_ft_drifted.csv"
    extra = make_tracks([80] * 3, seed=77).rename(columns={"latitude": "lat", "longitude": "lon"})
    extra["mmsi"] += 900_000
    pd.concat([local_tracks, extra], ignore_index=True).to_csv(drifted_csv, index=False)
    run("evaluate_region.py", ft_env, str(drifted_csv), "--model-dir", str(ft_models), expect_ok=False)

    eval_out = tmp_path / "region_eval.json"
    run("evaluate_region.py", ft_env, str(local_ft), "--model-dir", str(ft_models), "--out-json", str(eval_out))
    ev = json.loads(eval_out.read_text())
    assert ev["normal"]["vessels"] == 3
    assert "hybrid_baltic" in ev["synthetic_anomalies"] and "hybrid_regional" in ev["synthetic_anomalies"]
    assert 0.0 <= ev["synthetic_anomalies"]["hybrid_baltic"]["pr_auc"] <= 1.0

    # --all-vessels --exclude-csv keeps only unseen vessels (3 test + 3 extra = 6)
    eval_excl_out = tmp_path / "region_eval_excl.json"
    run("evaluate_region.py", ft_env, str(drifted_csv), "--model-dir", str(ft_models),
        "--all-vessels", "--exclude-csv", str(local_ft), "--out-json", str(eval_excl_out))
    ev_excl = json.loads(eval_excl_out.read_text())
    assert ev_excl["normal"]["vessels"] == 6

    # --exclude-csv without --all-vessels filters both val and test cleanly without leakage
    eval_split_excl = tmp_path / "region_eval_split_excl.json"
    run("evaluate_region.py", ft_env, str(drifted_csv), "--model-dir", str(ft_models),
        "--exclude-csv", str(local_ft), "--out-json", str(eval_split_excl))
    ev_split = json.loads(eval_split_excl.read_text())
    ex_tr, ex_va, _ = split_by_vessel(load_ais(local_ft), seed=19)
    excluded_mmsis = set(ex_tr["mmsi"].unique()) | set(ex_va["mmsi"].unique())
    _, dr_va, dr_te = split_by_vessel(load_ais(drifted_csv), seed=19)
    expected_test_vessels = len(set(dr_te["mmsi"].unique()) - excluded_mmsis)
    assert ev_split["normal"]["vessels"] == expected_test_vessels

    # Empty df_val after exclusion must not crash motion_features (regional threshold simply omitted)
    eval_empty_val = tmp_path / "region_eval_empty_val.json"
    run("evaluate_region.py", ft_env, str(local_ft), "--model-dir", str(ft_models),
        "--exclude-csv", str(local_ft), "--out-json", str(eval_empty_val))
    ev_no_val = json.loads(eval_empty_val.read_text())
    assert ev_no_val["normal"]["vessels"] == 3
    assert "regional_threshold_from_val" not in ev_no_val["normal"]

    # Empty df_test after exclusion must exit cleanly, not crash in motion_features
    all_excl = tmp_path / "all_excl.csv"
    local_tracks[local_tracks["mmsi"].isin(excluded_mmsis)].to_csv(all_excl, index=False)
    res_empty = run("evaluate_region.py", ft_env, str(all_excl), "--model-dir", str(ft_models),
                    "--all-vessels", "--exclude-csv", str(local_ft), expect_ok=False)
    assert "No held-out test vessels" in res_empty.stderr


def test_fetch_openwaters_multibox_resume_and_error_handling(tmp_path):
    requests_seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            requests_seen.append((parsed.path, qs))
            if parsed.path == "/v1/vessels":
                bbox = qs.get("bbox", [""])[0]
                if bbox == "forbid":
                    self.send_response(403)
                    self.end_headers()
                    return
                if bbox == "missing":
                    self.send_response(404)
                    self.end_headers()
                    return
                by_box = {
                    "-2,97,8,107": [100000001, 100000002, 100000003],
                    "5,72,15,82": [100000002, 100000004],  # 100000002 duplicates box 1
                }
                feats = [{"properties": {"mmsi": m}} for m in by_box[bbox]]
                body = json.dumps({"features": feats}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path.startswith("/v1/vessels/") and parsed.path.endswith("/track"):
                mmsi = int(parsed.path.split("/")[3])
                if mmsi == 100000003:
                    self.send_response(404)
                    self.end_headers()
                    return
                payload = {
                    "properties": {
                        "points": 2,
                        "times": ["2026-12-19T00:00:00Z", "2026-12-19T00:10:00Z"],
                        "sog": [10.0, 10.0],
                        "cog": [90.0, 90.0],
                        "heading": [90.0, 90.0],
                    },
                    "geometry": {"type": "LineString", "coordinates": [[80.0, 10.0], [80.03, 10.0]]},
                }
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = {**os.environ, "OPENWATERS_API": f"http://127.0.0.1:{server.server_port}/v1", "OPENWATERS_RPM": "60000"}
        out = tmp_path / "fetched.csv"
        run("fetch_openwaters.py", env, str(out), "--bbox=-2,97,8,107", "--bbox", "5,72,15,82")
        df = pd.read_csv(out)
        assert sorted(df["mmsi"].unique().tolist()) == [100000001, 100000002, 100000004]
        assert len(df) == 6

        # Resume must make zero track requests for already-fetched MMSIs (only the 404 MMSI is re-queried)
        requests_seen.clear()
        run("fetch_openwaters.py", env, str(out), "--bbox=-2,97,8,107", "--bbox", "5,72,15,82", "--resume")
        track_reqs = [p for p, _ in requests_seen if p.endswith("/track")]
        assert track_reqs == ["/v1/vessels/100000003/track"]
        assert len(pd.read_csv(out)) == 6

        # 403 must fail immediately without retrying 5 times
        requests_seen.clear()
        run("fetch_openwaters.py", env, str(tmp_path / "err.csv"), "--bbox", "forbid", expect_ok=False)
        assert len(requests_seen) == 1

        # 404 on /vessels must exit cleanly with a message rather than TypeError
        res_404 = run("fetch_openwaters.py", env, str(tmp_path / "err404.csv"), "--bbox", "missing", expect_ok=False)
        assert "returned 404" in res_404.stderr
    finally:
        server.shutdown()
        server.server_close()
