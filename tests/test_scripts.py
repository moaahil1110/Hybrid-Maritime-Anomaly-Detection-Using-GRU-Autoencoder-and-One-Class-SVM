"""End-to-end run of both training scripts on a tiny synthetic dataset (about a minute)."""
import json
import os
import subprocess
import sys
from pathlib import Path

from conftest import make_tracks

ROOT = Path(__file__).resolve().parent.parent


def run(script, env, *args):
    result = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args],
                            env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]


def test_training_scripts_produce_api_artifacts(tmp_path):
    csv = tmp_path / "training_set.csv"
    tracks = make_tracks([200] * 30).rename(columns={"latitude": "lat", "longitude": "lon"})
    tracks.sample(frac=1.0, random_state=0).to_csv(csv, index=False)

    models, results = tmp_path / "models", tmp_path / "results"
    env = {**os.environ, "MARITIME_DATA_CSV": str(csv), "MARITIME_MODEL_DIR": str(models),
           "MARITIME_RESULTS_DIR": str(results), "TF_CPP_MIN_LOG_LEVEL": "3"}

    run("train_autoencoder.py", env, "--epochs", "1", "--sample-vessels", "0.8")
    run("train_detector.py", env, "--svm-train-samples", "500", "--eval-samples", "1000")

    for name in ("gru_encoder.keras", "final_data_scaler.pkl",
                 "final_autoencoder_model.keras", "training_config.json", "detector_config.json"):
        assert (models / name).exists(), name
    assert json.loads((models / "training_config.json").read_text())["sample_vessels"] == 0.8

    detector = json.loads((models / "detector_config.json").read_text())
    assert detector["hybrid_threshold"] > 0 and detector["reconstruction_threshold"] > 0
    metrics = json.loads((results / "detector_metrics.json").read_text())
    assert 0 < metrics["test_anomaly_share"] < 0.3
    assert set(metrics["test"]) == {"reconstruction", "one_class_svm", "physics_rule", "hybrid"}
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
print(json.dumps(ok.get_json()))
assert client.post('/predict', json={'points': body['points'][:5]}).status_code == 400
assert client.post('/predict', json={'points': [{'latitude': 1}] * 11}).status_code == 400
assert client.post('/predict', data='not json', content_type='application/json').status_code == 400
spoofed = dict(body, points=[dict(p, speed=p['speed'] + 25) for p in body['points']])
print(json.dumps(client.post('/predict', json=spoofed).get_json()))
too_fast = dict(body, points=body['points'][:-1] + [dict(body['points'][-1], speed=90.0)])
response = client.post('/predict', json=too_fast)
assert response.status_code == 200, response.get_json()
print(json.dumps(response.get_json()))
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
    run("finetune_autoencoder.py", ft_env, str(local_ft),
        "--base-model-dir", str(models), "--out-model-dir", str(ft_models),
        "--epochs", "2", "--batch-size", "64")
    ft_cfg_noreplay = json.loads((ft_models / "training_config.json").read_text())
    assert ft_cfg_noreplay["finetune"]["replay_windows"] == 0

    run("finetune_autoencoder.py", ft_env, str(local_ft),
        "--base-model-dir", str(models), "--out-model-dir", str(ft_models),
        "--epochs", "2", "--batch-size", "64", "--replay-ratio", "1.0")

    for name in ("gru_encoder.keras", "final_data_scaler.pkl",
                 "final_autoencoder_model.keras", "training_config.json"):
        assert (ft_models / name).exists(), name
    assert (results / "finetune_loss.png").exists()

    ft_cfg = json.loads((ft_models / "training_config.json").read_text())
    assert ft_cfg["sample_vessels"] == 0.8
    assert ft_cfg["finetune"]["local_train_vessels"] == 9
    assert ft_cfg["finetune"]["local_val_vessels"] == 3
    assert ft_cfg["finetune"]["local_test_vessels"] == 3
    assert ft_cfg["finetune"]["replay_windows"] > 0
    assert ft_cfg["finetune"]["dropped_physics_glitches"] >= 1

    consistency_check = f"""
import joblib, numpy as np, tensorflow as tf
base_s = joblib.load({str(models / 'final_data_scaler.pkl')!r})
ft_s = joblib.load({str(ft_models / 'final_data_scaler.pkl')!r})
np.testing.assert_allclose(base_s.mean_, ft_s.mean_)
np.testing.assert_allclose(base_s.scale_, ft_s.scale_)
ae = tf.keras.models.load_model({str(ft_models / 'final_autoencoder_model.keras')!r})
enc = tf.keras.models.load_model({str(ft_models / 'gru_encoder.keras')!r})
x = np.zeros((4, 10, 11), dtype=np.float32)
enc_from_ae = tf.keras.Model(ae.input, ae.get_layer('encoder').output)
np.testing.assert_allclose(enc.predict(x, verbose=0), enc_from_ae.predict(x, verbose=0), atol=1e-5)
"""
    result = subprocess.run([sys.executable, "-c", consistency_check], env=ft_env,
                            cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]

    run("train_detector.py", ft_env, "--svm-train-samples", "500", "--eval-samples", "1000")
    run("calibrate_region.py", ft_env, "testocean", str(local_ft), "--split", "val", "--flag-rate", "0.05")
    ft_region = json.loads((ft_models / "detector_config.json").read_text())["regions"]["testocean"]
    assert ft_region["vessels"] == 3 and ft_region["windows"] == 3 * (80 - 1 - 9)

    eval_out = tmp_path / "region_eval.json"
    run("evaluate_region.py", ft_env, str(local_ft), "--model-dir", str(ft_models), "--out-json", str(eval_out))
    ev = json.loads(eval_out.read_text())
    assert ev["normal"]["vessels"] == 3
    assert "hybrid_baltic" in ev["synthetic_anomalies"] and "hybrid_regional" in ev["synthetic_anomalies"]
    assert 0.0 <= ev["synthetic_anomalies"]["hybrid_baltic"]["pr_auc"] <= 1.0
