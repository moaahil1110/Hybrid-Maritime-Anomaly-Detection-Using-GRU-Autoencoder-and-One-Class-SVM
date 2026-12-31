"""Tests for the clone-to-trained-model path (scripts/download_data.py and scripts/reproduce.py)."""
import hashlib
import importlib.util
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_BYTES = b",timestamp,mmsi,lat,lon,speed,course,heading\n0,2018-01-01,1,55,12,5,10,10\n"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fetch(tmp_path, zip_sha=None):
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("datasets/training_set.csv", CSV_BYTES)
    csv = tmp_path / "data" / "training_set.csv"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "download_data.py"), "--url", archive.as_uri(),
         "--zip-sha256", zip_sha or hashlib.sha256(archive.read_bytes()).hexdigest(),
         "--csv-sha256", hashlib.sha256(CSV_BYTES).hexdigest()],
        env={**os.environ, "MARITIME_DATA_CSV": str(csv)}, capture_output=True, text=True, timeout=60)
    return csv, result


def test_download_extracts_verified_csv_and_skips_when_present(tmp_path):
    csv, first = fetch(tmp_path)
    assert first.returncode == 0, first.stderr
    assert csv.read_bytes() == CSV_BYTES
    assert [p.name for p in csv.parent.iterdir()] == ["training_set.csv"]  # no zip or partial file left

    _, second = fetch(tmp_path)
    assert second.returncode == 0 and "already in place" in second.stdout


def test_download_rejects_a_changed_zip_and_keeps_an_unknown_csv(tmp_path):
    csv, bad = fetch(tmp_path, zip_sha="0" * 64)
    assert bad.returncode != 0 and "checksum" in bad.stderr
    assert not csv.exists() and not list(csv.parent.iterdir())

    csv.write_bytes(b"someone's own data")
    _, blocked = fetch(tmp_path)
    assert blocked.returncode != 0 and "not the expected training data" in blocked.stderr
    assert csv.read_bytes() == b"someone's own data"


def test_reproduce_only_reuses_models_with_the_published_settings():
    reproduce = load_script("reproduce")
    full = {"gru_units": 16, "thin_step_s": 600.0, "sample_vessels": 1.0, "extra_csvs": []}
    assert reproduce.is_published_setup(full, quick=False)
    assert not reproduce.is_published_setup(full, quick=True)
    assert not reproduce.is_published_setup({**full, "finetune": {"epochs": 40}}, quick=False)
    assert not reproduce.is_published_setup({**full, "gru_units": 32}, quick=False)


def test_reproduce_summary_lines_up_rebuilt_and_published_scores():
    reproduce = load_script("reproduce")
    scores = {"pr_auc": 0.5, "roc_auc": 0.75, "recall_at_far": {"0.5%": {"recall": None}}}
    lines = reproduce.summarize({"baltic_suite1_spoofing": {"spoofing_v2": scores}})
    assert len(lines) == 3 and lines[2].startswith("spoofing")
    assert "0.500 / 0.845" in lines[2] and "0.750 / 0.987" in lines[2] and "n/a" in lines[2]


def test_download_model_unpacks_verified_files_and_never_overwrites(tmp_path):
    archive = tmp_path / "model.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("detector_config.json", "{}")
    models = tmp_path / "models"

    def get(sha):
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "download_model.py"), "--url", archive.as_uri(), "--sha256", sha],
            env={**os.environ, "MARITIME_MODEL_DIR": str(models)}, capture_output=True, text=True, timeout=60)

    bad = get("0" * 64)
    assert bad.returncode != 0 and "checksum" in bad.stderr and not models.exists()
    good = get(hashlib.sha256(archive.read_bytes()).hexdigest())
    assert good.returncode == 0, good.stderr
    assert (models / "detector_config.json").read_text() == "{}"
    again = get(hashlib.sha256(archive.read_bytes()).hexdigest())
    assert again.returncode != 0 and "already holds files" in again.stderr
