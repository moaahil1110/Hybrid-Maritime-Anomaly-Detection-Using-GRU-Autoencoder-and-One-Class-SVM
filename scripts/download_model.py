"""Download the trained model from this project's GitHub release, instead of training it yourself.

The files go to MARITIME_MODEL_DIR (default models/latest-model/), where app/api.py reads them.
The download is about 1.7 MB and is checked against a checksum before anything is unpacked.

Usage:  python scripts/download_model.py
"""
import argparse
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from download_data import download, sha256
from maritime_ad import config

MODEL_URL = ("https://github.com/moaahil1110/Hybrid-Maritime-Anomaly-Detection-Using-GRU-Autoencoder-and-One-Class-SVM"
             "/releases/download/model-2026-12-31/latest-model.zip")
MODEL_SHA256 = "6527061a51267c5bbccf1059621baa6557184014a8356b2551d5ada1a008f8a0"


def main():
    parser = argparse.ArgumentParser(description="Download the trained model.")
    parser.add_argument("--url", default=MODEL_URL)
    parser.add_argument("--sha256", default=MODEL_SHA256)
    args = parser.parse_args()

    model_dir = config.MODEL_DIR
    if model_dir.exists() and any(model_dir.iterdir()):
        sys.exit(f"{model_dir} already holds files. Move them away, or set MARITIME_MODEL_DIR to another folder.")

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "latest-model.zip"
        print("Downloading", args.url)
        download(args.url, archive)
        if sha256(archive) != args.sha256:
            sys.exit("The downloaded model does not match its expected checksum, so nothing was unpacked.")
        model_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(model_dir)
    print("Trained model ready:", model_dir)


if __name__ == "__main__":
    main()
