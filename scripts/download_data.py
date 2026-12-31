"""Download the Baltic Sea AIS training data and check it is the exact file the model was trained on.

Source: https://github.com/hakola/marine-traffic-modelling (data/datasets.zip, about 290 MB).
The CSV is written to MARITIME_DATA_CSV (default data/training_set.csv, about 1.8 GB) and the zip is removed.
If a correct CSV is already there, nothing is downloaded.

Usage:  python scripts/download_data.py
"""
import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from maritime_ad import config

DATA_URL = "https://media.githubusercontent.com/media/hakola/marine-traffic-modelling/master/data/datasets.zip"
ZIP_SHA256 = "6c9bd9328bea13f32e2ce56dc641c7a7480fc63cb352abc16610333841821c37"
CSV_SHA256 = "a65494eca5fdb8c9f6eeed834d4408167994afce97cd408dc77086ceaaee9883"
CSV_MEMBER = "datasets/training_set.csv"
CHUNK = 1 << 20


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url, timeout=60) as response, open(dest, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done, next_mark = 0, 0
        while chunk := response.read(CHUNK):
            out.write(chunk)
            done += len(chunk)
            if total and done * 10 // total >= next_mark:
                print(f"  {done / 1e6:.0f} of {total / 1e6:.0f} MB", flush=True)
                next_mark = done * 10 // total + 1


def main():
    parser = argparse.ArgumentParser(description="Download and verify the Baltic AIS training data.")
    parser.add_argument("--url", default=DATA_URL)
    parser.add_argument("--zip-sha256", default=ZIP_SHA256)
    parser.add_argument("--csv-sha256", default=CSV_SHA256)
    args = parser.parse_args()

    csv_path = config.DATA_CSV
    if csv_path.exists():
        if sha256(csv_path) == args.csv_sha256:
            print("Training data already in place:", csv_path)
            return
        sys.exit(f"{csv_path} exists but is not the expected training data. "
                 "Move it away, or point MARITIME_DATA_CSV somewhere else, then run this again.")

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    zip_path = csv_path.with_name(csv_path.name + ".zip.part")
    csv_part = csv_path.with_name(csv_path.name + ".part")
    try:
        print("Downloading", args.url)
        download(args.url, zip_path)
        if sha256(zip_path) != args.zip_sha256:
            sys.exit("The downloaded zip does not match its expected checksum. Run this again; "
                     "if it keeps failing, the dataset has changed at its source.")
        print("Extracting", CSV_MEMBER)
        with zipfile.ZipFile(zip_path) as archive, archive.open(CSV_MEMBER) as src, open(csv_part, "wb") as out:
            shutil.copyfileobj(src, out, CHUNK)
        if sha256(csv_part) != args.csv_sha256:
            sys.exit("The extracted CSV does not match its expected checksum.")
        csv_part.replace(csv_path)  # the final name only ever holds a complete, verified file
    finally:
        zip_path.unlink(missing_ok=True)
        csv_part.unlink(missing_ok=True)
    print("Training data ready:", csv_path)


if __name__ == "__main__":
    main()
