"""Download recent tracks of the vessels in one area from Open Waters AIS, for scripts/calibrate_region.py.

Lists the vessels heard in the box over the last DAYS days (at most 500), then
downloads each one's track at one position per 10 minutes, the spacing of the
training data. Anonymous access allows 12 track requests a minute, so 300
vessels take about 25 minutes. Set OPENWATERS_TOKEN for higher limits.

Output: a CSV in the training format (timestamp, mmsi, lat, lon, speed in m/s, course, heading).

Usage:  python scripts/fetch_openwaters.py OUT.csv [--bbox 5,72,15,82] [--days 7]
"""
import argparse
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from maritime_ad.config import KNOTS_TO_MS, LIVE_MIN_STEP_S

API = "https://ais.openwaters.io/v1"
USER_AGENT = os.environ.get(
    "MARITIME_USER_AGENT",
    "maritime-anomaly-detector/2.0 (+https://github.com/moaahil1110/"
    "Hybrid-Maritime-Anomaly-Detection-Using-GRU-Autoencoder-and-One-Class-SVM)",
)
TRACK_REQUESTS_PER_MINUTE = 12

parser = argparse.ArgumentParser(description="Download recent vessel tracks in an area from Open Waters AIS.")
parser.add_argument("out", type=Path)
parser.add_argument("--bbox", default="5,72,15,82", help="minLat,minLon,maxLat,maxLon (anonymous: 100 square degrees)")
parser.add_argument("--days", type=float, default=7)
args = parser.parse_args()

session = requests.Session()
session.headers["User-Agent"] = USER_AGENT
if os.environ.get("OPENWATERS_TOKEN"):
    session.headers["Authorization"] = f"Bearer {os.environ['OPENWATERS_TOKEN']}"


def get(path, **params):
    while True:
        response = session.get(f"{API}{path}", params=params, timeout=60)
        if response.status_code != 429:
            response.raise_for_status()
            return response.json()
        time.sleep(int(response.headers.get("Retry-After", 60)))


age = f"{int(args.days * 86400)}s"
vessels = get("/vessels", bbox=args.bbox, kind="vessel", max_age=age, max_age_moving=age)["features"]
print(f"{len(vessels)} vessels in {args.bbox}")

to = datetime.now(timezone.utc).replace(microsecond=0)
frames = []
for i, vessel in enumerate(vessels, 1):
    started = time.monotonic()
    mmsi = vessel["properties"]["mmsi"]
    track = get(f"/vessels/{mmsi:09d}/track", interval=LIVE_MIN_STEP_S,
                **{"from": (to - timedelta(days=args.days)).isoformat(), "to": to.isoformat(), "limit": 1000})
    props, geometry = track["properties"], track["geometry"]
    if geometry and geometry["type"] == "LineString":
        lon, lat = zip(*geometry["coordinates"])
        frames.append(pd.DataFrame({
            "timestamp": props["times"], "mmsi": mmsi, "lat": lat, "lon": lon,
            "speed": pd.to_numeric(pd.Series(props["sog"]), errors="coerce") * KNOTS_TO_MS,
            "course": props["cog"], "heading": props["heading"],
        }))
    print(f"{i}/{len(vessels)} {mmsi}: {props['points']} points", flush=True)
    time.sleep(max(0.0, 60 / TRACK_REQUESTS_PER_MINUTE - (time.monotonic() - started)))

pd.concat(frames, ignore_index=True).to_csv(args.out, index=False)
print(f"Wrote {sum(map(len, frames))} points from {len(frames)} vessels to {args.out}")
