"""Download recent tracks of the vessels in one or more areas from Open Waters AIS.

Lists the vessels heard in each box over the last DAYS days, then downloads
each one's track at one position per --interval seconds (default 600 s, matching
the live client). Saves vessel_type (from /vessels) and per-point nav_status
(from /track) alongside position and motion columns, and chunks long date ranges
automatically when Open Waters reports truncated=True.

Output: a CSV in the training format (timestamp, mmsi, lat, lon, speed in m/s,
        course, heading, vessel_type, nav_status).

Usage:  python scripts/fetch_openwaters.py OUT.csv [--bbox 5,72,15,82 ...] [--days 7]
"""
import argparse
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from maritime_ad.config import KNOTS_TO_MS, LIVE_MIN_STEP_S, SEED

API = os.environ.get("OPENWATERS_API", "https://ais.openwaters.io/v1")
USER_AGENT = os.environ.get(
    "MARITIME_USER_AGENT",
    "maritime-anomaly-detector/2.0 (+https://github.com/moaahil1110/"
    "Hybrid-Maritime-Anomaly-Detection-Using-GRU-Autoencoder-and-One-Class-SVM)",
)
TRACK_REQUESTS_PER_MINUTE = float(os.environ.get("OPENWATERS_RPM", 12))
COLUMNS = ["timestamp", "mmsi", "lat", "lon", "speed", "course", "heading", "vessel_type", "nav_status"]

parser = argparse.ArgumentParser(description="Download recent vessel tracks from Open Waters AIS.")
parser.add_argument("out", type=Path)
parser.add_argument("--bbox", action="append",
                    help="minLat,minLon,maxLat,maxLon (repeatable; use --bbox=-2,97,8,107 for negative coordinates)")
parser.add_argument("--days", type=float, default=7)
parser.add_argument("--interval", type=int, default=LIVE_MIN_STEP_S,
                    help="track point spacing in seconds (default: 600)")
parser.add_argument("--max-per-box", type=int, help="sample at most this many vessels per box")
parser.add_argument("--seed", type=int, default=SEED, help="random seed for --max-per-box sampling")
parser.add_argument("--resume", action="store_true", help="keep existing rows in OUT and skip their MMSIs")
args = parser.parse_args()
bboxes = args.bbox or ["5,72,15,82"]

session = requests.Session()
session.headers["User-Agent"] = USER_AGENT
if os.environ.get("OPENWATERS_TOKEN"):
    session.headers["Authorization"] = f"Bearer {os.environ['OPENWATERS_TOKEN']}"


def get(path, **params):
    errors = 0
    while True:
        try:
            response = session.get(f"{API}{path}", params=params, timeout=60)
        except requests.RequestException:
            errors += 1
            if errors >= 5:
                raise
            time.sleep(min(60, 5 * errors))
            continue
        if response.status_code == 429:
            try:
                wait = max(1, int(response.headers.get("Retry-After", 60)))
            except ValueError:
                wait = 60
            time.sleep(wait)
            continue
        if response.status_code >= 500:
            errors += 1
            if errors >= 5:
                response.raise_for_status()
            time.sleep(min(60, 5 * errors))
            continue
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()


age = f"{int(args.days * 86400)}s"
rng = np.random.default_rng(args.seed)
mmsis, seen = [], set()
vessel_types = {}
for bbox in bboxes:
    payload = get("/vessels", bbox=bbox, kind="vessel", max_age=age, max_age_moving=age)
    if payload is None:
        sys.exit(f"Open Waters returned 404 for /vessels bbox={bbox}")
    features = payload["features"]
    for f in features:
        props = f.get("properties", {})
        m = props.get("mmsi")
        if m is not None and m not in vessel_types and props.get("type") is not None:
            vessel_types[m] = props["type"]
    box_mmsis = sorted({f["properties"]["mmsi"] for f in features if f["properties"]["mmsi"] not in seen})
    if args.max_per_box and len(box_mmsis) > args.max_per_box:
        box_mmsis = sorted(rng.choice(box_mmsis, size=args.max_per_box, replace=False).tolist())
    print(f"{bbox}: {len(features)} vessels ({len(box_mmsis)} selected)", flush=True)
    mmsis.extend(box_mmsis)
    seen.update(box_mmsis)

args.out.parent.mkdir(parents=True, exist_ok=True)
already = set()
if args.resume and args.out.exists() and args.out.stat().st_size > 0:
    already = set(pd.read_csv(args.out, usecols=["mmsi"])["mmsi"].unique())
    print(f"Resuming: skipping {len(already)} vessels already in {args.out}", flush=True)
else:
    pd.DataFrame(columns=COLUMNS).to_csv(args.out, index=False)

todo = [m for m in mmsis if m not in already]
print(f"Fetching tracks for {len(todo)} vessels -> {args.out}", flush=True)

to_dt = datetime.now(timezone.utc).replace(microsecond=0)
frm_dt = to_dt - timedelta(days=args.days)
frm_iso = frm_dt.isoformat()

written_vessels = 0
written_points = 0
for i, mmsi in enumerate(todo, 1):
    frames = []
    vtype = vessel_types.get(mmsi, "")
    cur_to = to_dt
    # Request full window in 1 call; only paginate backwards if the server reports truncated=True
    for _ in range(10):
        started = time.monotonic()
        track = get(f"/vessels/{mmsi:09d}/track", interval=args.interval, **{"from": frm_iso, "to": cur_to.isoformat(), "limit": 1000})
        time.sleep(max(0.0, 60 / TRACK_REQUESTS_PER_MINUTE - (time.monotonic() - started)))
        if not track:
            break
        props, geometry = track["properties"], track["geometry"]
        if geometry and geometry["type"] == "LineString":
            lon, lat = zip(*geometry["coordinates"])
            n = len(lat)
            nav = props.get("nav_status")
            if not isinstance(nav, list) or len(nav) != n:
                nav = [-1] * n
            frames.append(pd.DataFrame({
                "timestamp": props["times"], "mmsi": mmsi, "lat": lat, "lon": lon,
                "speed": pd.to_numeric(pd.Series(props["sog"]), errors="coerce") * KNOTS_TO_MS,
                "course": props["cog"], "heading": props["heading"],
                "vessel_type": [vtype] * n, "nav_status": nav,
            }))
        if not props.get("truncated") or not props.get("times"):
            break
        oldest = datetime.fromisoformat(props["times"][0].replace("Z", "+00:00"))
        if oldest <= frm_dt or oldest >= cur_to:
            break
        cur_to = oldest - timedelta(seconds=1)

    if frames:
        full = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["timestamp"])
        full.to_csv(args.out, mode="a", header=False, index=False)
        written_vessels += 1
        written_points += len(full)
        print(f"{i}/{len(todo)} {mmsi}: {len(full)} points (type={vtype or 'unknown'})", flush=True)
    else:
        print(f"{i}/{len(todo)} {mmsi}: 404 skipped", flush=True)

print(f"Wrote {written_points} points from {written_vessels} vessels to {args.out}", flush=True)
