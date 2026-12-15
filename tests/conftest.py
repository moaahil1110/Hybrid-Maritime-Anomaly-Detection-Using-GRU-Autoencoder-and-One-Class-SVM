import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6_371_000


def _sail(mmsi, speed, course, lat, lon, step_s):
    """Positions of a vessel that holds each (speed, course) for step_s seconds."""
    n = len(speed)
    lats, lons = np.empty(n), np.empty(n)
    lats[0], lons[0] = lat, lon
    for i in range(1, n):
        dist = speed[i] * step_s
        c = np.radians(course[i])
        lats[i] = lats[i - 1] + np.degrees(dist * np.cos(c) / EARTH_RADIUS_M)
        lons[i] = lons[i - 1] + np.degrees(dist * np.sin(c) / EARTH_RADIUS_M) / np.cos(np.radians(lats[i - 1]))
    return pd.DataFrame({
        "mmsi": mmsi,
        "timestamp": pd.date_range("2018-01-01", periods=n, freq=f"{step_s}s", tz="UTC"),
        "latitude": lats, "longitude": lons,
        "speed": speed, "course": course % 360, "heading": course % 360,
    })


def straight_track(n, speed=5.0, course=45.0, lat=58.0, lon=20.0, step_s=300, mmsi=100):
    return _sail(mmsi, np.full(n, speed), np.full(n, float(course)), lat, lon, step_s)


def make_tracks(points_per_vessel, seed=0):
    """Physically consistent tracks: speed and course drift slowly, positions follow them."""
    rng = np.random.default_rng(seed)
    frames = []
    for vessel, n in enumerate(points_per_vessel):
        speed = np.clip(rng.uniform(3, 8) + np.cumsum(rng.normal(0, 0.2, n)), 0.5, 12)
        course = rng.uniform(0, 360) + np.cumsum(rng.normal(0, 3, n))
        frames.append(_sail(100 + vessel, speed, course, 55 + vessel * 0.1, rng.uniform(12, 20), 300))
    return pd.concat(frames, ignore_index=True)
