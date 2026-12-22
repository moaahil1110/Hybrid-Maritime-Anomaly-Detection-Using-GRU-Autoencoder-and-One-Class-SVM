"""Lightweight unsupervised maritime spatial context learned from normal AIS traffic.

Learns two regional priors directly from unlabelled normal AIS tracks without
requiring external coastline or port shapefiles:
  1. Port & anchorage hubs: grid cells where multiple vessels stay stationary
     (speed < MOVING_SPEED_MS or nav_status in {1, 5}). Used to distinguish
     normal docking/anchoring from suspicious mid-sea stops and dark-ship gaps.
  2. Traffic corridor density: log-density of underway vessel traffic on a ~2 km
     grid + median local speed. Used to detect off-corridor or abnormal-location
     patterns (e.g., repeated passes over a subsea cable or off-lane loitering).

Both priors are optional: when no regional context model is available, queries
gracefully return neutral defaults so the detector still works zero-shot.
"""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import BallTree

from .config import MOVING_SPEED_MS

EARTH_RADIUS_KM = 6_371.0
STATIONARY_NAV_STATUSES = {1, 5}  # 1 = At anchor, 5 = Moored


class MaritimeContext:
    """Unsupervised port/anchorage hub and corridor density prior."""

    def __init__(
        self,
        hub_coords_rad: np.ndarray | None = None,
        corridor_coords_rad: np.ndarray | None = None,
        corridor_counts: np.ndarray | None = None,
        hub_radius_km: float = 5.0,
        corridor_radius_km: float = 5.0,
    ):
        self.hub_coords_rad = (
            np.asarray(hub_coords_rad, dtype=np.float64)
            if hub_coords_rad is not None and len(hub_coords_rad) > 0
            else np.empty((0, 2), dtype=np.float64)
        )
        self.corridor_coords_rad = (
            np.asarray(corridor_coords_rad, dtype=np.float64)
            if corridor_coords_rad is not None and len(corridor_coords_rad) > 0
            else np.empty((0, 2), dtype=np.float64)
        )
        self.corridor_counts = (
            np.asarray(corridor_counts, dtype=np.float32)
            if corridor_counts is not None and len(corridor_counts) > 0
            else np.empty(0, dtype=np.float32)
        )
        self.hub_radius_km = float(hub_radius_km)
        self.corridor_radius_km = float(corridor_radius_km)
        self._hub_tree = BallTree(self.hub_coords_rad, metric="haversine") if len(self.hub_coords_rad) else None
        self._corridor_tree = (
            BallTree(self.corridor_coords_rad, metric="haversine") if len(self.corridor_coords_rad) else None
        )

    def __getstate__(self):
        return {
            "hub_coords_rad": self.hub_coords_rad,
            "corridor_coords_rad": self.corridor_coords_rad,
            "corridor_counts": self.corridor_counts,
            "hub_radius_km": self.hub_radius_km,
            "corridor_radius_km": self.corridor_radius_km,
        }

    def __setstate__(self, state):
        self.__init__(**state)

    @classmethod
    def fit(
        cls,
        df,
        grid_deg: float = 0.02,
        min_hub_vessels: int = 2,
        min_hub_points: int = 5,
        hub_radius_km: float = 5.0,
        corridor_radius_km: float = 5.0,
    ) -> "MaritimeContext":
        """Learn stationary hubs (ports/anchorages) and corridor density from normal tracks."""
        if df is None or len(df) == 0:
            return cls(hub_radius_km=hub_radius_km, corridor_radius_km=corridor_radius_km)

        lat = df["latitude"].to_numpy(dtype=np.float64)
        lon = df["longitude"].to_numpy(dtype=np.float64)
        speed = df["speed"].to_numpy(dtype=np.float64)
        mmsi = df["mmsi"].to_numpy()

        stationary = speed < MOVING_SPEED_MS
        if "nav_status" in df.columns:
            nav = df["nav_status"].to_numpy()
            stationary = stationary | np.isin(nav, list(STATIONARY_NAV_STATUSES))

        hub_coords_rad = _grid_centroids(
            lat[stationary], lon[stationary], mmsi[stationary],
            grid_deg=grid_deg, min_vessels=min_hub_vessels, min_points=min_hub_points,
        )[0]

        moving = ~stationary
        corridor_coords_rad, corridor_counts = _grid_centroids(
            lat[moving], lon[moving], mmsi[moving],
            grid_deg=grid_deg, min_vessels=1, min_points=2,
        )
        return cls(
            hub_coords_rad=hub_coords_rad,
            corridor_coords_rad=corridor_coords_rad,
            corridor_counts=corridor_counts,
            hub_radius_km=hub_radius_km,
            corridor_radius_km=corridor_radius_km,
        )

    def dist_to_hub_km(self, lat, lon) -> np.ndarray:
        """Distance in km to nearest learned port/anchorage hub (inf if no hubs learned)."""
        lat_a = np.asarray(lat, dtype=np.float64)
        lon_a = np.asarray(lon, dtype=np.float64)
        if self._hub_tree is None or len(lat_a) == 0:
            return np.full(len(lat_a), np.inf, dtype=np.float32)
        pts = np.column_stack([np.radians(lat_a), np.radians(lon_a)])
        dist_rad, _ = self._hub_tree.query(pts, k=1)
        return (dist_rad[:, 0] * EARTH_RADIUS_KM).astype(np.float32)

    def is_near_hub(self, lat, lon, radius_km: float | None = None) -> np.ndarray:
        """Boolean mask for points within radius_km of a learned port/anchorage hub."""
        r = self.hub_radius_km if radius_km is None else float(radius_km)
        return self.dist_to_hub_km(lat, lon) <= r

    def corridor_log_density(self, lat, lon) -> np.ndarray:
        """Local log1p underway traffic count within corridor_radius_km (0 if sparse/unknown)."""
        lat_a = np.asarray(lat, dtype=np.float64)
        lon_a = np.asarray(lon, dtype=np.float64)
        if self._corridor_tree is None or len(lat_a) == 0:
            return np.zeros(len(lat_a), dtype=np.float32)
        pts = np.column_stack([np.radians(lat_a), np.radians(lon_a)])
        rad = self.corridor_radius_km / EARTH_RADIUS_KM
        ind = self._corridor_tree.query_radius(pts, r=rad)
        totals = np.array(
            [float(self.corridor_counts[ix].sum()) if len(ix) else 0.0 for ix in ind],
            dtype=np.float32,
        )
        return np.log1p(totals)

    def corridor_distance_km(self, lat, lon) -> np.ndarray:
        """Distance in km to nearest observed normal shipping corridor cell."""
        lat_a = np.asarray(lat, dtype=np.float64)
        lon_a = np.asarray(lon, dtype=np.float64)
        if self._corridor_tree is None or len(lat_a) == 0:
            return np.zeros(len(lat_a), dtype=np.float32)
        pts = np.column_stack([np.radians(lat_a), np.radians(lon_a)])
        dist_rad, _ = self._corridor_tree.query(pts, k=1)
        return (dist_rad[:, 0] * EARTH_RADIUS_KM).astype(np.float32)


def _grid_centroids(lat, lon, mmsi, grid_deg: float, min_vessels: int, min_points: int):
    if len(lat) == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float32)
    glat = np.floor(lat / grid_deg).astype(np.int64)
    glon = np.floor(lon / grid_deg).astype(np.int64)
    # Pack 2-D grid indices into 1-D keys safely
    keys = glat * 1_000_000 + glon
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    lat_s = lat[order]
    lon_s = lon[order]
    mmsi_s = mmsi[order]

    change = np.flatnonzero(keys_s[1:] != keys_s[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(keys_s)]))

    coords = []
    counts = []
    for s, e in zip(starts, ends):
        n_pts = e - s
        if n_pts < min_points:
            continue
        if min_vessels > 1 and len(np.unique(mmsi_s[s:e])) < min_vessels:
            continue
        coords.append((np.radians(lat_s[s:e].mean()), np.radians(lon_s[s:e].mean())))
        counts.append(float(n_pts))

    if not coords:
        return np.empty((0, 2), dtype=np.float64), np.empty(0, dtype=np.float32)
    return np.asarray(coords, dtype=np.float64), np.asarray(counts, dtype=np.float32)
