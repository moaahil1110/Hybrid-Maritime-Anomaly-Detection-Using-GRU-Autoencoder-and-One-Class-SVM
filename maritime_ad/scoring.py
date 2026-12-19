"""Anomaly scores for windows of motion features; higher means more anomalous."""
import numpy as np

from .config import FEATURES

_SPEED, _MOVED, _TRACK_COS = (FEATURES.index(f) for f in ("speed", "moved_speed", "track_cos"))


def reconstruction_score(autoencoder, scaled_windows):
    """Mean squared error of the autoencoder's rebuild of each window's last point."""
    rebuilt = autoencoder.predict(scaled_windows, batch_size=4096, verbose=0)
    return np.mean((rebuilt[:, -1] - scaled_windows[:, -1]) ** 2, axis=1)


def _step_physics_score(points):
    speed_gap = np.abs(points[..., _SPEED] - points[..., _MOVED])
    course_gap = points[..., _SPEED] * (1 - points[..., _TRACK_COS]) / 2
    return speed_gap + course_gap


def physics_score(windows):
    """Baseline rule on unscaled windows: m/s by which the last point's report disagrees with its movement."""
    return _step_physics_score(windows[:, -1])


def max_physics_score(windows):
    """Maximum per-step physics disagreement across all steps in each unscaled window."""
    return np.max(_step_physics_score(windows), axis=1)


def hybrid_score(reconstruction, physics, reconstruction_threshold, physics_threshold):
    """The served score: the larger of the two scores, each divided by its own threshold."""
    return np.maximum(reconstruction / reconstruction_threshold, physics / physics_threshold)
