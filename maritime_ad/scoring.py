"""Three-channel anomaly scoring and empirical rarity calibration.

Replaces the legacy coupled max(rec/rec_t, phys/phys_t) score with three
independent, probability-calibrated channels:
  1. Spoofing (reporting faults): trapezoidal vector dead-reckoning residual,
     uncapped hard-physics checks (teleports / impossible speeds / moored-moving),
     and sustained-drift window mean. Works immediately from 2 consecutive points.
  2. Behavior (suspicious movement): all-step GRU autoencoder reconstruction error
     on kinematic target features (excluding log_dt/flags) combined with directed
     multi-hour behavioral kinematics (turn energy, tortuosity, speed drops,
     offshore loitering) via pure-NumPy calibrated sub-scores, plus 10-step turn energy.
  3. Dark ships (AIS-off gaps): scores underway silences (> TRACK_GAP_S) by
     duration, dead-reckoning reappearance offset, and maneuver across the gap,
     suppressed near learned ports/anchorages or monitoring box edges.

Each channel is mapped via an EmpiricalCalibrator (fitted on clean, glitch-filtered
normal scores) to a common rarity scale:
    rarity(s) = -log10(p_emp(s))
so equal false-alarm budgets (1/3 each by default) never let a heavy-tailed channel
blind another channel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    CHANNEL_NAMES,
    DEFAULT_CHANNEL_BUDGETS,
    DEFAULT_TOTAL_FAR,
    FEATURES,
    MAX_SPEED_MS,
    MOVING_SPEED_MS,
    SCORE_FEATURE_INDICES,
    SEQ_LEN,
    UNDERWAY_GAP_SPEED_MS,
)
from .data import block_bounds

_SPEED, _MOVED, _TRACK_COS = (FEATURES.index(f) for f in ("speed", "moved_speed", "track_cos"))
_TURN_SIN, _TURN_COS = FEATURES.index("turn_sin"), FEATURES.index("turn_cos")

BEHAVIOR_FEATURE_NAMES = (
    "turn_energy_1h",
    "turn_energy_3h",
    "log_tortuosity_1h",
    "log_tortuosity_3h",
    "log_tortuosity_6h",
    "cum_abs_turn_3h",
    "speed_std_3h",
    "speed_drop_3h",
    "offshore_slow_frac_3h",
    "corridor_rarity",
)


# ---------------------------------------------------------------------------
# Autoencoder reconstruction scores
# ---------------------------------------------------------------------------

def reconstruction_score(autoencoder, scaled_windows, score_indices=SCORE_FEATURE_INDICES):
    """Last-step MSE on kinematic target features (kept for comparison & legacy tools)."""
    if len(scaled_windows) == 0:
        return np.empty(0, dtype=np.float32)
    rebuilt = _predict_fast(autoencoder, scaled_windows)
    target = scaled_windows[:, -1, score_indices]
    pred = rebuilt[:, -1, score_indices] if rebuilt.shape[-1] == scaled_windows.shape[-1] else rebuilt[:, -1, :]
    return np.mean((pred - target) ** 2, axis=1)


def all_step_reconstruction_score(autoencoder, scaled_windows, score_indices=SCORE_FEATURE_INDICES):
    """All-step MSE across the entire SEQ_LEN window on kinematic target features only.

    Excludes log_dt, has_heading, and is_moving so reception jitter or missing heading
    never inflates behavioral anomaly scores. Supports models outputting either
    len(SCORE_FEATURES) target channels or all len(FEATURES) channels.
    """
    if len(scaled_windows) == 0:
        return np.empty(0, dtype=np.float32)
    rebuilt = _predict_fast(autoencoder, scaled_windows)
    target = scaled_windows[:, :, score_indices]
    pred = rebuilt[:, :, score_indices] if rebuilt.shape[-1] == scaled_windows.shape[-1] else rebuilt
    return np.mean((pred - target) ** 2, axis=(1, 2))


def _predict_fast(model, X):
    """Avoid Keras .predict() dataset overhead for tiny live batches while staying fast on large batches."""
    if len(X) <= 32:
        return np.asarray(model(X, training=False), dtype=np.float32)
    return np.asarray(model.predict(X, batch_size=4096, verbose=0), dtype=np.float32)


# ---------------------------------------------------------------------------
# Channel 1: Spoofing (reporting faults)
# ---------------------------------------------------------------------------

def _step_physics_score(points):
    """Legacy endpoint physics disagreement on unscaled feature arrays (kept for baseline comparison)."""
    speed_gap = np.abs(points[..., _SPEED] - points[..., _MOVED])
    course_gap = points[..., _SPEED] * (1 - points[..., _TRACK_COS]) / 2
    return speed_gap + course_gap


def physics_score(windows):
    """Legacy baseline rule on unscaled windows: last-step speed + course disagreement (m/s)."""
    return _step_physics_score(windows[:, -1])


def max_physics_score(windows):
    """Maximum legacy per-step physics disagreement across all steps in each unscaled window."""
    return np.max(_step_physics_score(windows), axis=1)


def spoofing_step_scores(feats_df: pd.DataFrame, drift_window: int = 5, drift_weight: float = 2.0) -> np.ndarray:
    """Channel 1 spoofing score per motion_features row (works from the very first 2-point step!).

    Combines:
      - Instantaneous trapezoidal dead-reckoning residual (trapezoidal_err, m/s)
      - Uncapped hard physics violations (impossible speed > MAX_SPEED_MS, teleport, moored-moving)
      - Short rolling mean trapezoidal residual (drift_weight * mean over up to drift_window steps)
        to amplify sustained subtle GPS drift (0.5-3 m/s) while averaging out single-step noise.
    """
    if len(feats_df) == 0:
        return np.empty(0, dtype=np.float32)
    trap = feats_df["trapezoidal_err"].to_numpy(dtype=np.float64)
    hard = feats_df["hard_physics_err"].to_numpy(dtype=np.float64)
    seg = feats_df["segment"].to_numpy()

    sustained = np.zeros_like(trap)
    for s, e in zip(*block_bounds(seg)):
        seg_trap = trap[s:e]
        csum = np.concatenate(([0.0], np.cumsum(seg_trap)))
        idx = np.arange(e - s)
        lo = np.maximum(0, idx - drift_window + 1)
        counts = idx - lo + 1
        # Only boost sustained drift once we have at least 3 consecutive steps
        wmean = (csum[idx + 1] - csum[lo]) / counts
        sustained[s:e] = np.where(counts >= 3, drift_weight * wmean, 0.0)

    return np.maximum(trap + hard, sustained + hard).astype(np.float32)


def spoofing_clean_step_mask(feats_df: pd.DataFrame, glitch_cap: float, drift_window: int = 5) -> np.ndarray:
    """Boolean mask of steps whose trailing drift_window has NO step >= glitch_cap.

    Prevents a single GPS glitch at t-1 from bleeding through the 5-step rolling mean
    into clean calibration steps t..t+3.
    """
    n = len(feats_df)
    if n == 0 or glitch_cap <= 0:
        return np.ones(n, dtype=bool)
    step_err = (
        feats_df["trapezoidal_err"].to_numpy(dtype=np.float64)
        + feats_df["hard_physics_err"].to_numpy(dtype=np.float64)
    )
    bad = (step_err >= glitch_cap).astype(np.int32)
    seg = feats_df["segment"].to_numpy()
    clean = np.ones(n, dtype=bool)
    for s, e in zip(*block_bounds(seg)):
        csum = np.concatenate(([0], np.cumsum(bad[s:e])))
        idx = np.arange(e - s)
        lo = np.maximum(0, idx - drift_window + 1)
        clean[s:e] = (csum[idx + 1] - csum[lo]) == 0
    return clean


def max_spoofing_in_windows(feats_df: pd.DataFrame, end_indices: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Maximum per-step trapezoidal + hard physics error across each window (for glitch filtering)."""
    if len(end_indices) == 0:
        return np.empty(0, dtype=np.float32)
    step_err = (
        feats_df["trapezoidal_err"].to_numpy(dtype=np.float64)
        + feats_df["hard_physics_err"].to_numpy(dtype=np.float64)
    )
    idx = end_indices[:, None] - np.arange(seq_len - 1, -1, -1)
    return np.max(step_err[idx], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# Channel 2: Multi-hour behavioral features + turn-energy baseline
# ---------------------------------------------------------------------------

def turn_energy_baseline(windows) -> np.ndarray:
    """Simple one-line kinematic baseline: sum(|turn| * speed) over each unscaled window."""
    if len(windows) == 0:
        return np.empty(0, dtype=np.float32)
    turn_rad = np.abs(np.arctan2(windows[..., _TURN_SIN], windows[..., _TURN_COS]))
    return np.sum(turn_rad * windows[..., _SPEED], axis=1).astype(np.float32)


def multi_hour_behavior_features(feats_df: pd.DataFrame, context=None) -> np.ndarray:
    """Compute rolling 1h / 3h / 6h behavioral + optional spatial context features per row.

    Designed to catch physics-consistent anomalies that short 10-step windows miss:
    circling, loitering, sudden mid-sea stops/drifting, repeated cable passes, and
    erratic SAR/evasive maneuvers.
    """
    n = len(feats_df)
    out = np.zeros((n, len(BEHAVIOR_FEATURE_NAMES)), dtype=np.float32)
    if n == 0:
        return out

    seg = feats_df["segment"].to_numpy()
    t = (feats_df["timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)
    d_n = feats_df["d_north"].to_numpy(dtype=np.float64)
    d_e = feats_df["d_east"].to_numpy(dtype=np.float64)
    moved_m = feats_df["moved_m"].to_numpy(dtype=np.float64)
    speed = feats_df["speed"].to_numpy(dtype=np.float64)
    turn_abs = np.abs(np.arctan2(feats_df["turn_sin"].to_numpy(dtype=np.float64),
                                 feats_df["turn_cos"].to_numpy(dtype=np.float64)))
    turn_energy = feats_df["turn_speed_step"].to_numpy(dtype=np.float64)

    if context is not None:
        lat = feats_df["latitude"].to_numpy(dtype=np.float64)
        lon = feats_df["longitude"].to_numpy(dtype=np.float64)
        near_hub = context.is_near_hub(lat, lon)
        corridor_density = context.corridor_log_density(lat, lon)
        corridor_dist = context.corridor_distance_km(lat, lon)
        corridor_rarity = (corridor_dist / (1.0 + corridor_density)).astype(np.float32)
    else:
        near_hub = np.zeros(n, dtype=bool)
        corridor_rarity = np.zeros(n, dtype=np.float32)

    offshore_slow = ((speed < 2.0) & (~near_hub)).astype(np.float64)

    for s, e in zip(*block_bounds(seg)):
        m = e - s
        ts = t[s:e]
        cs_n = np.concatenate(([0.0], np.cumsum(d_n[s:e])))
        cs_e = np.concatenate(([0.0], np.cumsum(d_e[s:e])))
        cs_arc = np.concatenate(([0.0], np.cumsum(moved_m[s:e])))
        cs_te = np.concatenate(([0.0], np.cumsum(turn_energy[s:e])))
        cs_turn = np.concatenate(([0.0], np.cumsum(turn_abs[s:e])))
        cs_spd = np.concatenate(([0.0], np.cumsum(speed[s:e])))
        cs_spd2 = np.concatenate(([0.0], np.cumsum(speed[s:e] ** 2)))
        cs_slow = np.concatenate(([0.0], np.cumsum(offshore_slow[s:e])))

        hi = np.arange(1, m + 1)
        lo_1h = np.searchsorted(ts, ts - 3600.0, side="left")
        lo_3h = np.searchsorted(ts, ts - 10800.0, side="left")
        lo_6h = np.searchsorted(ts, ts - 21600.0, side="left")

        def _tortuosity(lo):
            arc = cs_arc[hi] - cs_arc[lo]
            net = np.hypot(cs_n[hi] - cs_n[lo], cs_e[hi] - cs_e[lo])
            # Only meaningful if vessel actually moved at least 500 m
            raw_t = np.where(arc >= 500.0, arc / np.maximum(net, 100.0), 1.0)
            return np.log1p(np.maximum(0.0, raw_t - 1.0))

        cnt_1h = np.maximum(1, hi - lo_1h)
        cnt_3h = np.maximum(1, hi - lo_3h)

        mean_spd_1h = (cs_spd[hi] - cs_spd[lo_1h]) / cnt_1h
        mean_spd_3h = (cs_spd[hi] - cs_spd[lo_3h]) / cnt_3h
        var_spd_3h = np.maximum(0.0, (cs_spd2[hi] - cs_spd2[lo_3h]) / cnt_3h - mean_spd_3h ** 2)

        # Previous speed (before the last 1h) minus current 1h speed: flags mid-voyage sudden stop/drift
        prev_cnt = np.maximum(1, lo_1h - lo_3h)
        has_prev = (lo_1h - lo_3h) >= 2
        prev_spd = np.where(has_prev, (cs_spd[lo_1h] - cs_spd[lo_3h]) / prev_cnt, mean_spd_1h)
        speed_drop = np.where(
            has_prev & (~near_hub[s:e]) & (prev_spd >= 3.0),
            np.maximum(0.0, prev_spd - mean_spd_1h),
            0.0,
        )

        out[s:e, 0] = cs_te[hi] - cs_te[lo_1h]
        out[s:e, 1] = cs_te[hi] - cs_te[lo_3h]
        out[s:e, 2] = _tortuosity(lo_1h)
        out[s:e, 3] = _tortuosity(lo_3h)
        out[s:e, 4] = _tortuosity(lo_6h)
        out[s:e, 5] = cs_turn[hi] - cs_turn[lo_3h]
        out[s:e, 6] = np.sqrt(var_spd_3h)
        out[s:e, 7] = speed_drop
        out[s:e, 8] = (cs_slow[hi] - cs_slow[lo_3h]) / cnt_3h
        out[s:e, 9] = corridor_rarity[s:e]

    return out


class MultiHourBehaviorModel:
    """Directed, pure-NumPy multi-hour behavioral scorer (zero cross-version sklearn pickle fragility).

    Computes 4 physically directed behavioral sub-scores from multi_hour_behavior_features
    and maps each to an empirical rarity (-log10 p) calibrated on clean normal traffic:
      1. maneuver: erratic high-speed turning (1h & 3h turn energy)
      2. loiter:   circling / back-and-forth tortuosity coupled with sustained turning
      3. stop:     mid-voyage sudden speed drop + slow offshore drifting away from hubs
      4. corridor: optional off-corridor rarity (only active when spatial context is provided)

    Replaces the flat Isolation Forest (which diluted strong kinematic anomalies with
    irrelevant dimensions and broke across sklearn versions).
    """

    SUB_NAMES = ("maneuver", "loiter", "stop", "corridor")

    def __init__(self, n_estimators: int = 0, max_samples: int = 0, seed: int = 42):
        self.calibrators: dict[str, EmpiricalCalibrator] = {}
        self.use_corridor: bool = False

    @staticmethod
    def extract_subscores(X: np.ndarray) -> dict[str, np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        # BEHAVIOR_FEATURE_NAMES indices:
        # 0: turn_energy_1h, 1: turn_energy_3h, 2: log_tortuosity_1h, 3: log_tortuosity_3h,
        # 4: log_tortuosity_6h, 5: cum_abs_turn_3h, 6: speed_std_3h, 7: speed_drop_3h,
        # 8: offshore_slow_frac_3h, 9: corridor_rarity
        maneuver = np.maximum(X[:, 0], 0.55 * X[:, 1]) + 0.5 * X[:, 6] * np.minimum(X[:, 0] / 10.0, 2.0)
        loiter = (X[:, 3] + 0.5 * X[:, 4]) * (1.0 + 0.5 * X[:, 5]) + 0.5 * X[:, 2] * X[:, 5]
        stop = X[:, 7] * (1.0 + 2.0 * X[:, 8])
        corridor = X[:, 9]
        return {
            "maneuver": maneuver.astype(np.float32),
            "loiter": loiter.astype(np.float32),
            "stop": stop.astype(np.float32),
            "corridor": corridor.astype(np.float32),
        }

    def fit(self, X: np.ndarray, max_train: int = 200_000, seed: int = 42):
        X = np.asarray(X, dtype=np.float32)
        if len(X) > max_train:
            rng = np.random.default_rng(seed)
            X = X[rng.choice(len(X), size=max_train, replace=False)]
        subs = self.extract_subscores(X)
        self.use_corridor = bool(np.percentile(subs["corridor"], 99) > 1e-3)
        self.calibrators = {k: EmpiricalCalibrator.fit(v) for k, v in subs.items()}
        return self

    def score_components(self, X: np.ndarray) -> dict[str, np.ndarray]:
        if len(X) == 0:
            return {k: np.empty(0, dtype=np.float32) for k in self.SUB_NAMES}
        subs = self.extract_subscores(X)
        out = {}
        for k in ("maneuver", "loiter", "stop"):
            out[k] = self.calibrators[k].rarity(subs[k]).astype(np.float32)
        if self.use_corridor and np.any(subs["corridor"] > 0):
            out["corridor"] = self.calibrators["corridor"].rarity(subs["corridor"]).astype(np.float32)
        else:
            out["corridor"] = np.zeros(len(X), dtype=np.float32)
        return out

    def score(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty(0, dtype=np.float32)
        comps = self.score_components(X)
        # Keep behavioral score purely kinematic (maneuver, loiter, stop);
        # corridor_rarity is tracked separately in score_components() so off-lane test ships never hijack behavior alerts.
        stack = np.vstack([comps["maneuver"], comps["loiter"], comps["stop"]])
        base = np.max(stack, axis=0) + 0.15 * np.mean(stack, axis=0)
        return base.astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "use_corridor": self.use_corridor,
            "calibrators": {k: v.to_dict() for k, v in self.calibrators.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MultiHourBehaviorModel":
        m = cls()
        m.use_corridor = bool(d.get("use_corridor", False))
        m.calibrators = {k: EmpiricalCalibrator.from_dict(v) for k, v in d["calibrators"].items()}
        return m


# ---------------------------------------------------------------------------
# Channel 3: Dark ships (AIS-off gaps)
# ---------------------------------------------------------------------------

def dark_ship_score(gaps_df: pd.DataFrame, max_tactical_gap_h: float = 24.0) -> np.ndarray:
    """Score extracted AIS gap events for tactical dark-ship shutoffs (1h < gap <= 24h).

    Suppresses:
      - Moored/anchored vessels (speed_before < UNDERWAY_GAP_SPEED_MS or nav_status in {1, 5})
      - Ships near learned ports/anchorages (near_hub) or monitoring box edges (near_edge)
      - Multi-day regional absences (> max_tactical_gap_h = 24 h)
      - Port-call round-trips where a ship disappears and reappears at nearly the same spot
        hours later (implied_gap_speed < 1.5 m/s)
      - Duplicate-MMSI teleports (implied_gap_speed > MAX_SPEED_MS), which belong to Spoofing.

    Rewards genuine dark transits (1.5 <= implied_gap_speed <= MAX_SPEED_MS) inside dense
    AIS coverage, boosted by duration, dead-reckoning detour offset, and course/speed change.
    """
    if len(gaps_df) == 0:
        return np.empty(0, dtype=np.float32)

    underway = gaps_df["was_underway"].to_numpy(dtype=bool)
    near_hub = gaps_df["near_hub"].to_numpy(dtype=bool)
    near_edge = gaps_df["near_edge"].to_numpy(dtype=bool)
    gap_h_raw = gaps_df["gap_hours"].to_numpy(dtype=np.float64)
    imp_spd = gaps_df["implied_gap_speed_ms"].to_numpy(dtype=np.float64)
    tactical = (gap_h_raw > 1.0) & (gap_h_raw <= max_tactical_gap_h)
    dark_transit = (imp_spd >= 1.5) & (imp_spd <= MAX_SPEED_MS)
    eligible = underway & (~near_hub) & (~near_edge) & tactical & dark_transit

    gap_h = np.minimum(gap_h_raw, max_tactical_gap_h)
    spd0 = gaps_df["speed_before"].to_numpy(dtype=np.float64)
    dr_km = gaps_df["dr_offset_m"].to_numpy(dtype=np.float64) / 1000.0
    cog_chg = gaps_df["course_change_deg"].to_numpy(dtype=np.float64)
    spd_chg = gaps_df["speed_change_ms"].to_numpy(dtype=np.float64)
    cov = (
        gaps_df["coverage_density"].to_numpy(dtype=np.float64)
        if "coverage_density" in gaps_df.columns
        else np.full(len(gaps_df), 3.0, dtype=np.float64)
    )
    # Strong preference for silences occurring deep inside dense AIS coverage
    cov_weight = np.clip(0.20 + 0.80 * (cov / 5.0), 0.20, 1.0)

    expected_km = np.maximum(spd0 * gap_h * 3.6, 5.0)
    duration_term = np.log1p(gap_h) * np.minimum(imp_spd / UNDERWAY_GAP_SPEED_MS, 3.0)
    dr_term = 2.5 * np.minimum(dr_km / expected_km, 3.0)
    maneuver_term = 0.6 * (cog_chg / 90.0) + 0.3 * (spd_chg / 5.0)

    raw = cov_weight * (duration_term + dr_term + maneuver_term)
    return np.where(eligible, raw, 0.0).astype(np.float32)


def active_dark_ship_scores_from_gaps(gaps_df: pd.DataFrame, max_tactical_gap_h: float = 24.0) -> np.ndarray:
    """Evaluate the active-silence formula on extracted gap events so /predict/gap has its own calibrator."""
    if len(gaps_df) == 0:
        return np.empty(0, dtype=np.float32)
    underway = gaps_df["was_underway"].to_numpy(dtype=bool)
    near_hub = gaps_df["near_hub"].to_numpy(dtype=bool)
    near_edge = gaps_df["near_edge"].to_numpy(dtype=bool)
    gap_h = gaps_df["gap_hours"].to_numpy(dtype=np.float64)
    spd0 = gaps_df["speed_before"].to_numpy(dtype=np.float64)
    tactical = (gap_h > 1.0) & (gap_h <= max_tactical_gap_h)
    eligible = underway & (~near_hub) & (~near_edge) & tactical
    raw = np.log1p(np.minimum(gap_h, max_tactical_gap_h)) * np.minimum(spd0 / UNDERWAY_GAP_SPEED_MS, 3.0)
    return np.where(eligible, raw, 0.0).astype(np.float32)


def active_dark_ship_score(
    gap_s: float,
    speed_before: float,
    nav_status_before: int = -1,
    near_hub: bool = False,
    near_edge: bool = False,
    max_tactical_gap_h: float = 24.0,
) -> float:
    """Score a vessel that is *currently* silent in live streaming (has not reappeared yet)."""
    gap_h = max(0.0, gap_s) / 3600.0
    if (
        speed_before < UNDERWAY_GAP_SPEED_MS
        or nav_status_before in (1, 5)
        or near_hub
        or near_edge
        or gap_h <= 1.0
        or gap_h > max_tactical_gap_h
    ):
        return 0.0
    return float(np.log1p(min(gap_h, max_tactical_gap_h)) * min(speed_before / UNDERWAY_GAP_SPEED_MS, 3.0))


# ---------------------------------------------------------------------------
# Empirical Rarity Calibration & Three-Channel Fusion
# ---------------------------------------------------------------------------

class EmpiricalCalibrator:
    """Maps raw scores from one channel onto a calibrated rarity scale: -log10(p_emp).

    Stores a compact quantile grid (JSON-serializable) fitted on clean normal calibration
    scores. Uses left-continuous empirical survival probability P(S_normal >= s) so
    tied / zero-inflated distributions map s == 0 to p = 1.0 (rarity = 0.0).
    """

    def __init__(self, grid_probs: list[float], grid_values: list[float], n_ref: int):
        self.grid_probs = [float(p) for p in grid_probs]
        self.grid_values = [float(v) for v in grid_values]
        self.n_ref = int(n_ref)

    @classmethod
    def fit(cls, clean_scores: np.ndarray, n_grid: int = 400) -> "EmpiricalCalibrator":
        scores = np.asarray(clean_scores, dtype=np.float64)
        scores = scores[np.isfinite(scores)]
        if len(scores) == 0:
            return cls([0.0, 1.0], [0.0, 1.0], 1)
        body = np.linspace(0.0, 0.90, n_grid // 4, endpoint=False)
        tail = 1.0 - np.geomspace(0.10, max(1.0 / (len(scores) + 1), 1e-5), n_grid - len(body))
        probs = np.unique(np.clip(np.concatenate([body, tail, [1.0]]), 0.0, 1.0))
        vals = np.quantile(scores, probs)
        return cls(probs.tolist(), vals.tolist(), int(len(scores)))

    def p_value(self, scores) -> np.ndarray:
        """Left-continuous empirical survival probability P(S_normal >= s), floored at 1 / (n_ref + 1)."""
        arr = np.asarray(scores, dtype=np.float64)
        scalar = arr.ndim == 0
        arr_1d = np.atleast_1d(arr)
        gv = np.asarray(self.grid_values, dtype=np.float64)
        gp = np.asarray(self.grid_probs, dtype=np.float64)

        # Left-edge interpolation: negate & reverse so np.interp returns the LOWEST prob matching tied values
        # -> cdf_left = P(S < s), so P(S >= s) = 1 - cdf_left (gives p(0.0) = 1.0 on zero-inflated scores!)
        cdf_left = np.interp(-arr_1d, -gv[::-1], gp[::-1], left=1.0, right=0.0)
        p_floor = 1.0 / (self.n_ref + 1.0)
        p = np.maximum(1.0 - cdf_left, p_floor)

        max_v = gv[-1]
        above = arr_1d > max_v
        if np.any(above):
            spread = max_v - gv[len(gv) // 2]
            if spread <= 1e-6:
                spread = max(max_v - gv[0], 1.0)
            excess = (arr_1d[above] - max_v) / spread
            p[above] = p_floor * np.exp(-np.minimum(excess, 50.0))
        return float(p[0]) if scalar else p.astype(np.float64)

    def rarity(self, scores) -> np.ndarray:
        """Calibrated rarity score = -log10(p_value). Higher = rarer / more anomalous."""
        p = self.p_value(scores)
        return -np.log10(np.maximum(p, 1e-12))

    def threshold_for_far(self, far: float) -> float:
        """Raw score threshold corresponding to a target false-alarm rate."""
        far = float(np.clip(far, 1e-6, 0.5))
        return float(np.interp(1.0 - far, self.grid_probs, self.grid_values))

    def to_dict(self) -> dict:
        return {"grid_probs": self.grid_probs, "grid_values": self.grid_values, "n_ref": self.n_ref}

    @classmethod
    def from_dict(cls, d: dict) -> "EmpiricalCalibrator":
        return cls(d["grid_probs"], d["grid_values"], d["n_ref"])


def combine_behavior_rarities(ae_rarity, mh_rarity, turn_rarity):
    """Blend GRU autoencoder, multi-hour and 10-step turn-energy rarities into one behavior score.

    Weights were chosen on validation vessels only (3 injection seeds). The second term is a floor
    that keeps sudden stops, which barely turn, from being diluted by the sum.
    """
    a = np.asarray(ae_rarity, dtype=np.float64)
    m = np.asarray(mh_rarity, dtype=np.float64)
    t = np.asarray(turn_rarity, dtype=np.float64)
    return np.maximum(0.25 * a + 0.75 * m + t, 1.25 * m)


def channel_rarity_thresholds(
    total_far: float = DEFAULT_TOTAL_FAR,
    budgets: dict[str, float] | None = None,
) -> dict[str, float]:
    """Convert total FAR budget and per-channel shares into rarity (-log10(p)) thresholds."""
    b = budgets or DEFAULT_CHANNEL_BUDGETS
    return {ch: float(-np.log10(max(total_far * b[ch], 1e-9))) for ch in CHANNEL_NAMES}


def hybrid_score(reconstruction, physics, reconstruction_threshold, physics_threshold):
    """Legacy v1 hybrid score (kept for backwards compatibility and v1 vs v2 benchmark comparison)."""
    return np.maximum(reconstruction / reconstruction_threshold, physics / physics_threshold)
