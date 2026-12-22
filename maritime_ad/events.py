"""Event grouping and streaming alert deduplication.

Instead of firing repeated alerts on every consecutive window of the same
vessel incident, groups nearby detections per MMSI into discrete events.
Used identically in offline evaluation (event recall, time-to-detect, false
alarms per vessel-day) and in app/live_client.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class AlertEvent:
    event_id: str
    mmsi: int | str
    start_ts: float
    end_ts: float
    peak_score: float
    channels: set[str] = field(default_factory=set)
    n_alerts: int = 1
    peak_ts: float = 0.0

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id,
            "mmsi": self.mmsi,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "peak_ts": self.peak_ts,
            "duration_s": round(max(0.0, self.end_ts - self.start_ts), 1),
            "peak_score": round(float(self.peak_score), 4),
            "channels": sorted(self.channels),
            "n_alerts": self.n_alerts,
        }


def group_alert_events(
    mmsis,
    timestamps,
    scores,
    flagged,
    channels=None,
    merge_gap_s: float = 3600.0,
) -> list[AlertEvent]:
    """Merge consecutive flagged alerts on the same vessel within merge_gap_s into events."""
    flagged_arr = np.asarray(flagged, dtype=bool)
    if not flagged_arr.any():
        return []

    idx = np.flatnonzero(flagged_arr)
    mmsi_arr = np.asarray(mmsis)[idx]
    ts_s = _to_epoch_seconds(timestamps)[idx]
    score_arr = np.asarray(scores, dtype=float)[idx]
    ch_arr = [channels[i] for i in idx] if channels is not None else [set() for _ in idx]

    order = np.lexsort((ts_s, mmsi_arr.astype(str)))
    events: list[AlertEvent] = []
    counter = 0

    for k in order:
        m = mmsi_arr[k]
        t = float(ts_s[k])
        sc = float(score_arr[k])
        ch = set(ch_arr[k]) if isinstance(ch_arr[k], (list, tuple, set)) else ({ch_arr[k]} if ch_arr[k] else set())

        if events and events[-1].mmsi == m and (t - events[-1].end_ts) <= merge_gap_s:
            ev = events[-1]
            ev.end_ts = max(ev.end_ts, t)
            ev.n_alerts += 1
            ev.channels.update(ch)
            if sc > ev.peak_score:
                ev.peak_score = sc
                ev.peak_ts = t
        else:
            counter += 1
            events.append(
                AlertEvent(
                    event_id=f"{m}-{counter}",
                    mmsi=int(m) if isinstance(m, (np.integer, int)) else m,
                    start_ts=t,
                    end_ts=t,
                    peak_score=sc,
                    channels=ch,
                    n_alerts=1,
                    peak_ts=t,
                )
            )
    return events


class LiveEventGrouper:
    """Stateful alert deduplicator for live AIS streaming."""

    def __init__(self, merge_gap_s: float = 3600.0, cooldown_s: float = 600.0):
        self.merge_gap_s = float(merge_gap_s)
        self.cooldown_s = float(cooldown_s)
        self._active: dict[int | str, AlertEvent] = {}
        self._last_emitted: dict[int | str, float] = {}
        self._seq = 0

    def update(
        self,
        mmsi: int | str,
        ts: float,
        score: float,
        channels: list[str] | set[str],
    ) -> tuple[AlertEvent, bool]:
        """Record a flagged detection; returns (event, should_notify_gui)."""
        ch = set(channels)
        ev = self._active.get(mmsi)
        if ev is not None and (ts - ev.end_ts) <= self.merge_gap_s:
            new_channel = bool(ch - ev.channels)
            ev.end_ts = max(ev.end_ts, ts)
            ev.n_alerts += 1
            ev.channels.update(ch)
            raised_peak = score > ev.peak_score * 1.25
            if score > ev.peak_score:
                ev.peak_score = score
                ev.peak_ts = ts
            should_notify = new_channel or raised_peak or (ts - self._last_emitted.get(mmsi, 0.0) >= self.cooldown_s)
            if should_notify:
                self._last_emitted[mmsi] = ts
            return ev, should_notify

        self._seq += 1
        ev = AlertEvent(
            event_id=f"{mmsi}-{self._seq}",
            mmsi=mmsi,
            start_ts=ts,
            end_ts=ts,
            peak_score=score,
            channels=ch,
            n_alerts=1,
            peak_ts=ts,
        )
        self._active[mmsi] = ev
        self._last_emitted[mmsi] = ts
        return ev, True

    def evict_older_than(self, cutoff_ts: float) -> None:
        stale = [m for m, ev in self._active.items() if ev.end_ts < cutoff_ts]
        for m in stale:
            self._active.pop(m, None)
            self._last_emitted.pop(m, None)


def _to_epoch_seconds(timestamps) -> np.ndarray:
    arr = np.asarray(timestamps)
    if np.issubdtype(arr.dtype, np.number):
        return arr.astype(np.float64)
    dt = pd.Series(pd.to_datetime(timestamps, utc=True))
    return (dt - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)
