"""Human-schedule duty-cycle policy for automated Majsoul testing.

Pure-Python, zero external dependencies, atomic JSON persistence so restarts
never reset the daily 8h / 30-game caps or active cooldown breaks.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, time as dt_time, timedelta


def _parse_hhmm(value: str) -> dt_time:
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected HH:MM, got {value!r}")
    h, m = int(parts[0]), int(parts[1])
    if not (0 <= h <= 23 and 0 <= m <= 59):
        raise ValueError(f"Invalid HH:MM time: {value!r}")
    return dt_time(hour=h, minute=m)


@dataclass
class ScheduleConfig:
    """Anti-ban duty-cycle parameters mimicking human play patterns."""

    max_session_min: int = 120          # max continuous session length (2h)
    cooldown_min: int = 60              # minimum break between sessions (1h)
    cooldown_jitter_min: int = 15       # extra random break (0..15m)
    max_daily_min: int = 480            # max total active play per day (8h)
    max_daily_games: int = 30           # max total completed matches per day
    active_start: str = "09:30"         # local time HH:MM
    active_end: str = "23:00"           # local time HH:MM
    min_remaining_min: int = 25         # don't start/re-queue with <25m left

    def window_bounds(self, day_dt: datetime) -> tuple[datetime, datetime]:
        t_start = _parse_hhmm(self.active_start)
        t_end = _parse_hhmm(self.active_end)
        start_dt = day_dt.replace(
            hour=t_start.hour, minute=t_start.minute, second=0, microsecond=0
        )
        end_dt = day_dt.replace(
            hour=t_end.hour, minute=t_end.minute, second=0, microsecond=0
        )
        if end_dt <= start_dt:
            raise ValueError(
                f"active_end ({self.active_end}) must be after active_start ({self.active_start})"
            )
        return start_dt, end_dt


@dataclass
class DailyState:
    """Persisted cross-restart state for daily caps and break cooldown."""

    date: str
    daily_active_sec: float = 0.0
    daily_games: int = 0
    last_session_end_ts: float = 0.0
    cooldown_until_ts: float = 0.0
    sessions: list[dict] = field(default_factory=list)

    def rollover_if_needed(self, now_dt: datetime) -> bool:
        """Reset daily counters on a new local date, preserving cooldown."""
        today = now_dt.strftime("%Y-%m-%d")
        if self.date != today:
            self.date = today
            self.daily_active_sec = 0.0
            self.daily_games = 0
            self.sessions = []
            return True
        return False

    @classmethod
    def load(cls, path: str, now_dt: datetime) -> "DailyState":
        if not os.path.exists(path):
            return cls(date=now_dt.strftime("%Y-%m-%d"))
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        state = cls(
            date=str(raw.get("date", now_dt.strftime("%Y-%m-%d"))),
            daily_active_sec=float(raw.get("daily_active_sec", 0.0)),
            daily_games=int(raw.get("daily_games", 0)),
            last_session_end_ts=float(raw.get("last_session_end_ts", 0.0)),
            cooldown_until_ts=float(raw.get("cooldown_until_ts", 0.0)),
            sessions=list(raw.get("sessions", [])),
        )
        state.rollover_if_needed(now_dt)
        return state

    def save_atomic(self, path: str) -> None:
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)


def _seconds_until_next_window(now_dt: datetime, cfg: ScheduleConfig) -> float:
    start_dt, end_dt = cfg.window_bounds(now_dt)
    if now_dt < start_dt:
        return max(1.0, (start_dt - now_dt).total_seconds())
    next_start = start_dt + timedelta(days=1)
    return max(1.0, (next_start - now_dt).total_seconds())


def can_start_session(
    now_dt: datetime, state: DailyState, cfg: ScheduleConfig
) -> tuple[bool, str, float]:
    """Check whether a new play session may start now.

    Returns (allowed, reason, suggested_wait_sec).
    """
    state.rollover_if_needed(now_dt)
    now_ts = now_dt.timestamp()
    start_dt, end_dt = cfg.window_bounds(now_dt)
    min_rem = timedelta(minutes=cfg.min_remaining_min)

    if now_dt < start_dt:
        return False, "before_active_window", max(1.0, (start_dt - now_dt).total_seconds())
    if now_dt > end_dt - min_rem:
        return False, "after_active_window", _seconds_until_next_window(now_dt, cfg)

    if state.daily_games >= cfg.max_daily_games:
        return False, "daily_game_cap", _seconds_until_next_window(now_dt, cfg)

    max_daily_sec = cfg.max_daily_min * 60.0
    min_rem_sec = cfg.min_remaining_min * 60.0
    if state.daily_active_sec > max_daily_sec - min_rem_sec:
        return False, "daily_time_cap", _seconds_until_next_window(now_dt, cfg)

    if now_ts < state.cooldown_until_ts:
        return False, "cooldown", max(1.0, state.cooldown_until_ts - now_ts)

    return True, "ok", 0.0


def should_stop_queuing(
    now_dt: datetime,
    session_start_ts: float,
    session_games: int,
    state: DailyState,
    cfg: ScheduleConfig,
) -> tuple[bool, str]:
    """Check whether to disable auto-requeue (still finishing any live match)."""
    now_ts = now_dt.timestamp()
    elapsed = max(0.0, now_ts - session_start_ts)
    start_dt, end_dt = cfg.window_bounds(now_dt)
    min_rem = timedelta(minutes=cfg.min_remaining_min)

    if state.daily_games + session_games >= cfg.max_daily_games:
        return True, "daily_game_cap"
    if elapsed >= cfg.max_session_min * 60.0:
        return True, "max_session_time"
    if state.daily_active_sec + elapsed >= cfg.max_daily_min * 60.0:
        return True, "daily_time_cap"
    if now_dt < start_dt or now_dt >= end_dt - min_rem:
        return True, "outside_active_window"

    return False, "continue"


def record_session_end(
    now_ts: float,
    session_sec: float,
    session_games: int,
    state: DailyState,
    cfg: ScheduleConfig,
    rng: random.Random | None = None,
    state_path: str | None = None,
    stop_reason: str = "",
) -> float:
    """Update daily totals, assign cooldown break (>= cooldown_min), and optionally save.

    Returns the cooldown duration in seconds.
    """
    r = rng if rng is not None else random.Random()
    jitter_min = r.uniform(0.0, max(0.0, float(cfg.cooldown_jitter_min)))
    cooldown_sec = (cfg.cooldown_min + jitter_min) * 60.0

    state.daily_active_sec += max(0.0, float(session_sec))
    state.daily_games += max(0, int(session_games))
    state.last_session_end_ts = float(now_ts)
    state.cooldown_until_ts = float(now_ts) + cooldown_sec
    state.sessions.append(
        {
            "end_ts": round(float(now_ts), 1),
            "duration_min": round(max(0.0, float(session_sec)) / 60.0, 2),
            "games": max(0, int(session_games)),
            "cooldown_min": round(cooldown_sec / 60.0, 2),
            "reason": stop_reason,
        }
    )
    if state_path:
        state.save_atomic(state_path)
    return cooldown_sec
