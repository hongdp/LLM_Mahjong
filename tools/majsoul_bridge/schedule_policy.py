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
    min_session_games: int = 4          # randomized per-session game cap lower bound
    max_session_games: int = 7          # randomized per-session game cap upper bound
    min_session_min: int = 65           # randomized per-session duration lower bound
    max_cooldown_min: int = 0           # >cooldown_min enables adaptive window pacing
    start_jitter_max_min: int = 0       # daily wake delay 0..N min past active_start
    est_game_min: float = 11.0          # est. minutes per match (4E≈11, 4S≈24)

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
    daily_start_offset_min: float | None = None
    sessions: list[dict] = field(default_factory=list)

    def rollover_if_needed(self, now_dt: datetime) -> bool:
        """Reset daily counters on a new local date, preserving cooldown."""
        today = now_dt.strftime("%Y-%m-%d")
        if self.date != today:
            self.date = today
            self.daily_active_sec = 0.0
            self.daily_games = 0
            self.daily_start_offset_min = None
            self.sessions = []
            return True
        return False

    @classmethod
    def load(cls, path: str, now_dt: datetime) -> "DailyState":
        if not os.path.exists(path):
            return cls(date=now_dt.strftime("%Y-%m-%d"))
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        raw_offset = raw.get("daily_start_offset_min", None)
        state = cls(
            date=str(raw.get("date", now_dt.strftime("%Y-%m-%d"))),
            daily_active_sec=float(raw.get("daily_active_sec", 0.0)),
            daily_games=int(raw.get("daily_games", 0)),
            last_session_end_ts=float(raw.get("last_session_end_ts", 0.0)),
            cooldown_until_ts=float(raw.get("cooldown_until_ts", 0.0)),
            daily_start_offset_min=None if raw_offset is None else float(raw_offset),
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


def plan_next_session(
    state: DailyState,
    cfg: ScheduleConfig,
    rng: random.Random | None = None,
) -> tuple[int, float]:
    """Draw randomized per-session (max_games, max_minutes) caps."""
    r = rng if rng is not None else random.Random()
    remaining_games = max(1, cfg.max_daily_games - state.daily_games)
    remaining_min = max(1.0, cfg.max_daily_min - state.daily_active_sec / 60.0)

    lo_g = max(1, min(cfg.min_session_games, cfg.max_session_games))
    hi_g = max(lo_g, cfg.max_session_games)
    if remaining_games <= lo_g + 1:
        target_games = remaining_games
    else:
        target_games = min(remaining_games, r.randint(lo_g, hi_g))

    lo_m = max(1.0, min(float(cfg.min_session_min), float(cfg.max_session_min)))
    hi_m = float(cfg.max_session_min)
    target_min = min(remaining_min, hi_m, r.uniform(lo_m, hi_m))
    return target_games, target_min


def can_start_session(
    now_dt: datetime,
    state: DailyState,
    cfg: ScheduleConfig,
    rng: random.Random | None = None,
    state_path: str | None = None,
) -> tuple[bool, str, float]:
    """Check whether a new play session may start now.

    Returns (allowed, reason, suggested_wait_sec).
    """
    state.rollover_if_needed(now_dt)
    now_ts = now_dt.timestamp()
    start_dt, end_dt = cfg.window_bounds(now_dt)
    min_rem = timedelta(minutes=cfg.min_remaining_min)

    if state.daily_start_offset_min is None:
        if cfg.start_jitter_max_min > 0:
            r = rng if rng is not None else random.Random()
            state.daily_start_offset_min = round(r.uniform(0.0, float(cfg.start_jitter_max_min)), 2)
        else:
            state.daily_start_offset_min = 0.0
        if state_path:
            state.save_atomic(state_path)

    effective_start_dt = start_dt + timedelta(minutes=state.daily_start_offset_min)

    if now_dt < effective_start_dt:
        return False, "before_active_window", max(1.0, (effective_start_dt - now_dt).total_seconds())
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
    session_game_cap: int | None = None,
    session_min_cap: float | None = None,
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
    if session_game_cap is not None and session_games >= session_game_cap:
        return True, "session_game_cap"
    if session_min_cap is not None and elapsed >= session_min_cap * 60.0:
        return True, "session_time_cap"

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

    When cfg.max_cooldown_min > cfg.cooldown_min, adaptively paces remaining breaks
    so the daily game budget spreads naturally across the remaining active window.
    Returns the cooldown duration in seconds.
    """
    r = rng if rng is not None else random.Random()
    state.daily_active_sec += max(0.0, float(session_sec))
    state.daily_games += max(0, int(session_games))

    rem_games = max(0, cfg.max_daily_games - state.daily_games)
    if rem_games > 0 and cfg.max_cooldown_min > cfg.cooldown_min:
        now_dt = datetime.fromtimestamp(float(now_ts))
        _, end_dt = cfg.window_bounds(now_dt)
        avg_sg = 0.5 * (max(1, cfg.min_session_games) + max(1, cfg.max_session_games))
        rem_sessions = max(1.0, rem_games / max(1.0, avg_sg))
        rem_window_min = max(0.0, (end_dt - now_dt).total_seconds() / 60.0 - cfg.min_remaining_min)
        rem_play_min = rem_games * max(1.0, float(cfg.est_game_min))
        ideal_gap_min = (rem_window_min - rem_play_min) / rem_sessions
        min_cd = float(cfg.cooldown_min)
        max_cd = float(cfg.max_cooldown_min)
        base_gap = max(min_cd, min(max_cd, ideal_gap_min))
        jitter = r.uniform(0.0, max(0.0, float(cfg.cooldown_jitter_min)))
        gap_min = base_gap * r.uniform(0.85, 1.15) + jitter * 0.25
        gap_min = max(min_cd, min(max_cd, gap_min))
        cooldown_sec = gap_min * 60.0
    else:
        jitter_min = r.uniform(0.0, max(0.0, float(cfg.cooldown_jitter_min)))
        cooldown_sec = (cfg.cooldown_min + jitter_min) * 60.0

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
