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
    # Opt-in human-like schedule randomization (all backward-compatible defaults)
    human_schedule: bool = False
    end_jitter_min: int = 0             # subtract 0..N min from active_end once per day
    daily_games_min: int = 0            # >0 enables daily randomized game budget [min, max]
    daily_games_max: int = 0
    light_day_prob: float = 0.0         # probability of drawing a lighter day budget
    light_day_games_min: int = 6
    light_day_games_max: int = 10
    session_game_weights: tuple[float, ...] = ()
    cooldown_short_min: float = 40.0
    cooldown_short_max: float = 115.0
    cooldown_long_min: float = 120.0
    cooldown_long_max: float = 240.0
    long_break_prob: float = 0.30
    meal_long_break_prob: float = 0.60
    inter_game_pause_min_sec: float = 0.0
    inter_game_pause_max_sec: float = 0.0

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
    daily_end_offset_min: float | None = None
    daily_game_budget: int | None = None
    is_light_day: bool = False
    sessions: list[dict] = field(default_factory=list)

    def rollover_if_needed(self, now_dt: datetime) -> bool:
        """Reset daily counters on a new local date, preserving cooldown."""
        today = now_dt.strftime("%Y-%m-%d")
        if self.date != today:
            self.date = today
            self.daily_active_sec = 0.0
            self.daily_games = 0
            self.daily_start_offset_min = None
            self.daily_end_offset_min = None
            self.daily_game_budget = None
            self.is_light_day = False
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
        raw_end_offset = raw.get("daily_end_offset_min", None)
        raw_budget = raw.get("daily_game_budget", None)
        state = cls(
            date=str(raw.get("date", now_dt.strftime("%Y-%m-%d"))),
            daily_active_sec=float(raw.get("daily_active_sec", 0.0)),
            daily_games=int(raw.get("daily_games", 0)),
            last_session_end_ts=float(raw.get("last_session_end_ts", 0.0)),
            cooldown_until_ts=float(raw.get("cooldown_until_ts", 0.0)),
            daily_start_offset_min=None if raw_offset is None else float(raw_offset),
            daily_end_offset_min=None if raw_end_offset is None else float(raw_end_offset),
            daily_game_budget=None if raw_budget is None else int(raw_budget),
            is_light_day=bool(raw.get("is_light_day", False)),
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


def ensure_daily_plan(
    state: DailyState,
    cfg: ScheduleConfig,
    rng: random.Random | None = None,
    state_path: str | None = None,
) -> bool:
    """Lazily draw and persist daily randomized start/end offsets and game budget."""
    r = rng if rng is not None else random.Random()
    changed = False

    if state.daily_start_offset_min is None:
        if cfg.start_jitter_max_min > 0:
            state.daily_start_offset_min = round(r.uniform(0.0, float(cfg.start_jitter_max_min)), 2)
        else:
            state.daily_start_offset_min = 0.0
        changed = True

    if state.daily_end_offset_min is None:
        if cfg.end_jitter_min > 0:
            state.daily_end_offset_min = round(r.uniform(0.0, float(cfg.end_jitter_min)), 2)
        else:
            state.daily_end_offset_min = 0.0
        changed = True

    if (
        state.daily_game_budget is None
        and cfg.daily_games_min > 0
        and cfg.daily_games_max >= cfg.daily_games_min
    ):
        if cfg.light_day_prob > 0.0 and r.random() < cfg.light_day_prob:
            lo = max(1, cfg.light_day_games_min)
            hi = max(lo, cfg.light_day_games_max)
            state.daily_game_budget = min(cfg.max_daily_games, r.randint(lo, hi))
            state.is_light_day = True
        else:
            lo = max(1, min(cfg.max_daily_games, cfg.daily_games_min))
            hi = max(lo, min(cfg.max_daily_games, cfg.daily_games_max))
            state.daily_game_budget = r.randint(lo, hi)
            state.is_light_day = False
        changed = True

    if changed and state_path:
        state.save_atomic(state_path)
    return changed


def effective_daily_game_cap(state: DailyState, cfg: ScheduleConfig) -> int:
    if state.daily_game_budget is not None:
        return min(cfg.max_daily_games, max(0, int(state.daily_game_budget)))
    return cfg.max_daily_games


def effective_window_bounds(
    now_dt: datetime,
    state: DailyState,
    cfg: ScheduleConfig,
) -> tuple[datetime, datetime]:
    start_dt, end_dt = cfg.window_bounds(now_dt)
    eff_start = start_dt + timedelta(minutes=float(state.daily_start_offset_min or 0.0))
    eff_end = end_dt - timedelta(minutes=float(state.daily_end_offset_min or 0.0))
    min_span = timedelta(minutes=max(60, cfg.min_remaining_min * 2))
    if eff_end < eff_start + min_span:
        eff_end = min(end_dt, eff_start + min_span)
    return eff_start, eff_end


def is_meal_window(dt: datetime) -> bool:
    """Return True if local time falls in lunch (11:30-13:30) or dinner (17:30-19:30)."""
    mins = dt.hour * 60 + dt.minute
    return (11 * 60 + 30 <= mins <= 13 * 60 + 30) or (17 * 60 + 30 <= mins <= 19 * 60 + 30)


def sample_inter_game_pause_sec(
    cfg: ScheduleConfig,
    rng: random.Random | None = None,
) -> float:
    """Sample a human-like pause between matches (80% short <=65s, 20% longer)."""
    if cfg.inter_game_pause_max_sec <= 0.0:
        return 0.0
    r = rng if rng is not None else random.Random()
    lo = max(0.0, float(cfg.inter_game_pause_min_sec))
    hi = max(lo, float(cfg.inter_game_pause_max_sec))
    mid = min(hi, max(lo, 65.0))
    if hi <= mid or r.random() < 0.80:
        return r.uniform(lo, mid)
    return r.uniform(mid, hi)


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
    daily_cap = effective_daily_game_cap(state, cfg)
    remaining_games = max(1, daily_cap - state.daily_games)
    remaining_min = max(1.0, cfg.max_daily_min - state.daily_active_sec / 60.0)

    lo_g = max(1, min(cfg.min_session_games, cfg.max_session_games))
    hi_g = max(lo_g, cfg.max_session_games)
    expected_len = hi_g - lo_g + 1
    if cfg.session_game_weights and len(cfg.session_game_weights) == expected_len:
        if remaining_games <= lo_g:
            target_games = remaining_games
        else:
            drawn = r.choices(
                range(lo_g, hi_g + 1), weights=cfg.session_game_weights, k=1
            )[0]
            target_games = min(remaining_games, drawn)
    elif remaining_games <= lo_g + 1:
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
    ensure_daily_plan(state, cfg, rng=rng, state_path=state_path)
    now_ts = now_dt.timestamp()
    effective_start_dt, effective_end_dt = effective_window_bounds(now_dt, state, cfg)
    min_rem = timedelta(minutes=cfg.min_remaining_min)

    if now_dt < effective_start_dt:
        return False, "before_active_window", max(1.0, (effective_start_dt - now_dt).total_seconds())
    if now_dt > effective_end_dt - min_rem:
        return False, "after_active_window", _seconds_until_next_window(now_dt, cfg)

    if state.daily_games >= effective_daily_game_cap(state, cfg):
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
    start_dt, _ = cfg.window_bounds(now_dt)
    _, effective_end_dt = effective_window_bounds(now_dt, state, cfg)
    min_rem = timedelta(minutes=cfg.min_remaining_min)

    if state.daily_games + session_games >= effective_daily_game_cap(state, cfg):
        return True, "daily_game_cap"
    if elapsed >= cfg.max_session_min * 60.0:
        return True, "max_session_time"
    if state.daily_active_sec + elapsed >= cfg.max_daily_min * 60.0:
        return True, "daily_time_cap"
    if now_dt < start_dt or now_dt >= effective_end_dt - min_rem:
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
    """Update daily totals, assign cooldown break, and optionally save.

    When cfg.human_schedule is True, samples a skewed continuous mixture of short
    breaks and longer breaks (elevated probability around lunch/dinner hours) to
    eliminate metronomic exact-60m clamping.
    Returns the cooldown duration in seconds.
    """
    r = rng if rng is not None else random.Random()
    state.daily_active_sec += max(0.0, float(session_sec))
    state.daily_games += max(0, int(session_games))

    break_type = ""
    if cfg.human_schedule:
        now_dt = datetime.fromtimestamp(float(now_ts))
        p_long = cfg.meal_long_break_prob if is_meal_window(now_dt) else cfg.long_break_prob
        if r.random() < p_long:
            break_type = "long"
            lo = max(1.0, float(cfg.cooldown_long_min))
            hi = max(lo, float(cfg.cooldown_long_max))
            mode = lo + 0.375 * (hi - lo)
        else:
            break_type = "short"
            lo = max(1.0, float(cfg.cooldown_short_min))
            hi = max(lo, float(cfg.cooldown_short_max))
            mode = lo + 0.37 * (hi - lo)
        gap_min = r.triangular(lo, hi, mode) if hi > lo else lo
        cooldown_sec = gap_min * 60.0
    else:
        rem_games = max(0, effective_daily_game_cap(state, cfg) - state.daily_games)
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
    entry: dict = {
        "end_ts": round(float(now_ts), 1),
        "duration_min": round(max(0.0, float(session_sec)) / 60.0, 2),
        "games": max(0, int(session_games)),
        "cooldown_min": round(cooldown_sec / 60.0, 2),
        "reason": stop_reason,
    }
    if break_type:
        entry["break_type"] = break_type
    state.sessions.append(entry)
    if state_path:
        state.save_atomic(state_path)
    return cooldown_sec
