"""Unit tests for tools/majsoul_bridge/schedule_policy.py."""

import os
import random
import sys
from datetime import datetime, timedelta

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BRIDGE = os.path.join(ROOT, "tools", "majsoul_bridge")
if BRIDGE not in sys.path:
    sys.path.insert(0, BRIDGE)

from schedule_policy import (  # noqa: E402
    DailyState,
    ScheduleConfig,
    can_start_session,
    record_session_end,
    should_stop_queuing,
)


def _dt(h: int, m: int, day: int = 27) -> datetime:
    return datetime(2026, 12, day, h, m, 0)


def test_active_window_bounds():
    cfg = ScheduleConfig(active_start="09:30", active_end="23:00", min_remaining_min=25)
    st = DailyState(date="2026-12-27")

    ok, reason, wait_s = can_start_session(_dt(8, 30), st, cfg)
    assert not ok and reason == "before_active_window" and wait_s == 3600.0

    ok, reason, _ = can_start_session(_dt(9, 30), st, cfg)
    assert ok and reason == "ok"

    ok, reason, _ = can_start_session(_dt(22, 30), st, cfg)
    assert ok and reason == "ok"

    # 22:40 leaves only 20 min (< 25 min)
    ok, reason, wait_s = can_start_session(_dt(22, 40), st, cfg)
    assert not ok and reason == "after_active_window"
    expected_next = (_dt(9, 30, day=28) - _dt(22, 40)).total_seconds()
    assert abs(wait_s - expected_next) < 1e-6


def test_two_hour_session_limit_and_one_hour_cooldown():
    cfg = ScheduleConfig(max_session_min=120, cooldown_min=60, cooldown_jitter_min=10)
    st = DailyState(date="2026-12-27")
    start_ts = _dt(10, 0).timestamp()

    stop, reason = should_stop_queuing(_dt(11, 59), start_ts, 4, st, cfg)
    assert not stop and reason == "continue"

    stop, reason = should_stop_queuing(_dt(12, 0), start_ts, 4, st, cfg)
    assert stop and reason == "max_session_time"

    cd = record_session_end(
        _dt(12, 15).timestamp(), 135 * 60, 5, st, cfg, rng=random.Random(0), stop_reason=reason
    )
    assert 60 * 60 <= cd <= 70 * 60
    assert st.daily_games == 5
    assert st.daily_active_sec == 135 * 60

    # Blocked during cooldown
    ok, r, wait_s = can_start_session(_dt(13, 0), st, cfg)
    assert not ok and r == "cooldown" and wait_s > 0

    # Allowed after cooldown
    ok, r, _ = can_start_session(datetime.fromtimestamp(st.cooldown_until_ts + 5), st, cfg)
    assert ok and r == "ok"


def test_daily_caps_games_and_time():
    cfg = ScheduleConfig(max_daily_games=30, max_daily_min=480, min_remaining_min=25)
    st = DailyState(date="2026-12-27", daily_games=28, daily_active_sec=200 * 60)

    stop, reason = should_stop_queuing(_dt(14, 0), _dt(13, 30).timestamp(), 1, st, cfg)
    assert not stop
    stop, reason = should_stop_queuing(_dt(14, 0), _dt(13, 30).timestamp(), 2, st, cfg)
    assert stop and reason == "daily_game_cap"

    st.daily_games = 30
    ok, reason, _ = can_start_session(_dt(15, 0), st, cfg)
    assert not ok and reason == "daily_game_cap"

    # Daily time cap: 460 min used -> only 20 min left (< 25 min min_remaining)
    st2 = DailyState(date="2026-12-27", daily_games=10, daily_active_sec=460 * 60)
    ok, reason, _ = can_start_session(_dt(15, 0), st2, cfg)
    assert not ok and reason == "daily_time_cap"

    # In-session daily time cap hit
    st3 = DailyState(date="2026-12-27", daily_games=10, daily_active_sec=450 * 60)
    stop, reason = should_stop_queuing(_dt(15, 30), _dt(15, 0).timestamp(), 1, st3, cfg)
    assert stop and reason == "daily_time_cap"


def test_persistence_and_midnight_rollover_preserves_cooldown(tmp_path):
    path = str(tmp_path / "scheduler_state.json")
    cfg = ScheduleConfig(cooldown_min=60, cooldown_jitter_min=0, active_start="00:00", active_end="23:59")
    st = DailyState.load(path, _dt(23, 30, day=27))
    record_session_end(
        _dt(23, 30, day=27).timestamp(),
        3600,
        4,
        st,
        cfg,
        rng=random.Random(1),
        state_path=path,
        stop_reason="outside_active_window",
    )

    # Reload same night: persists counters and cooldown
    reloaded_same = DailyState.load(path, _dt(23, 45, day=27))
    assert reloaded_same.daily_games == 4
    assert reloaded_same.daily_active_sec == 3600
    assert reloaded_same.cooldown_until_ts == (_dt(23, 30, day=27) + timedelta(minutes=60)).timestamp()

    # Reload after midnight: daily counters reset, BUT cooldown from 23:30->00:30 is preserved!
    reloaded_next = DailyState.load(path, _dt(0, 10, day=28))
    assert reloaded_next.date == "2026-12-28"
    assert reloaded_next.daily_games == 0
    assert reloaded_next.daily_active_sec == 0.0
    ok, reason, wait_s = can_start_session(_dt(0, 10, day=28), reloaded_next, cfg)
    assert not ok and reason == "cooldown" and abs(wait_s - 1200.0) < 1e-6


def test_window_end_triggers_graceful_stop():
    cfg = ScheduleConfig(active_start="09:30", active_end="23:00", min_remaining_min=25)
    st = DailyState(date="2026-12-27")
    stop, reason = should_stop_queuing(_dt(22, 34), _dt(21, 30).timestamp(), 1, st, cfg)
    assert not stop
    stop, reason = should_stop_queuing(_dt(22, 35), _dt(21, 30).timestamp(), 1, st, cfg)
    assert stop and reason == "outside_active_window"
