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
    plan_next_session,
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


def test_plan_next_session_and_per_session_stops():
    cfg = ScheduleConfig(
        min_session_games=4,
        max_session_games=7,
        min_session_min=65,
        max_session_min=120,
        max_daily_games=30,
        max_daily_min=480,
    )
    rng = random.Random(42)
    st = DailyState(date="2026-12-27")
    for _ in range(20):
        g_cap, m_cap = plan_next_session(st, cfg, rng=rng)
        assert 4 <= g_cap <= 7
        assert 65.0 <= m_cap <= 120.0

    # Small tail avoids leaving a lonely 1-game session
    st_tail = DailyState(date="2026-12-27", daily_games=25)
    g_tail, _ = plan_next_session(st_tail, cfg, rng=rng)
    assert g_tail == 5

    # Per-session caps stop queuing cleanly
    start_ts = _dt(10, 0).timestamp()
    stop, why = should_stop_queuing(
        _dt(10, 45), start_ts, 5, st, cfg, session_game_cap=5, session_min_cap=90.0
    )
    assert stop and why == "session_game_cap"

    stop, why = should_stop_queuing(
        _dt(11, 20), start_ts, 3, st, cfg, session_game_cap=7, session_min_cap=75.0
    )
    assert stop and why == "session_time_cap"


def test_full_day_30_east_games_spread_naturally():
    cfg = ScheduleConfig(
        active_start="09:30",
        active_end="23:00",
        min_remaining_min=25,
        max_session_min=120,
        min_session_min=65,
        cooldown_min=60,
        max_cooldown_min=150,
        cooldown_jitter_min=15,
        min_session_games=4,
        max_session_games=7,
        max_daily_games=30,
        max_daily_min=480,
        start_jitter_max_min=30,
        est_game_min=11.0,
    )
    rng = random.Random(20261227)
    st = DailyState(date="2026-12-27")
    now = _dt(9, 30)
    sessions = []

    while True:
        ok, reason, wait_s = can_start_session(now, st, cfg, rng=rng)
        if not ok:
            if reason in ("before_active_window", "cooldown"):
                now = now + timedelta(seconds=wait_s + 1)
                continue
            break
        g_cap, m_cap = plan_next_session(st, cfg, rng=rng)
        start_dt = now
        games = 0
        stop_reason = ""
        while True:
            games += 1
            now = now + timedelta(minutes=11)
            stop, why = should_stop_queuing(
                now,
                start_dt.timestamp(),
                games,
                st,
                cfg,
                session_game_cap=g_cap,
                session_min_cap=m_cap,
            )
            if stop:
                stop_reason = why
                break
        dur_sec = (now - start_dt).total_seconds()
        cd_sec = record_session_end(
            now.timestamp(), dur_sec, games, st, cfg, rng=rng, stop_reason=stop_reason
        )
        sessions.append((start_dt, now, games, dur_sec / 60.0, cd_sec / 60.0, stop_reason))

    assert len(sessions) >= 4
    assert sum(s[2] for s in sessions) <= 30
    assert st.daily_active_sec <= 480 * 60
    assert all(s[3] <= 120.0 for s in sessions)
    assert all(s[4] >= 60.0 for s in sessions)
    # Morning start & afternoon/evening coverage
    assert sessions[0][0].hour < 11
    assert sessions[-1][1].hour >= 18


def test_daily_start_jitter_persists_and_resets(tmp_path):
    path = str(tmp_path / "scheduler_state.json")
    cfg = ScheduleConfig(
        active_start="09:30",
        active_end="23:00",
        start_jitter_max_min=30,
    )
    st = DailyState.load(path, _dt(9, 0, day=27))
    ok, reason, _ = can_start_session(_dt(9, 0, day=27), st, cfg, rng=random.Random(7), state_path=path)
    assert not ok and reason == "before_active_window"
    first_offset = st.daily_start_offset_min
    assert first_offset is not None and 0.0 <= first_offset <= 30.0

    # Reload same date keeps identical offset
    st_same = DailyState.load(path, _dt(9, 15, day=27))
    assert st_same.daily_start_offset_min == first_offset

    # Next date resets offset to None until re-drawn
    st_next = DailyState.load(path, _dt(9, 0, day=28))
    assert st_next.daily_start_offset_min is None


def test_serve_bot_override_tracking():
    import pytest

    pytest.importorskip("torch")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from scripts.serve_mjai_bot import State

    class _DummyBot:
        def __init__(self):
            self.game_record = {"kyokus": [{"decisions": []}]}

    st = object.__new__(State)
    st.bot = _DummyBot()
    st.log = None
    st.game_overrides = 0
    st.consecutive_overrides = 0
    st.total_overrides = 0

    decs = st.bot.game_record["kyokus"][0]["decisions"]
    decs.extend([
        {"phase": "turn", "executed": "6p", "override": True},
        {"phase": "claim", "executed": "skip", "override": False},
        {"phase": "turn", "executed": "S", "override": True},
        {"phase": "turn", "executed": "3s", "override": True},
    ])
    st.flush_decisions()
    assert st.game_overrides == 3
    assert st.consecutive_overrides == 3
    assert st.total_overrides == 3

    # Non-overridden turn resets consecutive counter but preserves totals.
    decs.append({"phase": "turn", "executed": "1m", "override": False})
    st.flush_decisions()
    assert st.game_overrides == 3
    assert st.consecutive_overrides == 0
    assert st.total_overrides == 3

    # Already-logged decisions are not double-counted.
    st.flush_decisions()
    assert st.game_overrides == 3
    assert st.total_overrides == 3


def test_serve_bot_per_game_rotation(tmp_path, monkeypatch):
    import json
    import pytest

    pytest.importorskip("torch")
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import scripts.serve_mjai_bot as smb

    class _DummyPolicy:
        def __init__(self, tag):
            self.tag = tag

    class _DummyBot:
        def __init__(self, policy):
            self.policy = policy
            self.n_decisions = 0
            self.game_record = {"kyokus": []}
            self.on_game_end = None

    monkeypatch.setattr(smb, "load_policy", lambda p, d, t: _DummyPolicy(p))
    monkeypatch.setattr(smb, "MjaiDnnBot", _DummyBot)

    p0 = str(tmp_path / "expA" / "m0.pt")
    p1 = str(tmp_path / "expB" / "m1.pt")
    state_file = str(tmp_path / "per_game_rotate_state.json")
    games_dir = str(tmp_path / "games")

    st = smb.State(p0, "cpu", 0.0, None, rotate_ckpts=[p0, p1], rotate_state_path=state_file)
    st.games_dir = games_dir
    st.temperature = 0.0

    seen_names = []
    for step in range(4):
        st.select_model_for_new_game()
        seen_names.append(st.name)
        st.bot.n_decisions = 10
        st._write_game({"seat": step % 4, "kyokus": []})

    assert seen_names == ["expA/m0.pt", "expB/m1.pt", "expA/m0.pt", "expB/m1.pt"]
    assert st._prior_decisions + st.bot.n_decisions == 40

    saved_jsons = sorted(os.listdir(games_dir))
    assert len(saved_jsons) == 4
    stamped = [json.load(open(os.path.join(games_dir, fn)))["model_name"] for fn in saved_jsons]
    # Note: files within the same second overwrite the same timestamp filename; check rotate state too.
    assert json.loads(open(state_file).read())["next_index"] == 2
    assert set(stamped).issubset({"expA/m0.pt", "expB/m1.pt"})

    # Reload picks up next_index=2 -> expA/m0.pt
    st2 = smb.State(p0, "cpu", 0.0, None, rotate_ckpts=[p0, p1], rotate_state_path=state_file)
    st2.select_model_for_new_game()
    assert st2.name == "expA/m0.pt"
    assert json.loads(open(state_file).read())["next_index"] == 1
