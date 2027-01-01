"""Unit tests for strict UI-only MAKA automation helpers and runner CLI wiring."""

from __future__ import annotations

import io
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

BRIDGE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "tools", "majsoul_bridge")
)
if BRIDGE_DIR not in sys.path:
    sys.path.insert(0, BRIDGE_DIR)

import maka_ui  # noqa: E402
from maka_ui import (  # noqa: E402
    DEFAULT_LOBBY_PAIPU_BTN,
    MakaConfig,
    MakaCoords,
    MakaState,
    has_jade_cost_indicator,
    is_lobby_bottom_bar,
    is_maka_modal_action_btn,
    is_maka_report_ready,
    is_shop_screen,
    parse_probe_clicks,
    run_maka_ui_pass,
    save_grid_overlay,
)
import xvfb_runner  # noqa: E402

LIVE_DIR = Path("/data/LLM_Mahjong/experiments/majsoul_xvfb_live")


def test_maka_coords_default_and_roundtrip(tmp_path: Path):
    default = MakaCoords.load(str(tmp_path / "missing.json"))
    assert default.calibrated is False
    assert default.lobby_paipu_btn == DEFAULT_LOBBY_PAIPU_BTN == (925, 665)

    p = tmp_path / "maka_coords.json"
    src = MakaCoords(
        lobby_paipu_btn=(925, 665),
        calibrated=True,
        paipu_back_btn=(80, 48),
        row_maka_btns=[(1080, 220), (1080, 320)],
        confirm_trigger_btn=(640, 480),
        cancel_modal_btn=(500, 480),
        report_back_btn=(80, 48),
        grade_crop_box=(900, 120, 1180, 260),
    )
    src.save_atomic(str(p))
    loaded = MakaCoords.load(str(p))
    assert loaded == src


def test_maka_state_rollover_and_quota(tmp_path: Path):
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    for name in (
        "game_20261227_150000_seat0.json",
        "game_20261227_160000_seat0.json",
        "game_20261227_170000_seat0.json",
    ):
        (games_dir / name).write_text("{}", encoding="utf-8")

    state_path = tmp_path / "maka_state.json"
    day1 = datetime(2026, 12, 27, 17, 0)
    cfg = MakaConfig(daily_limit=2)
    st = MakaState.load(str(state_path), day1)
    assert st.can_trigger(cfg, str(games_dir)) == (True, "ok")
    assert st.pending_game_files(str(games_dir)) == [
        "game_20261227_170000_seat0.json",
        "game_20261227_160000_seat0.json",
        "game_20261227_150000_seat0.json",
    ]

    st.mark_processed("game_20261227_170000_seat0.json")
    assert st.visible_pending_rows(str(games_dir), 4) == [
        (1, "game_20261227_160000_seat0.json"),
        (2, "game_20261227_150000_seat0.json"),
    ]
    st.daily_triggers = 2
    st.quota_exhausted = True
    st.save_atomic(str(state_path))

    reloaded = MakaState.load(str(state_path), day1)
    assert reloaded.can_trigger(cfg, str(games_dir)) == (False, "quota_exhausted")

    reloaded.quota_exhausted = False
    assert reloaded.can_trigger(cfg, str(games_dir)) == (False, "daily_limit_reached")

    # Next day rollover resets quota counters but retains processed history
    day2 = datetime(2026, 12, 28, 9, 30)
    next_day = MakaState.load(str(state_path), day2)
    assert next_day.daily_triggers == 0
    assert next_day.quota_exhausted is False
    assert "game_20261227_170000_seat0.json" in next_day.processed_game_files
    assert next_day.pending_game_files(str(games_dir)) == [
        "game_20261227_160000_seat0.json",
        "game_20261227_150000_seat0.json",
    ]

    # Empty games directory
    empty_dir = tmp_path / "empty_games"
    empty_dir.mkdir()
    assert next_day.can_trigger(cfg, str(empty_dir)) == (False, "no_pending_games")

    # Processed list bounded to 200 entries
    for i in range(250):
        next_day.mark_processed(f"game_{i:04d}.json")
    assert len(next_day.processed_game_files) == 200


def test_parse_probe_clicks():
    assert parse_probe_clicks("") == []
    assert parse_probe_clicks("925,665,3.0; 1100,250") == [
        (925, 665, 3.0),
        (1100, 250, 2.5),
    ]
    with pytest.raises(ValueError):
        parse_probe_clicks("1500,100,1.0")
    with pytest.raises(ValueError):
        parse_probe_clicks("100")
    with pytest.raises(ValueError):
        parse_probe_clicks("100,100,-1")


def test_run_maka_ui_pass_refuses_uncalibrated_and_in_game(tmp_path: Path):
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    (games_dir / "game_20261227_155637_seat0.json").write_text("{}", encoding="utf-8")

    bm = MagicMock()
    bm.is_in_game.return_value = False
    bm.browser._action_queue = MagicMock()

    res = run_maka_ui_pass(bm, str(tmp_path), MakaConfig(), MakaCoords(calibrated=False))
    assert res["ok"] is False
    assert res["reason"] == "uncalibrated"
    assert res["triggered"] == 0
    bm.browser._action_queue.put.assert_not_called()

    bm.is_in_game.return_value = True
    res2 = run_maka_ui_pass(bm, str(tmp_path), MakaConfig(), MakaCoords(calibrated=True))
    assert res2["ok"] is False
    assert res2["reason"] == "in_game"
    bm.browser._action_queue.put.assert_not_called()


def test_record_attempt_jsonl(tmp_path: Path):
    out = MakaState.record_attempt(str(tmp_path), {"game_file": "g1.json", "status": "triggered"})
    lines = Path(out).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    obj = json.loads(lines[0])
    assert obj["game_file"] == "g1.json"
    assert obj["status"] == "triggered"
    assert "ts" in obj


def test_image_guards_synthetic_and_grid(tmp_path: Path):
    PIL = pytest.importorskip("PIL")
    from PIL import Image

    # Synthetic shop screen: gold header at (70,48),(220,48), dark top bar elsewhere
    shop = Image.new("RGB", (1280, 720), (30, 30, 30))
    for x in range(40, 260):
        for y in range(25, 70):
            shop.putpixel((x, y), (210, 175, 100))
    assert is_shop_screen(shop) is True
    assert is_lobby_bottom_bar(shop) is False

    # Dark screen is not shop and has no jade cost indicator
    dark = Image.new("RGB", (1280, 720), (20, 20, 20))
    assert is_shop_screen(dark) is False
    assert has_jade_cost_indicator(dark) is False
    assert has_jade_cost_indicator(None) is False

    # Synthetic jade orb strictly inside the action button region (520, 455, 760, 535)
    jade = Image.new("RGB", (1280, 720), (20, 20, 20))
    for x in range(560, 584):
        for y in range(480, 504):
            jade.putpixel((x, y), (30, 180, 240))
    assert has_jade_cost_indicator(jade) is True

    # Grid overlay output check
    buf = io.BytesIO()
    dark.save(buf, format="PNG")
    grid_path = tmp_path / "grid.png"
    save_grid_overlay(buf.getvalue(), str(grid_path), step=80)
    out_im = Image.open(grid_path)
    assert out_im.size == (1280, 720)


def test_image_guards_on_real_screenshots():
    pytest.importorskip("PIL")
    from PIL import Image

    lobby_path = LIVE_DIR / "run_silver_check3.png"
    gameover_path = LIVE_DIR / "ref_gameover_confirm.png"
    if not lobby_path.exists() or not gameover_path.exists():
        pytest.skip("live calibration screenshots not present")

    lobby_vp = Image.open(lobby_path).convert("RGB").crop((0, 149, 1280, 869))
    assert is_lobby_bottom_bar(lobby_vp) is True
    assert is_shop_screen(lobby_vp) is False

    gameover_vp = Image.open(gameover_path).convert("RGB").crop((0, 149, 1280, 869))
    assert is_lobby_bottom_bar(gameover_vp) is False
    assert is_shop_screen(gameover_vp) is False
    assert maka_ui.is_gameover_ok_button(gameover_vp) is True


def test_maka_modal_and_report_regression_real_screenshots():
    pytest.importorskip("PIL")
    from PIL import Image

    modal_path = LIVE_DIR / "maka_shots/probe_20261227_185055/probe_02_after_1032_159.png"
    report_path = LIVE_DIR / "maka_shots/probe_20261227_185237/probe_03_after_640_495.png"
    if not modal_path.exists() or not report_path.exists():
        pytest.skip("real MAKA modal/report screenshots not present")

    modal_im = Image.open(modal_path).convert("RGB")
    assert is_maka_modal_action_btn(modal_im) is True
    assert has_jade_cost_indicator(modal_im) is False
    assert is_maka_report_ready(modal_im) is False
    assert is_shop_screen(modal_im) is False

    report_im = Image.open(report_path).convert("RGB")
    assert is_maka_modal_action_btn(report_im) is True
    assert has_jade_cost_indicator(report_im) is False
    assert is_maka_report_ready(report_im) is True
    assert is_shop_screen(report_im) is False


def test_xvfb_runner_parse_args_maka(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["xvfb_runner.py", "--mode", "maka", "--maka-probe", "--maka-probe-clicks", "925,665,2.0"],
    )
    a1 = xvfb_runner.parse_args()
    assert a1.mode == "maka"
    assert a1.maka_probe is True
    assert a1.maka_probe_clicks == "925,665,2.0"

    monkeypatch.setattr(
        sys,
        "argv",
        ["xvfb_runner.py", "--mode", "run", "--auto-maka", "--maka-daily-limit", "5"],
    )
    a2 = xvfb_runner.parse_args()
    assert a2.mode == "run"
    assert a2.auto_maka is True
    assert a2.maka_daily_limit == 5

    monkeypatch.setattr(
        sys,
        "argv",
        ["xvfb_runner.py", "--mode", "run", "--ckpt-queue", "a.pt,b.pt,c.pt"],
    )
    a3 = xvfb_runner.parse_args()
    assert a3.ckpt_queue == "a.pt,b.pt,c.pt"


def test_read_game_model_name(tmp_path: Path):
    games_dir = tmp_path / "games"
    games_dir.mkdir()
    (games_dir / "g1.json").write_text(json.dumps({"model_name": "bc49.pt"}), encoding="utf-8")
    (games_dir / "g2.json").write_text(json.dumps({"seat": 0}), encoding="utf-8")
    assert maka_ui._read_game_model_name(str(games_dir), "g1.json", "fallback") == "bc49.pt"
    assert maka_ui._read_game_model_name(str(games_dir), "g2.json", "fallback") == "fallback"
    assert maka_ui._read_game_model_name(str(games_dir), "missing.json", "fallback") == "fallback"


def test_model_queue_state_and_validation(tmp_path: Path):
    q1 = tmp_path / "m1.pt"
    q2 = tmp_path / "m2.pt"
    q1.write_bytes(b"")
    q2.write_bytes(b"")
    parsed = xvfb_runner.parse_ckpt_queue(f"{q1}, {q2}")
    assert parsed == [str(q1), str(q2)]
    with pytest.raises(FileNotFoundError):
        xvfb_runner.parse_ckpt_queue(str(tmp_path / "nope.pt"))

    st_path = str(tmp_path / "model_queue_state.json")
    mq = xvfb_runner.ModelQueueState.load(st_path, parsed)
    assert mq.current_ckpt() == str(q1)
    assert mq.advance(0, st_path) == str(q1)  # 0-game abort doesn't rotate
    assert mq.advance(4, st_path) == str(q2)
    reloaded = xvfb_runner.ModelQueueState.load(st_path, parsed)
    assert reloaded.current_ckpt() == str(q2)
    assert reloaded.advance(4, st_path) == str(q1)  # cycles cleanly
    assert len(reloaded.completed_sessions) == 2

    # Changing queue resets index to 0
    q3 = tmp_path / "m3.pt"
    q3.write_bytes(b"")
    changed = xvfb_runner.ModelQueueState.load(st_path, [str(q3), str(q1)])
    assert changed.index == 0
    assert changed.current_ckpt() == str(q3)


def test_serve_mjai_bot_write_game_stamps_model_provenance(tmp_path: Path):
    scripts_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "scripts")
    )
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    pytest.importorskip("torch")
    import serve_mjai_bot

    dummy = object.__new__(serve_mjai_bot.State)
    dummy.games_dir = str(tmp_path / "games")
    dummy.name = "exp124s2_S2/games_384000000.pt"
    dummy.ckpt = "/data/LLM_Mahjong/experiments/exp124s2_S2/games_384000000.pt"
    dummy.temperature = 0.0
    dummy.log = None
    dummy.record = MagicMock()

    dummy._write_game({"seat": 2, "kyokus": [{"decisions": [{"a": 1, "_logged": True}]}], "end_game": {}})
    saved = list((tmp_path / "games").glob("game_*_seat2.json"))
    assert len(saved) == 1
    obj = json.loads(saved[0].read_text(encoding="utf-8"))
    assert obj["model_name"] == "exp124s2_S2/games_384000000.pt"
    assert obj["ckpt"] == dummy.ckpt
    assert obj["temperature"] == 0.0
    assert "_logged" not in obj["kyokus"][0]["decisions"][0]


def test_wait_for_lobby_after_session_confirm_bg_and_shop_abort(monkeypatch):
    import types

    PIL = pytest.importorskip("PIL")
    from PIL import Image

    def _to_png(im):
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    # Fake game.img_proc so ImgTemp.MAIN_MENU imports cleanly outside MC venv
    fake_img_proc = types.ModuleType("game.img_proc")
    fake_img_proc.ImgTemp = types.SimpleNamespace(MAIN_MENU="MAIN_MENU")
    monkeypatch.setitem(sys.modules, "game.img_proc", fake_img_proc)
    monkeypatch.setattr(xvfb_runner.time, "sleep", lambda _s: None)

    clicks = []
    monkeypatch.setattr(
        xvfb_runner,
        "_ui_click",
        lambda _bm, x, y, **_kw: clicks.append((x, y)) or {"ok": True},
    )

    # Frame 1: gameover confirm button
    go = Image.new("RGB", (1280, 720), (20, 20, 20))
    for rx in (1100, 1145, 1190, 1235):
        for ry in (640, 680):
            go.putpixel((rx, ry), (245, 210, 100))
    # Frame 2: post-match overlay (neither confirm nor lobby nor shop)
    overlay = Image.new("RGB", (1280, 720), (30, 30, 40))
    # Frame 3: lobby bottom bar
    lobby = Image.new("RGB", (1280, 720), (20, 20, 20))
    lobby.putpixel((1240, 55), (210, 180, 140))
    lobby.putpixel((1150, 650), (210, 60, 80))
    lobby.putpixel((1180, 650), (230, 220, 200))

    frames = iter([_to_png(go), _to_png(overlay), _to_png(lobby)])
    bm = MagicMock()
    bm.browser.screen_shot.side_effect = lambda: next(frames)
    bm.automation.g_v.comp_temp.return_value = (False, 99.0)

    assert xvfb_runner._wait_for_lobby_after_session(bm, timeout_s=30.0) is True
    assert clicks == [(1170, 660), (200, 360)]

    # Shop screen must abort immediately without clicking
    clicks.clear()
    shop = Image.new("RGB", (1280, 720), (30, 30, 30))
    for x in range(40, 260):
        for y in range(25, 70):
            shop.putpixel((x, y), (210, 175, 100))
    bm.browser.screen_shot.side_effect = lambda: _to_png(shop)
    assert xvfb_runner._wait_for_lobby_after_session(bm, timeout_s=30.0) is False
    assert clicks == []


def test_xvfb_runner_reexec_flag_and_script_path(monkeypatch):
    assert os.path.isfile(xvfb_runner.SCRIPT_PATH)
    assert os.path.basename(xvfb_runner.SCRIPT_PATH) == "xvfb_runner.py"
    monkeypatch.setattr(sys, "argv", ["xvfb_runner.py", "--mode", "run"])
    assert xvfb_runner.parse_args().no_reexec is False
    monkeypatch.setattr(sys, "argv", ["xvfb_runner.py", "--mode", "run", "--no-reexec"])
    assert xvfb_runner.parse_args().no_reexec is True
