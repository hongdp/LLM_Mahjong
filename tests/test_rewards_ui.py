"""Unit tests for strict UI-only Majsoul free reward claiming (rewards_ui.py)."""

from __future__ import annotations

import io
import json
import os
import sys
from datetime import datetime, timezone

import pytest
from PIL import Image, ImageDraw

BRIDGE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "tools", "majsoul_bridge")
)
if BRIDGE_DIR not in sys.path:
    sys.path.insert(0, BRIDGE_DIR)

import rewards_ui as rui  # noqa: E402
import xvfb_runner  # noqa: E402


def _png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _paint_lobby(im: Image.Image) -> Image.Image:
    """Paint minimal calibrated Lobby bottom-bar signature matching maka_ui.is_lobby_bottom_bar."""
    d = ImageDraw.Draw(im)
    d.point((1240, 55), fill=(220, 190, 140))    # gear
    d.point((1150, 650), fill=(210, 60, 50))     # shop roof
    d.point((1180, 650), fill=(220, 210, 200))   # neko
    return im


def _paint_shop(im: Image.Image) -> Image.Image:
    """Paint minimal Shop screen signature matching maka_ui.is_shop_screen."""
    d = ImageDraw.Draw(im)
    d.point((70, 48), fill=(200, 160, 100))
    d.point((220, 48), fill=(200, 160, 100))
    d.point((1240, 55), fill=(20, 20, 20))
    d.point((400, 48), fill=(20, 20, 20))
    d.point((600, 60), fill=(20, 20, 20))
    return im


def _fill_box(im: Image.Image, box: tuple[int, int, int, int], color: tuple[int, int, int]) -> None:
    ImageDraw.Draw(im).rectangle(box, fill=color)


def _new_canvas(bg: tuple[int, int, int] = (30, 35, 60)) -> Image.Image:
    return Image.new("RGB", (1280, 720), bg)


class _FakeQueue:
    def put(self, fn):
        fn()


class _FakeBrowser:
    def __init__(self, handler):
        self._handler = handler
        self._action_queue = _FakeQueue()
        self.page = self
        self.viewport_size = {"width": 1280, "height": 720}
        self.mouse = self
        self.clicks: list[tuple[int, int]] = []
        self._pending_xy: tuple[int, int] = (0, 0)

    def move(self, x, y, steps=1):
        self._pending_xy = (x, y)

    def down(self):
        pass

    def up(self):
        self.clicks.append(self._pending_xy)
        self._handler.on_click(*self._pending_xy)

    def screen_shot(self) -> bytes:
        return _png_bytes(self._handler.current_image())


class _FakeSt:
    browser_width = 1280
    browser_height = 720


class _FakeBM:
    def __init__(self, handler, in_game: bool = False):
        self.browser = _FakeBrowser(handler)
        self.st = _FakeSt()
        self._in_game = in_game

    def is_in_game(self) -> bool:
        return self._in_game


class _StateMachine:
    def __init__(
        self,
        *,
        event_charm_red: bool = False,
        charm_gold: bool = False,
        bounty_gold_passes: int = 0,
        starlight_lobby_red: bool = False,
        starlight_gold: bool = False,
        qingyun_gold: bool = False,
        mail_rows: list[dict[str, bool]] | None = None,
        shop_on_screen: str = "",
    ):
        self.screen = "lobby"
        self.event_charm_red = event_charm_red
        self.charm_gold = charm_gold
        self.bounty_gold_passes = bounty_gold_passes
        self.starlight_lobby_red = starlight_lobby_red
        self.starlight_gold = starlight_gold
        self.qingyun_gold = qingyun_gold
        self.mail_rows = [dict(r) for r in (mail_rows or [])]
        self.mail_selected = 0
        self.shop_on_screen = shop_on_screen
        self.events: list[tuple[str, int, int]] = []

    def on_click(self, x: int, y: int) -> None:
        self.events.append((self.screen, x, y))
        def _near(pt, tol=10):
            return abs(x - pt[0]) <= tol and abs(y - pt[1]) <= tol

        if self.screen == "lobby":
            if _near(rui.LOBBY_EVENT_BTN):
                self.screen = "event"
            elif _near(rui.LOBBY_STARLIGHT_BTN):
                self.screen = "starlight"
            elif _near(rui.LOBBY_QINGYUN_BTN):
                self.screen = "qingyun"
            elif _near(rui.LOBBY_MAIL_BTN):
                self.screen = "mail"
                self.mail_selected = 0
        elif self.screen == "event":
            if _near(rui.EVENT_CHARM_TAB_BTN):
                self.screen = "charm"
            elif _near(rui.EVENT_BOUNTY_TAB_BTN):
                self.screen = "bounty"
            elif _near(rui.EVENT_CLOSE_BTN):
                self.screen = "lobby"
        elif self.screen == "charm":
            if _near(rui.CHARM_CLAIM_BTN) and self.charm_gold:
                self.charm_gold = False
                self.screen = "charm_overlay"
            elif _near(rui.EVENT_BOUNTY_TAB_BTN):
                self.screen = "bounty"
            elif _near(rui.EVENT_CLOSE_BTN):
                self.screen = "lobby"
        elif self.screen == "charm_overlay":
            if _near(rui.REWARD_DISMISS_POS):
                self.screen = "charm"
        elif self.screen == "bounty":
            if _near(rui.BOUNTY_ROW_BTNS[0]) and self.bounty_gold_passes > 0:
                self.bounty_gold_passes -= 1
                self.screen = "bounty_overlay"
            elif _near(rui.EVENT_CLOSE_BTN):
                self.screen = "lobby"
        elif self.screen == "bounty_overlay":
            if _near(rui.REWARD_DISMISS_POS):
                self.screen = "bounty"
        elif self.screen == "starlight":
            if _near(rui.STARLIGHT_TASKS_BTN):
                self.screen = "starlight_tasks"
            elif _near(rui.STARLIGHT_BACK_BTN):
                self.screen = "lobby"
        elif self.screen == "starlight_tasks":
            if _near(rui.STARLIGHT_CLAIM_ALL_BTN) and self.starlight_gold:
                self.starlight_gold = False
                self.starlight_lobby_red = False
                self.screen = "starlight_overlay"
            elif _near(rui.STARLIGHT_MODAL_CLOSE_BTN):
                self.screen = "starlight"
        elif self.screen == "starlight_overlay":
            if _near(rui.REWARD_DISMISS_POS):
                self.screen = "starlight_tasks"
        elif self.screen == "qingyun":
            if _near(rui.QINGYUN_REWARDS_BTN):
                self.screen = "qingyun_rewards"
            elif _near(rui.QINGYUN_BACK_BTN):
                self.screen = "lobby"
        elif self.screen == "qingyun_rewards":
            if _near(rui.QINGYUN_CLAIM_ALL_BTN) and self.qingyun_gold:
                self.qingyun_gold = False
                self.screen = "qingyun_overlay"
            elif _near(rui.QINGYUN_MODAL_CLOSE_BTN):
                self.screen = "qingyun"
        elif self.screen == "qingyun_overlay":
            if _near(rui.REWARD_DISMISS_POS):
                self.screen = "qingyun_rewards"
        elif self.screen == "mail":
            if _near(rui.MAIL_CLOSE_BTN):
                self.screen = "lobby"
            elif _near(rui.MAIL_CLAIM_BTN):
                if 0 <= self.mail_selected < len(self.mail_rows):
                    row = self.mail_rows[self.mail_selected]
                    if row.get("gold"):
                        row["gold"] = False
                        row["red"] = False
                        self.screen = "mail_overlay"
            else:
                for idx, pt in enumerate(rui.MAIL_ROW_BTNS):
                    if _near(pt, tol=16) and idx < len(self.mail_rows):
                        self.mail_selected = idx
                        if not self.mail_rows[idx].get("gold"):
                            self.mail_rows[idx]["red"] = False
                        break
        elif self.screen == "mail_overlay":
            if _near(rui.REWARD_DISMISS_POS):
                self.screen = "mail"

    def current_image(self) -> Image.Image:
        im = _new_canvas()
        if self.shop_on_screen == self.screen:
            return _paint_shop(im)
        if self.screen == "lobby":
            _paint_lobby(im)
            if self.starlight_lobby_red:
                _fill_box(im, rui.LOBBY_STARLIGHT_RED_BOX, (230, 35, 35))
            if any(r.get("red") for r in self.mail_rows):
                _fill_box(im, rui.LOBBY_MAIL_RED_BOX, (230, 35, 35))
            return im
        if self.screen == "event":
            if self.event_charm_red:
                _fill_box(im, rui.EVENT_CHARM_RED_BOX, (230, 35, 35))
            return im
        if self.screen in ("charm", "charm_overlay"):
            _fill_box(im, rui.CHARM_PRICE_RIBBON_BOX, (180, 50, 50))
            _fill_box(
                im,
                rui.CHARM_CLAIM_BOX,
                (230, 190, 100) if self.charm_gold else (182, 185, 182),
            )
            if self.charm_gold:
                # Simulate the free +60 jade icon drawn on the active charm button
                _fill_box(im, (930, 545, 955, 575), (40, 150, 220))
            return im
        if self.screen in ("bounty", "bounty_overlay"):
            _fill_box(im, rui.BOUNTY_NAVY_BOX, (25, 40, 80))
            _fill_box(im, rui.BOUNTY_CLIP_BOX, (225, 185, 100))
            for idx, (_rx, ry) in enumerate(rui.BOUNTY_ROW_BTNS):
                is_gold = idx == 0 and self.bounty_gold_passes > 0
                color = (225, 190, 105) if is_gold else (64, 87, 139)
                _fill_box(im, rui.bounty_row_box(ry), color)
            return im
        if self.screen in ("starlight_tasks", "starlight_overlay"):
            color = (227, 192, 110) if self.starlight_gold else (184, 182, 196)
            _fill_box(im, rui.STARLIGHT_CLAIM_ALL_BOX, color)
            return im
        if self.screen in ("qingyun_rewards", "qingyun_overlay"):
            color = (219, 177, 96) if self.qingyun_gold else (199, 183, 170)
            _fill_box(im, rui.QINGYUN_CLAIM_ALL_BOX, color)
            return im
        if self.screen in ("mail", "mail_overlay"):
            _fill_box(im, rui.MAIL_HEADER_NAVY_BOX, (25, 40, 80))
            _fill_box(im, rui.MAIL_BODY_NAVY_BOX, (25, 40, 80))
            for idx, (_rx, ry) in enumerate(rui.MAIL_ROW_BTNS):
                if idx < len(self.mail_rows) and self.mail_rows[idx].get("red"):
                    _fill_box(im, rui.mail_row_red_box(ry), (230, 35, 35))
            sel_gold = (
                0 <= self.mail_selected < len(self.mail_rows)
                and bool(self.mail_rows[self.mail_selected].get("gold"))
            )
            btn_color = (235, 195, 105) if sel_gold else (64, 105, 175)
            _fill_box(im, rui.MAIL_CLAIM_BOX, btn_color)
            return im
        return im


def test_assert_safe_reward_click_accepts_calibrated_and_rejects_forbidden():
    safe_pts = [
        rui.LOBBY_EVENT_BTN,
        rui.EVENT_CLOSE_BTN,
        rui.EVENT_CHARM_TAB_BTN,
        rui.CHARM_CLAIM_BTN,
        rui.EVENT_BOUNTY_TAB_BTN,
        *rui.BOUNTY_ROW_BTNS,
        rui.LOBBY_STARLIGHT_BTN,
        rui.STARLIGHT_TASKS_BTN,
        rui.STARLIGHT_CLAIM_ALL_BTN,
        rui.STARLIGHT_MODAL_CLOSE_BTN,
        rui.STARLIGHT_BACK_BTN,
        rui.LOBBY_QINGYUN_BTN,
        rui.QINGYUN_REWARDS_BTN,
        rui.QINGYUN_CLAIM_ALL_BTN,
        rui.QINGYUN_MODAL_CLOSE_BTN,
        rui.QINGYUN_BACK_BTN,
        rui.LOBBY_MAIL_BTN,
        rui.MAIL_CLAIM_BTN,
        rui.MAIL_CLOSE_BTN,
        *rui.MAIL_ROW_BTNS,
        rui.REWARD_DISMISS_POS,
    ]
    for x, y in safe_pts:
        for dx in (-4, 0, 4):
            for dy in (-4, 0, 4):
                rui.assert_safe_reward_click(x + dx, y + dy)

    for bad in [
        (1110, 665),  # 商店
        (1210, 665),  # 尋覓
        (576, 48),    # 銅幣 +
        (772, 48),    # 輝玉 +
        (740, 560),   # 購買御守 NTD170
        (-1, 100),
        (1281, 100),
    ]:
        with pytest.raises(ValueError):
            rui.assert_safe_reward_click(*bad)


def test_color_detectors_synthetic():
    im = _new_canvas()
    box = rui.STARLIGHT_CLAIM_ALL_BOX
    _fill_box(im, box, (227, 192, 110))
    assert rui.is_gold_claim_btn(im, box, check_jade=True) is True

    # Add a realistic 20x20 blue jade-orb patch inside box -> must reject when check_jade=True
    _fill_box(im, (920, 568, 940, 588), (40, 150, 220))
    assert rui.is_gold_claim_btn(im, box, check_jade=True) is False
    assert rui.is_gold_claim_btn(im, box, check_jade=False) is True

    # Blue 更換 button -> False
    im_blue = _new_canvas()
    _fill_box(im_blue, box, (64, 87, 139))
    assert rui.is_gold_claim_btn(im_blue, box) is False

    # Grey 已領取 button -> False
    im_grey = _new_canvas()
    _fill_box(im_grey, box, (184, 182, 196))
    assert rui.is_gold_claim_btn(im_grey, box) is False

    # Red dot detector
    im_red = _new_canvas()
    assert rui.has_red_dot(im_red, rui.LOBBY_STARLIGHT_RED_BOX) is False
    _fill_box(im_red, rui.LOBBY_STARLIGHT_RED_BOX, (225, 30, 30))
    assert rui.has_red_dot(im_red, rui.LOBBY_STARLIGHT_RED_BOX) is True

    # Bounty & charm pane detectors
    im_b = _new_canvas()
    _fill_box(im_b, rui.BOUNTY_NAVY_BOX, (25, 40, 80))
    _fill_box(im_b, rui.BOUNTY_CLIP_BOX, (225, 185, 100))
    assert rui.is_bounty_panel(im_b) is True
    assert rui.is_charm_panel(im_b) is False

    im_c = _new_canvas()
    _fill_box(im_c, rui.CHARM_PRICE_RIBBON_BOX, (180, 50, 50))
    assert rui.is_charm_panel(im_c) is True
    assert rui.is_bounty_panel(im_c) is False


def test_majsoul_reset_day_boundary():
    before = datetime(2026, 12, 29, 20, 59, tzinfo=timezone.utc)  # 12:59 PST / 04:59 UTC+8
    after = datetime(2026, 12, 29, 21, 1, tzinfo=timezone.utc)    # 13:01 PST / 05:01 UTC+8
    assert rui.majsoul_reset_day(before) == "2026-12-29"
    assert rui.majsoul_reset_day(after) == "2026-12-30"


def test_run_rewards_ui_pass_in_game_and_shop_abort(tmp_path, monkeypatch):
    monkeypatch.setattr(rui.time, "sleep", lambda _s: None)
    bm_game = _FakeBM(_StateMachine(), in_game=True)
    res_game = rui.run_rewards_ui_pass(bm_game, str(tmp_path))
    assert res_game["ok"] is False and res_game["reason"] == "in_game"

    bm_shop = _FakeBM(_StateMachine(shop_on_screen="lobby"))
    res_shop = rui.run_rewards_ui_pass(bm_shop, str(tmp_path))
    assert res_shop["ok"] is False and res_shop["reason"] == "shop_detected"
    assert bm_shop.browser.clicks == []


def test_run_rewards_ui_pass_full_claims_and_qingyun_gating(tmp_path, monkeypatch):
    monkeypatch.setattr(rui.time, "sleep", lambda _s: None)
    sm = _StateMachine(
        event_charm_red=True,
        charm_gold=True,
        bounty_gold_passes=2,
        starlight_lobby_red=True,
        starlight_gold=True,
        qingyun_gold=True,
        mail_rows=[
            {"red": True, "gold": True},
            {"red": True, "gold": True},
            {"red": True, "gold": False},
        ],
    )
    bm = _FakeBM(sm)
    now1 = datetime(2026, 12, 29, 22, 0, tzinfo=timezone.utc)
    cfg = rui.RewardsConfig(settle_sec=0.0, qingyun_load_timeout_sec=7.0, lobby_return_timeout_sec=2.0)
    res1 = rui.run_rewards_ui_pass(bm, str(tmp_path), cfg, now_utc=now1)
    assert res1["ok"] is True
    assert res1["claims"] == {"charm": 1, "bounty": 2, "starlight": 1, "qingyun": 1, "mail": 2}
    assert res1["total_claimed"] == 7

    # Verify (640, 360) dismiss clicks occurred and zero forbidden clicks were made
    assert any(abs(x - 640) <= 6 and abs(y - 360) <= 6 for x, y in bm.browser.clicks)
    for x, y in bm.browser.clicks:
        rui.assert_safe_reward_click(x, y)

    # Second run on same reset day must skip starlight, qingyun, and mail (no red dots)
    bm2 = _FakeBM(sm)
    sm.bounty_gold_passes = 0
    sm.event_charm_red = False
    sm.qingyun_gold = True  # even if gold, must NOT enter qingyun again same reset day
    res2 = rui.run_rewards_ui_pass(bm2, str(tmp_path), cfg, now_utc=now1)
    assert res2["ok"] is True
    assert res2["total_claimed"] == 0
    assert not any(
        scr in ("qingyun", "starlight", "mail") for scr, _x, _y in sm.events[len(bm.browser.clicks):]
    )

    # State & JSONL persisted cleanly
    st = rui.RewardsState.load(str(tmp_path / "rewards_state.json"))
    assert st.qingyun_last_checked_reset_day == "2026-12-30"
    assert st.total_claims == 7
    lines = [json.loads(l) for l in (tmp_path / "rewards_records.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["total_claimed"] == 7 and lines[1]["total_claimed"] == 0


def test_mail_pass_text_only_and_shop_abort(tmp_path, monkeypatch):
    monkeypatch.setattr(rui.time, "sleep", lambda _s: None)
    cfg = rui.RewardsConfig(
        check_event=False,
        check_starlight=False,
        check_qingyun_daily=False,
        check_mail=True,
        settle_sec=0.0,
        lobby_return_timeout_sec=2.0,
    )

    # Unread text-only mail: blue 刪除 button must NEVER be clicked
    sm_text = _StateMachine(mail_rows=[{"red": True, "gold": False}])
    bm_text = _FakeBM(sm_text)
    res_text = rui.run_rewards_ui_pass(bm_text, str(tmp_path), cfg)
    assert res_text["ok"] is True
    assert res_text["claims"]["mail"] == 0
    assert res_text["total_claimed"] == 0
    assert not any(
        abs(x - rui.MAIL_CLAIM_BTN[0]) <= 10 and abs(y - rui.MAIL_CLAIM_BTN[1]) <= 10
        for x, y in bm_text.browser.clicks
    )

    # Shop screen inside Mail -> immediate hard abort
    sm_shop = _StateMachine(mail_rows=[{"red": True, "gold": True}], shop_on_screen="mail")
    bm_shop = _FakeBM(sm_shop)
    res_shop = rui.run_rewards_ui_pass(bm_shop, str(tmp_path), cfg)
    assert res_shop["ok"] is False and res_shop["reason"] == "shop_detected"
    assert res_shop["claims"]["mail"] == 0


def test_live_mail_fixtures_if_present():
    mail_dir = "/data/LLM_Mahjong/experiments/majsoul_xvfb_live/reward_shots/manual_mail_20261231"
    if not os.path.isdir(mail_dir):
        pytest.skip("live mail calibration screenshots not present")

    def _open(path: str) -> Image.Image:
        return Image.open(path).convert("RGB")

    im_before = _open(os.path.join(mail_dir, "00_lobby_before.png"))
    im_after = _open(os.path.join(mail_dir, "04_lobby_after.png"))
    im_open = _open(os.path.join(mail_dir, "01_mail_open.png"))
    im_post = _open(os.path.join(mail_dir, "03_mail_after.png"))

    assert rui.is_rewards_lobby(im_before) is True
    assert rui.has_red_dot(im_before, rui.LOBBY_MAIL_RED_BOX) is True
    assert rui.is_mail_panel(im_before) is False

    assert rui.is_rewards_lobby(im_after) is True
    assert rui.has_red_dot(im_after, rui.LOBBY_MAIL_RED_BOX) is False
    assert rui.is_mail_panel(im_after) is False

    assert rui.is_mail_panel(im_open) is True
    assert rui.is_rewards_lobby(im_open) is False
    assert rui.has_red_dot(im_open, rui.mail_row_red_box(168)) is True
    assert rui.has_red_dot(im_open, rui.mail_row_red_box(256)) is False
    assert rui.is_gold_claim_btn(im_open, rui.MAIL_CLAIM_BOX, check_jade=True) is True

    assert rui.is_mail_panel(im_post) is True
    assert rui.has_red_dot(im_post, rui.mail_row_red_box(168)) is False
    assert rui.is_gold_claim_btn(im_post, rui.MAIL_CLAIM_BOX, check_jade=True) is False

    probe_dir = "/tmp/reward_probe"
    if os.path.isdir(probe_dir):
        for fname in sorted(os.listdir(probe_dir)):
            if not fname.endswith(".png") or fname.endswith("_grid.png"):
                continue
            im = _open(os.path.join(probe_dir, fname))
            assert rui.is_mail_panel(im) is False, f"{fname} falsely matched is_mail_panel"


def test_live_reward_probe_fixtures_if_present():
    probe_dir = "/tmp/reward_probe"
    if not os.path.isdir(probe_dir):
        pytest.skip("live probe screenshots not present")

    def _open(name: str) -> Image.Image:
        path = os.path.join(probe_dir, name)
        if not os.path.exists(path):
            pytest.skip(f"missing {path}")
        return Image.open(path).convert("RGB")

    im_l1 = _open("01_lobby.png")
    im_l6 = _open("06_lobby_after_event.png")
    im_l9g = _open("09g_lobby.png")
    assert rui.is_rewards_lobby(im_l1) and not rui.is_shop_screen(im_l1)
    assert rui.is_rewards_lobby(im_l6) and rui.is_rewards_lobby(im_l9g)
    assert rui.has_red_dot(im_l1, rui.LOBBY_EVENT_RED_BOX) is True
    assert rui.has_red_dot(im_l6, rui.LOBBY_EVENT_RED_BOX) is False
    assert rui.has_red_dot(im_l1, rui.LOBBY_STARLIGHT_RED_BOX) is True
    assert rui.has_red_dot(im_l9g, rui.LOBBY_STARLIGHT_RED_BOX) is False

    im_ev = _open("02_event.png")
    assert rui.has_red_dot(im_ev, rui.EVENT_CHARM_RED_BOX) is True

    im_bounty = _open("03_bounty.png")
    assert rui.is_bounty_panel(im_bounty) is True
    assert rui.is_rewards_lobby(im_bounty) is False
    assert rui.is_charm_panel(im_bounty) is False
    for _rx, ry in rui.BOUNTY_ROW_BTNS:
        assert rui.is_gold_claim_btn(im_bounty, rui.bounty_row_box(ry)) is False

    im_charm = _open("04_charm.png")
    assert rui.is_charm_panel(im_charm) is True
    assert rui.is_rewards_lobby(im_charm) is False
    assert rui.is_bounty_panel(im_charm) is False
    assert rui.is_gold_claim_btn(im_charm, rui.CHARM_CLAIM_BOX, check_jade=False) is False

    im_sl_on = _open("08_starlight_tasks.png")
    im_sl_off = _open("09b_lobby.png")
    assert rui.is_gold_claim_btn(im_sl_on, rui.STARLIGHT_CLAIM_ALL_BOX) is True
    assert rui.is_gold_claim_btn(im_sl_off, rui.STARLIGHT_CLAIM_ALL_BOX) is False

    im_qy_on = _open("10c_qingyun_rewards.png")
    im_qy_off = _open("10d_qingyun_claimed.png")
    assert rui.is_gold_claim_btn(im_qy_on, rui.QINGYUN_CLAIM_ALL_BOX) is True
    assert rui.is_gold_claim_btn(im_qy_off, rui.QINGYUN_CLAIM_ALL_BOX) is False


def test_xvfb_runner_auto_claim_rewards_flag(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["xvfb_runner.py", "--mode", "run", "--auto-maka", "--auto-claim-rewards"])
    ns = xvfb_runner.parse_args()
    assert ns.auto_maka is True
    assert ns.auto_claim_rewards is True

    monkeypatch.setattr(sys, "argv", ["xvfb_runner.py", "--mode", "run"])
    ns_default = xvfb_runner.parse_args()
    assert ns_default.auto_claim_rewards is False


def _paint_loading_screen(pct: float = 0.38) -> Image.Image:
    im = _new_canvas((40, 45, 75))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 610, 1280, 720), fill=(25, 25, 30))
    d.rectangle((0, 667, max(1, int(1280 * pct)), 672), fill=(250, 250, 250))
    return im


def test_is_loading_screen_synthetic_and_wait_behavior(monkeypatch):
    # Synthetic loading screens (10%, 38%, 97%) -> True
    for pct in (0.10, 0.38, 0.97):
        assert rui.is_loading_screen(_paint_loading_screen(pct)) is True

    # Non-loading lobby / plain dark bottom without bar -> False
    assert rui.is_loading_screen(_paint_lobby(_new_canvas())) is False
    im_dark = _new_canvas()
    ImageDraw.Draw(im_dark).rectangle((0, 610, 1280, 720), fill=(20, 20, 25))
    assert rui.is_loading_screen(im_dark) is False

    # Fake clock so _wait_for_qingyun_loaded runs deterministically without sleeping
    clock = {"t": 100.0}
    monkeypatch.setattr(rui.time, "time", lambda: clock["t"])

    def _fake_sleep(s):
        clock["t"] += s

    monkeypatch.setattr(rui.time, "sleep", _fake_sleep)

    # Case 1: stalled loading screen throughout -> must return False on timeout
    loading_im = _paint_loading_screen(0.38)
    monkeypatch.setattr(rui, "_grab_rgb", lambda _bm: loading_im)
    ok, _im = rui._wait_for_qingyun_loaded(object(), timeout_s=10.0)
    assert ok is False

    # Case 2: loading frames for first 10s, then stable loaded qingyun screen -> must wait and return True
    loaded_im = _new_canvas((55, 65, 95))
    calls = {"n": 0}

    def _grab_transition(_bm):
        calls["n"] += 1
        return loading_im if clock["t"] - 100.0 < 10.0 else loaded_im

    clock["t"] = 100.0
    monkeypatch.setattr(rui, "_grab_rgb", _grab_transition)
    ok2, im2 = rui._wait_for_qingyun_loaded(object(), timeout_s=20.0)
    assert ok2 is True
    assert clock["t"] - 100.0 >= 10.0
    assert im2 is loaded_im


def test_is_loading_screen_live_fixtures_if_present():
    stalled_path = "/data/LLM_Mahjong/experiments/majsoul_xvfb_live/reward_shots/run_20261230_134826/04_qingyun_rewards.png"
    if os.path.exists(stalled_path):
        im_stalled = Image.open(stalled_path).convert("RGB")
        assert rui.is_loading_screen(im_stalled) is True

    run_dir = "/data/LLM_Mahjong/experiments/majsoul_xvfb_live/reward_shots/run_20261230_134826"
    for name in ("00_lobby_before.png", "02_bounty.png", "03_starlight_tasks.png", "03b_starlight_claimed.png"):
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            assert rui.is_loading_screen(Image.open(p).convert("RGB")) is False, name

    probe_dir = "/tmp/reward_probe"
    if os.path.isdir(probe_dir):
        loading_names = {"00_lobby.png", "00_lobby_grid.png", "10_qingyun.png", "10_qingyun_grid.png", "11_mail.png", "11_mail_grid.png"}
        for fname in sorted(os.listdir(probe_dir)):
            if not fname.endswith(".png"):
                continue
            im = Image.open(os.path.join(probe_dir, fname)).convert("RGB")
            expected = fname in loading_names
            assert rui.is_loading_screen(im) is expected, f"{fname}: expected {expected}"
