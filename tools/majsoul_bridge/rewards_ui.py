"""Strict UI-only post-MAKA free reward claiming automation for Majsoul.

Policy:
  - Never call Majsoul RPCs directly.
  - All clicks run through Playwright mouse events inside GameBrowser's Playwright thread
    via `maka_ui._ui_click`, guarded by `assert_safe_reward_click` hard forbidden zones.
  - Never click `商店` (Shop), `尋覓` (Summon/Gacha), currency `+` buttons, or `購買御守`.
  - Only click calibrated gold free-claim buttons (and blue `更換` buttons are ignored).
  - Dismiss `獲得獎勵` overlays at `(640, 360)` (not `(640, 680)`, which failed to clear
    the modal click-blocker in live calibration on 2026-12-29).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable

from maka_ui import (
    REF_H,
    REF_W,
    _atomic_write_json,
    _capture_step,
    _load_rgb,
    _px,
    _scale_box,
    _ui_click,
    has_jade_cost_indicator,
    is_lobby_bottom_bar,
    is_shop_screen,
)

# ---------------------------------------------------------------------------
# Hard forbidden click zones (1280x720 reference space, inclusive)
# ---------------------------------------------------------------------------

FORBIDDEN_ZONES: dict[str, tuple[int, int, int, int]] = {
    "shop_lobby": (1065, 625, 1155, 720),      # 商店
    "summon_lobby": (1160, 585, 1280, 720),    # 尋覓
    "copper_plus": (545, 25, 605, 85),         # 銅幣 +
    "jade_plus": (740, 25, 805, 85),           # 輝玉 +
    "charm_buy_btn": (635, 515, 845, 605),     # 月勢御守 購買御守 NTD170
}

# ---------------------------------------------------------------------------
# Calibrated 1280x720 coordinates & detection boxes (2026-12-29 live probe)
# ---------------------------------------------------------------------------

# 活動 (Event menu: 月勢御守 + 懸賞任務)
LOBBY_EVENT_BTN: tuple[int, int] = (875, 58)
LOBBY_EVENT_RED_BOX: tuple[int, int, int, int] = (822, 62, 850, 90)
EVENT_CLOSE_BTN: tuple[int, int] = (1208, 175)

EVENT_CHARM_TAB_BTN: tuple[int, int] = (240, 470)
EVENT_CHARM_RED_BOX: tuple[int, int, int, int] = (330, 424, 354, 448)
CHARM_CLAIM_BTN: tuple[int, int] = (995, 560)
CHARM_CLAIM_BOX: tuple[int, int, int, int] = (910, 535, 1080, 585)
CHARM_PRICE_RIBBON_BOX: tuple[int, int, int, int] = (685, 505, 805, 530)

EVENT_BOUNTY_TAB_BTN: tuple[int, int] = (240, 565)
BOUNTY_NAVY_BOX: tuple[int, int, int, int] = (580, 130, 860, 185)
BOUNTY_CLIP_BOX: tuple[int, int, int, int] = (405, 135, 445, 175)
BOUNTY_ROW_BTNS: tuple[tuple[int, int], ...] = (
    (1015, 265),
    (1015, 405),
    (1015, 545),
)

# 聖星巡禮 (Starlight event)
LOBBY_STARLIGHT_BTN: tuple[int, int] = (1235, 415)
LOBBY_STARLIGHT_RED_BOX: tuple[int, int, int, int] = (1250, 382, 1270, 402)
STARLIGHT_TASKS_BTN: tuple[int, int] = (1215, 90)
STARLIGHT_CLAIM_ALL_BTN: tuple[int, int] = (970, 580)
STARLIGHT_CLAIM_ALL_BOX: tuple[int, int, int, int] = (905, 560, 1035, 600)
STARLIGHT_MODAL_CLOSE_BTN: tuple[int, int] = (1149, 163)
STARLIGHT_BACK_BTN: tuple[int, int] = (56, 56)

# 青雲之志 (Qingyun permanent event rewards)
LOBBY_QINGYUN_BTN: tuple[int, int] = (1235, 505)
QINGYUN_REWARDS_BTN: tuple[int, int] = (1210, 72)
QINGYUN_CLAIM_ALL_BTN: tuple[int, int] = (936, 622)
QINGYUN_CLAIM_ALL_BOX: tuple[int, int, int, int] = (875, 604, 995, 640)
QINGYUN_MODAL_CLOSE_BTN: tuple[int, int] = (1096, 86)
QINGYUN_BACK_BTN: tuple[int, int] = (45, 50)

# 郵件 (Mail free gift claiming; per-mail gold 領取, never blue 刪除)
LOBBY_MAIL_BTN: tuple[int, int] = (985, 56)
LOBBY_MAIL_RED_BOX: tuple[int, int, int, int] = (943, 61, 971, 89)
MAIL_HEADER_NAVY_BOX: tuple[int, int, int, int] = (450, 50, 830, 100)
MAIL_BODY_NAVY_BOX: tuple[int, int, int, int] = (450, 115, 1050, 175)
# Gold 領取 spans (674, 579, 873, 632); y=616 keeps >=7px margin below charm_buy_btn (y<=605)
# even under _ui_click's +/-4px jitter, and >=12px above the button bottom.
MAIL_CLAIM_BTN: tuple[int, int] = (774, 616)
MAIL_CLAIM_BOX: tuple[int, int, int, int] = (680, 580, 868, 628)
MAIL_CLOSE_BTN: tuple[int, int] = (1176, 126)
MAIL_ROW_BTNS: tuple[tuple[int, int], ...] = (
    (270, 168),
    (270, 256),
    (270, 344),
    (270, 432),
    (270, 520),
    (270, 608),
)

# Overlay dismiss spot (verified live: clears 獲得獎勵 modal click-blocker)
REWARD_DISMISS_POS: tuple[int, int] = (640, 360)


def bounty_row_box(row_y: int) -> tuple[int, int, int, int]:
    return (945, int(row_y) - 22, 1085, int(row_y) + 22)


def mail_row_red_box(row_y: int) -> tuple[int, int, int, int]:
    return (366, int(row_y) - 38, 392, int(row_y) - 16)


def assert_safe_reward_click(ref_x: int, ref_y: int) -> None:
    """Reject clicks outside 1280x720 or inside any hard forbidden zone."""
    x, y = int(ref_x), int(ref_y)
    if not (0 <= x <= REF_W and 0 <= y <= REF_H):
        raise ValueError(f"Reward click out of {REF_W}x{REF_H} bounds: ({x}, {y})")
    for name, (x0, y0, x1, y1) in FORBIDDEN_ZONES.items():
        if x0 <= x <= x1 and y0 <= y <= y1:
            raise ValueError(f"Refusing click ({x}, {y}) inside forbidden zone {name!r}")


def _safe_click(bm, ref_x: int, ref_y: int, timeout_s: float = 15.0) -> dict:
    assert_safe_reward_click(ref_x, ref_y)
    return _ui_click(bm, ref_x, ref_y, timeout_s=timeout_s)


# ---------------------------------------------------------------------------
# Color classifiers & visual detectors
# ---------------------------------------------------------------------------

def _iter_pixels(crop):
    if hasattr(crop, "get_flattened_data"):
        return crop.get_flattened_data()
    return crop.getdata()


def box_color_ratios(im, box: tuple[int, int, int, int]) -> dict[str, float]:
    """Compute calibrated color fractions inside a 1280x720-referenced bounding box."""
    if im is None:
        return {"gold": 0.0, "blue": 0.0, "grey": 0.0, "red": 0.0, "navy": 0.0, "ribbon_red": 0.0}
    sx0, sy0, sx1, sy1 = _scale_box(im, box)
    crop = im.crop((sx0, sy0, sx1, sy1))
    px = list(_iter_pixels(crop))
    n = len(px)
    if n == 0:
        return {"gold": 0.0, "blue": 0.0, "grey": 0.0, "red": 0.0, "navy": 0.0, "ribbon_red": 0.0}
    gold = blue = grey = red = navy = ribbon_red = 0
    for r, g, b in px:
        if r > 200 and g > 165 and b < 135 and (r - b) > 75:
            gold += 1
        if b > r + 20 and b > 100:
            blue += 1
        if abs(r - g) < 25 and abs(g - b) < 25 and 120 < r < 230:
            grey += 1
        if r > 180 and g < 80 and b < 80:
            red += 1
        if b > r + 15 and r < 55 and g < 65 and b < 105:
            navy += 1
        if r > 140 and r > g + 45 and r > b + 45:
            ribbon_red += 1
    inv = 1.0 / n
    return {
        "gold": gold * inv,
        "blue": blue * inv,
        "grey": grey * inv,
        "red": red * inv,
        "navy": navy * inv,
        "ribbon_red": ribbon_red * inv,
    }


def is_gold_claim_btn(im, box: tuple[int, int, int, int], *, check_jade: bool = True) -> bool:
    """Return True iff `box` clearly depicts an active gold free-claim button."""
    if im is None or is_shop_screen(im):
        return False
    if check_jade and has_jade_cost_indicator(im, box):
        return False
    ratios = box_color_ratios(im, box)
    return ratios["gold"] >= 0.35 and ratios["blue"] <= 0.15 and ratios["grey"] <= 0.25


def has_red_dot(im, box: tuple[int, int, int, int], min_ratio: float = 0.10) -> bool:
    if im is None or is_shop_screen(im):
        return False
    return box_color_ratios(im, box)["red"] >= min_ratio


LOBBY_MAIL_WARM_BOX: tuple[int, int, int, int] = (955, 28, 1015, 78)
LOBBY_RANK_BANNER_BOX: tuple[int, int, int, int] = (735, 165, 1065, 265)


LOADING_DARK_TOP_BOX: tuple[int, int, int, int] = (0, 610, 1280, 650)
LOADING_DARK_BOT_BOX: tuple[int, int, int, int] = (0, 680, 1280, 720)


def is_loading_screen(im) -> bool:
    """Detect Majsoul full-screen loading transition (dark bottom band + white progress bar)."""
    if im is None or is_lobby_bottom_bar(im):
        return False
    w, h = im.size
    if w <= 0 or h <= 0:
        return False

    def _dark_frac(box: tuple[int, int, int, int]) -> float:
        sx0, sy0, sx1, sy1 = _scale_box(im, box)
        px = list(_iter_pixels(im.crop((sx0, sy0, sx1, sy1))))
        if not px:
            return 0.0
        return sum(1 for r, g, b in px if max(r, g, b) < 60) / len(px)

    if _dark_frac(LOADING_DARK_TOP_BOX) < 0.20 or _dark_frac(LOADING_DARK_BOT_BOX) < 0.20:
        return False

    x_step = max(1, w // 160)
    left_limit = max(1, int(w * 0.12))
    for ref_y in range(664, 676):
        sy = min(h - 1, max(0, int(ref_y * h / REF_H)))
        full_xs = range(0, w, x_step)
        full_white = sum(1 for x in full_xs if min(_px(im, x, sy)[:3]) > 220) / max(1, len(full_xs))
        if full_white >= 0.20:
            return True
        if full_white >= 0.08:
            left_xs = range(0, left_limit, max(1, left_limit // 24))
            left_white = sum(1 for x in left_xs if min(_px(im, x, sy)[:3]) > 220) / max(1, len(left_xs))
            if left_white >= 0.65:
                return True
    return False


def is_rewards_lobby(im) -> bool:
    """Skin-independent Lobby detector compatible with seasonal Christmas/default skins."""
    if im is None or is_shop_screen(im):
        return False
    if is_lobby_bottom_bar(im):
        return True
    gear = _px(im, 1240, 55)
    if not (gear[0] > 180 and gear[1] > 150 and gear[2] > 110):
        return False
    msx0, msy0, msx1, msy1 = _scale_box(im, LOBBY_MAIL_WARM_BOX)
    mpx = list(_iter_pixels(im.crop((msx0, msy0, msx1, msy1))))
    if not mpx:
        return False
    mail_warm = sum(1 for r, g, b in mpx if r > 170 and g > 100 and b < 130 and r > b + 60) / len(mpx)
    rsx0, rsy0, rsx1, rsy1 = _scale_box(im, LOBBY_RANK_BANNER_BOX)
    rpx = list(_iter_pixels(im.crop((rsx0, rsy0, rsx1, rsy1))))
    if not rpx:
        return False
    rank_navy = sum(1 for r, g, b in rpx if b > r + 15 and r < 70 and g < 85 and b > 60) / len(rpx)
    return mail_warm >= 0.45 and rank_navy >= 0.25


def is_bounty_panel(im) -> bool:
    """Calibrated detector for the 懸賞任務 pane inside 活動."""
    if im is None or is_shop_screen(im):
        return False
    return (
        box_color_ratios(im, BOUNTY_NAVY_BOX)["navy"] >= 0.70
        and box_color_ratios(im, BOUNTY_CLIP_BOX)["gold"] >= 0.18
        and box_color_ratios(im, CHARM_PRICE_RIBBON_BOX)["ribbon_red"] < 0.10
    )


def is_charm_panel(im) -> bool:
    """Calibrated detector for the 月勢御守 pane inside 活動."""
    if im is None or is_shop_screen(im):
        return False
    return box_color_ratios(im, CHARM_PRICE_RIBBON_BOX)["ribbon_red"] >= 0.15


def is_mail_panel(im) -> bool:
    """Calibrated detector for the 郵件 modal."""
    if im is None or is_shop_screen(im) or is_rewards_lobby(im):
        return False
    if is_bounty_panel(im) or is_charm_panel(im):
        return False
    return (
        box_color_ratios(im, MAIL_HEADER_NAVY_BOX)["navy"] >= 0.72
        and box_color_ratios(im, MAIL_BODY_NAVY_BOX)["navy"] >= 0.70
    )


def _frame_diff_mean(im_a, im_b) -> float:
    if im_a is None or im_b is None or im_a.size != im_b.size:
        return 255.0
    small_a = list(_iter_pixels(im_a.resize((160, 90))))
    small_b = list(_iter_pixels(im_b.resize((160, 90))))
    if not small_a:
        return 255.0
    total = 0
    for pa, pb in zip(small_a, small_b):
        total += abs(pa[0] - pb[0]) + abs(pa[1] - pb[1]) + abs(pa[2] - pb[2])
    return total / (len(small_a) * 3)


# ---------------------------------------------------------------------------
# Reset day, config & state persistence
# ---------------------------------------------------------------------------

def majsoul_reset_day(now_utc: datetime | None = None) -> str:
    """Return Majsoul daily reset date string (rolls over at 05:00 UTC+8 / 13:00 PST)."""
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_utc.astimezone(timezone.utc)
    shifted = now_utc + timedelta(hours=8) - timedelta(hours=5)
    return shifted.strftime("%Y-%m-%d")


@dataclass
class RewardsConfig:
    check_event: bool = True
    check_starlight: bool = True
    check_qingyun_daily: bool = True
    check_mail: bool = True
    settle_sec: float = 1.5
    qingyun_load_timeout_sec: float = 45.0
    lobby_return_timeout_sec: float = 12.0
    max_bounty_claims: int = 6
    max_mail_claims: int = 6


@dataclass
class RewardsState:
    qingyun_last_checked_reset_day: str = ""
    total_claims: int = 0
    last_run_ts: str = ""

    @classmethod
    def load(cls, path: str) -> "RewardsState":
        if not path or not os.path.exists(path):
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls(
            qingyun_last_checked_reset_day=str(raw.get("qingyun_last_checked_reset_day", "")),
            total_claims=int(raw.get("total_claims", 0)),
            last_run_ts=str(raw.get("last_run_ts", "")),
        )

    def save_atomic(self, path: str) -> None:
        _atomic_write_json(path, asdict(self))

    @staticmethod
    def record_run(exp_dir: str, entry: dict) -> str:
        os.makedirs(exp_dir, exist_ok=True)
        path = os.path.join(exp_dir, "rewards_records.jsonl")
        payload = dict(entry)
        payload.setdefault("ts", datetime.now().isoformat(timespec="seconds"))
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return path


# ---------------------------------------------------------------------------
# UI navigation helpers & orchestrator
# ---------------------------------------------------------------------------

def _grab_rgb(bm):
    try:
        return _load_rgb(bm.browser.screen_shot())
    except Exception:
        return None


def _wait_for_lobby(bm, timeout_s: float) -> tuple[bool, object]:
    deadline = time.time() + max(0.5, float(timeout_s))
    while True:
        im = _grab_rgb(bm)
        if is_shop_screen(im):
            return False, im
        if is_rewards_lobby(im):
            return True, im
        if time.time() >= deadline:
            return False, im
        time.sleep(1.0)


def _wait_for_qingyun_loaded(bm, timeout_s: float) -> tuple[bool, object]:
    time.sleep(3.0)
    start_ts = time.time() - 3.0
    deadline = start_ts + max(6.0, float(timeout_s))
    prev_im = _grab_rgb(bm)
    if is_shop_screen(prev_im):
        return False, prev_im
    while time.time() < deadline:
        time.sleep(1.5)
        cur_im = _grab_rgb(bm)
        if is_shop_screen(cur_im):
            return False, cur_im
        elapsed = time.time() - start_ts
        if elapsed >= 6.0 and not is_rewards_lobby(cur_im) and not is_loading_screen(cur_im):
            if _frame_diff_mean(prev_im, cur_im) < 25.0:
                return True, cur_im
        prev_im = cur_im
    ok = (
        prev_im is not None
        and not is_rewards_lobby(prev_im)
        and not is_shop_screen(prev_im)
        and not is_loading_screen(prev_im)
    )
    return ok, prev_im


def _finish_run(
    exp_dir: str,
    state_path: str,
    state: RewardsState,
    claims: dict[str, int],
    reason: str,
    ok: bool,
    shots_dir: str,
) -> dict:
    total = int(sum(claims.values()))
    state.total_claims += total
    state.last_run_ts = datetime.now().isoformat(timespec="seconds")
    state.save_atomic(state_path)
    result = {
        "ok": bool(ok),
        "reason": reason,
        "claims": dict(claims),
        "total_claimed": total,
        "shots_dir": shots_dir,
    }
    RewardsState.record_run(exp_dir, result)
    return result


def run_rewards_ui_pass(
    bm,
    exp_dir: str,
    cfg: RewardsConfig | None = None,
    log_fn: Callable[[str], None] = print,
    *,
    now_utc: datetime | None = None,
) -> dict:
    """Claim free Majsoul rewards strictly via calibrated UI clicks after MAKA."""
    if cfg is None:
        cfg = RewardsConfig()
    if bm.is_in_game():
        log_fn("Rewards pass skipped: currently in a game.")
        return {"ok": False, "reason": "in_game", "claims": {}, "total_claimed": 0, "shots_dir": ""}

    state_path = os.path.join(exp_dir, "rewards_state.json")
    state = RewardsState.load(state_path)
    reset_day = majsoul_reset_day(now_utc)
    shots_dir = os.path.join(exp_dir, "reward_shots", f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    claims = {"charm": 0, "bounty": 0, "starlight": 0, "qingyun": 0, "mail": 0}

    png0, _ = _capture_step(bm, shots_dir, "00_lobby_before")
    im0 = _load_rgb(png0)
    if is_shop_screen(im0):
        log_fn("Rewards pass HARD ABORT: Shop screen detected before start.")
        return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)
    if not is_rewards_lobby(im0):
        log_fn("Rewards pass skipped: Lobby not detected.")
        return _finish_run(exp_dir, state_path, state, claims, "not_in_lobby", False, shots_dir)

    im_lobby = im0

    # Pass 1: 活動 (月勢御守 + 懸賞任務)
    if cfg.check_event:
        cres = _safe_click(bm, *LOBBY_EVENT_BTN)
        if not cres.get("ok"):
            log_fn(f"Rewards pass: failed clicking 活動: {cres}")
            return _finish_run(exp_dir, state_path, state, claims, "event_click_failed", False, shots_dir)
        time.sleep(cfg.settle_sec)
        im_ev = _grab_rgb(bm)
        if is_shop_screen(im_ev):
            log_fn("Rewards pass HARD ABORT: Shop screen detected after opening 活動.")
            return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)

        if has_red_dot(im_ev, EVENT_CHARM_RED_BOX):
            _safe_click(bm, *EVENT_CHARM_TAB_BTN)
            time.sleep(cfg.settle_sec)
            png_c, _ = _capture_step(bm, shots_dir, "01_charm")
            im_c = _load_rgb(png_c)
            if is_shop_screen(im_c):
                log_fn("Rewards pass HARD ABORT: Shop screen detected in 月勢御守.")
                return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)
            # Only CHARM_CLAIM_BOX uses check_jade=False because the FREE +60 jade button shows a jade icon
            if is_charm_panel(im_c) and is_gold_claim_btn(im_c, CHARM_CLAIM_BOX, check_jade=False):
                _safe_click(bm, *CHARM_CLAIM_BTN)
                time.sleep(cfg.settle_sec)
                _capture_step(bm, shots_dir, "01b_charm_claimed")
                _safe_click(bm, *REWARD_DISMISS_POS)
                time.sleep(1.0)
                claims["charm"] += 1
                log_fn("Rewards pass: claimed 月勢御守 daily free jade.")

        _safe_click(bm, *EVENT_BOUNTY_TAB_BTN)
        time.sleep(cfg.settle_sec)
        png_b, _ = _capture_step(bm, shots_dir, "02_bounty")
        im_b = _load_rgb(png_b)
        if is_shop_screen(im_b):
            log_fn("Rewards pass HARD ABORT: Shop screen detected in 懸賞任務.")
            return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)
        if is_bounty_panel(im_b):
            for _pass_idx in range(3):
                if claims["bounty"] >= cfg.max_bounty_claims:
                    break
                found = False
                for rx, ry in BOUNTY_ROW_BTNS:
                    if claims["bounty"] >= cfg.max_bounty_claims:
                        break
                    if is_gold_claim_btn(im_b, bounty_row_box(ry), check_jade=True):
                        found = True
                        _safe_click(bm, rx, ry)
                        time.sleep(1.2)
                        k = claims["bounty"] + 1
                        _capture_step(bm, shots_dir, f"02b_bounty_claim_{k}")
                        _safe_click(bm, *REWARD_DISMISS_POS)
                        time.sleep(1.0)
                        claims["bounty"] = k
                        log_fn(f"Rewards pass: claimed 懸賞任務 #{k} at ({rx}, {ry}).")
                        im_b = _grab_rgb(bm)
                        if is_shop_screen(im_b):
                            log_fn("Rewards pass HARD ABORT: Shop detected after bounty claim.")
                            return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)
                        break
                if not found:
                    break

        _safe_click(bm, *EVENT_CLOSE_BTN)
        on_lobby, im_lobby = _wait_for_lobby(bm, cfg.lobby_return_timeout_sec)
        if is_shop_screen(im_lobby):
            log_fn("Rewards pass HARD ABORT: Shop detected after closing 活動.")
            return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)
        if not on_lobby:
            log_fn("Rewards pass: failed returning to lobby after 活動; stopping safely.")
            return _finish_run(exp_dir, state_path, state, claims, "lobby_return_failed_event", False, shots_dir)

    # Pass 2: 聖星巡禮 (red-dot gated)
    if cfg.check_starlight and is_rewards_lobby(im_lobby) and has_red_dot(im_lobby, LOBBY_STARLIGHT_RED_BOX):
        _safe_click(bm, *LOBBY_STARLIGHT_BTN)
        time.sleep(3.0)
        if is_shop_screen(_grab_rgb(bm)):
            log_fn("Rewards pass HARD ABORT: Shop detected in 聖星巡禮.")
            return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)
        _safe_click(bm, *STARLIGHT_TASKS_BTN)
        time.sleep(cfg.settle_sec)
        png_s, _ = _capture_step(bm, shots_dir, "03_starlight_tasks")
        im_s = _load_rgb(png_s)
        if is_shop_screen(im_s):
            log_fn("Rewards pass HARD ABORT: Shop detected in 聖星巡禮 任務.")
            return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)
        if is_gold_claim_btn(im_s, STARLIGHT_CLAIM_ALL_BOX, check_jade=True):
            _safe_click(bm, *STARLIGHT_CLAIM_ALL_BTN)
            time.sleep(cfg.settle_sec)
            _capture_step(bm, shots_dir, "03b_starlight_claimed")
            _safe_click(bm, *REWARD_DISMISS_POS)
            time.sleep(1.2)
            claims["starlight"] += 1
            log_fn("Rewards pass: claimed 聖星巡禮 全部領取.")
        _safe_click(bm, *STARLIGHT_MODAL_CLOSE_BTN)
        time.sleep(1.2)
        _safe_click(bm, *STARLIGHT_BACK_BTN)
        on_lobby, im_lobby = _wait_for_lobby(bm, cfg.lobby_return_timeout_sec)
        if is_shop_screen(im_lobby):
            log_fn("Rewards pass HARD ABORT: Shop detected after closing 聖星巡禮.")
            return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)
        if not on_lobby:
            log_fn("Rewards pass: failed returning to lobby after 聖星巡禮; stopping safely.")
            return _finish_run(exp_dir, state_path, state, claims, "lobby_return_failed_starlight", False, shots_dir)

    # Pass 3: 青雲之志 (checked once per Majsoul reset day)
    if (
        cfg.check_qingyun_daily
        and is_rewards_lobby(im_lobby)
        and state.qingyun_last_checked_reset_day != reset_day
    ):
        _safe_click(bm, *LOBBY_QINGYUN_BTN)
        qy_ok, im_qy = _wait_for_qingyun_loaded(bm, cfg.qingyun_load_timeout_sec)
        if is_shop_screen(im_qy):
            log_fn("Rewards pass HARD ABORT: Shop detected in 青雲之志.")
            return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)
        if qy_ok:
            _safe_click(bm, *QINGYUN_REWARDS_BTN)
            time.sleep(cfg.settle_sec)
            png_q, _ = _capture_step(bm, shots_dir, "04_qingyun_rewards")
            im_q = _load_rgb(png_q)
            if is_shop_screen(im_q):
                log_fn("Rewards pass HARD ABORT: Shop detected in 青雲之志 獎勵.")
                return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)
            if is_gold_claim_btn(im_q, QINGYUN_CLAIM_ALL_BOX, check_jade=True):
                _safe_click(bm, *QINGYUN_CLAIM_ALL_BTN)
                time.sleep(cfg.settle_sec)
                _capture_step(bm, shots_dir, "04b_qingyun_claimed")
                _safe_click(bm, *REWARD_DISMISS_POS)
                time.sleep(1.2)
                claims["qingyun"] += 1
                log_fn("Rewards pass: claimed 青雲之志 全部領取.")
            _safe_click(bm, *QINGYUN_MODAL_CLOSE_BTN)
            time.sleep(1.2)
            _safe_click(bm, *QINGYUN_BACK_BTN)
            on_lobby, im_lobby = _wait_for_lobby(bm, cfg.lobby_return_timeout_sec)
            if is_shop_screen(im_lobby):
                log_fn("Rewards pass HARD ABORT: Shop detected after closing 青雲之志.")
                return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)
            if on_lobby:
                state.qingyun_last_checked_reset_day = reset_day
            else:
                log_fn("Rewards pass: failed returning to lobby after 青雲之志.")
                return _finish_run(exp_dir, state_path, state, claims, "lobby_return_failed_qingyun", False, shots_dir)
        else:
            log_fn("Rewards pass: 青雲之志 did not finish loading in time; skipping without marking reset day.")

    # Pass 4: 郵件 (red-dot gated; click only gold 領取, never blue 刪除)
    if cfg.check_mail and is_rewards_lobby(im_lobby) and has_red_dot(im_lobby, LOBBY_MAIL_RED_BOX):
        cres = _safe_click(bm, *LOBBY_MAIL_BTN)
        if not cres.get("ok"):
            log_fn(f"Rewards pass: failed clicking 郵件: {cres}")
            return _finish_run(exp_dir, state_path, state, claims, "mail_click_failed", False, shots_dir)
        time.sleep(cfg.settle_sec)
        png_m, _ = _capture_step(bm, shots_dir, "05_mail_open")
        im_m = _load_rgb(png_m)
        if is_shop_screen(im_m):
            log_fn("Rewards pass HARD ABORT: Shop screen detected after opening 郵件.")
            return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)
        if is_mail_panel(im_m):
            if claims["mail"] < cfg.max_mail_claims and is_gold_claim_btn(im_m, MAIL_CLAIM_BOX, check_jade=True):
                _safe_click(bm, *MAIL_CLAIM_BTN)
                time.sleep(cfg.settle_sec)
                k = claims["mail"] + 1
                _capture_step(bm, shots_dir, f"05b_mail_claim_{k}")
                _safe_click(bm, *REWARD_DISMISS_POS)
                time.sleep(1.0)
                claims["mail"] = k
                log_fn(f"Rewards pass: claimed 郵件 #{k}.")
                im_m = _grab_rgb(bm)
                if is_shop_screen(im_m):
                    log_fn("Rewards pass HARD ABORT: Shop detected after mail claim.")
                    return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)

            visited_rows: set[int] = set()
            for _step_idx in range(len(MAIL_ROW_BTNS) + cfg.max_mail_claims):
                if claims["mail"] >= cfg.max_mail_claims or not is_mail_panel(im_m):
                    break
                target_row: tuple[int, int, int] | None = None
                for idx, (rx, ry) in enumerate(MAIL_ROW_BTNS):
                    if idx not in visited_rows and has_red_dot(im_m, mail_row_red_box(ry)):
                        target_row = (idx, rx, ry)
                        break
                if target_row is None:
                    break
                idx, rx, ry = target_row
                _safe_click(bm, rx, ry)
                time.sleep(0.8)
                im_m = _grab_rgb(bm)
                if is_shop_screen(im_m):
                    log_fn("Rewards pass HARD ABORT: Shop detected after selecting mail row.")
                    return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)
                if not is_mail_panel(im_m):
                    break
                if is_gold_claim_btn(im_m, MAIL_CLAIM_BOX, check_jade=True):
                    _safe_click(bm, *MAIL_CLAIM_BTN)
                    time.sleep(cfg.settle_sec)
                    k = claims["mail"] + 1
                    _capture_step(bm, shots_dir, f"05b_mail_claim_{k}")
                    _safe_click(bm, *REWARD_DISMISS_POS)
                    time.sleep(1.0)
                    claims["mail"] = k
                    log_fn(f"Rewards pass: claimed 郵件 #{k} (row {idx}).")
                    im_m = _grab_rgb(bm)
                    if is_shop_screen(im_m):
                        log_fn("Rewards pass HARD ABORT: Shop detected after mail claim.")
                        return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)
                else:
                    visited_rows.add(idx)

        _safe_click(bm, *MAIL_CLOSE_BTN)
        on_lobby, im_lobby = _wait_for_lobby(bm, cfg.lobby_return_timeout_sec)
        if is_shop_screen(im_lobby):
            log_fn("Rewards pass HARD ABORT: Shop detected after closing 郵件.")
            return _finish_run(exp_dir, state_path, state, claims, "shop_detected", False, shots_dir)
        if not on_lobby:
            log_fn("Rewards pass: failed returning to lobby after 郵件; stopping safely.")
            return _finish_run(exp_dir, state_path, state, claims, "lobby_return_failed_mail", False, shots_dir)

    _capture_step(bm, shots_dir, "99_lobby_after")
    return _finish_run(exp_dir, state_path, state, claims, "ok", True, shots_dir)
