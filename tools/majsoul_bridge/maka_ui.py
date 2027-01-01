"""Strict UI-only MAKA (Seer) scoring automation helpers for Majsoul.

Policy:
  - Never call Majsoul RPCs (`createSeerReport`, `fetchSeerReportList`, etc.) directly.
  - All clicks run through Playwright mouse events inside GameBrowser's Playwright thread.
  - Hard calibration lock: only the verified lobby `牌譜` icon `(925, 665)` (in 1280x720
    viewport space) may be clicked during `--maka-probe`; automated report triggers refuse
    to click anything until `maka_coords.json` has `calibrated=true`.
  - Visual safety guards abort immediately on Shop screen or jade-cost confirmation modals.
"""

from __future__ import annotations

import io
import json
import os
import random
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Callable

REF_W = 1280
REF_H = 720
DEFAULT_LOBBY_PAIPU_BTN: tuple[int, int] = (925, 665)
MAX_PROCESSED_HISTORY = 200
MAKA_ACTION_BTN_BOX: tuple[int, int, int, int] = (520, 455, 760, 535)
MAKA_BADGE_BOXES: tuple[tuple[int, int, int, int], ...] = (
    (500, 326, 530, 359),
    (944, 326, 974, 359),
    (500, 365, 530, 398),
    (944, 365, 974, 398),
)


def _atomic_write_json(path: str, payload: dict) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _as_point(raw, default: tuple[int, int] | None = None) -> tuple[int, int] | None:
    if raw is None:
        return default
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return (int(raw[0]), int(raw[1]))
    raise ValueError(f"Expected 2-element point, got {raw!r}")


def _as_box(raw) -> tuple[int, int, int, int] | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        return (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
    raise ValueError(f"Expected 4-element box, got {raw!r}")


@dataclass
class MakaConfig:
    """Quota and timing limits for automated MAKA UI passes."""

    daily_limit: int = 5
    max_per_session: int = 3
    wait_report_sec: int = 75
    settle_sec: float = 2.5


@dataclass
class MakaCoords:
    """1280x720 reference-viewport UI coordinates for 牌譜屋 / MAKA."""

    lobby_paipu_btn: tuple[int, int] = DEFAULT_LOBBY_PAIPU_BTN
    calibrated: bool = False
    paipu_back_btn: tuple[int, int] | None = None
    row_maka_btns: list[tuple[int, int]] = field(default_factory=list)
    confirm_trigger_btn: tuple[int, int] | None = None
    cancel_modal_btn: tuple[int, int] | None = None
    report_back_btn: tuple[int, int] | None = None
    grade_crop_box: tuple[int, int, int, int] | None = None

    @classmethod
    def load(cls, path: str) -> "MakaCoords":
        if not path or not os.path.exists(path):
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        rows = [_as_point(pt) for pt in raw.get("row_maka_btns", [])]
        return cls(
            lobby_paipu_btn=_as_point(raw.get("lobby_paipu_btn"), DEFAULT_LOBBY_PAIPU_BTN)
            or DEFAULT_LOBBY_PAIPU_BTN,
            calibrated=bool(raw.get("calibrated", False)),
            paipu_back_btn=_as_point(raw.get("paipu_back_btn")),
            row_maka_btns=[pt for pt in rows if pt is not None],
            confirm_trigger_btn=_as_point(raw.get("confirm_trigger_btn")),
            cancel_modal_btn=_as_point(raw.get("cancel_modal_btn")),
            report_back_btn=_as_point(raw.get("report_back_btn")),
            grade_crop_box=_as_box(raw.get("grade_crop_box")),
        )

    def save_atomic(self, path: str) -> None:
        payload = {
            "lobby_paipu_btn": list(self.lobby_paipu_btn),
            "calibrated": bool(self.calibrated),
            "paipu_back_btn": list(self.paipu_back_btn) if self.paipu_back_btn else None,
            "row_maka_btns": [list(pt) for pt in self.row_maka_btns],
            "confirm_trigger_btn": list(self.confirm_trigger_btn) if self.confirm_trigger_btn else None,
            "cancel_modal_btn": list(self.cancel_modal_btn) if self.cancel_modal_btn else None,
            "report_back_btn": list(self.report_back_btn) if self.report_back_btn else None,
            "grade_crop_box": list(self.grade_crop_box) if self.grade_crop_box else None,
        }
        _atomic_write_json(path, payload)


@dataclass
class MakaState:
    """Persisted cross-restart daily quota & processed-game tracker."""

    date: str
    daily_triggers: int = 0
    quota_exhausted: bool = False
    processed_game_files: list[str] = field(default_factory=list)
    last_run_ts: float = 0.0

    def rollover_if_needed(self, now_dt: datetime) -> bool:
        today = now_dt.strftime("%Y-%m-%d")
        if self.date != today:
            self.date = today
            self.daily_triggers = 0
            self.quota_exhausted = False
            self.processed_game_files = list(self.processed_game_files[-MAX_PROCESSED_HISTORY:])
            return True
        if len(self.processed_game_files) > MAX_PROCESSED_HISTORY:
            self.processed_game_files = list(self.processed_game_files[-MAX_PROCESSED_HISTORY:])
        return False

    @classmethod
    def load(cls, path: str, now_dt: datetime | None = None) -> "MakaState":
        cur = now_dt if now_dt is not None else datetime.now()
        if not path or not os.path.exists(path):
            return cls(date=cur.strftime("%Y-%m-%d"))
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        state = cls(
            date=str(raw.get("date", cur.strftime("%Y-%m-%d"))),
            daily_triggers=int(raw.get("daily_triggers", 0)),
            quota_exhausted=bool(raw.get("quota_exhausted", False)),
            processed_game_files=[str(x) for x in raw.get("processed_game_files", [])],
            last_run_ts=float(raw.get("last_run_ts", 0.0)),
        )
        state.rollover_if_needed(cur)
        return state

    def save_atomic(self, path: str) -> None:
        if len(self.processed_game_files) > MAX_PROCESSED_HISTORY:
            self.processed_game_files = list(self.processed_game_files[-MAX_PROCESSED_HISTORY:])
        _atomic_write_json(path, asdict(self))

    def mark_processed(self, game_filename: str) -> None:
        if game_filename not in self.processed_game_files:
            self.processed_game_files.append(game_filename)
        if len(self.processed_game_files) > MAX_PROCESSED_HISTORY:
            self.processed_game_files = list(self.processed_game_files[-MAX_PROCESSED_HISTORY:])

    def remaining_quota(self, cfg: MakaConfig) -> int:
        if self.quota_exhausted:
            return 0
        return max(0, int(cfg.daily_limit) - int(self.daily_triggers))

    def all_game_files(self, games_dir: str) -> list[str]:
        if not games_dir or not os.path.isdir(games_dir):
            return []
        names = [name for name in os.listdir(games_dir) if name.endswith(".json")]
        # game_YYYYMMDD_HHMMSS_seatX.json sorts newest-first in reverse order
        names.sort(reverse=True)
        return names

    def pending_game_files(self, games_dir: str) -> list[str]:
        seen = set(self.processed_game_files)
        return [name for name in self.all_game_files(games_dir) if name not in seen]

    def visible_pending_rows(self, games_dir: str, n_rows: int) -> list[tuple[int, str]]:
        seen = set(self.processed_game_files)
        recent = self.all_game_files(games_dir)[: max(0, int(n_rows))]
        return [(idx, name) for idx, name in enumerate(recent) if name not in seen]

    def can_trigger(self, cfg: MakaConfig, games_dir: str) -> tuple[bool, str]:
        if self.quota_exhausted:
            return False, "quota_exhausted"
        if self.remaining_quota(cfg) <= 0:
            return False, "daily_limit_reached"
        if not self.pending_game_files(games_dir):
            return False, "no_pending_games"
        return True, "ok"

    @staticmethod
    def record_attempt(exp_dir: str, entry: dict) -> str:
        os.makedirs(exp_dir, exist_ok=True)
        path = os.path.join(exp_dir, "maka_records.jsonl")
        payload = dict(entry)
        payload.setdefault("ts", datetime.now().isoformat(timespec="seconds"))
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return path


def parse_probe_clicks(spec: str) -> list[tuple[int, int, float]]:
    """Parse semicolon-separated probe clicks: 'x,y,wait; x,y' (1280x720 ref space)."""
    spec = (spec or "").strip()
    if not spec:
        return []
    clicks: list[tuple[int, int, float]] = []
    for raw_item in spec.split(";"):
        item = raw_item.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(",")]
        if len(parts) not in (2, 3):
            raise ValueError(f"Invalid probe click {item!r}; expected 'x,y' or 'x,y,wait_s'")
        x = int(parts[0])
        y = int(parts[1])
        wait_s = float(parts[2]) if len(parts) == 3 else 2.5
        if not (0 <= x <= REF_W and 0 <= y <= REF_H):
            raise ValueError(f"Probe click out of 1280x720 bounds: ({x}, {y})")
        if wait_s < 0.0 or wait_s > 60.0:
            raise ValueError(f"Probe click wait_s out of range [0, 60]: {wait_s}")
        clicks.append((x, y, wait_s))
    return clicks


# ---------------------------------------------------------------------------
# Visual safety guards & diagnostic grid overlay (lazy PIL imports)
# ---------------------------------------------------------------------------

def _load_rgb(png_bytes: bytes | None):
    if not png_bytes:
        return None
    try:
        from PIL import Image

        return Image.open(io.BytesIO(png_bytes)).convert("RGB")
    except Exception:
        return None


def _px(im, ref_x: int, ref_y: int) -> tuple[int, int, int]:
    iw, ih = im.size
    x = min(iw - 1, max(0, int(round(iw * ref_x / REF_W))))
    y = min(ih - 1, max(0, int(round(ih * ref_y / REF_H))))
    return im.getpixel((x, y))


def is_shop_screen(im) -> bool:
    """Calibrated match to /data/MahjongCopilot/game/automation.py."""
    if im is None:
        return False
    hdr1 = _px(im, 70, 48)
    hdr2 = _px(im, 220, 48)
    s_tr = _px(im, 1240, 55)
    s_m1 = _px(im, 400, 48)
    s_m2 = _px(im, 600, 60)
    return (
        hdr1[0] > 175 and hdr1[1] > 135 and hdr1[2] < 170
        and hdr2[0] > 175 and hdr2[1] > 135 and hdr2[2] < 170
        and max(s_tr) < 65 and max(s_m1) < 65 and max(s_m2) < 65
    )


def is_lobby_bottom_bar(im) -> bool:
    """Calibrated match to /data/MahjongCopilot/game/automation.py."""
    if im is None:
        return False
    gear = _px(im, 1240, 55)
    shop_roof = _px(im, 1150, 650)
    neko = _px(im, 1180, 650)
    return (
        gear[0] > 180 and gear[1] > 150 and gear[2] > 110
        and shop_roof[0] > 170 and shop_roof[1] < 100
        and neko[0] > 190 and neko[1] > 180 and neko[2] > 160
    )


def is_gameover_ok_button(im) -> bool:
    """Calibrated match to /data/MahjongCopilot/game/automation.py."""
    if im is None or is_shop_screen(im) or is_lobby_bottom_bar(im):
        return False
    hits = 0
    for ref_x in (1100, 1145, 1190, 1235):
        for ref_y in (640, 680):
            r, g, b = _px(im, ref_x, ref_y)
            if r > 220 and g > 185 and b < 145 and (r - b) > 70:
                hits += 1
    return hits >= 6


def _scale_box(im, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    iw, ih = im.size
    x0, y0, x1, y1 = box
    sx0 = max(0, min(iw - 1, int(round(iw * x0 / REF_W))))
    sy0 = max(0, min(ih - 1, int(round(ih * y0 / REF_H))))
    sx1 = max(sx0 + 1, min(iw, int(round(iw * x1 / REF_W))))
    sy1 = max(sy0 + 1, min(ih, int(round(ih * y1 / REF_H))))
    return sx0, sy0, sx1, sy1


def is_maka_modal_action_btn(im, min_gold_pixels: int = 800) -> bool:
    """Calibrated detector for the gold 開始分析 / 進入牌譜 button inside the MAKA modal."""
    if im is None or is_shop_screen(im):
        return False
    sx0, sy0, sx1, sy1 = _scale_box(im, MAKA_ACTION_BTN_BOX)
    gold = 0
    for yy in range(sy0, sy1, 2):
        for xx in range(sx0, sx1, 2):
            r, g, b = im.getpixel((xx, yy))
            if r > 220 and g > 180 and b < 150:
                gold += 1
                if gold >= min_gold_pixels:
                    return True
    return False


def is_maka_report_ready(im, min_bright_per_badge: int = 50, min_badges: int = 3) -> bool:
    """Calibrated detector checking the 4 player MAKA grade badges inside the modal."""
    if im is None or is_shop_screen(im):
        return False
    matched = 0
    for box in MAKA_BADGE_BOXES:
        sx0, sy0, sx1, sy1 = _scale_box(im, box)
        bright = 0
        for yy in range(sy0, sy1):
            for xx in range(sx0, sx1):
                r, g, b = im.getpixel((xx, yy))
                if r + g + b > 420:
                    bright += 1
                    if bright >= min_bright_per_badge:
                        break
            if bright >= min_bright_per_badge:
                break
        if bright >= min_bright_per_badge:
            matched += 1
    return matched >= min_badges


def has_jade_cost_indicator(
    im,
    box: tuple[int, int, int, int] | None = None,
    min_pixels: int = 18,
) -> bool:
    """Conservative blue-jade-orb detector strictly inside the action button region.

    Returns False when `im` is None. Defaults to MAKA_ACTION_BTN_BOX (520, 455, 760, 535)
    where real free-quota MAKA modals contain <=1 blue pixel vs >=18 for a jade orb.
    """
    if im is None:
        return False
    sx0, sy0, sx1, sy1 = _scale_box(im, box if box is not None else MAKA_ACTION_BTN_BOX)
    crop = im.crop((sx0, sy0, sx1, sy1))
    cw, ch = crop.size
    hits = 0
    # Sample every 2px for speed while catching small jade icons (~16-28px wide)
    for yy in range(0, ch, 2):
        for xx in range(0, cw, 2):
            r, g, b = crop.getpixel((xx, yy))
            if b > 175 and g > 110 and r < 100 and (b - r) > 95:
                hits += 1
                if hits >= min_pixels:
                    return True
    return False


def save_grid_overlay(png_bytes: bytes, out_path: str, step: int = 40) -> None:
    """Draw a coordinate grid in 1280x720 reference space over a screenshot PNG."""
    from PIL import Image, ImageDraw

    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    iw, ih = im.size
    draw = ImageDraw.Draw(im)
    for ref_x in range(0, REF_W, step):
        px = int(round(iw * ref_x / REF_W))
        draw.line([(px, 0), (px, ih - 1)], fill=(255, 60, 60), width=1)
        if ref_x % (step * 2) == 0:
            draw.text((px + 2, 2), str(ref_x), fill=(255, 255, 0))
            draw.text((px + 2, max(2, ih - 14)), str(ref_x), fill=(255, 255, 0))
    for ref_y in range(0, REF_H, step):
        py = int(round(ih * ref_y / REF_H))
        draw.line([(0, py), (iw - 1, py)], fill=(60, 255, 60), width=1)
        if ref_y % (step * 2) == 0:
            draw.text((2, py + 2), str(ref_y), fill=(0, 255, 255))
            draw.text((max(2, iw - 34), py + 2), str(ref_y), fill=(0, 255, 255))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    im.save(out_path)


def _save_crop(png_bytes: bytes, box: tuple[int, int, int, int], out_path: str) -> str | None:
    im = _load_rgb(png_bytes)
    if im is None:
        return None
    iw, ih = im.size
    x0, y0, x1, y1 = box
    sx0 = max(0, min(iw - 1, int(round(iw * x0 / REF_W))))
    sy0 = max(0, min(ih - 1, int(round(ih * y0 / REF_H))))
    sx1 = max(sx0 + 1, min(iw, int(round(iw * x1 / REF_W))))
    sy1 = max(sy0 + 1, min(ih, int(round(ih * y1 / REF_H))))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    im.crop((sx0, sy0, sx1, sy1)).save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Playwright thread UI primitives
# ---------------------------------------------------------------------------

def _ui_click(
    bm,
    ref_x: int,
    ref_y: int,
    timeout_s: float = 15.0,
    jitter_px: int = 4,
) -> dict:
    """Queue a human-like mouse click inside GameBrowser's Playwright thread."""
    done = threading.Event()
    res: dict = {"ok": False, "ref": [int(ref_x), int(ref_y)]}

    def _task() -> None:
        try:
            page = bm.browser.page
            if page is None:
                res["error"] = "browser page is None"
                return
            vp = page.viewport_size or {
                "width": getattr(bm.st, "browser_width", REF_W),
                "height": getattr(bm.st, "browser_height", REF_H),
            }
            vw, vh = int(vp["width"]), int(vp["height"])
            tx = int(round(vw * ref_x / REF_W)) + random.randint(-jitter_px, jitter_px)
            ty = int(round(vh * ref_y / REF_H)) + random.randint(-jitter_px, jitter_px)
            tx = max(0, min(vw - 1, tx))
            ty = max(0, min(vh - 1, ty))
            page.mouse.move(tx, ty, steps=random.randint(4, 8))
            time.sleep(random.uniform(0.08, 0.18))
            page.mouse.down()
            time.sleep(random.uniform(0.06, 0.11))
            page.mouse.up()
            res["ok"] = True
            res["clicked"] = [tx, ty]
            res["viewport"] = [vw, vh]
        except Exception as e:
            res["error"] = f"{type(e).__name__}: {e}"
        finally:
            done.set()

    bm.browser._action_queue.put(_task)
    if not done.wait(timeout=timeout_s):
        return {"ok": False, "ref": [int(ref_x), int(ref_y)], "error": "click_timeout"}
    return res


def _is_main_menu_template(bm) -> bool:
    try:
        from game.img_proc import ImgTemp

        ok, _ = bm.automation.g_v.comp_temp(ImgTemp.MAIN_MENU)
        return bool(ok)
    except Exception:
        return False


def _capture_step(
    bm,
    shots_dir: str,
    tag: str,
    make_grid: bool = False,
) -> tuple[bytes | None, str | None]:
    os.makedirs(shots_dir, exist_ok=True)
    png = None
    try:
        png = bm.browser.screen_shot()
    except Exception:
        png = None
    if not png:
        return None, None
    out_path = os.path.join(shots_dir, f"{tag}.png")
    with open(out_path, "wb") as f:
        f.write(png)
    if make_grid:
        grid_path = os.path.join(shots_dir, f"{tag}_grid.png")
        try:
            save_grid_overlay(png, grid_path)
        except Exception:
            pass
    return png, out_path


# ---------------------------------------------------------------------------
# High-level UI orchestrators
# ---------------------------------------------------------------------------

def run_maka_probe(
    bm,
    exp_dir: str,
    coords: MakaCoords,
    extra_clicks: list[tuple[int, int, float]] | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict:
    """Safe calibration runner: opens 牌譜屋 and captures gridded screenshots."""
    if bm.is_in_game():
        log_fn("MAKA probe aborted: currently in a game.")
        return {"ok": False, "reason": "in_game", "shots": []}

    shots_dir = os.path.join(exp_dir, "maka_shots", f"probe_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    saved: list[str] = []

    png0, p0 = _capture_step(bm, shots_dir, "probe_00_lobby", make_grid=True)
    if p0:
        saved.append(p0)
    im0 = _load_rgb(png0)
    if is_shop_screen(im0):
        log_fn("MAKA probe aborted: Shop screen detected before first click.")
        return {"ok": False, "reason": "shop_detected", "shots": saved}
    if not (is_lobby_bottom_bar(im0) or _is_main_menu_template(bm)):
        log_fn("MAKA probe aborted: Lobby not detected (neither lobby bottom bar nor MAIN_MENU).")
        return {"ok": False, "reason": "not_in_lobby", "shots": saved}

    px, py = coords.lobby_paipu_btn
    log_fn(f"MAKA probe clicking verified lobby 牌譜 button ({px}, {py})...")
    click_res = _ui_click(bm, px, py)
    if not click_res.get("ok"):
        log_fn(f"MAKA probe click failed: {click_res}")
        return {"ok": False, "reason": "click_failed", "error": click_res.get("error"), "shots": saved}
    time.sleep(3.0)

    png1, p1 = _capture_step(bm, shots_dir, "probe_01_paipu", make_grid=True)
    if p1:
        saved.append(p1)
    if is_shop_screen(_load_rgb(png1)):
        log_fn("MAKA probe HARD ABORT: Shop screen detected after opening 牌譜!")
        return {"ok": False, "reason": "shop_detected", "shots": saved}

    for idx, (cx, cy, wait_s) in enumerate(extra_clicks or [], start=2):
        cur_png = None
        try:
            cur_png = bm.browser.screen_shot()
        except Exception:
            cur_png = None
        if is_shop_screen(_load_rgb(cur_png)):
            log_fn(f"MAKA probe HARD ABORT before click #{idx}: Shop screen detected.")
            return {"ok": False, "reason": "shop_detected", "shots": saved}
        log_fn(f"MAKA probe extra click #{idx}: ({cx}, {cy}), wait={wait_s:.1f}s")
        cres = _ui_click(bm, cx, cy)
        if not cres.get("ok"):
            log_fn(f"MAKA probe extra click #{idx} failed: {cres}")
            return {"ok": False, "reason": "click_failed", "error": cres.get("error"), "shots": saved}
        time.sleep(wait_s)
        png_n, pn = _capture_step(bm, shots_dir, f"probe_{idx:02d}_after_{cx}_{cy}", make_grid=True)
        if pn:
            saved.append(pn)
        if is_shop_screen(_load_rgb(png_n)):
            log_fn(f"MAKA probe HARD ABORT after click #{idx}: Shop screen detected.")
            return {"ok": False, "reason": "shop_detected", "shots": saved}

    log_fn(f"MAKA probe finished OK ({len(saved)} screenshots saved under {shots_dir})")
    return {"ok": True, "reason": "ok", "shots_dir": shots_dir, "shots": saved}


def _read_game_model_name(games_dir: str, game_file: str, fallback: str = "") -> str:
    """Read `model_name` stamped by serve_mjai_bot.py in game JSON, else fallback."""
    try:
        path = os.path.join(games_dir, game_file)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            name = data.get("model_name")
            if isinstance(name, str) and name.strip():
                return name.strip()
    except Exception:
        pass
    return fallback


def run_maka_ui_pass(
    bm,
    exp_dir: str,
    cfg: MakaConfig,
    coords: MakaCoords,
    log_fn: Callable[[str], None] = print,
    model_name: str = "",
) -> dict:
    """Trigger MAKA reports via strict UI clicks using calibrated coordinates."""
    if bm.is_in_game():
        log_fn("MAKA pass skipped: currently in a game.")
        return {"ok": False, "reason": "in_game", "triggered": 0}

    state_path = os.path.join(exp_dir, "maka_state.json")
    games_dir = os.path.join(exp_dir, "games")
    state = MakaState.load(state_path, datetime.now())
    allowed, why = state.can_trigger(cfg, games_dir)
    if not allowed:
        log_fn(f"MAKA pass skipped ({why}): daily={state.daily_triggers}/{cfg.daily_limit}")
        return {"ok": True, "reason": why, "triggered": 0}

    if not coords.calibrated:
        log_fn(
            "MAKA UI coordinates not calibrated yet; skipping automated triggers "
            "(run --mode maka --maka-probe first)"
        )
        return {"ok": False, "reason": "uncalibrated", "triggered": 0}

    if not coords.row_maka_btns or coords.confirm_trigger_btn is None:
        log_fn("MAKA coords marked calibrated but missing row_maka_btns or confirm_trigger_btn; aborting.")
        return {"ok": False, "reason": "incomplete_coords", "triggered": 0}

    visible_rows = state.visible_pending_rows(games_dir, len(coords.row_maka_btns))
    if not visible_rows:
        log_fn(f"MAKA pass skipped: no pending games in top {len(coords.row_maka_btns)} visible rows.")
        return {"ok": True, "reason": "no_visible_pending_rows", "triggered": 0}

    shots_dir = os.path.join(exp_dir, "maka_shots", f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    png0, _ = _capture_step(bm, shots_dir, "00_lobby")
    im0 = _load_rgb(png0)
    if is_shop_screen(im0):
        log_fn("MAKA pass aborted: Shop screen detected before opening 牌譜.")
        return {"ok": False, "reason": "shop_detected", "triggered": 0}
    if not (is_lobby_bottom_bar(im0) or _is_main_menu_template(bm)):
        log_fn("MAKA pass aborted: not in lobby.")
        return {"ok": False, "reason": "not_in_lobby", "triggered": 0}

    # Open 牌譜屋
    px, py = coords.lobby_paipu_btn
    cres = _ui_click(bm, px, py)
    if not cres.get("ok"):
        return {"ok": False, "reason": "click_failed", "error": cres.get("error"), "triggered": 0}
    time.sleep(cfg.settle_sec)
    list_png, list_path = _capture_step(bm, shots_dir, "01_paipu_list")
    if is_shop_screen(_load_rgb(list_png)):
        log_fn("MAKA pass HARD ABORT: Shop screen detected after opening 牌譜.")
        return {"ok": False, "reason": "shop_detected", "triggered": 0}

    n_target = min(
        cfg.max_per_session,
        state.remaining_quota(cfg),
        len(visible_rows),
    )
    triggered = 0
    records: list[dict] = []

    try:
        for step_i in range(n_target):
            row_idx, game_file = visible_rows[step_i]
            cur_png = bm.browser.screen_shot()
            if is_shop_screen(_load_rgb(cur_png)):
                log_fn("MAKA pass HARD ABORT: Shop screen detected inside loop.")
                return {"ok": False, "reason": "shop_detected", "triggered": triggered}

            rx, ry = coords.row_maka_btns[row_idx]
            log_fn(
                f"MAKA [{step_i + 1}/{n_target}] opening row {row_idx} ({rx}, {ry}) for {game_file}"
            )
            rc = _ui_click(bm, rx, ry)
            if not rc.get("ok"):
                log_fn(f"MAKA row click failed: {rc}")
                break
            time.sleep(cfg.settle_sec)

            modal_png, modal_path = _capture_step(bm, shots_dir, f"row{row_idx}_modal")
            modal_im = _load_rgb(modal_png)
            if is_shop_screen(modal_im):
                log_fn("MAKA pass HARD ABORT: Shop screen detected after row click.")
                return {"ok": False, "reason": "shop_detected", "triggered": triggered}

            if is_maka_report_ready(modal_im):
                grade_crop_path = None
                if modal_png and coords.grade_crop_box is not None:
                    grade_crop_path = _save_crop(
                        modal_png,
                        coords.grade_crop_box,
                        os.path.join(shots_dir, f"row{row_idx}_grade_crop.png"),
                    )
                state.mark_processed(game_file)
                state.last_run_ts = time.time()
                state.save_atomic(state_path)
                entry = {
                    "game_file": game_file,
                    "row_idx": row_idx,
                    "status": "already_ready",
                    "model_name": _read_game_model_name(games_dir, game_file, model_name),
                    "screenshot": modal_path,
                    "list_screenshot": list_path,
                    "grade_crop": grade_crop_path,
                    "daily_triggers": state.daily_triggers,
                }
                state.record_attempt(exp_dir, entry)
                records.append(entry)
                log_fn(
                    f"MAKA [{step_i + 1}/{n_target}] row {row_idx} already analyzed; captured without clicking 進入牌譜."
                )
                if coords.report_back_btn is not None:
                    _ui_click(bm, *coords.report_back_btn)
                    time.sleep(1.5)
                continue

            if not is_maka_modal_action_btn(modal_im):
                log_fn(
                    f"MAKA modal action button not detected on row {row_idx}; skipping safely."
                )
                if coords.cancel_modal_btn is not None:
                    _ui_click(bm, *coords.cancel_modal_btn)
                    time.sleep(1.0)
                continue

            if has_jade_cost_indicator(modal_im):
                log_fn("MAKA jade-cost indicator detected; cancelling and marking quota_exhausted.")
                if coords.cancel_modal_btn is not None:
                    _ui_click(bm, *coords.cancel_modal_btn)
                    time.sleep(1.0)
                state.quota_exhausted = True
                state.last_run_ts = time.time()
                state.save_atomic(state_path)
                entry = {
                    "game_file": game_file,
                    "row_idx": row_idx,
                    "status": "quota_exhausted",
                    "model_name": _read_game_model_name(games_dir, game_file, model_name),
                    "screenshot": modal_path,
                }
                state.record_attempt(exp_dir, entry)
                records.append(entry)
                break

            cx, cy = coords.confirm_trigger_btn
            cc = _ui_click(bm, cx, cy)
            if not cc.get("ok"):
                log_fn(f"MAKA confirm click failed: {cc}")
                break

            state.daily_triggers += 1
            state.mark_processed(game_file)
            state.last_run_ts = time.time()
            state.save_atomic(state_path)
            triggered += 1

            # Early-exit poll every 5s up to wait_report_sec for MAKA grade badges
            deadline = time.time() + max(5, int(cfg.wait_report_sec))
            report_png = None
            report_path = None
            ready = False
            while time.time() < deadline:
                time.sleep(min(5.0, max(1.0, deadline - time.time())))
                report_png, report_path = _capture_step(bm, shots_dir, f"row{row_idx}_report")
                report_im = _load_rgb(report_png)
                if is_shop_screen(report_im):
                    log_fn("MAKA pass HARD ABORT: Shop screen detected while waiting for report.")
                    return {"ok": False, "reason": "shop_detected", "triggered": triggered}
                if is_maka_report_ready(report_im):
                    ready = True
                    break

            grade_crop_path = None
            if report_png and coords.grade_crop_box is not None:
                grade_crop_path = _save_crop(
                    report_png,
                    coords.grade_crop_box,
                    os.path.join(shots_dir, f"row{row_idx}_grade_crop.png"),
                )

            status = "completed" if ready else "triggered_pending"
            entry = {
                "game_file": game_file,
                "row_idx": row_idx,
                "status": status,
                "model_name": _read_game_model_name(games_dir, game_file, model_name),
                "screenshot": report_path or modal_path,
                "list_screenshot": list_path,
                "grade_crop": grade_crop_path,
                "daily_triggers": state.daily_triggers,
            }
            state.record_attempt(exp_dir, entry)
            records.append(entry)
            log_fn(
                f"MAKA [{step_i + 1}/{n_target}] {status} for row {row_idx} ({game_file}) "
                f"(daily={state.daily_triggers}/{cfg.daily_limit}, shot={report_path})"
            )

            if coords.report_back_btn is not None:
                _ui_click(bm, *coords.report_back_btn)
                time.sleep(1.5)
    finally:
        if coords.paipu_back_btn is not None:
            try:
                _ui_click(bm, *coords.paipu_back_btn)
                time.sleep(1.5)
            except Exception as e:
                log_fn(f"MAKA paipu_back warning: {e}")

    state.last_run_ts = time.time()
    state.save_atomic(state_path)
    return {
        "ok": True,
        "reason": "ok",
        "triggered": triggered,
        "records": records,
        "shots_dir": shots_dir,
    }
