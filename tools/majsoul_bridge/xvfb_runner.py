#!/usr/bin/env python3
"""Linux Xvfb runner for MahjongCopilot + LLM_Mahjong with human-like scheduling.

Runs under /data/MahjongCopilot/venv/bin/python (NO torch required in that venv;
our DNN agent runs in a separate CPU-only serve_mjai_bot.py process on 127.0.0.1:18765).

Modes:
  --mode login      : Xvfb + localhost-only x11vnc (:5999) + MC browser (no automation)
                      so the user logs into their alt account once to save browser_data.
  --mode cred-login : Load credentials from ~/.config/llm_mahjong/majsoul_creds.json (0600),
                      fill login form once via Playwright without logging secrets, capture
                      cred_login_result.png, and flush browser_data cleanly.
  --mode run        : CPU serve_mjai_bot.py + duty-cycle BotManager loop enforcing
                      <=2h/session, >=1h break, <=8h/day, <=30 games/day, active window,
                      graceful finish-current-match stop, and fail-safe pause on login loss/CAPTCHA.
  --mode smoke      : Offline E2E smoke test under Xvfb verifying bot server, mitmproxy,
                      and Playwright Chromium WebGL2 boot & shutdown cleanly.
  --mode maka       : Enter lobby via saved browser_data/creds and run strict UI-only MAKA
                      calibration (`--maka-probe`) or calibrated report pass.
"""

from __future__ import annotations

import argparse
import atexit
import io
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

SCRIPT_PATH = os.path.abspath(__file__)
HERE = os.path.dirname(SCRIPT_PATH)
WORKTREE_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_MC_DIR = "/data/MahjongCopilot"
DEFAULT_BOT_PYTHON = "/home/hongdp/miniconda3/envs/rlhf_mahjong/bin/python"
DEFAULT_CKPT = "/data/LLM_Mahjong/experiments/exp124s2_S2/games_256000000.pt"
DEFAULT_CHROME = "/home/hongdp/.cache/ms-playwright/chromium-1208/chrome-linux64/chrome"
DEFAULT_EXP_DIR = "/data/LLM_Mahjong/experiments/majsoul_xvfb_live"

if HERE not in sys.path:
    sys.path.insert(0, HERE)

from majsoul_creds import (  # noqa: E402
    DEFAULT_CREDS_PATH,
    load_creds,
    mask_username,
)
from maka_ui import (  # noqa: E402
    MakaConfig,
    MakaCoords,
    _load_rgb,
    _ui_click,
    is_gameover_ok_button,
    is_lobby_bottom_bar,
    is_shop_screen,
    parse_probe_clicks,
    run_maka_probe,
    run_maka_ui_pass,
)
from rewards_ui import (  # noqa: E402
    RewardsConfig,
    run_rewards_ui_pass,
)
from schedule_policy import (  # noqa: E402
    DailyState,
    ScheduleConfig,
    can_start_session,
    effective_daily_game_cap,
    effective_window_bounds,
    plan_next_session,
    record_session_end,
    sample_inter_game_pause_sec,
    should_stop_queuing,
)


def parse_session_game_weights(spec: str) -> tuple[float, ...]:
    raw = (spec or "").strip()
    if not raw:
        return ()
    weights = tuple(float(tok.strip()) for tok in raw.split(",") if tok.strip())
    if any(w <= 0.0 for w in weights):
        raise ValueError(f"session_game_weights must be positive, got {weights!r}")
    return weights


def _run_inter_game_pause(
    bm,
    exp_dir: str,
    cfg: ScheduleConfig,
    rng: random.Random,
    session_start_ts: float,
    session_games: int,
    state: DailyState,
    session_game_cap: int,
    session_min_cap: float,
) -> tuple[str, str]:
    """Pause naturally in lobby between matches; returns ('ok'|'drain'|'exc'|'browser_exit', reason)."""
    pause_sec = sample_inter_game_pause_sec(cfg, rng=rng)
    if pause_sec <= 0.0:
        return "ok", ""
    bm.disable_autojoin()
    log(f"Inter-game pause: returning to lobby then waiting {pause_sec:.1f}s...")
    returned = _wait_for_lobby_after_session(bm, timeout_s=60.0)
    if returned:
        try:
            from game.automation import UiState

            if getattr(bm.automation, "ui_state", None) == UiState.GAME_ENDING:
                bm.automation.ui_state = UiState.MAIN_MENU
        except Exception as e:
            log(f"Inter-game pause warning (ui_state sync skipped): {type(e).__name__}: {e}")
    else:
        log("Inter-game pause: lobby not confirmed within 60s; pausing anyway.")

    deadline = time.time() + pause_sec
    while time.time() < deadline:
        if bm.main_thread_exception is not None:
            write_attention(exp_dir, f"main_thread_exception: {bm.main_thread_exception}", bm)
            return "exc", str(bm.main_thread_exception)
        if not bm.browser.is_running():
            write_attention(exp_dir, "browser exited unexpectedly", bm)
            return "browser_exit", "browser_exit"
        should_stop, why = should_stop_queuing(
            datetime.now(),
            session_start_ts,
            session_games,
            state,
            cfg,
            session_game_cap=session_game_cap,
            session_min_cap=session_min_cap,
        )
        if should_stop:
            log(f"Graceful drain triggered during inter-game pause ({why}); auto_join stays disabled.")
            return "drain", why
        time.sleep(min(2.0, max(0.2, deadline - time.time())))

    bm.enable_autojoin()
    log("Inter-game pause finished; auto_join re-enabled.")
    return "ok", ""


def _ckpt_model_name(ckpt: str) -> str:
    return "/".join(os.path.normpath(ckpt).split(os.sep)[-2:])


def parse_ckpt_queue(spec: str) -> list[str]:
    """Parse comma-separated checkpoint paths and fail fast if any path is missing."""
    raw = (spec or "").strip()
    if not raw:
        return []
    paths = [p.strip() for p in raw.split(",") if p.strip()]
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(f"--ckpt-queue checkpoint not found: {p}")
    return paths


class ModelQueueState:
    """Persisted cross-restart session rotation queue for strong-model evaluation."""

    def __init__(
        self,
        queue: list[str],
        index: int = 0,
        completed_sessions: list[dict] | None = None,
    ) -> None:
        if not queue:
            raise ValueError("ModelQueueState requires a non-empty queue")
        self.queue = [os.path.normpath(p) for p in queue]
        self.index = max(0, int(index))
        self.completed_sessions = list(completed_sessions or [])

    @classmethod
    def load(cls, path: str, queue: list[str]) -> "ModelQueueState":
        norm_q = [os.path.normpath(p) for p in queue]
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            saved_q = [os.path.normpath(p) for p in raw.get("queue", [])]
            if saved_q == norm_q:
                return cls(
                    queue=norm_q,
                    index=int(raw.get("index", 0)),
                    completed_sessions=list(raw.get("completed_sessions", [])),
                )
        return cls(queue=norm_q, index=0, completed_sessions=[])

    def save_atomic(self, path: str) -> None:
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        tmp = f"{path}.tmp.{os.getpid()}"
        payload = {
            "queue": self.queue,
            "index": self.index,
            "completed_sessions": self.completed_sessions[-100:],
        }
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def current_ckpt(self) -> str:
        return self.queue[self.index % len(self.queue)]

    def advance(self, session_games: int, state_path: str) -> str:
        if int(session_games) >= 1:
            done_ckpt = self.current_ckpt()
            self.completed_sessions.append(
                {
                    "ts": datetime.now().isoformat(timespec="seconds"),
                    "ckpt": done_ckpt,
                    "model_name": _ckpt_model_name(done_ckpt),
                    "games": int(session_games),
                }
            )
            self.index += 1
            self.save_atomic(state_path)
        return self.current_ckpt()


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def wait_http_ok(url: str, timeout_s: float = 45.0) -> dict:
    deadline = time.time() + timeout_s
    last_err = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
        time.sleep(0.5)
    raise RuntimeError(f"HTTP health check failed for {url}: {last_err}")


def stop_proc(proc: subprocess.Popen | None, name: str, timeout: float = 8.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        log(f"Force-killing {name} (pid={proc.pid})")
        proc.kill()
        try:
            proc.wait(timeout=3.0)
        except Exception:
            pass
    except Exception as e:
        log(f"Error stopping {name}: {e}")


class ManagedServices:
    """Tracks subprocesses and guarantees clean teardown on exit/signal."""

    def __init__(self) -> None:
        self.xvfb: subprocess.Popen | None = None
        self.vnc: subprocess.Popen | None = None
        self.bot_srv: subprocess.Popen | None = None
        self.bm = None
        self._cleaned = False

    def start_xvfb(self, display: str, screen: str = "1280x900x24") -> None:
        os.environ["DISPLAY"] = display
        # Clean stale X lock only if no process holds the display
        self.xvfb = subprocess.Popen(
            ["Xvfb", display, "-screen", "0", screen, "-nolisten", "tcp"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.8)
        if self.xvfb.poll() is not None:
            raise RuntimeError(f"Xvfb failed to start on {display} (rc={self.xvfb.returncode})")
        log(f"Xvfb started on {display} ({screen}), pid={self.xvfb.pid}")

    def start_vnc(self, display: str, port: int) -> None:
        self.vnc = subprocess.Popen(
            [
                "x11vnc",
                "-display",
                display,
                "-localhost",
                "-rfbport",
                str(port),
                "-nopw",
                "-forever",
                "-shared",
                "-quiet",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(0.6)
        if self.vnc.poll() is not None:
            raise RuntimeError(f"x11vnc failed to start on 127.0.0.1:{port} (rc={self.vnc.returncode})")
        log(f"x11vnc listening on 127.0.0.1:{port} ONLY (display {display}), pid={self.vnc.pid}")

    def start_bot_server(
        self,
        bot_python: str,
        ckpt: str,
        host: str,
        port: int,
        temperature: float,
        exp_dir: str,
        rotate_ckpts: str = "",
        rotate_state_path: str = "",
    ) -> dict:
        os.makedirs(exp_dir, exist_ok=True)
        games_dir = os.path.join(exp_dir, "games")
        os.makedirs(games_dir, exist_ok=True)
        log_jsonl = os.path.join(exp_dir, "mjai_session.jsonl")
        srv_log_path = os.path.join(exp_dir, "serve_mjai_bot.log")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = WORKTREE_ROOT
        env["PYTHONUNBUFFERED"] = "1"
        srv_log = open(srv_log_path, "a", encoding="utf-8")
        cmd = [
            bot_python,
            os.path.join(WORKTREE_ROOT, "scripts", "serve_mjai_bot.py"),
            "--ckpt",
            ckpt,
            "--host",
            host,
            "--port",
            str(port),
            "--temperature",
            str(temperature),
            "--log",
            log_jsonl,
            "--games-dir",
            games_dir,
        ]
        if rotate_ckpts:
            cmd.extend(["--rotate-ckpts", rotate_ckpts])
            if rotate_state_path:
                cmd.extend(["--rotate-state", rotate_state_path])
        self.bot_srv = subprocess.Popen(
            cmd,
            cwd=WORKTREE_ROOT,
            env=env,
            stdout=srv_log,
            stderr=subprocess.STDOUT,
        )
        health = wait_http_ok(f"http://{host}:{port}/health", timeout_s=60.0)
        log(f"serve_mjai_bot.py OK on {host}:{port} (pid={self.bot_srv.pid}): {health}")
        return health

    def restart_bot_server(
        self,
        bot_python: str,
        ckpt: str,
        host: str,
        port: int,
        temperature: float,
        exp_dir: str,
    ) -> dict:
        stop_proc(self.bot_srv, "serve_mjai_bot.py")
        self.bot_srv = None
        time.sleep(0.5)
        return self.start_bot_server(bot_python, ckpt, host, port, temperature, exp_dir)

    def stop_bot_manager(self) -> None:
        if self.bm is not None:
            try:
                self.bm.disable_autojoin()
                self.bm.disable_automation()
                self.bm.stop(True)
            except Exception as e:
                log(f"BotManager stop warning: {e}")
            self.bm = None

    def cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        self.stop_bot_manager()
        stop_proc(self.vnc, "x11vnc")
        stop_proc(self.bot_srv, "serve_mjai_bot.py")
        stop_proc(self.xvfb, "Xvfb")
        log("All managed services stopped.")


def configure_mc_env(mc_dir: str, chrome_exec: str) -> None:
    os.environ["MC_CHROME_EXEC"] = chrome_exec
    os.chdir(mc_dir)
    if mc_dir not in sys.path:
        sys.path.insert(0, mc_dir)


def build_mc_settings(args: argparse.Namespace, enable_automation: bool, auto_join: bool, ms_url: str):
    from common.settings import Settings

    st = Settings(os.path.join(args.mc_dir, "settings.json"))
    st.ms_url = ms_url
    st.mitm_port = args.mitm_port
    st.browser_width = 1280
    st.browser_height = 720
    st.auto_launch_browser = True
    st.enable_chrome_ext = False
    st.enable_proxinject = False
    st.enable_overlay = False
    st.model_type = "LLM_Mahjong"
    st.llmmahjong_url = f"http://{args.bot_host}:{args.bot_port}"
    st.enable_automation = enable_automation
    st.ai_randomize_choice = 0
    st.auto_join_game = auto_join
    st.auto_join_level = args.level
    st.auto_join_mode = args.game_mode
    st.auto_idle_move = True
    st.auto_random_move = True
    st.delay_random_lower = 0.6
    st.delay_random_upper = 1.4
    st.save_json()
    return st


def count_game_jsons(exp_dir: str) -> int:
    gdir = os.path.join(exp_dir, "games")
    if not os.path.isdir(gdir):
        return 0
    return sum(1 for name in os.listdir(gdir) if name.endswith(".json"))


def write_attention(exp_dir: str, reason: str, bm=None) -> None:
    os.makedirs(exp_dir, exist_ok=True)
    if bm is not None and getattr(bm, "browser", None) is not None:
        try:
            png = bm.browser.screen_shot()
            if png:
                Path(exp_dir, "last_error.png").write_bytes(png)
                log(f"Saved diagnostic screenshot -> {exp_dir}/last_error.png")
        except Exception as e:
            log(f"Screenshot capture failed: {e}")
    path = os.path.join(exp_dir, "NEEDS_ATTENTION")
    Path(path).write_text(f"[{datetime.now().isoformat()}] {reason}\n", encoding="utf-8")
    log(f"NEEDS_ATTENTION: {reason} -> {path}")


def _configure_mc_logger() -> None:
    import logging
    from common.log_helper import LOGGER

    if not LOGGER.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setLevel(logging.INFO)
        h.setFormatter(logging.Formatter("[MC %(levelname)s] %(message)s"))
        LOGGER.addHandler(h)
        LOGGER.setLevel(logging.INFO)


def run_login_mode(args: argparse.Namespace, svc: ManagedServices) -> int:
    configure_mc_env(args.mc_dir, args.chrome_exec)
    _configure_mc_logger()
    svc.start_xvfb(args.display)
    svc.start_vnc(args.display, args.vnc_port)
    # Start a local bot server so BotManager finishes initializing cleanly with zero error banner
    svc.start_bot_server(
        args.bot_python, args.ckpt, args.bot_host, args.bot_port, args.temperature, args.exp_dir
    )
    from bot_manager import BotManager

    st = build_mc_settings(args, enable_automation=False, auto_join=False, ms_url=args.ms_url)
    bm = BotManager(st)
    svc.bm = bm
    bm.start()
    log("================================================================")
    log(f"Login browser launched for {args.ms_url}")
    log(f"Connect from your local machine via SSH tunnel:")
    log(f"  ssh -N -L {args.vnc_port}:127.0.0.1:{args.vnc_port} <this-server>")
    log(f"Then open a VNC viewer to 127.0.0.1:{args.vnc_port} and log in.")
    log("After entering the lobby, press Ctrl+C here to save browser_data cleanly.")
    log("================================================================")
    while True:
        time.sleep(2.0)
        if bm.main_thread_exception:
            log(f"BotManager error: {bm.main_thread_exception}")
            return 1


def _sanitize_secret(text: str, *secrets: str) -> str:
    out = text
    for s in secrets:
        if s:
            out = out.replace(s, "[REDACTED]")
    return out


def _save_diagnostic_png(bm, exp_dir: str, filename: str, display: str) -> str | None:
    os.makedirs(exp_dir, exist_ok=True)
    out_path = os.path.join(exp_dir, filename)
    png = None
    if bm is not None and getattr(bm, "browser", None) is not None:
        try:
            png = bm.browser.screen_shot()
        except Exception as e:
            log(f"Playwright screenshot warning: {type(e).__name__}: {e}")
    if png:
        Path(out_path).write_bytes(png)
        log(f"Saved screenshot -> {out_path} ({len(png)} bytes)")
        return out_path
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "x11grab",
                "-video_size",
                "1280x900",
                "-i",
                f"{display}.0",
                "-vframes",
                "1",
                out_path,
            ],
            check=True,
            timeout=10,
        )
        log(f"Saved fallback x11grab screenshot -> {out_path}")
        return out_path
    except Exception as e:
        log(f"Fallback screenshot failed: {type(e).__name__}: {e}")
        return None


def _is_majsoul_cn_login_ready(png_bytes: bytes | None) -> bool:
    """Return True when the gold Majsoul login button pixels are visible at ~1280x720."""
    if not png_bytes:
        return False
    try:
        from PIL import Image

        im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        iw, ih = im.size
        x = min(iw - 1, max(0, int(round(iw * 950 / 1280))))
        hits = 0
        for ref_y in (406, 414, 422, 430, 438):
            y = min(ih - 1, max(0, int(round(ih * ref_y / 720))))
            r, g, b = im.getpixel((x, y))
            if r > 180 and g > 140 and b < 155:
                hits += 1
        return hits >= 3
    except Exception:
        return False


def _real_click(page, x: int, y: int) -> None:
    page.mouse.move(x, y, steps=4)
    page.mouse.down()
    time.sleep(0.08)
    page.mouse.up()


def _active_element_meta(page) -> dict:
    try:
        return page.evaluate(
            """() => {
                const el = document.activeElement;
                if (!el) return null;
                return {
                    tag: el.tagName || '',
                    type: el.type || '',
                    id: el.id || '',
                    cls: String(el.className || '').slice(0, 40)
                };
            }"""
        )
    except Exception as e:
        return {"err": type(e).__name__}


def _inputs_meta_only(page) -> list[dict]:
    try:
        return page.evaluate(
            """() => Array.from(document.querySelectorAll('input, textarea')).map((el, i) => {
                const st = window.getComputedStyle(el);
                return {
                    i,
                    tag: el.tagName,
                    type: el.type || '',
                    display: st.display,
                    opacity: st.opacity,
                    vis: st.visibility
                };
            })"""
        )
    except Exception:
        return []


def _run_cred_login_in_browser_thread(bm, username: str, password: str, result: dict, done: threading.Event) -> None:
    """Runs strictly inside GameBrowser's Playwright thread. Never logs secrets."""
    try:
        page = bm.browser.page
        if page is None:
            result["ok"] = False
            result["error"] = "browser page is None"
            return

        vp = page.viewport_size or {"width": bm.st.browser_width, "height": bm.st.browser_height}
        w, h = int(vp["width"]), int(vp["height"])
        result["viewport"] = f"{w}x{h}"

        # Inspect DOM metadata only (never call input_value() or read .value).
        inputs = page.locator("input")
        input_count = inputs.count()
        input_meta = []
        vis_pw = None
        vis_user = None
        for idx in range(input_count):
            el = inputs.nth(idx)
            try:
                visible = el.is_visible()
                itype = (el.get_attribute("type") or "").lower()
                ph = el.get_attribute("placeholder") or ""
                box = el.bounding_box()
                input_meta.append(
                    {"i": idx, "vis": visible, "type": itype, "ph": ph[:24], "box": box}
                )
                if not visible:
                    continue
                if itype == "password" and vis_pw is None:
                    vis_pw = el
                elif itype in ("", "text", "email") and vis_user is None:
                    vis_user = el
            except Exception:
                continue

        btn_count = 0
        try:
            btn_count = page.locator("button, [role='button']").count()
        except Exception:
            pass
        result["input_count"] = input_count
        result["input_meta"] = input_meta
        result["button_count"] = btn_count

        if vis_pw is not None and vis_user is not None:
            result["strategy"] = "dom_inputs"
            vis_user.click(timeout=5000)
            vis_user.fill(username, timeout=5000)
            time.sleep(0.25)
            vis_pw.click(timeout=5000)
            vis_pw.fill(password, timeout=5000)
            time.sleep(0.3)

            submit_action = None
            btn_pattern = re.compile(r"進入遊戲|进入游戏|登入|登录|Log\s*in", re.IGNORECASE)
            try:
                cand = page.get_by_text(btn_pattern)
                for idx in range(cand.count()):
                    c = cand.nth(idx)
                    if c.is_visible():
                        c.click(timeout=4000)
                        submit_action = f"text_match[{idx}]"
                        break
            except Exception:
                pass

            if submit_action is None:
                try:
                    vis_pw.press("Enter", timeout=3000)
                    submit_action = "enter_key"
                except Exception:
                    pass

            if submit_action is None:
                sx, sy = int(w * 950 / 1280), int(h * 422 / 720)
                _real_click(page, sx, sy)
                submit_action = f"canvas_click({sx},{sy})"

            result["submit_action"] = submit_action
            result["ok"] = True
        else:
            # Verified 1280x720 LayaAir login canvas coordinates
            result["strategy"] = "canvas_fallback"
            ux, uy = int(w * 950 / 1280), int(h * 206 / 720)
            px, py = int(w * 950 / 1280), int(h * 286 / 720)
            sx, sy = int(w * 950 / 1280), int(h * 422 / 720)

            _real_click(page, ux, uy)
            time.sleep(0.5)
            u_active = _active_element_meta(page)
            result["u_active"] = u_active
            result["all_inputs_after_click"] = _inputs_meta_only(page)
            u_is_input = bool(u_active and u_active.get("tag") in ("INPUT", "TEXTAREA"))
            if u_is_input:
                page.keyboard.press("Control+A")
                page.keyboard.press("Backspace")
            page.keyboard.type(username, delay=35)
            time.sleep(0.3)

            _real_click(page, px, py)
            time.sleep(0.5)
            p_active = _active_element_meta(page)
            result["p_active"] = p_active
            p_is_input = bool(p_active and p_active.get("tag") in ("INPUT", "TEXTAREA"))
            if p_is_input:
                page.keyboard.press("Control+A")
                page.keyboard.press("Backspace")
            page.keyboard.type(password, delay=35)
            time.sleep(0.4)

            _real_click(page, sx, sy)
            result["submit_action"] = f"canvas_click(u_in={u_is_input},p_in={p_is_input},submit=({sx},{sy}))"
            result["ok"] = True
    except Exception as e:
        result["ok"] = False
        result["error"] = f"{type(e).__name__}: {_sanitize_secret(str(e), username, password)}"
    finally:
        done.set()


def run_cred_login_mode(args: argparse.Namespace, svc: ManagedServices) -> int:
    creds = load_creds(Path(args.creds_path))
    ms_url = creds["ms_url"]
    masked = mask_username(creds["username"])
    log(f"Loaded credentials for {masked} ({ms_url})")

    configure_mc_env(args.mc_dir, args.chrome_exec)
    svc.start_xvfb(args.display)
    svc.start_bot_server(
        args.bot_python, args.ckpt, args.bot_host, args.bot_port, args.temperature, args.exp_dir
    )
    from bot_manager import BotManager
    from game.img_proc import ImgTemp

    _configure_mc_logger()

    st = build_mc_settings(args, enable_automation=False, auto_join=False, ms_url=ms_url)
    bm = BotManager(st)
    svc.bm = bm
    bm.start()

    # Wait up to 45s for page title / initial load
    deadline = time.time() + 45.0
    while time.time() < deadline:
        if bm.main_thread_exception:
            log(f"BotManager error: {bm.main_thread_exception}")
            return 1
        if bm.browser.is_page_normal():
            break
        time.sleep(0.5)
    if not bm.browser.is_page_normal():
        _save_diagnostic_png(bm, args.exp_dir, "cred_login_result.png", args.display)
        log(
            f"CRED_LOGIN_PAGE_TIMEOUT: running={bm.browser.is_running()} "
            f"page={bm.browser.page is not None} title={bm.browser._page_title!r} "
            f"mitm={bm.mitm_server.is_running()} exc={bm.main_thread_exception} gexc={bm.game_exception}"
        )
        return 1

    # Wait dynamically up to 240s for either lobby login/MAIN_MENU or the rendered login button
    log("Page loaded; waiting up to 240s for login UI gold button (or auto-login)...")
    ui_ready = False
    mm_already = False
    wait_start = time.time()
    last_hb = wait_start
    ready_deadline = wait_start + 240.0
    while time.time() < ready_deadline:
        if bm.lobby_flow_id is not None:
            break
        try:
            mm_ok, _ = bm.automation.g_v.comp_temp(ImgTemp.MAIN_MENU)
            if mm_ok:
                mm_already = True
                log("MAIN_MENU already detected before login submission")
                break
        except Exception:
            pass
        png = bm.browser.screen_shot()
        if _is_majsoul_cn_login_ready(png):
            log("Login UI ready (gold button detected); settling 1.5s...")
            time.sleep(1.5)
            ui_ready = True
            break
        now_t = time.time()
        if now_t - last_hb >= 20.0:
            log(f"Still waiting for login UI gold button (elapsed={now_t - wait_start:.0f}s)...")
            last_hb = now_t
        time.sleep(3.0)

    if bm.lobby_flow_id is None and not mm_already:
        if not ui_ready:
            _save_diagnostic_png(bm, args.exp_dir, "cred_login_result.png", args.display)
            log("CRED_LOGIN_UI_NOT_READY: gold button not detected within 240s; aborting without clicking.")
            return 2
        done = threading.Event()
        result: dict = {}
        bm.browser._action_queue.put(
            lambda: _run_cred_login_in_browser_thread(
                bm, creds["username"], creds["password"], result, done
            )
        )
        if not done.wait(timeout=30.0):
            _save_diagnostic_png(bm, args.exp_dir, "cred_login_result.png", args.display)
            log("CRED_LOGIN_SUBMIT_TIMEOUT: browser action callback did not finish within 30s")
            return 2

        log(
            "Login submission summary: "
            f"ok={result.get('ok')} strategy={result.get('strategy')} "
            f"viewport={result.get('viewport')} inputs={result.get('input_count')} "
            f"buttons={result.get('button_count')} submit={result.get('submit_action')} "
            f"u_active={result.get('u_active')} p_active={result.get('p_active')} "
            f"inputs_after_click={result.get('all_inputs_after_click')} "
            f"meta={result.get('input_meta')} err={result.get('error')}"
        )
        if not result.get("ok"):
            _save_diagnostic_png(bm, args.exp_dir, "cred_login_result.png", args.display)
            return 2
    else:
        log(f"Already logged in via existing browser_data (lobby_flow_id={bm.lobby_flow_id}, main_menu={mm_already})")

    # Passively poll up to 35s for oauth2Login / MAIN_MENU visual confirmation
    log(f"MITM proxy status: running={bm.mitm_server.is_running()} proxy_str={bm.mitm_server.proxy_str}")
    poll_deadline = time.time() + 35.0
    while time.time() < poll_deadline:
        lobby_id = bm.lobby_flow_id
        main_menu_ok, main_menu_diff = False, -1.0
        try:
            main_menu_ok, main_menu_diff = bm.automation.g_v.comp_temp(ImgTemp.MAIN_MENU)
        except Exception as e:
            log(f"MAIN_MENU template check warning: {type(e).__name__}: {e}")
        log(f"Post-login poll: lobby_flow_id={lobby_id} main_menu={main_menu_ok} (diff={main_menu_diff:.1f})")
        if lobby_id is not None or main_menu_ok:
            log("Lobby indicator detected; waiting 5s to flush browser_data...")
            time.sleep(5.0)
            _save_diagnostic_png(bm, args.exp_dir, "cred_login_result.png", args.display)
            log(f"CRED_LOGIN_OK (lobby_flow_id={lobby_id}, main_menu={main_menu_ok}, diff={main_menu_diff:.1f})")
            return 0
        time.sleep(2.0)

    _save_diagnostic_png(bm, args.exp_dir, "cred_login_result.png", args.display)
    time.sleep(3.0)
    log("CRED_LOGIN_PENDING_CHECK (no lobby_flow_id or MAIN_MENU after 25s)")
    return 2


def run_smoke_mode(args: argparse.Namespace, svc: ManagedServices) -> int:
    configure_mc_env(args.mc_dir, args.chrome_exec)
    svc.start_xvfb(args.display)
    svc.start_bot_server(
        args.bot_python, args.ckpt, args.bot_host, args.bot_port, args.temperature, args.exp_dir
    )
    from bot_manager import BotManager

    target_url = f"http://{args.bot_host}:{args.bot_port}/panel"
    st = build_mc_settings(args, enable_automation=False, auto_join=False, ms_url=target_url)
    bm = BotManager(st)
    svc.bm = bm
    bm.start()

    deadline = time.time() + 45.0
    ok = False
    while time.time() < deadline:
        if bm.main_thread_exception:
            raise RuntimeError(f"BotManager exception during smoke: {bm.main_thread_exception}")
        if bm.is_bot_created() and bm.mitm_server.is_running() and bm.browser.is_page_normal():
            ok = True
            break
        time.sleep(0.5)

    if not ok:
        raise RuntimeError(
            f"Smoke timeout: bot={bm.is_bot_created()} mitm={bm.mitm_server.is_running()} "
            f"page={bm.browser.is_page_normal()} exc={bm.main_thread_exception} gexc={bm.game_exception}"
        )
    log(
        f"SMOKE_E2E_OK bot={bm.bot.info_str} mitm={bm.mitm_server.proxy_str} "
        f"page_title={bm.browser._page_title!r}"
    )
    return 0


def _wait_for_lobby_after_session(bm, timeout_s: float = 90.0) -> bool:
    """Wait for lobby after a drained match, clicking Confirm only on verified scoreboard.

    After the first verified Confirm click, harmless background clicks at (200, 360)
    advance the post-match PT/rank/reward overlays cleanly to Lobby. Always aborts
    immediately if the Shop screen is detected.
    """
    from game.img_proc import ImgTemp

    deadline = time.time() + timeout_s
    ok_clicked = 0
    bg_clicked = 0
    while time.time() < deadline:
        png = None
        try:
            png = bm.browser.screen_shot()
        except Exception:
            png = None
        im = _load_rgb(png)
        if is_shop_screen(im):
            log("Post-session MAKA: Shop screen detected; aborting return-to-lobby clicks.")
            return False
        if is_lobby_bottom_bar(im):
            return True
        try:
            mm_ok, _ = bm.automation.g_v.comp_temp(ImgTemp.MAIN_MENU)
            if mm_ok:
                return True
        except Exception:
            pass
        if is_gameover_ok_button(im) and ok_clicked < 4:
            log(
                f"Post-session MAKA: verified scoreboard Confirm button ({ok_clicked + 1}/4); "
                "clicking (1170, 660)..."
            )
            _ui_click(bm, 1170, 660)
            ok_clicked += 1
            time.sleep(3.0)
            continue
        if ok_clicked >= 1 and bg_clicked < 6:
            log(
                f"Post-session MAKA: advancing post-match overlay ({bg_clicked + 1}/6); "
                "clicking harmless spot (200, 360)..."
            )
            _ui_click(bm, 200, 360)
            bg_clicked += 1
            time.sleep(3.0)
            continue
        time.sleep(2.0)
    return False


def _maka_coords_path(args: argparse.Namespace) -> str:
    return args.maka_coords or os.path.join(args.exp_dir, "maka_coords.json")


def run_maka_mode(args: argparse.Namespace, svc: ManagedServices) -> int:
    configure_mc_env(args.mc_dir, args.chrome_exec)
    _configure_mc_logger()
    svc.start_xvfb(args.display)
    if args.attach_vnc:
        svc.start_vnc(args.display, args.vnc_port)

    mq_path = os.path.join(args.exp_dir, "model_queue_state.json")
    queue_paths = parse_ckpt_queue(args.ckpt_queue)
    mq = ModelQueueState.load(mq_path, queue_paths) if queue_paths else None
    active_ckpt = mq.current_ckpt() if mq is not None else args.ckpt
    if mq is not None:
        mq.save_atomic(mq_path)
        log(
            f"Model queue enabled ({len(mq.queue)} models, slot={mq.index % len(mq.queue) + 1}/{len(mq.queue)}): "
            f"{_ckpt_model_name(active_ckpt)}"
        )

    rotate_state_path = os.path.join(args.exp_dir, "per_game_rotate_state.json") if args.bot_rotate_ckpts else ""
    if args.bot_rotate_ckpts:
        log(f"Per-game model rotation enabled: {args.bot_rotate_ckpts}")
    svc.start_bot_server(
        args.bot_python,
        active_ckpt,
        args.bot_host,
        args.bot_port,
        args.temperature,
        args.exp_dir,
        rotate_ckpts=args.bot_rotate_ckpts,
        rotate_state_path=rotate_state_path,
    )
    from bot_manager import BotManager
    from game.img_proc import ImgTemp

    st = build_mc_settings(args, enable_automation=False, auto_join=False, ms_url=args.ms_url)
    bm = BotManager(st)
    svc.bm = bm
    bm.start()

    start_ts = time.time()
    deadline = start_ts + float(args.login_timeout_sec)
    cred_fallback_tried = False
    in_lobby = False
    while time.time() < deadline:
        if bm.main_thread_exception is not None:
            log(f"MAKA mode BotManager error: {bm.main_thread_exception}")
            return 2
        if not cred_fallback_tried and bm.lobby_flow_id is None and (time.time() - start_ts) >= 20.0:
            if Path(args.creds_path).expanduser().exists() and bm.browser.is_page_normal():
                if _is_majsoul_cn_login_ready(bm.browser.screen_shot()):
                    cred_fallback_tried = True
                    try:
                        creds = load_creds(Path(args.creds_path))
                        log(f"MAKA mode: attempting single-shot credential fallback for {mask_username(creds['username'])}")
                        time.sleep(1.5)
                        done = threading.Event()
                        res: dict = {}
                        bm.browser._action_queue.put(
                            lambda c=creds, r=res, d=done: _run_cred_login_in_browser_thread(
                                bm, c["username"], c["password"], r, d
                            )
                        )
                        if done.wait(timeout=30.0):
                            log(
                                "MAKA mode credential fallback summary: "
                                f"ok={res.get('ok')} strategy={res.get('strategy')} "
                                f"submit={res.get('submit_action')} err={res.get('error')}"
                            )
                        else:
                            log("MAKA mode credential fallback timed out waiting for browser thread (30s)")
                    except Exception as e:
                        log(f"MAKA mode credential fallback error: {type(e).__name__}")
        im = None
        try:
            im = _load_rgb(bm.browser.screen_shot())
        except Exception:
            im = None
        if is_lobby_bottom_bar(im):
            in_lobby = True
            break
        try:
            mm_ok, _ = bm.automation.g_v.comp_temp(ImgTemp.MAIN_MENU)
            if mm_ok:
                in_lobby = True
                break
        except Exception:
            pass
        time.sleep(2.0)

    if not in_lobby:
        _save_diagnostic_png(bm, args.exp_dir, "maka_login_timeout.png", args.display)
        log(f"MAKA_MODE_TIMEOUT: lobby not reached within {args.login_timeout_sec}s")
        return 2

    log("MAKA mode: lobby reached; settling 3.0s...")
    time.sleep(3.0)
    coords = MakaCoords.load(_maka_coords_path(args))
    if args.maka_probe or args.maka_probe_clicks:
        extra = parse_probe_clicks(args.maka_probe_clicks)
        summary = run_maka_probe(bm, args.exp_dir, coords, extra_clicks=extra, log_fn=log)
        log(f"MAKA_PROBE_SUMMARY: {json.dumps(summary, ensure_ascii=False)}")
        return 0 if summary.get("ok") else 2

    cfg = MakaConfig(
        daily_limit=args.maka_daily_limit,
        max_per_session=args.maka_max_per_session,
        wait_report_sec=args.maka_wait_sec,
    )
    summary = run_maka_ui_pass(bm, args.exp_dir, cfg, coords, log_fn=log)
    log(f"MAKA_PASS_SUMMARY: {json.dumps(summary, ensure_ascii=False)}")
    return 0 if summary.get("ok") else 2


def run_schedule_mode(args: argparse.Namespace, svc: ManagedServices) -> int:
    os.makedirs(args.exp_dir, exist_ok=True)
    state_path = os.path.join(args.exp_dir, "scheduler_state.json")
    cfg = ScheduleConfig(
        max_session_min=args.max_session_min,
        cooldown_min=args.cooldown_min,
        cooldown_jitter_min=args.cooldown_jitter_min,
        max_daily_min=args.max_daily_min,
        max_daily_games=args.max_daily_games,
        active_start=args.active_start,
        active_end=args.active_end,
        min_remaining_min=args.min_remaining_min,
        min_session_games=args.min_session_games,
        max_session_games=args.max_session_games,
        max_cooldown_min=args.max_cooldown_min,
        start_jitter_max_min=args.start_jitter_max_min,
        est_game_min=11.0 if args.game_mode == "4E" else 24.0,
        human_schedule=args.human_schedule,
        end_jitter_min=args.end_jitter_min,
        daily_games_min=args.daily_games_min,
        daily_games_max=args.daily_games_max,
        light_day_prob=args.light_day_prob,
        light_day_games_min=args.light_day_games_min,
        light_day_games_max=args.light_day_games_max,
        session_game_weights=parse_session_game_weights(args.session_game_weights),
        cooldown_short_min=args.cooldown_short_min,
        cooldown_short_max=args.cooldown_short_max,
        cooldown_long_min=args.cooldown_long_min,
        cooldown_long_max=args.cooldown_long_max,
        long_break_prob=args.long_break_prob,
        meal_long_break_prob=args.meal_long_break_prob,
        inter_game_pause_min_sec=args.inter_game_pause_min_sec,
        inter_game_pause_max_sec=args.inter_game_pause_max_sec,
    )
    rng = random.Random()
    configure_mc_env(args.mc_dir, args.chrome_exec)
    _configure_mc_logger()
    svc.start_xvfb(args.display)
    if args.attach_vnc:
        svc.start_vnc(args.display, args.vnc_port)

    mq_path = os.path.join(args.exp_dir, "model_queue_state.json")
    queue_paths = parse_ckpt_queue(args.ckpt_queue)
    mq = ModelQueueState.load(mq_path, queue_paths) if queue_paths else None
    active_ckpt = mq.current_ckpt() if mq is not None else args.ckpt
    if mq is not None:
        mq.save_atomic(mq_path)
        log(
            f"Model queue enabled ({len(mq.queue)} models, slot={mq.index % len(mq.queue) + 1}/{len(mq.queue)}): "
            f"{_ckpt_model_name(active_ckpt)}"
        )

    rotate_state_path = os.path.join(args.exp_dir, "per_game_rotate_state.json") if args.bot_rotate_ckpts else ""
    if args.bot_rotate_ckpts:
        log(f"Per-game model rotation enabled: {args.bot_rotate_ckpts}")
    svc.start_bot_server(
        args.bot_python,
        active_ckpt,
        args.bot_host,
        args.bot_port,
        args.temperature,
        args.exp_dir,
        rotate_ckpts=args.bot_rotate_ckpts,
        rotate_state_path=rotate_state_path,
    )
    from bot_manager import BotManager

    last_wait_log = 0.0
    while True:
        now_dt = datetime.now()
        state = DailyState.load(state_path, now_dt)
        allowed, reason, wait_sec = can_start_session(
            now_dt, state, cfg, rng=rng, state_path=state_path
        )
        if not allowed:
            if time.time() - last_wait_log >= 600.0:
                eff_cap = effective_daily_game_cap(state, cfg)
                win_info = ""
                if cfg.human_schedule:
                    es, ee = effective_window_bounds(now_dt, state, cfg)
                    win_info = f", win={es.strftime('%H:%M')}-{ee.strftime('%H:%M')}, light={state.is_light_day}"
                log(
                    f"Waiting ({reason}): {wait_sec/60:.1f} min | "
                    f"today={state.daily_games}/{eff_cap} games, "
                    f"{state.daily_active_sec/60:.1f}/{cfg.max_daily_min} min{win_info}"
                )
                last_wait_log = time.time()
            time.sleep(min(60.0, max(5.0, wait_sec)))
            continue

        # --- Start one play session ---
        last_wait_log = 0.0
        session_start_ts = time.time()
        session_game_cap, session_min_cap = plan_next_session(state, cfg, rng=rng)
        start_json_count = count_game_jsons(args.exp_dir)
        transition_games = 0
        was_in_game = False
        draining = False
        drain_start_ts = 0.0
        stop_reason = ""
        game_exc_count = 0
        last_seen_exc = None
        cred_fallback_tried = False
        last_health_poll_ts = 0.0
        override_alerted_game = -1

        st = build_mc_settings(args, enable_automation=True, auto_join=True, ms_url=args.ms_url)
        bm = BotManager(st)
        svc.bm = bm
        bm.start()
        eff_cap = effective_daily_game_cap(state, cfg)
        win_info = ""
        if cfg.human_schedule:
            es, ee = effective_window_bounds(now_dt, state, cfg)
            win_info = f", win={es.strftime('%H:%M')}-{ee.strftime('%H:%M')}, light={state.is_light_day}"
        log(
            f"Session STARTED | session_cap={session_game_cap} games / {session_min_cap:.0f} min | "
            f"today={state.daily_games}/{eff_cap} games, "
            f"{state.daily_active_sec/60:.1f}/{cfg.max_daily_min} min{win_info}"
        )

        while True:
            time.sleep(2.0)
            now_dt = datetime.now()
            now_ts = now_dt.timestamp()

            if bm.main_thread_exception is not None:
                write_attention(args.exp_dir, f"main_thread_exception: {bm.main_thread_exception}", bm)
                return 2

            cur_exc = bm.game_exception
            if cur_exc is not None and cur_exc is not last_seen_exc:
                last_seen_exc = cur_exc
                game_exc_count += 1
                log(f"game_exception ({game_exc_count}/3): {cur_exc}")
                if game_exc_count >= 3:
                    write_attention(args.exp_dir, f"repeated game_exception: {cur_exc}", bm)
                    return 3

            if (
                not draining
                and bm.lobby_flow_id is None
                and not cred_fallback_tried
                and (now_ts - session_start_ts) >= 20.0
                and Path(args.creds_path).expanduser().exists()
                and bm.browser.is_page_normal()
            ):
                if _is_majsoul_cn_login_ready(bm.browser.screen_shot()):
                    cred_fallback_tried = True
                    try:
                        creds = load_creds(Path(args.creds_path))
                        log(f"Login screen detected; attempting single-shot credential fallback for {mask_username(creds['username'])}")
                        time.sleep(1.5)
                        done = threading.Event()
                        res: dict = {}
                        bm.browser._action_queue.put(
                            lambda c=creds, r=res, d=done: _run_cred_login_in_browser_thread(
                                bm, c["username"], c["password"], r, d
                            )
                        )
                        if done.wait(timeout=30.0):
                            log(
                                "Credential fallback summary: "
                                f"ok={res.get('ok')} strategy={res.get('strategy')} "
                                f"submit={res.get('submit_action')} err={res.get('error')}"
                            )
                        else:
                            log("Credential fallback timed out waiting for browser thread (30s)")
                    except Exception as e:
                        log(f"Credential fallback error: {type(e).__name__}")

            if not draining and bm.lobby_flow_id is None and (now_ts - session_start_ts) > args.login_timeout_sec:
                write_attention(
                    args.exp_dir,
                    f"no lobby login after {args.login_timeout_sec}s (expired session or CAPTCHA?)",
                    bm,
                )
                return 4

            if (now_ts - session_start_ts) > 20.0 and not bm.browser.is_running():
                write_attention(args.exp_dir, "browser exited unexpectedly", bm)
                return 5

            in_game = bm.is_in_game()
            match_just_ended = was_in_game and not in_game
            if match_just_ended:
                transition_games += 1
                log(f"Match ended (session_transitions={transition_games})")
            was_in_game = in_game

            json_delta = max(0, count_game_jsons(args.exp_dir) - start_json_count)
            session_games = max(transition_games, json_delta)

            if match_just_ended and not draining:
                should_stop, why = should_stop_queuing(
                    now_dt,
                    session_start_ts,
                    session_games,
                    state,
                    cfg,
                    session_game_cap=session_game_cap,
                    session_min_cap=session_min_cap,
                )
                if should_stop:
                    draining = True
                    drain_start_ts = now_ts
                    stop_reason = why
                    bm.disable_autojoin()
                    log(f"Graceful drain triggered ({why}); auto_join disabled, in_game={in_game}")
                    break
                if cfg.inter_game_pause_max_sec > 0.0:
                    p_status, p_reason = _run_inter_game_pause(
                        bm,
                        args.exp_dir,
                        cfg,
                        rng,
                        session_start_ts,
                        session_games,
                        state,
                        session_game_cap,
                        session_min_cap,
                    )
                    if p_status == "exc":
                        return 2
                    if p_status == "browser_exit":
                        return 5
                    if p_status == "drain":
                        draining = True
                        drain_start_ts = time.time()
                        stop_reason = p_reason
                        break

            if in_game and (now_ts - last_health_poll_ts) >= 10.0:
                last_health_poll_ts = now_ts
                try:
                    with urllib.request.urlopen(
                        f"http://{args.bot_host}:{args.bot_port}/health", timeout=2.0
                    ) as resp:
                        health = json.loads(resp.read().decode("utf-8"))
                    consec = int(health.get("consecutive_overrides", 0) or 0)
                    g_ovr = int(health.get("game_overrides", 0) or 0)
                    if consec >= 3 and override_alerted_game != session_games:
                        override_alerted_game = session_games
                        log(
                            f"[ALERT] consecutive_overrides={consec} game_overrides={g_ovr} "
                            "in_game — possible Majsoul AFK/auto-tsumogiri"
                        )
                        try:
                            png = bm.browser.screen_shot()
                            if png:
                                shot_path = os.path.join(
                                    args.exp_dir,
                                    f"override_alert_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                                )
                                Path(shot_path).write_bytes(png)
                                log(f"Saved override alert screenshot -> {shot_path}")
                        except Exception as se:
                            log(f"Override alert screenshot failed: {se}")
                except Exception:
                    pass

            if not draining:
                should_stop, why = should_stop_queuing(
                    now_dt,
                    session_start_ts,
                    session_games,
                    state,
                    cfg,
                    session_game_cap=session_game_cap,
                    session_min_cap=session_min_cap,
                )
                if should_stop:
                    draining = True
                    drain_start_ts = now_ts
                    stop_reason = why
                    bm.disable_autojoin()
                    log(f"Graceful drain triggered ({why}); auto_join disabled, in_game={in_game}")

            if draining:
                if not in_game:
                    break
                if (now_ts - drain_start_ts) > args.drain_timeout_min * 60.0:
                    log(f"Drain timeout ({args.drain_timeout_min}m) hit; closing session anyway.")
                    break

        session_sec = time.time() - session_start_ts
        json_delta = max(0, count_game_jsons(args.exp_dir) - start_json_count)
        session_games = max(transition_games, json_delta)
        if args.auto_maka:
            try:
                log("Post-session MAKA: waiting up to 90s for lobby...")
                if _wait_for_lobby_after_session(bm, timeout_s=90.0):
                    maka_cfg = MakaConfig(
                        daily_limit=args.maka_daily_limit,
                        max_per_session=args.maka_max_per_session,
                        wait_report_sec=args.maka_wait_sec,
                    )
                    maka_coords = MakaCoords.load(_maka_coords_path(args))
                    maka_res = run_maka_ui_pass(
                        bm,
                        args.exp_dir,
                        maka_cfg,
                        maka_coords,
                        log_fn=log,
                        model_name=_ckpt_model_name(active_ckpt),
                    )
                    log(f"Post-session MAKA summary: {json.dumps(maka_res, ensure_ascii=False)}")
                else:
                    log("Post-session MAKA skipped: lobby not reached within 90s.")
            except Exception as e:
                log(f"Post-session MAKA warning (ignored so cooldown persists): {type(e).__name__}: {e}")
        if args.auto_claim_rewards:
            try:
                log("Post-session rewards: waiting up to 60s for lobby...")
                if _wait_for_lobby_after_session(bm, timeout_s=60.0):
                    rewards_res = run_rewards_ui_pass(bm, args.exp_dir, RewardsConfig(), log_fn=log)
                    log(f"Post-session rewards summary: {json.dumps(rewards_res, ensure_ascii=False)}")
                else:
                    log("Post-session rewards skipped: lobby not reached within 60s.")
            except Exception as e:
                log(f"Post-session rewards warning (ignored so cooldown persists): {type(e).__name__}: {e}")
        svc.stop_bot_manager()
        cd_sec = record_session_end(
            time.time(),
            session_sec,
            session_games,
            state,
            cfg,
            rng=rng,
            state_path=state_path,
            stop_reason=stop_reason,
        )
        eff_cap_end = effective_daily_game_cap(state, cfg)
        btype_info = ""
        if cfg.human_schedule and state.sessions and state.sessions[-1].get("break_type"):
            btype_info = f" ({state.sessions[-1]['break_type']})"
        log(
            f"Session ENDED ({stop_reason}): {session_sec/60:.1f} min, {session_games} games | "
            f"model={_ckpt_model_name(active_ckpt)} | "
            f"cooldown={cd_sec/60:.1f} min{btype_info} | today={state.daily_games}/{eff_cap_end} games, "
            f"{state.daily_active_sec/60:.1f}/{cfg.max_daily_min} min"
        )
        if mq is not None and session_games >= 1:
            next_ckpt = mq.advance(session_games, mq_path)
            if next_ckpt != active_ckpt:
                log(
                    f"Rotating bot server model: {_ckpt_model_name(active_ckpt)} -> "
                    f"{_ckpt_model_name(next_ckpt)} (next slot={mq.index % len(mq.queue) + 1}/{len(mq.queue)})"
                )
                active_ckpt = next_ckpt
                if args.no_reexec:
                    svc.restart_bot_server(
                        args.bot_python, active_ckpt, args.bot_host, args.bot_port, args.temperature, args.exp_dir
                    )
        if not args.no_reexec:
            log("Re-execing fresh process between sessions for clean mitmproxy/Playwright state...")
            svc.cleanup()
            time.sleep(1.5)
            os.chdir(WORKTREE_ROOT)
            os.execv(sys.executable, [sys.executable, SCRIPT_PATH, *sys.argv[1:]])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Linux Xvfb runner for Majsoul + LLM_Mahjong")
    p.add_argument("--mode", choices=["login", "cred-login", "run", "smoke", "maka"], required=True)
    p.add_argument("--creds-path", default=str(DEFAULT_CREDS_PATH))
    p.add_argument("--mc-dir", default=DEFAULT_MC_DIR)
    p.add_argument("--bot-python", default=DEFAULT_BOT_PYTHON)
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--ckpt-queue", default="", help="Comma-separated .pt checkpoints rotated one per play session")
    p.add_argument("--bot-rotate-ckpts", default="", help="Comma-separated .pt checkpoints alternated one per game inside serve_mjai_bot.py")
    p.add_argument("--chrome-exec", default=DEFAULT_CHROME)
    p.add_argument("--exp-dir", default=DEFAULT_EXP_DIR)
    p.add_argument("--ms-url", default="https://game.maj-soul.com/1/")
    p.add_argument("--bot-host", default="127.0.0.1")
    p.add_argument("--bot-port", type=int, default=18765)
    p.add_argument("--mitm-port", type=int, default=10999)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--display", default=":97")
    p.add_argument("--vnc-port", type=int, default=5999)
    p.add_argument("--attach-vnc", action="store_true")
    p.add_argument("--level", type=int, default=0, help="0=Bronze 1=Silver 2=Gold 3=Jade 4=Throne")
    p.add_argument("--game-mode", default="4S", choices=["4E", "4S"])
    p.add_argument("--max-session-min", type=int, default=120)
    p.add_argument("--cooldown-min", type=int, default=60)
    p.add_argument("--max-cooldown-min", type=int, default=150)
    p.add_argument("--cooldown-jitter-min", type=int, default=15)
    p.add_argument("--min-session-games", type=int, default=4)
    p.add_argument("--max-session-games", type=int, default=7)
    p.add_argument("--start-jitter-max-min", type=int, default=30)
    p.add_argument("--human-schedule", action="store_true", help="Enable randomized human-like daily plan, session sizes, skewed breaks, and inter-game pauses")
    p.add_argument("--end-jitter-min", type=int, default=0, help="Daily random early-stop jitter (0..N min before active-end)")
    p.add_argument("--daily-games-min", type=int, default=0, help="Daily randomized game budget lower bound (>0 enables)")
    p.add_argument("--daily-games-max", type=int, default=0, help="Daily randomized game budget upper bound")
    p.add_argument("--light-day-prob", type=float, default=0.0, help="Probability of a lighter daily game budget")
    p.add_argument("--light-day-games-min", type=int, default=6)
    p.add_argument("--light-day-games-max", type=int, default=10)
    p.add_argument("--session-game-weights", default="", help="Comma-separated weights for [min_session_games..max_session_games]")
    p.add_argument("--cooldown-short-min", type=float, default=40.0)
    p.add_argument("--cooldown-short-max", type=float, default=115.0)
    p.add_argument("--cooldown-long-min", type=float, default=120.0)
    p.add_argument("--cooldown-long-max", type=float, default=240.0)
    p.add_argument("--long-break-prob", type=float, default=0.30)
    p.add_argument("--meal-long-break-prob", type=float, default=0.60)
    p.add_argument("--inter-game-pause-min-sec", type=float, default=0.0)
    p.add_argument("--inter-game-pause-max-sec", type=float, default=0.0)
    p.add_argument("--max-daily-min", type=int, default=480)
    p.add_argument("--max-daily-games", type=int, default=30)
    p.add_argument("--active-start", default="09:30")
    p.add_argument("--active-end", default="23:00")
    p.add_argument("--min-remaining-min", type=int, default=25)
    p.add_argument("--drain-timeout-min", type=int, default=45)
    p.add_argument("--login-timeout-sec", type=int, default=240)
    p.add_argument("--auto-maka", action="store_true", help="Run strict UI-only MAKA pass after each session drains")
    p.add_argument("--auto-claim-rewards", action="store_true", help="Run strict UI-only free reward claim pass after post-session MAKA")
    p.add_argument("--maka-daily-limit", type=int, default=5)
    p.add_argument("--maka-max-per-session", type=int, default=3)
    p.add_argument("--maka-wait-sec", type=int, default=75)
    p.add_argument("--maka-coords", default="")
    p.add_argument("--maka-probe", action="store_true", help="Open 牌譜屋 and save gridded calibration screenshots")
    p.add_argument("--maka-probe-clicks", default="", help="Semicolon-separated 'x,y,wait' extra clicks in 1280x720 ref space")
    p.add_argument("--no-reexec", action="store_true", help="Disable inter-session os.execv process isolation")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    svc = ManagedServices()
    atexit.register(svc.cleanup)

    def _on_signal(signum, _frame):
        log(f"Received signal {signum}; shutting down cleanly...")
        svc.cleanup()
        sys.exit(0)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        if args.mode == "login":
            return run_login_mode(args, svc)
        if args.mode == "cred-login":
            return run_cred_login_mode(args, svc)
        if args.mode == "smoke":
            return run_smoke_mode(args, svc)
        if args.mode == "maka":
            return run_maka_mode(args, svc)
        return run_schedule_mode(args, svc)
    finally:
        svc.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
