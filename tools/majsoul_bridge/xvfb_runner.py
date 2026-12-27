#!/usr/bin/env python3
"""Linux Xvfb runner for MahjongCopilot + LLM_Mahjong with human-like scheduling.

Runs under /data/MahjongCopilot/venv/bin/python (NO torch required in that venv;
our DNN agent runs in a separate CPU-only serve_mjai_bot.py process on 127.0.0.1:18765).

Modes:
  --mode login : Xvfb + localhost-only x11vnc (:5999) + MC browser (no automation)
                 so the user logs into their alt account once to save browser_data.
  --mode run   : CPU serve_mjai_bot.py + duty-cycle BotManager loop enforcing
                 <=2h/session, >=1h break, <=8h/day, <=30 games/day, active window,
                 graceful finish-current-match stop, and fail-safe pause on login loss/CAPTCHA.
  --mode smoke : Offline E2E smoke test under Xvfb verifying bot server, mitmproxy,
                 and Playwright Chromium WebGL2 boot & shutdown cleanly.
"""

from __future__ import annotations

import argparse
import atexit
import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_MC_DIR = "/data/MahjongCopilot"
DEFAULT_BOT_PYTHON = "/home/hongdp/miniconda3/envs/rlhf_mahjong/bin/python"
DEFAULT_CKPT = "/data/LLM_Mahjong/experiments/exp124s2_S2/games_256000000.pt"
DEFAULT_CHROME = "/home/hongdp/.cache/ms-playwright/chromium-1208/chrome-linux64/chrome"
DEFAULT_EXP_DIR = "/data/LLM_Mahjong/experiments/majsoul_xvfb_live"

if HERE not in sys.path:
    sys.path.insert(0, HERE)

from schedule_policy import (  # noqa: E402
    DailyState,
    ScheduleConfig,
    can_start_session,
    record_session_end,
    should_stop_queuing,
)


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

    def start_xvfb(self, display: str, screen: str = "1280x800x24") -> None:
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
        self.bot_srv = subprocess.Popen(
            [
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
            ],
            cwd=WORKTREE_ROOT,
            env=env,
            stdout=srv_log,
            stderr=subprocess.STDOUT,
        )
        health = wait_http_ok(f"http://{host}:{port}/health", timeout_s=60.0)
        log(f"serve_mjai_bot.py OK on {host}:{port} (pid={self.bot_srv.pid}): {health}")
        return health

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


def run_login_mode(args: argparse.Namespace, svc: ManagedServices) -> int:
    configure_mc_env(args.mc_dir, args.chrome_exec)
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
    )
    rng = random.Random()
    configure_mc_env(args.mc_dir, args.chrome_exec)
    svc.start_xvfb(args.display)
    if args.attach_vnc:
        svc.start_vnc(args.display, args.vnc_port)
    svc.start_bot_server(
        args.bot_python, args.ckpt, args.bot_host, args.bot_port, args.temperature, args.exp_dir
    )
    from bot_manager import BotManager

    last_wait_log = 0.0
    while True:
        now_dt = datetime.now()
        state = DailyState.load(state_path, now_dt)
        allowed, reason, wait_sec = can_start_session(now_dt, state, cfg)
        if not allowed:
            if time.time() - last_wait_log >= 600.0:
                log(
                    f"Waiting ({reason}): {wait_sec/60:.1f} min | "
                    f"today={state.daily_games}/{cfg.max_daily_games} games, "
                    f"{state.daily_active_sec/60:.1f}/{cfg.max_daily_min} min"
                )
                last_wait_log = time.time()
            time.sleep(min(60.0, max(5.0, wait_sec)))
            continue

        # --- Start one play session ---
        last_wait_log = 0.0
        session_start_ts = time.time()
        start_json_count = count_game_jsons(args.exp_dir)
        transition_games = 0
        was_in_game = False
        draining = False
        drain_start_ts = 0.0
        stop_reason = ""
        game_exc_count = 0
        last_seen_exc = None

        st = build_mc_settings(args, enable_automation=True, auto_join=True, ms_url=args.ms_url)
        bm = BotManager(st)
        svc.bm = bm
        bm.start()
        log(
            f"Session STARTED | today={state.daily_games}/{cfg.max_daily_games} games, "
            f"{state.daily_active_sec/60:.1f}/{cfg.max_daily_min} min"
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
            if was_in_game and not in_game:
                transition_games += 1
                log(f"Match ended (session_transitions={transition_games})")
            was_in_game = in_game

            json_delta = max(0, count_game_jsons(args.exp_dir) - start_json_count)
            session_games = max(transition_games, json_delta)

            if not draining:
                should_stop, why = should_stop_queuing(
                    now_dt, session_start_ts, session_games, state, cfg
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
        log(
            f"Session ENDED ({stop_reason}): {session_sec/60:.1f} min, {session_games} games | "
            f"cooldown={cd_sec/60:.1f} min | today={state.daily_games}/{cfg.max_daily_games} games, "
            f"{state.daily_active_sec/60:.1f}/{cfg.max_daily_min} min"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Linux Xvfb runner for Majsoul + LLM_Mahjong")
    p.add_argument("--mode", choices=["login", "run", "smoke"], required=True)
    p.add_argument("--mc-dir", default=DEFAULT_MC_DIR)
    p.add_argument("--bot-python", default=DEFAULT_BOT_PYTHON)
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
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
    p.add_argument("--cooldown-jitter-min", type=int, default=15)
    p.add_argument("--max-daily-min", type=int, default=480)
    p.add_argument("--max-daily-games", type=int, default=30)
    p.add_argument("--active-start", default="09:30")
    p.add_argument("--active-end", default="23:00")
    p.add_argument("--min-remaining-min", type=int, default=25)
    p.add_argument("--drain-timeout-min", type=int, default=45)
    p.add_argument("--login-timeout-sec", type=int, default=180)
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
        if args.mode == "smoke":
            return run_smoke_mode(args, svc)
        return run_schedule_mode(args, svc)
    finally:
        svc.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
