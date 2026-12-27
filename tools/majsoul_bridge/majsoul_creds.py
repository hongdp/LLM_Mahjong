#!/usr/bin/env python3
"""Secure local credential-storage CLI for automated Majsoul alt-account login.

Stores credentials outside the git repository at:
    ~/.config/llm_mahjong/majsoul_creds.json  (dir 0700, file 0600)

Passwords are read strictly via interactive hidden prompt (getpass) and are
never accepted as CLI arguments, echoed, or logged.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import stat
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Callable

DEFAULT_CREDS_PATH = Path.home() / ".config" / "llm_mahjong" / "majsoul_creds.json"

SERVER_PRESETS: dict[str, str] = {
    "cn": "https://game.maj-soul.com/1/",
    "en": "https://mahjongsoul.game.yo-star.com/",
    "jp": "https://game.mahjongsoul.com/",
}


def mask_username(username: str) -> str:
    """Return a masked representation of a username or email address."""
    raw = (username or "").strip()
    if not raw:
        return "***"
    if "@" in raw:
        local, _, domain = raw.partition("@")
        if len(local) <= 2:
            masked_local = "***"
        else:
            masked_local = f"{local[0]}***{local[-1]}"
        return f"{masked_local}@{domain}"
    if len(raw) <= 2:
        return "***"
    return f"{raw[:2]}***{raw[-1]}"


def _validate_ms_url(ms_url: str) -> str:
    url = (ms_url or "").strip()
    if not url.startswith("https://"):
        raise ValueError(f"Server URL must start with https:// (got: {url!r})")
    return url


def _resolve_server_choice(choice: str) -> str:
    s = (choice or "").strip()
    if s in ("", "1", "cn", "CN"):
        return SERVER_PRESETS["cn"]
    if s in ("2", "en", "EN"):
        return SERVER_PRESETS["en"]
    if s in ("3", "jp", "JP"):
        return SERVER_PRESETS["jp"]
    return _validate_ms_url(s)


def save_creds(
    username: str,
    password: str,
    ms_url: str = SERVER_PRESETS["cn"],
    path: Path = DEFAULT_CREDS_PATH,
) -> Path:
    """Atomically write credentials with strict 0700 parent dir and 0600 file perms."""
    user = (username or "").strip()
    if not user:
        raise ValueError("Username/email must not be empty.")
    if not password:
        raise ValueError("Password must not be empty.")
    url = _validate_ms_url(ms_url)

    target = Path(path).expanduser()
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(parent, 0o700)

    payload = {
        "ms_url": url,
        "username": user,
        "password": password,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=".majsoul_creds.", suffix=".tmp", dir=str(parent)
    )
    tmp_path = Path(tmp_name)
    try:
        # Enforce 0600 before writing any bytes (mkstemp creates 0600; re-open/chmod defensively).
        os.close(tmp_fd)
        fd = os.open(
            str(tmp_path),
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            0o600,
        )
        try:
            view = memoryview(encoded)
            written = 0
            while written < len(view):
                n = os.write(fd, view[written:])
                if n <= 0:
                    raise OSError("Short write while saving credentials")
                written += n
            os.fsync(fd)
        finally:
            os.close(fd)
        os.chmod(tmp_path, 0o600)
        os.replace(str(tmp_path), str(target))
        os.chmod(target, 0o600)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return target


def load_creds(path: Path = DEFAULT_CREDS_PATH) -> dict:
    """Load credentials after verifying strict file permissions (no group/other access)."""
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"Credentials file not found: {target}")

    mode = target.stat().st_mode
    if (mode & 0o077) != 0:
        oct_mode = oct(stat.S_IMODE(mode))
        raise PermissionError(
            f"Insecure permissions {oct_mode} on {target}; run: chmod 600 {target}"
        )

    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid credentials format in {target}")

    username = data.get("username")
    password = data.get("password")
    ms_url = data.get("ms_url")
    if not isinstance(username, str) or not username.strip():
        raise ValueError(f"Missing or empty 'username' in {target}")
    if not isinstance(password, str) or not password:
        raise ValueError(f"Missing or empty 'password' in {target}")
    if not isinstance(ms_url, str) or not ms_url.startswith("https://"):
        raise ValueError(f"Missing or invalid 'ms_url' (must start with https://) in {target}")

    return data


def delete_creds(path: Path = DEFAULT_CREDS_PATH) -> bool:
    """Delete stored credentials file if it exists."""
    target = Path(path).expanduser()
    if not target.exists():
        return False
    target.unlink()
    return True


def cmd_set(
    args: argparse.Namespace,
    input_fn: Callable[[str], str] = input,
    getpass_fn: Callable[[str], str] = getpass.getpass,
) -> int:
    print("选择雀魂服务器：")
    print(f"  [1] 国服 CN ({SERVER_PRESETS['cn']}) [默认]")
    print(f"  [2] 国际服 EN ({SERVER_PRESETS['en']})")
    print(f"  [3] 日服 JP ({SERVER_PRESETS['jp']})")
    print("  或直接输入自定义 https:// URL")
    try:
        choice = input_fn("服务器 [1]: ")
        ms_url = _resolve_server_choice(choice)
    except ValueError as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1

    username = input_fn("账号/邮箱: ").strip()
    if not username:
        print("错误: 账号/邮箱不能为空。", file=sys.stderr)
        return 1

    password = getpass_fn("密码 (输入隐藏): ")
    if not password:
        print("错误: 密码不能为空。", file=sys.stderr)
        return 1

    confirm = getpass_fn("再次输入密码 (输入隐藏): ")
    if password != confirm:
        print("错误: 两次输入的密码不一致，未保存。", file=sys.stderr)
        return 1

    try:
        saved_path = save_creds(username=username, password=password, ms_url=ms_url, path=Path(args.path))
    except Exception as e:
        print(f"保存失败: {e}", file=sys.stderr)
        return 1

    mode_str = oct(stat.S_IMODE(saved_path.stat().st_mode))
    print(f"已安全保存凭据：{saved_path} (权限 {mode_str}, 等同 chmod 600)")
    print(f"  服务器: {ms_url}")
    print(f"  账号:   {mask_username(username)}")
    print("  密码:   [已隐藏保存]")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    target = Path(args.path).expanduser()
    if not target.exists():
        print(f"状态: 未存储凭据 ({target})")
        return 0

    raw_mode = stat.S_IMODE(target.stat().st_mode)
    mode_str = f"{raw_mode:04o}"
    try:
        data = load_creds(target)
    except PermissionError as e:
        print(f"状态: 文件存在但权限过宽 ({mode_str}) -> {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"状态: 文件存在但读取失败 ({target}) -> {e}", file=sys.stderr)
        return 1

    print("状态: 已存储凭据")
    print(f"  路径:         {target}")
    print(f"  权限:         {mode_str}")
    print(f"  服务器:       {data['ms_url']}")
    print(f"  账号:         {mask_username(data['username'])}")
    print("  password_set: True")
    print(f"  updated_at:   {data.get('updated_at', 'unknown')}")
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    target = Path(args.path).expanduser()
    if delete_creds(target):
        print(f"已删除凭据文件: {target}")
    else:
        print(f"未找到凭据文件，无需删除: {target}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--path",
        default=str(DEFAULT_CREDS_PATH),
        help=f"凭据文件路径（默认: {DEFAULT_CREDS_PATH}）",
    )

    parser = argparse.ArgumentParser(
        prog="majsoul-creds",
        description="安全存储雀魂小号登录凭据到本地 0600 文件（不进 git、不回显、不进历史）。",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_set = sub.add_parser("set", parents=[common], help="交互式保存/更新凭据（隐藏密码输入）")
    p_set.set_defaults(func=cmd_set)

    p_status = sub.add_parser("status", parents=[common], help="查看脱敏后的凭据状态")
    p_status.set_defaults(func=cmd_status)

    p_del = sub.add_parser("delete", parents=[common], help="删除已保存的凭据文件")
    p_del.set_defaults(func=cmd_delete)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
