"""Unit tests for tools/majsoul_bridge/majsoul_creds.py."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

BRIDGE_DIR = Path(__file__).resolve().parent.parent / "tools" / "majsoul_bridge"
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

import majsoul_creds as mc  # noqa: E402


def test_save_and_load_round_trip_and_permissions(tmp_path: Path) -> None:
    creds_dir = tmp_path / "secure_cfg"
    creds_path = creds_dir / "majsoul_creds.json"

    saved = mc.save_creds(
        username="alt_player@example.com",
        password="SuperSecret!Password9",
        ms_url=mc.SERVER_PRESETS["en"],
        path=creds_path,
    )
    assert saved == creds_path
    assert creds_path.exists()

    dir_mode = stat.S_IMODE(creds_dir.stat().st_mode)
    file_mode = stat.S_IMODE(creds_path.stat().st_mode)
    assert dir_mode == 0o700
    assert file_mode == 0o600

    loaded = mc.load_creds(creds_path)
    assert loaded["username"] == "alt_player@example.com"
    assert loaded["password"] == "SuperSecret!Password9"
    assert loaded["ms_url"] == mc.SERVER_PRESETS["en"]
    assert loaded["updated_at"]


def test_load_rejects_insecure_permissions(tmp_path: Path) -> None:
    creds_path = tmp_path / "majsoul_creds.json"
    mc.save_creds("user123", "pw123", path=creds_path)
    os.chmod(creds_path, 0o644)

    with pytest.raises(PermissionError, match="chmod 600"):
        mc.load_creds(creds_path)


def test_cmd_set_and_status_never_leak_password(tmp_path: Path, capsys) -> None:
    creds_path = tmp_path / "cfg" / "majsoul_creds.json"
    secret_pw = "UltraSecret#Token42"
    inputs = iter(["2", "alice.smith@example.com"])
    passwords = iter([secret_pw, secret_pw])

    args = mc.build_parser().parse_args(["set", "--path", str(creds_path)])
    rc = mc.cmd_set(
        args,
        input_fn=lambda _prompt: next(inputs),
        getpass_fn=lambda _prompt: next(passwords),
    )
    assert rc == 0
    out_set = capsys.readouterr()
    assert secret_pw not in out_set.out
    assert secret_pw not in out_set.err
    assert "a***h@example.com" in out_set.out
    assert "alice.smith@example.com" not in out_set.out

    status_args = mc.build_parser().parse_args(["status", "--path", str(creds_path)])
    rc_status = mc.cmd_status(status_args)
    assert rc_status == 0
    out_status = capsys.readouterr()
    assert secret_pw not in out_status.out
    assert secret_pw not in out_status.err
    assert "a***h@example.com" in out_status.out
    assert "alice.smith@example.com" not in out_status.out
    assert "password_set: True" in out_status.out


def test_cmd_set_rejects_mismatched_password(tmp_path: Path, capsys) -> None:
    creds_path = tmp_path / "majsoul_creds.json"
    inputs = iter(["1", "bob_alt"])
    passwords = iter(["passA", "passB"])

    args = mc.build_parser().parse_args(["set", "--path", str(creds_path)])
    rc = mc.cmd_set(
        args,
        input_fn=lambda _prompt: next(inputs),
        getpass_fn=lambda _prompt: next(passwords),
    )
    assert rc == 1
    assert not creds_path.exists()
    err = capsys.readouterr().err
    assert "passA" not in err
    assert "passB" not in err


def test_delete_creds(tmp_path: Path) -> None:
    creds_path = tmp_path / "majsoul_creds.json"
    assert mc.delete_creds(creds_path) is False
    mc.save_creds("user_del", "pw_del", path=creds_path)
    assert creds_path.exists()
    assert mc.delete_creds(creds_path) is True
    assert not creds_path.exists()
    assert mc.delete_creds(creds_path) is False


def test_save_rejects_non_https_url(tmp_path: Path) -> None:
    creds_path = tmp_path / "majsoul_creds.json"
    with pytest.raises(ValueError, match="https://"):
        mc.save_creds("user", "pw", ms_url="http://game.maj-soul.com/1/", path=creds_path)
    assert not creds_path.exists()
