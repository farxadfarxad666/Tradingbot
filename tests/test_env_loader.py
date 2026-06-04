from __future__ import annotations

import os
from pathlib import Path

import pytest

from xauusd_system.env import load_env_file


def test_load_env_file_overrides_existing_env_by_default(tmp_path: Path, monkeypatch) -> None:
    """The .env file must be the authoritative source for keys it declares,
    so an operator can rotate a secret or change a model id and have the
    next process restart actually use it — even if the parent process was
    started with a stale value in its shell env."""
    env_path = tmp_path / ".env"
    env_path.write_text("OPENAI_MODEL=gpt-5.4\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5.4-mini")  # pretend parent had stale value

    load_env_file(env_path)

    assert os.environ["OPENAI_MODEL"] == "gpt-5.4"


def test_load_env_file_with_override_false_preserves_existing(tmp_path: Path, monkeypatch) -> None:
    """Opt-out path: when a caller explicitly wants shell-set values to win
    (rare, e.g. a CI run that injects test secrets), override=False keeps
    the legacy behaviour."""
    env_path = tmp_path / ".env"
    env_path.write_text("MY_KEY=from_dotenv\n", encoding="utf-8")
    monkeypatch.setenv("MY_KEY", "from_shell")

    load_env_file(env_path, override=False)

    assert os.environ["MY_KEY"] == "from_shell"


def test_load_env_file_populates_missing_key(tmp_path: Path, monkeypatch) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("BRAND_NEW_VAR=hello\n", encoding="utf-8")
    monkeypatch.delenv("BRAND_NEW_VAR", raising=False)

    load_env_file(env_path)

    assert os.environ["BRAND_NEW_VAR"] == "hello"


def test_load_env_file_strips_quotes_and_whitespace(tmp_path: Path, monkeypatch) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text('SOME_VAR =  "value with spaces"  \n', encoding="utf-8")
    monkeypatch.delenv("SOME_VAR", raising=False)

    load_env_file(env_path)

    assert os.environ["SOME_VAR"] == "value with spaces"


def test_load_env_file_skips_missing_file(tmp_path: Path) -> None:
    """No .env file present is not an error — the loader is a no-op."""
    load_env_file(tmp_path / "does-not-exist.env")  # must not raise
