"""Unit tests for atomic JSON configuration persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.core.config import ConfigError, load_json_config, merge_defaults, save_json_config_atomic


def test_merge_defaults_preserves_user_values() -> None:
    defaults = {"a": 1, "nested": {"x": True, "y": "default"}}
    user = {"nested": {"y": "custom"}, "extra": 42}
    assert merge_defaults(user, defaults) == {
        "a": 1,
        "nested": {"x": True, "y": "custom"},
        "extra": 42,
    }


def test_save_and_load_atomic_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "sub" / "settings.json"
    save_json_config_atomic(cfg_path, {"mode": "fast", "count": 5})

    loaded = load_json_config(cfg_path, defaults={"mode": "daily", "extra": True})
    assert loaded == {"mode": "fast", "count": 5, "extra": True}
    # Ensure no leftover .tmp files remain
    assert list(cfg_path.parent.glob("*.tmp")) == []


def test_load_missing_returns_defaults(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    assert load_json_config(missing, defaults={"k": "v"}) == {"k": "v"}


def test_load_invalid_json_raises_config_error(tmp_path: Path) -> None:
    bad = tmp_path / "broken.json"
    bad.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_json_config(bad)
